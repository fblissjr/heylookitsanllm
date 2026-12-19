"""Pure-MLX quantized projection fusion, ``pad4`` head helper, and MoE view helpers.

Zero ``mlx_vlm`` or ``providers/`` imports. Shared across Gemma 4, Qwen 3.5/3.8,
Qwen 4, and Muse-Glimmer native models and runtime shims.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

MIN_QMV_OUT_ROWS = 32768
MIN_VERIFY_T = 2
MAX_VERIFY_T = 8


def _has_additive_bias(mod: Any) -> bool:
    return (isinstance(mod, dict) and "bias" in mod) or (
        hasattr(mod, "__contains__")
        and callable(getattr(mod, "get", None))
        and "bias" in mod
    )


def quantized_head_logits(
    head: Any, hidden: mx.array, *, min_out_rows: int = MIN_QMV_OUT_ROWS
) -> mx.array:
    """Project ``hidden`` through an LM head / tied embedding, padding ``T in (2, 3)`` to 4.

    MLX 0.33.0's ``quantized_matmul`` dispatches ``M < 4`` to repeated ``qmv`` (1.8x-2.8x
    slower on wide vocab heads on non-NAX GPUs; up to ``M < 6`` for 8-bit on NAX) and switches
    to ``affine_qmv_mma`` at ``M >= 4``. Zero-padding ``T in (2, 3)`` to 4 and slicing
    ``[:, :T, :]`` hits ``affine_qmv_mma`` without custom Metal kernels.
    """
    project = (
        head.as_linear
        if isinstance(head, (nn.Embedding, nn.QuantizedEmbedding))
        else head
    )
    if (
        isinstance(head, (nn.QuantizedLinear, nn.QuantizedEmbedding))
        and str(getattr(head, "mode", "affine")) == "affine"
        and hidden.ndim == 3
        and int(hidden.shape[0]) == 1
        and int(hidden.shape[1]) in (2, 3)
        and int(head.weight.shape[0]) >= min_out_rows
    ):
        t = int(hidden.shape[1])
        pad = mx.zeros((1, 4 - t, int(hidden.shape[2])), dtype=hidden.dtype)
        return project(mx.concatenate([hidden, pad], axis=1))[:, :t, :]
    return project(hidden)


def verified_one_expert_view(a: mx.array) -> mx.array:
    """Return ``a[:1]`` when it aliases ``a`` at offset 0, else ``a``.

    Eliminates MLX's 50 MB command-buffer flush on stacked MoE expert weights
    while indexing all experts from the verified base pointer.
    """
    view = a[:1]
    mx.eval(view)
    whole, first = memoryview(a), memoryview(view)
    addr_a = np.frombuffer(whole, dtype=np.uint8).ctypes.data
    addr_v = np.frombuffer(first, dtype=np.uint8).ctypes.data
    if whole.c_contiguous and first.c_contiguous and addr_v == addr_a:
        return view
    return a


@dataclass(slots=True)
class FusedQuantizedLinears:
    """Non-Module container holding concatenated sibling ``QuantizedLinear`` buffers."""

    weight: mx.array
    scales: mx.array
    biases: Optional[mx.array]
    splits: tuple[int, ...]
    group_size: int
    bits: int
    mode: str

    def project_raw(self, x: mx.array) -> mx.array:
        if (
            self.mode == "affine"
            and x.ndim == 3
            and int(x.shape[0]) == 1
            and int(x.shape[1]) in (2, 3)
            and int(self.weight.shape[0]) >= MIN_QMV_OUT_ROWS
        ):
            t = int(x.shape[1])
            pad = mx.zeros((1, 4 - t, int(x.shape[2])), dtype=x.dtype)
            out = mx.quantized_matmul(
                mx.concatenate([x, pad], axis=1),
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
            return out[:, :t, :]
        return mx.quantized_matmul(
            x,
            self.weight,
            scales=self.scales,
            biases=self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )

    def project(self, x: mx.array) -> tuple[mx.array, ...]:
        return tuple(mx.split(self.project_raw(x), list(self.splits), axis=-1))

    __call__ = project


def fuse_quantized_linears(
    linears: Sequence[Any], *, rebind_slices: bool = True
) -> Optional[FusedQuantizedLinears]:
    """Concatenate sibling bias-free ``QuantizedLinear`` weights into one buffer.

    When ``rebind_slices=True``, re-points each child module's ``weight``,
    ``scales``, and ``biases`` to zero-copy slices of the fused buffer so peak
    weight memory stays flat.
    """
    if len(linears) < 2:
        return None
    if not all(
        isinstance(m, nn.QuantizedLinear)
        and not _has_additive_bias(m)
        and (m.get("global_scale") if hasattr(m, "get") else getattr(m, "global_scale", None)) is None
        for m in linears
    ):
        return None
    bits0 = getattr(linears[0], "bits", None)
    gs0 = getattr(linears[0], "group_size", None)
    mode0 = getattr(linears[0], "mode", None)
    if bits0 is None or gs0 is None or mode0 is None:
        return None
    if any(
        getattr(m, "bits", None) != bits0
        or getattr(m, "group_size", None) != gs0
        or getattr(m, "mode", None) != mode0
        for m in linears[1:]
    ):
        return None
    weights = [getattr(m, "weight", None) for m in linears]
    scales = [getattr(m, "scales", None) for m in linears]
    biases = [getattr(m, "biases", None) for m in linears]
    if any(
        w is None
        or s is None
        or getattr(w, "ndim", 0) != 2
        or getattr(s, "ndim", 0) != 2
        for w, s in zip(weights, scales)
    ):
        return None
    has_biases = all(b is not None and getattr(b, "ndim", 0) == 2 for b in biases)
    if not has_biases and any(b is not None for b in biases):
        return None
    in_cols = int(weights[0].shape[1])
    if any(int(w.shape[1]) != in_cols for w in weights[1:]):
        return None

    fw = mx.concatenate(weights, axis=0)
    fs = mx.concatenate(scales, axis=0)
    fb = mx.concatenate(biases, axis=0) if has_biases else None
    if fb is not None:
        mx.eval(fw, fs, fb)
    else:
        mx.eval(fw, fs)

    splits: list[int] = []
    offset = 0
    for idx, m in enumerate(linears):
        rows = int(weights[idx].shape[0])
        if rebind_slices:
            m.weight = fw[offset : offset + rows]
            m.scales = fs[offset : offset + rows]
            if fb is not None:
                m.biases = fb[offset : offset + rows]
        offset += rows
        if idx < len(linears) - 1:
            splits.append(offset)

    return FusedQuantizedLinears(
        weight=fw,
        scales=fs,
        biases=fb,
        splits=tuple(splits),
        group_size=int(gs0),
        bits=int(bits0),
        mode=str(mode0),
    )


__all__ = [
    "FusedQuantizedLinears",
    "MAX_VERIFY_T",
    "MIN_QMV_OUT_ROWS",
    "MIN_VERIFY_T",
    "_has_additive_bias",
    "fuse_quantized_linears",
    "quantized_head_logits",
    "verified_one_expert_view",
]
