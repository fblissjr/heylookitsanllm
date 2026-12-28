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

from ..capabilities import (
    apple_gpu_generation,
    env_enabled,
    mlx_has_bm64_affine_qmm_t,
    qmv_mma_min_rows,
)

MIN_QMV_OUT_ROWS = 32768
MIN_VERIFY_T = 2
MAX_VERIFY_T = 8
ENV_VERIFY_PAD4 = "HEYLOOK_VERIFY_PAD4"

# Dense prefill: an affine-quantized projection over at least this many rows
# dequantizes its weight and runs MLX's dense GEMM instead of
# ``quantized_matmul``. On M1/M2-class GPUs without ``mlx#5249`` (32-row
# ``affine_qmm_t``), dense GEMM outruns ``qmm`` from ~512 rows; once
# ``mlx.metallib`` includes ``mlx#5249``'s 64-row ``_bm_64_bn_32`` kernel,
# ``affine_qmm_t`` wins across full Gemma 4 / Qwen 4 layers up to ``M < 2048``
# while avoiding temporary BF16 weight allocations, crossing over at 2048 rows.
# omlx measured the dense route slower than ``qmm`` on M3-class GPUs
# (coderef/omlx commit 6d4b7d53), so it remains limited to M1/M2.
DENSE_PREFILL_MIN_ROWS_LEGACY = 512
DENSE_PREFILL_MIN_ROWS_BM64 = 2048
DENSE_PREFILL_MIN_ROWS = (
    DENSE_PREFILL_MIN_ROWS_BM64
    if mlx_has_bm64_affine_qmm_t()
    else DENSE_PREFILL_MIN_ROWS_LEGACY
)
DENSE_PREFILL_MIN_OUT_ROWS = 256
DENSE_PREFILL_MAX_OUT_ROWS = 131072
DENSE_PREFILL_GPU_GENERATIONS = frozenset({13, 14})
ENV_DENSE_PREFILL = "HEYLOOK_DENSE_PREFILL"


def dense_prefill_enabled() -> bool:
    """True on M1/M2-class GPUs unless ``HEYLOOK_DENSE_PREFILL`` is off.

    M3 and later keep ``quantized_matmul``: the dense route lost there in
    omlx's measurement, and M5+ has its own ``qmm_nax`` kernels.
    """
    if not env_enabled(ENV_DENSE_PREFILL, default=True):
        return False
    return apple_gpu_generation() in DENSE_PREFILL_GPU_GENERATIONS


def quantized_linear_matmul(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: Optional[mx.array],
    *,
    group_size: int,
    bits: int,
    mode: str,
) -> mx.array:
    """``x @ W.T`` for a quantized ``W``, taking dense prefill on wide inputs.

    Rows below ``DENSE_PREFILL_MIN_ROWS``, output shapes outside
    ``[DENSE_PREFILL_MIN_OUT_ROWS, DENSE_PREFILL_MAX_OUT_ROWS]`` (tiny MoE
    routers and giant untied vocab heads), non-affine modes, and inputs whose
    dtype differs from the scales (a mixed-dtype GEMM would promote to fp32)
    stay on ``quantized_matmul`` unchanged.
    """
    if (
        x.ndim >= 2
        and x.size >= DENSE_PREFILL_MIN_ROWS * x.shape[-1]
        and DENSE_PREFILL_MIN_OUT_ROWS <= int(weight.shape[0]) <= DENSE_PREFILL_MAX_OUT_ROWS
        and mode == "affine"
        and x.dtype == scales.dtype
        and dense_prefill_enabled()
    ):
        # ``depends`` ties the dequantize to this call's input, so the graph
        # cannot schedule every layer's dense weight ahead of the activations.
        w = mx.dequantize(
            mx.depends(weight, x), scales, biases,
            group_size=group_size, bits=bits, mode=mode,
        )
        return x @ w.T
    return mx.quantized_matmul(
        x,
        weight,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )


class DensePrefillQuantizedLinear(nn.QuantizedLinear):
    """``nn.QuantizedLinear`` whose wide (prefill) calls take ``quantized_linear_matmul``.

    Decode and verify calls cost one row check, then run the upstream ``__call__``.
    """

    def __call__(self, x: mx.array) -> mx.array:
        if (
            x.ndim < 2
            or x.size < DENSE_PREFILL_MIN_ROWS * x.shape[-1]
            or not (
                DENSE_PREFILL_MIN_OUT_ROWS
                <= int(self["weight"].shape[0])
                <= DENSE_PREFILL_MAX_OUT_ROWS
            )
            or self.mode != "affine"
        ):
            return super().__call__(x)
        y = quantized_linear_matmul(
            x,
            self["weight"],
            self["scales"],
            self.get("biases"),
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        if "bias" in self:
            y = y + self["bias"]
        return y


def adopt_dense_prefill_linears(model: nn.Module) -> int:
    """Re-class every plain ``nn.QuantizedLinear`` under ``model``; returns how many.

    Only the exact class is adopted: subclasses (LoRA wrappers, scaled or
    sharded variants) keep their own ``__call__``.
    """
    adopted = 0
    for _, module in model.named_modules():
        if type(module) is nn.QuantizedLinear:
            module.__class__ = DensePrefillQuantizedLinear
            adopted += 1
    return adopted


def _has_additive_bias(mod: Any) -> bool:
    return (isinstance(mod, dict) and "bias" in mod) or (
        hasattr(mod, "__contains__")
        and callable(getattr(mod, "get", None))
        and "bias" in mod
    )


def _pad_and_project_qmv_mma(
    x: mx.array,
    project_fn: Any,
    *,
    bits: int,
    mode: str,
    out_rows: int,
    min_out_rows: int = MIN_QMV_OUT_ROWS,
) -> mx.array:
    """Flatten 3D ``(B, T, K)`` and zero-pad ``M = B * T`` up to ``qmv_mma_min_rows``."""
    if (
        str(mode or "affine") == "affine"
        and x.ndim == 3
        and out_rows >= min_out_rows
        and env_enabled(ENV_VERIFY_PAD4, default=True)
    ):
        b, t, k = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        m = b * t
        min_rows = qmv_mma_min_rows(bits, mode)
        if MIN_VERIFY_T <= m < min_rows:
            x_flat = x.reshape(1, m, k)
            pad = mx.zeros((1, min_rows - m, k), dtype=x.dtype)
            out = project_fn(mx.concatenate([x_flat, pad], axis=1))[:, :m, :]
            return out.reshape(b, t, -1)
    return project_fn(x)


def quantized_head_logits(
    head: Any, hidden: mx.array, *, min_out_rows: int = MIN_QMV_OUT_ROWS
) -> mx.array:
    """Project ``hidden`` through an LM head / tied embedding, padding ``M = B * T`` to ``qmv_mma_min_rows``.

    Flattens 3D ``(B, T, K)`` inputs with ``2 <= B * T < qmv_mma_min_rows(bits, mode)``
    to ``(1, min_rows, K)``, projects once through MLX's ``affine_qmv_mma`` kernel,
    slices back to ``M`` rows, and restores ``(B, T, N)``.
    """
    project = (
        head.as_linear
        if isinstance(head, (nn.Embedding, nn.QuantizedEmbedding))
        else head
    )
    if isinstance(head, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
        return _pad_and_project_qmv_mma(
            hidden,
            project,
            bits=int(getattr(head, "bits", 4)),
            mode=str(getattr(head, "mode", "affine")),
            out_rows=int(head.weight.shape[0]),
            min_out_rows=min_out_rows,
        )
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
        return _pad_and_project_qmv_mma(
            x,
            lambda inp: quantized_linear_matmul(
                inp,
                self.weight,
                self.scales,
                self.biases,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            ),
            bits=self.bits,
            mode=self.mode,
            out_rows=int(self.weight.shape[0]),
            min_out_rows=MIN_QMV_OUT_ROWS,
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
    "DENSE_PREFILL_GPU_GENERATIONS",
    "DENSE_PREFILL_MAX_OUT_ROWS",
    "DENSE_PREFILL_MIN_OUT_ROWS",
    "DENSE_PREFILL_MIN_ROWS",
    "DensePrefillQuantizedLinear",
    "ENV_DENSE_PREFILL",
    "ENV_VERIFY_PAD4",
    "FusedQuantizedLinears",
    "MAX_VERIFY_T",
    "MIN_QMV_OUT_ROWS",
    "MIN_VERIFY_T",
    "_has_additive_bias",
    "adopt_dense_prefill_linears",
    "dense_prefill_enabled",
    "fuse_quantized_linears",
    "quantized_head_logits",
    "quantized_linear_matmul",
    "verified_one_expert_view",
]
