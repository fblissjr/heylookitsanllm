"""Shared RoPE and interleaved M-RoPE primitives (with single-operand fused apply)."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from heylook_llm.providers.common import mlx_vlm_adapter


def rotate_half(x: mx.array) -> mx.array:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return mx.concatenate([-x2, x1], axis=-1)


class VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta

    def __call__(self, seqlen: int) -> mx.array:
        inv_freq = 1.0 / (
            self.theta ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim)
        )
        seq = mx.arange(seqlen, dtype=inv_freq.dtype)
        return mx.outer(seq, inv_freq)


def _yarn_inv_freq(
    dim: int,
    base: float,
    rope_parameters: dict[str, Any],
    max_position_embeddings: int,
) -> tuple[mx.array, float]:
    factor = float(rope_parameters["factor"])
    original_max = rope_parameters.get(
        "original_max_position_embeddings", max_position_embeddings
    )
    beta_fast = rope_parameters.get("beta_fast") or 32
    beta_slow = rope_parameters.get("beta_slow") or 1

    def get_mscale(scale: float, mscale: float = 1.0) -> float:
        return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0

    attention_factor = rope_parameters.get("attention_factor")
    if attention_factor is None:
        mscale = rope_parameters.get("mscale")
        mscale_all_dim = rope_parameters.get("mscale_all_dim")
        if mscale and mscale_all_dim:
            attention_factor = get_mscale(factor, mscale) / get_mscale(
                factor, mscale_all_dim
            )
        else:
            attention_factor = get_mscale(factor)

    def correction_dim(num_rotations: float) -> float:
        return (dim * math.log(original_max / (num_rotations * 2 * math.pi))) / (
            2 * math.log(base)
        )

    low, high = correction_dim(beta_fast), correction_dim(beta_slow)
    if rope_parameters.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += 0.001
    ramp = mx.clip((mx.arange(dim // 2, dtype=mx.float32) - low) / (high - low), 0, 1)
    extrapolation = 1 - ramp
    pos_freqs = base ** (mx.arange(0, dim, 2).astype(mx.float32) / dim)
    inv_freq = (1.0 / (factor * pos_freqs)) * (1 - extrapolation) + (
        1.0 / pos_freqs
    ) * extrapolation
    return inv_freq, float(attention_factor)


def build_mrope(
    dim: int,
    *,
    max_position_embeddings: int = 2048,
    base: float = 10000.0,
    mrope_section: Sequence[int] = (11, 11, 10),
    rope_parameters: Optional[dict[str, Any]] = None,
) -> Any:
    """Build an interleaved ``MRoPERotaryEmbedding`` with optional YaRN scaling."""
    mrope_cls = mlx_vlm_adapter.mrope_rotary_embedding_class()
    rotary = mrope_cls(
        dim,
        max_position_embeddings=max_position_embeddings,
        base=base,
        mrope_section=list(mrope_section),
        style="interleaved",
    )
    rope_type = (rope_parameters or {}).get("type") or (rope_parameters or {}).get(
        "rope_type"
    )
    if rope_type == "yarn" and rope_parameters is not None:
        rotary._inv_freq, rotary.attention_scaling = _yarn_inv_freq(
            dim, base, rope_parameters, max_position_embeddings
        )
        rotary.fused_apply = False
        rotary._compiled_apply = None
    mx.eval(rotary.inv_freq)
    return rotary


def apply_mrope_single(rotary_emb: Any, x: mx.array, position_ids: mx.array) -> mx.array:
    """Apply M-RoPE to a single 4-D tensor without launching a throwaway second operand."""
    if (
        rotary_emb is not None
        and getattr(rotary_emb, "fused_apply", False)
        and getattr(position_ids, "ndim", 0) in (2, 3)
        and getattr(x, "ndim", 0) == 4
    ):
        kernel = mlx_vlm_adapter.mrope_apply_kernel_fn()(
            rotary_emb.dim, position_ids.ndim, rotary_emb.pairing
        )
        if kernel is not None:
            inv_freq = rotary_emb.inv_freq
            half_dim = inv_freq.shape[0]
            slots = half_dim + x.shape[-1] - half_dim * 2
            work_size = x.shape[0] * x.shape[1] * x.shape[2] * slots
            (out,) = kernel(
                inputs=[x, position_ids, inv_freq, rotary_emb.position_selector],
                template=[("T", x.dtype)],
                grid=(work_size, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[x.shape],
                output_dtypes=[x.dtype],
            )
            return out
    rotated, _ = rotary_emb.apply_rotary(x, x, position_ids, unsqueeze_dim=1)
    return rotated


def apply_multimodal_rotary_pos_emb(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array, unsqueeze_dim: int = 1
) -> tuple[mx.array, mx.array]:
    return mlx_vlm_adapter.apply_multimodal_rotary_pos_emb(
        q, k, cos, sin, style="interleaved", unsqueeze_dim=unsqueeze_dim
    )


def initialize_rope(
    dims: int,
    base: float,
    traditional: bool,
    scaling_config: Optional[dict[str, Any]] = None,
    max_position_embeddings: Optional[int] = None,
) -> Any:
    return mlx_vlm_adapter.initialize_rope(
        dims=dims,
        base=base,
        traditional=traditional,
        scaling_config=scaling_config,
        max_position_embeddings=max_position_embeddings,
    )
