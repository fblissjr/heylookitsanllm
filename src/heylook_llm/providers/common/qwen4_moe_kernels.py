"""Fused MoE kernel shim & upstream ``mlx-vlm`` hook installer for Qwen4 / Qwen3.5.

All pure-MLX Metal kernels and plan builders live in
``heylook_llm.models._primitives.kernels.moe_kernels`` (zero ``mlx_vlm`` imports).
This module re-exports them for backwards compatibility and installs the
class-level patches needed only when running upstream ``mlx_vlm`` Qwen4 / Qwen3.5
MoE checkpoints.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

import mlx.core as mx

from heylook_llm.models._primitives.kernels.moe_kernels import (
    PATCH_QWEN4_MOE_FUSED,
    WINDOW_MAX_ROWS,
    _AffineFormat,
    _Qwen4MoEPlan,
    _affine_format,
    _build_plan,
    _down_window_kernel,
    _gate_up_topk_kernel,
    _gate_up_window_kernel,
    _qmv_fast_layout,
    _quantized_ok,
    _softmax_topk_rows_kernel,
    _weight_key,
    bind_native_qwen4_moe_fused,
    get_qwen4_moe_plan,
    qwen4_moe_fused_enabled,
    run_fused_qwen4_moe,
)

logger = logging.getLogger(__name__)


def bind_qwen4_moe_fused(lm: Any) -> bool:
    """Install fused MoE decode/verify hooks for Qwen4 (native and upstream)."""
    if not mx.metal.is_available():
        return False

    inner = getattr(lm, "model", None)
    layers = getattr(inner, "layers", None) or getattr(lm, "layers", None) or ()
    try:
        from mlx_vlm.models.qwen3_5.speculative_verifier import (
            Qwen3_5BatchInvariantForward,
        )
        from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock
    except ImportError:
        Qwen3_5BatchInvariantForward = None
        Qwen3_5MoeSparseMoeBlock = None

    has_upstream = Qwen3_5MoeSparseMoeBlock is not None and any(
        isinstance(getattr(layer, "mlp", None), Qwen3_5MoeSparseMoeBlock)
        for layer in layers
    )
    if not bind_native_qwen4_moe_fused(lm):
        return False
    if not has_upstream:
        return True

    # 1. Patch verifier `_feed_forward` (handles T=1..16 verify windows).
    vf_orig = getattr(Qwen3_5BatchInvariantForward, "_feed_forward", None)
    if (
        callable(vf_orig)
        and getattr(vf_orig, "_heylook_patch", None) != PATCH_QWEN4_MOE_FUSED
        and tuple(inspect.signature(vf_orig).parameters) == ("self", "feed_forward", "x")
    ):

        def _feed_forward(self, feed_forward, x):
            if isinstance(feed_forward, Qwen3_5MoeSparseMoeBlock):
                y = run_fused_qwen4_moe(feed_forward, x, linear_fn=self._linear)
                if y is not None:
                    return y
            return vf_orig(self, feed_forward, x)

        _feed_forward._heylook_patch = PATCH_QWEN4_MOE_FUSED
        _feed_forward._heylook_upstream = vf_orig
        Qwen3_5BatchInvariantForward._feed_forward = _feed_forward

    # 2. Patch `Qwen3_5MoeSparseMoeBlock.__call__` (handles T=1 undrafted decode).
    blk_orig = getattr(Qwen3_5MoeSparseMoeBlock, "__call__", None)
    if (
        callable(blk_orig)
        and getattr(blk_orig, "_heylook_patch", None) != PATCH_QWEN4_MOE_FUSED
        and tuple(inspect.signature(blk_orig).parameters) == ("self", "x")
    ):

        def _call(self, x):
            if (
                getattr(x, "ndim", 0) == 3
                and int(x.shape[0]) == 1
                and int(x.shape[1]) == 1
            ):
                y = run_fused_qwen4_moe(self, x)
                if y is not None:
                    return y
            return blk_orig(self, x)

        _call._heylook_patch = PATCH_QWEN4_MOE_FUSED
        _call._heylook_upstream = blk_orig
        Qwen3_5MoeSparseMoeBlock.__call__ = _call

    return True


__all__ = [
    "PATCH_QWEN4_MOE_FUSED",
    "WINDOW_MAX_ROWS",
    "_AffineFormat",
    "_Qwen4MoEPlan",
    "_affine_format",
    "_build_plan",
    "_down_window_kernel",
    "_gate_up_topk_kernel",
    "_gate_up_window_kernel",
    "_qmv_fast_layout",
    "_quantized_ok",
    "_softmax_topk_rows_kernel",
    "_weight_key",
    "bind_qwen4_moe_fused",
    "get_qwen4_moe_plan",
    "qwen4_moe_fused_enabled",
    "run_fused_qwen4_moe",
]
