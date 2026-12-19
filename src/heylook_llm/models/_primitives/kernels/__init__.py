"""Pure-MLX Metal kernels and load-time projection fusion helpers.

Zero ``mlx_vlm`` or ``providers/`` imports.
"""

from .hc_verify import (
    QWEN4_HC_DTYPE_ATTR,
    QWEN4_HC_FUSED_ATTR,
    QWEN4_HC_FUSED_DTYPE_ATTR,
    QWEN4_HC_FUSED_ROWS_ATTR,
    QWEN4_HC_PROJECTIONS,
    QWEN4_HC_ROWS_ATTR,
    QWEN4_SDPA_DTYPE_ATTR,
    QWEN4_SDPA_ROWS_ATTR,
    FusedHCDownInject,
    build_fused_hc_down_inject,
    qwen4_dense_sdpa_exact_rows,
    qwen4_hc_exact_rows,
    qwen4_hc_fused_exact_rows,
    qwen4_hc_modules,
    qwen4_hc_split_gates,
    qwen4_qsa_attentions,
)
from .linear_kernels import (
    MAX_VERIFY_T,
    MIN_QMV_OUT_ROWS,
    MIN_VERIFY_T,
    FusedQuantizedLinears,
    fuse_quantized_linears,
    quantized_head_logits,
    verified_one_expert_view,
)
from .moe_kernels import (
    PATCH_QWEN4_MOE_FUSED,
    WINDOW_MAX_ROWS,
    bind_native_qwen4_moe_fused,
    get_qwen4_moe_plan,
    qwen4_moe_fused_enabled,
    run_fused_qwen4_moe,
)

__all__ = [
    "FusedHCDownInject",
    "FusedQuantizedLinears",
    "MAX_VERIFY_T",
    "MIN_QMV_OUT_ROWS",
    "MIN_VERIFY_T",
    "PATCH_QWEN4_MOE_FUSED",
    "QWEN4_HC_DTYPE_ATTR",
    "QWEN4_HC_FUSED_ATTR",
    "QWEN4_HC_FUSED_DTYPE_ATTR",
    "QWEN4_HC_FUSED_ROWS_ATTR",
    "QWEN4_HC_PROJECTIONS",
    "QWEN4_HC_ROWS_ATTR",
    "QWEN4_SDPA_DTYPE_ATTR",
    "QWEN4_SDPA_ROWS_ATTR",
    "WINDOW_MAX_ROWS",
    "bind_native_qwen4_moe_fused",
    "build_fused_hc_down_inject",
    "fuse_quantized_linears",
    "get_qwen4_moe_plan",
    "qwen4_dense_sdpa_exact_rows",
    "qwen4_hc_exact_rows",
    "qwen4_hc_fused_exact_rows",
    "qwen4_hc_modules",
    "qwen4_hc_split_gates",
    "qwen4_moe_fused_enabled",
    "qwen4_qsa_attentions",
    "quantized_head_logits",
    "run_fused_qwen4_moe",
    "verified_one_expert_view",
]
