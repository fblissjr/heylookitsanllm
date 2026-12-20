"""Self-contained row-invariant speculative verification linear & argmax helpers.

Zero ``mlx_vlm`` or ``providers/`` imports. Retains the exact dense GEMV kernel,
singleton ``gather_qmm`` oracle (for opt-in ``exact_speculative_verify=True`` and
load-time row-exact checks), packed-bitmask helpers, and native MLX 0.33.0
quantized argmax dispatch with ``T in (2, 3)`` pad-to-4 on wide heads.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import sum_gradients

from .capabilities import env_enabled, qmv_mma_min_rows
from .kernels.linear_kernels import ENV_VERIFY_PAD4, MIN_VERIFY_T

AFFINE_BITS = frozenset((2, 3, 4, 5, 6, 8))
FIXED_FORMATS = {
    "mxfp4": (4, 32),
    "mxfp8": (8, 32),
    "nvfp4": (4, 16),
}
_QUANTIZED_LINEARS = (nn.QuantizedLinear, nn.QuantizedAllToShardedLinear)
_PAD4_MIN_OUT_ROWS = 32768


def _is_scaled_quantized_linear(module: Any) -> bool:
    return type(module).__name__ == "ScaledQuantizedLinear"


def _is_quantized_switch_linear(module: Any) -> bool:
    return type(module).__name__ == "QuantizedSwitchLinear"


def supports_quantization(module: Any) -> bool:
    """Return whether ``module`` uses one of MLX's native quantized weight formats."""
    if not (
        isinstance(module, _QUANTIZED_LINEARS) or _is_quantized_switch_linear(module)
    ):
        return False
    if module.mode == "affine":
        return module.bits in AFFINE_BITS and module.group_size in (32, 64, 128)
    return (module.bits, module.group_size) == FIXED_FORMATS.get(module.mode)


def supports_optimized_affine_head(linear: Any) -> bool:
    if (
        not isinstance(linear, nn.QuantizedLinear)
        or linear.bits not in AFFINE_BITS
        or linear.mode != "affine"
        or linear.biases is None
        or linear.scales.dtype not in (mx.bfloat16, mx.float16)
        or linear.biases.dtype != linear.scales.dtype
    ):
        return False
    k = linear.weight.shape[1] * 32 // linear.bits
    n = linear.weight.shape[0]
    return k % 512 == 0 and n % 8 == 0


def _input_dims(module: Any) -> int:
    return int(module.scales.shape[-1]) * int(module.group_size)


# ---------------------------------------------------------------------------
# Exact dense verify GEMV (BF16 / FP16)
# ---------------------------------------------------------------------------

_EXACT_SPECULATIVE_VERIFY_GEMV = (
    mx.fast.metal_kernel(
        name="heylook_exact_speculative_verify_gemv",
        input_names=["x", "weight"],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=r"""
        uint lane = thread_position_in_grid.x;
        uint out_block = thread_position_in_grid.y;
        uint row = thread_position_in_grid.z;

        constexpr int TM = 4;
        constexpr int TN = 4;
        constexpr int SN = 32;
        constexpr int blockN = SN * TN;

        if (row >= R) {
            return;
        }
        int out_row = int(out_block * TM);
        if (out_row >= O) {
            return;
        }

        const device T* in_vec = x + row * K;
        const device T* mat = weight + out_row * K;

        float result[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
        int col = int(lane * TN);
        int n_iter = K / blockN;
        int leftover = K - blockN * n_iter;

        for (int iter = 0; iter < n_iter; ++iter) {
            float v[TN];
            for (int tn = 0; tn < TN; ++tn) {
                v[tn] = static_cast<float>(in_vec[col + tn]);
            }
            for (int tm = 0; tm < TM; ++tm) {
                for (int tn = 0; tn < TN; ++tn) {
                    result[tm] += static_cast<float>(mat[tm * K + col + tn]) * v[tn];
                }
            }
            col += blockN;
        }
        if (leftover > 0) {
            float v[TN];
            for (int tn = 0; tn < TN; ++tn) {
                v[tn] = (col + tn < K) ? static_cast<float>(in_vec[col + tn]) : 0.0f;
            }
            for (int tm = 0; tm < TM; ++tm) {
                for (int tn = 0; tn < TN; ++tn) {
                    T m = (col + tn < K) ? mat[tm * K + col + tn] : T(0);
                    result[tm] += static_cast<float>(m) * v[tn];
                }
            }
        }
        for (int tm = 0; tm < TM; ++tm) {
            for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
                result[tm] += simd_shuffle_down(result[tm], sn);
            }
        }
        if (lane == 0) {
            for (int tm = 0; tm < TM; ++tm) {
                out[row * O + out_row + tm] = static_cast<T>(result[tm]);
            }
        }
    """,
    )
    if mx.metal.is_available()
    else None
)


def exact_speculative_verify_dense_available() -> bool:
    return _EXACT_SPECULATIVE_VERIFY_GEMV is not None


def exact_speculative_verify_weight(
    weight: mx.array, x: mx.array
) -> Optional[mx.array]:
    """Multiply a small verification block by a dense BF16/FP16 weight."""
    if _EXACT_SPECULATIVE_VERIFY_GEMV is None or x.ndim != 3:
        return None
    batch, length, dimensions = x.shape
    outputs = weight.shape[0]
    if (
        outputs < 4
        or outputs % 4 != 0
        or dimensions >= 16 * outputs
        or weight.dtype != x.dtype
    ):
        return None
    rows = batch * length
    padded_rows = ((rows + 7) // 8) * 8
    out = _EXACT_SPECULATIVE_VERIFY_GEMV(
        inputs=[x.reshape(rows, dimensions), weight],
        template=[
            ("T", x.dtype),
            ("K", dimensions),
            ("O", outputs),
            ("R", rows),
        ],
        grid=(32, outputs // 4, padded_rows),
        threadgroup=(32, 1, 8),
        output_shapes=[(rows, outputs)],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(batch, length, outputs)


# ---------------------------------------------------------------------------
# Singleton gather_qmm fallback & packed mask helpers
# ---------------------------------------------------------------------------


def pad_verify_token_mask(token_mask: mx.array, output_size: int) -> mx.array:
    """Pad a packed vocabulary bitmask to cover every output row."""
    required = (output_size + 31) // 32
    missing = required - token_mask.shape[-1]
    if missing <= 0:
        return token_mask
    shape = (*token_mask.shape[:-1], missing)
    return mx.concatenate([token_mask, mx.zeros(shape, token_mask.dtype)], axis=-1)


def _masked_argmax(logits: mx.array, token_mask: mx.array) -> mx.array:
    if token_mask.ndim == 1:
        token_mask = token_mask[None]
    rows = logits.shape[0] * logits.shape[1]
    output_size = logits.shape[-1]
    if (
        token_mask.dtype != mx.int32
        or token_mask.shape[0] != rows
        or token_mask.shape[1] < (output_size + 31) // 32
    ):
        raise ValueError(
            "packed token mask must be int32 with one complete row per token"
        )
    token_ids = mx.arange(output_size, dtype=mx.int32)
    words = token_mask[:, token_ids // 32]
    allowed = ((words >> (token_ids % 32)) & 1).astype(mx.bool_)
    flat_logits = logits.reshape(rows, output_size)
    masked = mx.where(allowed, flat_logits, -float("inf"))
    return mx.argmax(masked, axis=-1).reshape(logits.shape[:2])


def singleton_quantized_linear(linear: Any, x: mx.array) -> Optional[mx.array]:
    """Fuse a runtime-sized batch while retaining singleton qmv arithmetic."""
    if (
        not supports_quantization(linear)
        or not isinstance(linear, _QUANTIZED_LINEARS)
        or x.ndim != 3
        or x.shape[-1] != _input_dims(linear)
    ):
        return None
    if isinstance(linear, nn.QuantizedAllToShardedLinear):
        x = sum_gradients(linear.group)(x)
    indices = mx.zeros((*x.shape[:2], 1), dtype=mx.int32)
    projected = mx.expand_dims(mx.contiguous(x), (-2, -3))
    output = (
        mx.gather_qmm(
            projected,
            linear.weight[None],
            linear.scales[None],
            None if linear.biases is None else linear.biases[None],
            rhs_indices=indices,
            transpose=True,
            group_size=linear.group_size,
            bits=linear.bits,
            mode=linear.mode,
            sorted_indices=False,
        )
        .squeeze(-2)
        .squeeze(-2)
    )
    if "bias" in linear:
        output = output + linear["bias"]
    return output


def singleton_quantized_argmax(
    linear: Any, x: mx.array, token_mask: Optional[mx.array] = None
) -> Optional[mx.array]:
    logits = singleton_quantized_linear(linear, x)
    if logits is None:
        return None
    if token_mask is not None:
        return _masked_argmax(logits, token_mask)
    return mx.argmax(logits, axis=-1)


# ---------------------------------------------------------------------------
# High-level target verify linear / argmax dispatchers
# ---------------------------------------------------------------------------


def _use_target_verify_dense(linear: Any, x: mx.array) -> bool:
    return (
        exact_speculative_verify_dense_available()
        and x.ndim == 3
        and (x.shape[0] > 1 or x.shape[1] > 1)
        and (
            isinstance(linear, (nn.Linear, nn.QuantizedLinear))
            or _is_scaled_quantized_linear(linear)
        )
    )


def _target_verify_timewise(fn: Any, x: mx.array) -> mx.array:
    return mx.concatenate(
        [fn(mx.contiguous(x[:, i : i + 1])) for i in range(x.shape[1])], axis=1
    )


def _target_verify_singletons(fn: Any, x: mx.array) -> mx.array:
    rows = [
        mx.concatenate(
            [fn(x[row : row + 1, i : i + 1]) for i in range(x.shape[1])], axis=1
        )
        for row in range(x.shape[0])
    ]
    return mx.concatenate(rows, axis=0)


def _decode_quantized_linears_fused(
    linears: Sequence[Any], x: mx.array
) -> Optional[tuple[mx.array, ...]]:
    if (
        x.ndim != 3
        or x.shape[1] != 1
        or len(linears) != 4
        or not all(isinstance(linear, nn.QuantizedLinear) for linear in linears)
    ):
        return None
    first = linears[0]
    if not all(
        linear.bits == first.bits
        and linear.group_size == first.group_size
        and linear.mode == first.mode
        and linear.biases is not None
        and linear.scales.dtype == x.dtype
        and linear.biases.dtype == x.dtype
        and "bias" not in linear
        for linear in linears
    ):
        return None
    cache_key = tuple(
        (id(linear.weight), id(linear.scales), id(linear.biases)) for linear in linears
    )
    cached = getattr(first, "_fused_decode_linears", None)
    if cached is None or cached[0] != cache_key:
        weights = mx.concatenate([linear.weight for linear in linears], axis=0)
        scales = mx.concatenate([linear.scales for linear in linears], axis=0)
        biases = mx.concatenate([linear.biases for linear in linears], axis=0)
        split_indices = []
        offset = 0
        for linear in linears[:-1]:
            offset += linear.weight.shape[0]
            split_indices.append(offset)
        mx.eval(weights, scales, biases)
        cached = (cache_key, weights, scales, biases, split_indices)
        first._fused_decode_linears = cached
    _, weights, scales, biases, split_indices = cached
    output = mx.quantized_matmul(
        x,
        weights,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=first.group_size,
        bits=first.bits,
        mode=first.mode,
    )
    return tuple(mx.split(output, split_indices, axis=-1))


def target_verify_quantized_linear(linear: Any, x: mx.array) -> Optional[mx.array]:
    return singleton_quantized_linear(linear, x)


def target_verify_quantized_argmax(
    linear: Any, x: mx.array, token_mask: Optional[mx.array] = None
) -> Optional[mx.array]:
    """Compute (optionally masked) quantized argmax using native MLX ``quantized_matmul``.

    Flattens 3D ``(B, T, K)`` and zero-pads ``M = B * T`` up to
    ``qmv_mma_min_rows(bits, mode)`` on wide heads (``N >= 32768``) so MLX
    dispatches ``affine_qmv_mma`` instead of repeated single-row ``qmv``.
    """
    if not supports_quantization(linear):
        return None
    mode = str(getattr(linear, "mode", "affine"))
    bits = int(getattr(linear, "bits", 4))
    min_rows = qmv_mma_min_rows(bits, mode)
    if (
        mode == "affine"
        and x.ndim == 3
        and int(linear.weight.shape[0]) >= _PAD4_MIN_OUT_ROWS
        and env_enabled(ENV_VERIFY_PAD4, default=True)
        and MIN_VERIFY_T <= int(x.shape[0]) * int(x.shape[1]) < min_rows
    ):
        b, t, k = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        m = b * t
        x_flat = x.reshape(1, m, k)
        pad = mx.zeros((1, min_rows - m, k), dtype=x.dtype)
        logits = linear(mx.concatenate([x_flat, pad], axis=1))[:, :m, :].reshape(b, t, -1)
    else:
        logits = linear(x)
    if token_mask is not None:
        return _masked_argmax(logits, token_mask).astype(mx.int32)
    return mx.argmax(logits, axis=-1).astype(mx.int32)


def target_verify_linear(linear: Any, x: mx.array) -> mx.array:
    if not _use_target_verify_dense(linear, x):
        return linear(x)
    if isinstance(linear, nn.QuantizedLinear):
        out = target_verify_quantized_linear(linear, x)
        if out is not None:
            return out
        if x.shape[0] > 1:
            return _target_verify_singletons(linear, x)
        return _target_verify_timewise(linear, x)
    if isinstance(linear, nn.Linear) and "bias" not in linear:
        out = exact_speculative_verify_weight(linear.weight, x)
        if out is not None:
            return out
    return _target_verify_singletons(linear, x)


def target_verify_linears(
    linears: Sequence[Any], x: mx.array
) -> tuple[mx.array, ...]:
    if not (
        x.ndim == 3
        and (x.shape[0] > 1 or x.shape[1] > 1)
        and all(
            isinstance(linear, (nn.Linear, nn.QuantizedLinear))
            or _is_scaled_quantized_linear(linear)
            for linear in linears
        )
    ):
        out = _decode_quantized_linears_fused(linears, x)
        if out is not None:
            return out
        return tuple(linear(x) for linear in linears)
    return tuple(target_verify_linear(linear, x) for linear in linears)


def target_verify_embedding_as_linear(embedding: Any, x: mx.array) -> mx.array:
    if not (x.ndim == 3 and (x.shape[0] > 1 or x.shape[1] > 1)):
        return embedding.as_linear(x)
    if isinstance(embedding, nn.QuantizedEmbedding):
        return _target_verify_timewise(embedding.as_linear, x)
    out = exact_speculative_verify_weight(embedding.weight, x)
    if out is not None:
        return out
    return _target_verify_timewise(embedding.as_linear, x)


def decode_quantized_argmax(
    linear: Any, x: mx.array, token_mask: Optional[mx.array] = None
) -> Optional[mx.array]:
    return target_verify_quantized_argmax(linear, x, token_mask=token_mask)


__all__ = [
    "AFFINE_BITS",
    "FIXED_FORMATS",
    "decode_quantized_argmax",
    "exact_speculative_verify_dense_available",
    "exact_speculative_verify_weight",
    "pad_verify_token_mask",
    "singleton_quantized_argmax",
    "singleton_quantized_linear",
    "supports_optimized_affine_head",
    "supports_quantization",
    "target_verify_embedding_as_linear",
    "target_verify_linear",
    "target_verify_linears",
    "target_verify_quantized_argmax",
    "target_verify_quantized_linear",
]
