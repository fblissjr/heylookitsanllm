"""Self-contained row-invariant speculative verification linear & argmax helpers.

Zero ``mlx_vlm`` or ``providers/`` imports. Owns the exact dense GEMV, affine
quantized QMV/QArgmax, fused sibling QMV, NVFP4 argmax, and singleton
``gather_qmm`` fallback kernels guaranteeing ``T > 1`` speculative verification
matches ``T = 1`` decode bit-for-bit.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import sum_gradients

AFFINE_BITS = frozenset((2, 3, 4, 5, 6, 8))
FIXED_FORMATS = {
    "mxfp4": (4, 32),
    "mxfp8": (8, 32),
    "nvfp4": (4, 16),
}
_QUANTIZED_LINEARS = (nn.QuantizedLinear, nn.QuantizedAllToShardedLinear)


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
# Exact affine verify QMV / QArgmax Metal kernels
# ---------------------------------------------------------------------------


def _target_verify_qlinear_header(
    bits: int, group_size: int, results_per_simdgroup: int = 4
) -> str:
    return (
        r"""
    using namespace metal;

    constant constexpr int SIMD_SIZE = 32;
    constant constexpr int BITS = __BITS__;
    constant constexpr int GS = __GS__;
    constant constexpr int PACK_FACTOR =
        (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS);
    constant constexpr int BYTES_PER_PACK =
        ((BITS & (BITS - 1)) == 0) ? 4 : (BITS == 5 ? 5 : 3);
    constant constexpr int PACKS_PER_THREAD = BITS == 2 ? 1 : 2;
    constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
    constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
    constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
    constant constexpr int RESULTS_PER_SIMDGROUP = __RESULTS_PER_SIMDGROUP__;
    constant constexpr int NUM_SIMDGROUPS = 2;
    constant constexpr int BN = RESULTS_PER_SIMDGROUP * NUM_SIMDGROUPS;

    template <typename T>
    inline float load_vector_exact(const device T* x, thread float* x_thread) {
      float sum = 0.0f;
      if (BITS == 2) {
        for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
          sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
          x_thread[i] = x[i];
          x_thread[i + 1] = x[i + 1] / 4.0f;
          x_thread[i + 2] = x[i + 2] / 16.0f;
          x_thread[i + 3] = x[i + 3] / 64.0f;
        }
      } else if (BITS == 3) {
        for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
          sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
              float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
          x_thread[i] = x[i];
          x_thread[i + 1] = x[i + 1] / 8.0f;
          x_thread[i + 2] = x[i + 2] / 64.0f;
          x_thread[i + 3] = x[i + 3] / 2.0f;
          x_thread[i + 4] = x[i + 4] / 16.0f;
          x_thread[i + 5] = x[i + 5] / 128.0f;
          x_thread[i + 6] = x[i + 6] / 4.0f;
          x_thread[i + 7] = x[i + 7] / 32.0f;
        }
      } else if (BITS == 6) {
        for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
          sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
          x_thread[i] = x[i];
          x_thread[i + 1] = x[i + 1] / 64.0f;
          x_thread[i + 2] = x[i + 2] / 16.0f;
          x_thread[i + 3] = x[i + 3] / 4.0f;
        }
      } else if (BITS == 4) {
        for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
          sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
          x_thread[i] = x[i];
          x_thread[i + 1] = x[i + 1];
          x_thread[i + 2] = x[i + 2];
          x_thread[i + 3] = x[i + 3];
        }
      } else if (BITS == 5) {
        for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
          sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
              float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
          x_thread[i] = x[i];
          x_thread[i + 1] = x[i + 1] / 32.0f;
          x_thread[i + 2] = x[i + 2] / 4.0f;
          x_thread[i + 3] = x[i + 3] / 128.0f;
          x_thread[i + 4] = x[i + 4] / 16.0f;
          x_thread[i + 5] = x[i + 5] / 2.0f;
          x_thread[i + 6] = x[i + 6] / 64.0f;
          x_thread[i + 7] = x[i + 7] / 8.0f;
        }
      } else if (BITS == 8) {
        for (int i = 0; i < VALUES_PER_THREAD; i++) {
          sum += x[i];
          x_thread[i] = x[i];
        }
      }
      return sum;
    }

    inline float qdot_exact(
        const device uint8_t* w,
        const thread float* x_thread,
        float scale,
        float bias,
        float sum) {
      float accum = 0.0f;
      if (BITS == 2) {
        for (int i = 0; i < (VALUES_PER_THREAD / 4); i++) {
          accum +=
              (x_thread[4 * i] * (w[i] & 0x03) +
               x_thread[4 * i + 1] * (w[i] & 0x0c) +
               x_thread[4 * i + 2] * (w[i] & 0x30) +
               x_thread[4 * i + 3] * (w[i] & 0xc0));
        }
      } else if (BITS == 3) {
        for (int i = 0; i < (VALUES_PER_THREAD / 8); i++) {
          const thread float* xt = x_thread + 8 * i;
          const device uint8_t* wb = w + 3 * i;
          accum += (wb[0] & 0x07) * xt[0];
          accum += (wb[0] & 0x38) * xt[1];
          accum += (wb[0] & 0xc0) * xt[2];
          accum += (wb[1] & 0x01) * (xt[2] * 256.0f);
          accum += (wb[1] & 0x0e) * xt[3];
          accum += (wb[1] & 0x70) * xt[4];
          accum += (wb[1] & 0x80) * xt[5];
          accum += (wb[2] & 0x03) * (xt[5] * 256.0f);
          accum += (wb[2] & 0x1c) * xt[6];
          accum += (wb[2] & 0xe0) * xt[7];
        }
      } else if (BITS == 6) {
        for (int i = 0; i < (VALUES_PER_THREAD / 4); i++) {
          const thread float* xt = x_thread + 4 * i;
          const device uint8_t* wb = w + 3 * i;
          accum += (wb[0] & 0x3f) * xt[0];
          accum += (wb[0] & 0xc0) * xt[1];
          accum += (wb[1] & 0x0f) * (xt[1] * 256.0f);
          accum += (wb[1] & 0xf0) * xt[2];
          accum += (wb[2] & 0x03) * (xt[2] * 256.0f);
          accum += (wb[2] & 0xfc) * xt[3];
        }
      } else if (BITS == 4) {
        const device uint16_t* ws = (const device uint16_t*)w;
        for (int i = 0; i < (VALUES_PER_THREAD / 4); i++) {
          uint packed = ws[i];
          accum +=
              (x_thread[4 * i] * (packed & 0x000f) +
               x_thread[4 * i + 1] * ((packed >> 4) & 0x000f) +
               x_thread[4 * i + 2] * ((packed >> 8) & 0x000f) +
               x_thread[4 * i + 3] * ((packed >> 12) & 0x000f));
        }
      } else if (BITS == 5) {
        for (int i = 0; i < (VALUES_PER_THREAD / 8); i++) {
          const thread float* xt = x_thread + 8 * i;
          const device uint8_t* wb = w + 5 * i;
          accum += (wb[0] & 0x1f) * xt[0];
          accum += (wb[0] & 0xe0) * xt[1];
          accum += (wb[1] & 0x3) * (xt[1] * 256.0f);
          accum += (wb[1] & 0x7c) * xt[2];
          accum += (wb[1] & 0x80) * xt[3];
          accum += (wb[2] & 0xf) * (xt[3] * 256.0f);
          accum += (wb[2] & 0xf0) * xt[4];
          accum += (wb[3] & 0x1) * (xt[4] * 256.0f);
          accum += (wb[3] & 0x3e) * xt[5];
          accum += (wb[3] & 0xc0) * xt[6];
          accum += (wb[4] & 0x7) * (xt[6] * 256.0f);
          accum += (wb[4] & 0xf8) * xt[7];
        }
      } else if (BITS == 8) {
        for (int i = 0; i < VALUES_PER_THREAD; i++) {
          accum += x_thread[i] * w[i];
        }
      }
      return scale * accum + sum * bias;
    }

    inline float qdot_exact(
        const thread uint16_t* ws,
        const thread float* x_thread,
        float scale,
        float bias,
        float sum) {
      float accum = 0.0f;
      if (BITS == 4) {
        for (int i = 0; i < (VALUES_PER_THREAD / 4); i++) {
          uint packed = ws[i];
          accum +=
              (x_thread[4 * i] * (packed & 0x000f) +
               x_thread[4 * i + 1] * ((packed >> 4) & 0x000f) +
               x_thread[4 * i + 2] * ((packed >> 8) & 0x000f) +
               x_thread[4 * i + 3] * ((packed >> 12) & 0x000f));
        }
      }
      return scale * accum + sum * bias;
    }
"""
        .replace("__BITS__", str(bits))
        .replace("__GS__", str(group_size))
        .replace("__RESULTS_PER_SIMDGROUP__", str(results_per_simdgroup))
    )


_TARGET_VERIFY_QMV_SOURCE = r"""
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
    int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    int in_vec_size_g = K_SIZE / GS;

    const device uint8_t* ws =
        (const device uint8_t*)w + out_row * in_vec_size_w +
        int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device T* sc =
        scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* bs =
        biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xk =
        x + int(b_idx) * VERIFY_T * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;

    float result[VERIFY_T][RESULTS_PER_SIMDGROUP];
    float x_thread[VERIFY_T][VALUES_PER_THREAD];
    for (int t = 0; t < VERIFY_T; ++t) {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        result[t][row] = 0.0f;
      }
    }

    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
      float sums[VERIFY_T];
      for (int t = 0; t < VERIFY_T; ++t) {
        sums[t] = load_vector_exact<T>(xk + t * K_SIZE, x_thread[t]);
      }
#pragma clang loop unroll_count(2)
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = float(sc[row * in_vec_size_g]);
        float b = float(bs[row * in_vec_size_g]);
        for (int t = 0; t < VERIFY_T; ++t) {
          result[t][row] += qdot_exact(wl, x_thread[t], s, b, sums[t]);
        }
      }
      ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sc += BLOCK_SIZE / GS;
      bs += BLOCK_SIZE / GS;
      xk += BLOCK_SIZE;
    }

    for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
      int n = out_row + row;
      for (int t = 0; t < VERIFY_T; ++t) {
        float r = simd_sum(result[t][row]);
        if (simd_lid == 0) {
          y[(int(b_idx) * VERIFY_T + t) * N_SIZE + n] = T(r);
        }
      }
    }
"""

_TARGET_VERIFY_QARGMAX_SOURCE = r"""
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
    int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    int in_vec_size_g = K_SIZE / GS;

    threadgroup float tile_best_values[VERIFY_T][NUM_SIMDGROUPS];
    threadgroup int tile_best_indices[VERIFY_T][NUM_SIMDGROUPS];

    const device uint8_t* ws =
        (const device uint8_t*)w + out_row * in_vec_size_w +
        int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device T* sc =
        scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* bs =
        biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xk =
        x + int(b_idx) * VERIFY_T * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;

    float result[VERIFY_T][RESULTS_PER_SIMDGROUP];
    float x_thread[VERIFY_T][VALUES_PER_THREAD];
    for (int t = 0; t < VERIFY_T; ++t) {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        result[t][row] = 0.0f;
      }
    }

    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
      float sums[VERIFY_T];
      for (int t = 0; t < VERIFY_T; ++t) {
        sums[t] = load_vector_exact<T>(xk + t * K_SIZE, x_thread[t]);
      }
#pragma clang loop unroll_count(2)
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = float(sc[row * in_vec_size_g]);
        float b = float(bs[row * in_vec_size_g]);
        for (int t = 0; t < VERIFY_T; ++t) {
          result[t][row] += qdot_exact(wl, x_thread[t], s, b, sums[t]);
        }
      }
      ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sc += BLOCK_SIZE / GS;
      bs += BLOCK_SIZE / GS;
      xk += BLOCK_SIZE;
    }

    for (int t = 0; t < VERIFY_T; ++t) {
      float best_value = -3.4028234663852886e38f;
      int best_index = 0;
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        int n = out_row + row;
        if (n < N_SIZE) {
          float rounded = float(T(simd_sum(result[t][row])));
          if (rounded > best_value) {
            best_value = rounded;
            best_index = n;
          }
        }
      }
      if (simd_lid == 0) {
        tile_best_values[t][simd_gid] = best_value;
        tile_best_indices[t][simd_gid] = best_index;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0 && simd_lid == 0) {
      for (int t = 0; t < VERIFY_T; ++t) {
        float best = tile_best_values[t][0];
        int best_idx = tile_best_indices[t][0];
        for (int i = 1; i < NUM_SIMDGROUPS; ++i) {
          if (tile_best_values[t][i] > best) {
            best = tile_best_values[t][i];
            best_idx = tile_best_indices[t][i];
          }
        }
        int offset = (int(b_idx) * VERIFY_T + t) * NUM_TILES + int(n_tile);
        tile_values[offset] = T(best);
        tile_indices[offset] = best_idx;
      }
    }
"""

_TARGET_VERIFY_QMV_TOKEN_TILED_SOURCE = r"""
    uint n_tile = threadgroup_position_in_grid.y;
    uint token_tile = threadgroup_position_in_grid.z;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int TOKEN_TILE = 2;
    constexpr int NUM_TOKEN_TILES = (VERIFY_T + TOKEN_TILE - 1) / TOKEN_TILE;
    int b_idx = int(token_tile) / NUM_TOKEN_TILES;
    int token_tile_idx = int(token_tile) - b_idx * NUM_TOKEN_TILES;
    int token_start = token_tile_idx * TOKEN_TILE;
    int token_count = min(TOKEN_TILE, VERIFY_T - token_start);
    int flat_token_start = b_idx * VERIFY_T + token_start;
    int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
    int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    int in_vec_size_g = K_SIZE / GS;

    const device uint8_t* ws =
        (const device uint8_t*)w + out_row * in_vec_size_w +
        int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device T* sc =
        scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* bs =
        biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xk =
        x + flat_token_start * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;

    float result[TOKEN_TILE][RESULTS_PER_SIMDGROUP];
    float x_thread[TOKEN_TILE][VALUES_PER_THREAD];
    for (int t = 0; t < TOKEN_TILE; ++t) {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        result[t][row] = 0.0f;
      }
    }

    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
      float sums[TOKEN_TILE];
      for (int t = 0; t < token_count; ++t) {
        sums[t] = load_vector_exact<T>(xk + t * K_SIZE, x_thread[t]);
      }
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = float(sc[row * in_vec_size_g]);
        float b = float(bs[row * in_vec_size_g]);
        for (int t = 0; t < token_count; ++t) {
          result[t][row] += qdot_exact(wl, x_thread[t], s, b, sums[t]);
        }
      }
      ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sc += BLOCK_SIZE / GS;
      bs += BLOCK_SIZE / GS;
      xk += BLOCK_SIZE;
    }

    for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
      int n = out_row + row;
      for (int t = 0; t < token_count; ++t) {
        float r = simd_sum(result[t][row]);
        if (simd_lid == 0) {
          y[(flat_token_start + t) * N_SIZE + n] = T(r);
        }
      }
    }
"""

_TARGET_VERIFY_QARGMAX_TOKEN_TILED_SOURCE = r"""
    uint n_tile = threadgroup_position_in_grid.y;
    uint token_tile = threadgroup_position_in_grid.z;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int TOKEN_TILE = 2;
    constexpr int NUM_TOKEN_TILES = (VERIFY_T + TOKEN_TILE - 1) / TOKEN_TILE;
    int b_idx = int(token_tile) / NUM_TOKEN_TILES;
    int token_tile_idx = int(token_tile) - b_idx * NUM_TOKEN_TILES;
    int token_start = token_tile_idx * TOKEN_TILE;
    int token_count = min(TOKEN_TILE, VERIFY_T - token_start);
    int flat_token_start = b_idx * VERIFY_T + token_start;
    int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
    int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    int in_vec_size_g = K_SIZE / GS;

    threadgroup float tile_best_values[TOKEN_TILE][NUM_SIMDGROUPS];
    threadgroup int tile_best_indices[TOKEN_TILE][NUM_SIMDGROUPS];

    const device uint8_t* ws =
        (const device uint8_t*)w + out_row * in_vec_size_w +
        int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device T* sc =
        scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* bs =
        biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xk =
        x + flat_token_start * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;

    float result[TOKEN_TILE][RESULTS_PER_SIMDGROUP];
    float x_thread[TOKEN_TILE][VALUES_PER_THREAD];
    for (int t = 0; t < TOKEN_TILE; ++t) {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        result[t][row] = 0.0f;
      }
    }

    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
      float sums[TOKEN_TILE];
      for (int t = 0; t < token_count; ++t) {
        sums[t] = load_vector_exact<T>(xk + t * K_SIZE, x_thread[t]);
      }
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = float(sc[row * in_vec_size_g]);
        float b = float(bs[row * in_vec_size_g]);
        for (int t = 0; t < token_count; ++t) {
          result[t][row] += qdot_exact(wl, x_thread[t], s, b, sums[t]);
        }
      }
      ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sc += BLOCK_SIZE / GS;
      bs += BLOCK_SIZE / GS;
      xk += BLOCK_SIZE;
    }

    for (int t = 0; t < token_count; ++t) {
      float best_value = -3.4028234663852886e38f;
      int best_index = 0;
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        int n = out_row + row;
        if (n < N_SIZE) {
          float rounded = float(T(simd_sum(result[t][row])));
          if (rounded > best_value) {
            best_value = rounded;
            best_index = n;
          }
        }
      }
      if (simd_lid == 0) {
        tile_best_values[t][simd_gid] = best_value;
        tile_best_indices[t][simd_gid] = best_index;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0 && simd_lid == 0) {
      for (int t = 0; t < token_count; ++t) {
        float best = tile_best_values[t][0];
        int best_idx = tile_best_indices[t][0];
        for (int i = 1; i < NUM_SIMDGROUPS; ++i) {
          if (tile_best_values[t][i] > best) {
            best = tile_best_values[t][i];
            best_idx = tile_best_indices[t][i];
          }
        }
        int offset = (flat_token_start + t) * NUM_TILES + int(n_tile);
        tile_values[offset] = T(best);
        tile_indices[offset] = best_idx;
      }
    }
"""

_TARGET_VERIFY_QMV_STREAMED_SOURCE = r"""
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
    int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    int in_vec_size_g = K_SIZE / GS;

    const device uint8_t* ws =
        (const device uint8_t*)w + out_row * in_vec_size_w +
        int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device T* sc =
        scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* bs =
        biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xk =
        x + int(b_idx) * VERIFY_T * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;

    float result[VERIFY_T][RESULTS_PER_SIMDGROUP];
    for (int t = 0; t < VERIFY_T; ++t) {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        result[t][row] = 0.0f;
      }
    }

    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        const device uint16_t* source =
            (const device uint16_t*)(ws + row * in_vec_size_w);
        uint16_t packed[VALUES_PER_THREAD / 4];
        for (int index = 0; index < VALUES_PER_THREAD / 4; ++index) {
          packed[index] = source[index];
        }
        float scale = float(sc[row * in_vec_size_g]);
        float bias = float(bs[row * in_vec_size_g]);
        for (int t = 0; t < VERIFY_T; ++t) {
          float x_thread[VALUES_PER_THREAD];
          float sum = load_vector_exact<T>(xk + t * K_SIZE, x_thread);
          result[t][row] += qdot_exact(packed, x_thread, scale, bias, sum);
        }
      }
      ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sc += BLOCK_SIZE / GS;
      bs += BLOCK_SIZE / GS;
      xk += BLOCK_SIZE;
    }

    for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
      int n = out_row + row;
      for (int t = 0; t < VERIFY_T; ++t) {
        float value = simd_sum(result[t][row]);
        if (simd_lid == 0) {
          y[(int(b_idx) * VERIFY_T + t) * N_SIZE + n] = T(value);
        }
      }
    }
"""

_TARGET_VERIFY_QARGMAX_STREAMED_SOURCE = r"""
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
    int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    int in_vec_size_g = K_SIZE / GS;

    threadgroup float tile_best_values[VERIFY_T][NUM_SIMDGROUPS];
    threadgroup int tile_best_indices[VERIFY_T][NUM_SIMDGROUPS];

    const device uint8_t* ws =
        (const device uint8_t*)w + out_row * in_vec_size_w +
        int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device T* sc =
        scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* bs =
        biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xk =
        x + int(b_idx) * VERIFY_T * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;

    float result[VERIFY_T][RESULTS_PER_SIMDGROUP];
    for (int t = 0; t < VERIFY_T; ++t) {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        result[t][row] = 0.0f;
      }
    }

    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        const device uint16_t* source =
            (const device uint16_t*)(ws + row * in_vec_size_w);
        uint16_t packed[VALUES_PER_THREAD / 4];
        for (int index = 0; index < VALUES_PER_THREAD / 4; ++index) {
          packed[index] = source[index];
        }
        float scale = float(sc[row * in_vec_size_g]);
        float bias = float(bs[row * in_vec_size_g]);
        for (int t = 0; t < VERIFY_T; ++t) {
          float x_thread[VALUES_PER_THREAD];
          float sum = load_vector_exact<T>(xk + t * K_SIZE, x_thread);
          result[t][row] += qdot_exact(packed, x_thread, scale, bias, sum);
        }
      }
      ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sc += BLOCK_SIZE / GS;
      bs += BLOCK_SIZE / GS;
      xk += BLOCK_SIZE;
    }

    for (int t = 0; t < VERIFY_T; ++t) {
      float best_value = -3.4028234663852886e38f;
      int best_index = 0;
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        int n = out_row + row;
        float rounded = float(T(simd_sum(result[t][row])));
        if (n < N_SIZE && rounded > best_value) {
          best_value = rounded;
          best_index = n;
        }
      }
      if (simd_lid == 0) {
        tile_best_values[t][simd_gid] = best_value;
        tile_best_indices[t][simd_gid] = best_index;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0 && simd_lid == 0) {
      for (int t = 0; t < VERIFY_T; ++t) {
        float best = tile_best_values[t][0];
        int best_idx = tile_best_indices[t][0];
        for (int i = 1; i < NUM_SIMDGROUPS; ++i) {
          if (tile_best_values[t][i] > best) {
            best = tile_best_values[t][i];
            best_idx = tile_best_indices[t][i];
          }
        }
        int offset = (int(b_idx) * VERIFY_T + t) * NUM_TILES + int(n_tile);
        tile_values[offset] = T(best);
        tile_indices[offset] = best_idx;
      }
    }
"""

_TARGET_VERIFY_MASKED_QARGMAX_SOURCE = _TARGET_VERIFY_QARGMAX_SOURCE.replace(
    "if (n < N_SIZE) {",
    """if (
          n < N_SIZE &&
          ((as_type<uint>(mask[
                (int(b_idx) * VERIFY_T + t) * mask_shape[1] + (n >> 5)]) >>
            (n & 31)) & 1u) != 0u) {""",
)

_TARGET_VERIFY_MASKED_QARGMAX_TOKEN_TILED_SOURCE = (
    _TARGET_VERIFY_QARGMAX_TOKEN_TILED_SOURCE.replace(
        "if (n < N_SIZE) {",
        """if (
          n < N_SIZE &&
          ((as_type<uint>(mask[
                (flat_token_start + t) * mask_shape[1] + (n >> 5)]) >>
            (n & 31)) & 1u) != 0u) {""",
    )
)

_TARGET_VERIFY_MASKED_QARGMAX_STREAMED_SOURCE = (
    _TARGET_VERIFY_QARGMAX_STREAMED_SOURCE.replace(
        "if (n < N_SIZE && rounded > best_value) {",
        """if (
          n < N_SIZE &&
          ((as_type<uint>(mask[
                (int(b_idx) * VERIFY_T + t) * mask_shape[1] + (n >> 5)]) >>
            (n & 31)) & 1u) != 0u &&
          rounded > best_value) {""",
    )
)


def _target_verify_fused_qmv_source(source: str, n_sizes: Sequence[int]) -> str:
    selections = []
    offset = int(n_sizes[0])
    for index, n_size in enumerate(n_sizes[1:], start=1):
        selections.append(
            f"""    if (global_out >= {offset}) {{
      local_out = global_out - {offset};
      selected_w = (const device uint8_t*)w{index};
      selected_scales = scales{index};
      selected_biases = biases{index};
    }}"""
        )
        offset += int(n_size)
    selection = "\n".join(selections)
    source = source.replace(
        "    int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;",
        f"""    int global_out = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
    int local_out = global_out;
    const device uint8_t* selected_w = (const device uint8_t*)w0;
    const device T* selected_scales = scales0;
    const device T* selected_biases = biases0;
{selection}""",
    )
    return (
        source.replace(
            "(const device uint8_t*)w + out_row * in_vec_size_w",
            "selected_w + local_out * in_vec_size_w",
        )
        .replace(
            "scales + out_row * in_vec_size_g",
            "selected_scales + local_out * in_vec_size_g",
        )
        .replace(
            "biases + out_row * in_vec_size_g",
            "selected_biases + local_out * in_vec_size_g",
        )
        .replace("int n = out_row + row;", "int n = global_out + row;")
    )


def _dtype_tag(dtype: Any) -> str:
    return {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")


@lru_cache(maxsize=None)
def _target_verify_qmv_kernel(bits, group_size, dtype, verify_t, k_size, n_size):
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_affine_qmv_"
            f"b{bits}_gs{group_size}_t{verify_t}_k{k_size}_n{n_size}_{_dtype_tag(dtype)}"
        ),
        input_names=["x", "w", "scales", "biases"],
        output_names=["y"],
        header=_target_verify_qlinear_header(bits, group_size),
        source=_TARGET_VERIFY_QMV_SOURCE,
    )


@lru_cache(maxsize=None)
def _target_verify_qargmax_kernel(bits, group_size, dtype, verify_t, k_size, n_size):
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_affine_qargmax_"
            f"b{bits}_gs{group_size}_t{verify_t}_k{k_size}_n{n_size}_{_dtype_tag(dtype)}"
        ),
        input_names=["x", "w", "scales", "biases"],
        output_names=["tile_values", "tile_indices"],
        header=_target_verify_qlinear_header(bits, group_size),
        source=_TARGET_VERIFY_QARGMAX_SOURCE,
    )


@lru_cache(maxsize=None)
def _target_verify_masked_qargmax_kernel(
    bits, group_size, dtype, verify_t, k_size, n_size
):
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_affine_masked_qargmax_"
            f"b{bits}_gs{group_size}_t{verify_t}_k{k_size}_n{n_size}_{_dtype_tag(dtype)}"
        ),
        input_names=["x", "w", "scales", "biases", "mask"],
        output_names=["tile_values", "tile_indices"],
        header=_target_verify_qlinear_header(bits, group_size),
        source=_TARGET_VERIFY_MASKED_QARGMAX_SOURCE,
    )


@lru_cache(maxsize=None)
def _target_verify_qmv_token_tiled_kernel(
    bits, group_size, dtype, verify_t, k_size, n_size
):
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_affine_qmv_tt_"
            f"b{bits}_gs{group_size}_t{verify_t}_k{k_size}_n{n_size}_{_dtype_tag(dtype)}"
        ),
        input_names=["x", "w", "scales", "biases"],
        output_names=["y"],
        header=_target_verify_qlinear_header(bits, group_size),
        source=_TARGET_VERIFY_QMV_TOKEN_TILED_SOURCE,
    )


@lru_cache(maxsize=None)
def _target_verify_qargmax_token_tiled_kernel(
    bits, group_size, dtype, verify_t, k_size, n_size
):
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_affine_qargmax_tt_"
            f"b{bits}_gs{group_size}_t{verify_t}_k{k_size}_n{n_size}_{_dtype_tag(dtype)}"
        ),
        input_names=["x", "w", "scales", "biases"],
        output_names=["tile_values", "tile_indices"],
        header=_target_verify_qlinear_header(bits, group_size),
        source=_TARGET_VERIFY_QARGMAX_TOKEN_TILED_SOURCE,
    )


@lru_cache(maxsize=None)
def _target_verify_masked_qargmax_token_tiled_kernel(
    bits, group_size, dtype, verify_t, k_size, n_size
):
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_affine_masked_qargmax_tt_"
            f"b{bits}_gs{group_size}_t{verify_t}_k{k_size}_n{n_size}_{_dtype_tag(dtype)}"
        ),
        input_names=["x", "w", "scales", "biases", "mask"],
        output_names=["tile_values", "tile_indices"],
        header=_target_verify_qlinear_header(bits, group_size),
        source=_TARGET_VERIFY_MASKED_QARGMAX_TOKEN_TILED_SOURCE,
    )


@lru_cache(maxsize=None)
def _target_verify_qmv_streamed_kernel(
    bits, group_size, dtype, verify_t, k_size, n_size
):
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_affine_qmv_st_"
            f"b{bits}_gs{group_size}_t{verify_t}_k{k_size}_n{n_size}_{_dtype_tag(dtype)}"
        ),
        input_names=["x", "w", "scales", "biases"],
        output_names=["y"],
        header=_target_verify_qlinear_header(bits, group_size, 1),
        source=_TARGET_VERIFY_QMV_STREAMED_SOURCE,
    )


@lru_cache(maxsize=None)
def _target_verify_qargmax_streamed_kernel(
    bits, group_size, dtype, verify_t, k_size, n_size
):
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_affine_qargmax_st_"
            f"b{bits}_gs{group_size}_t{verify_t}_k{k_size}_n{n_size}_{_dtype_tag(dtype)}"
        ),
        input_names=["x", "w", "scales", "biases"],
        output_names=["tile_values", "tile_indices"],
        header=_target_verify_qlinear_header(bits, group_size, 1),
        source=_TARGET_VERIFY_QARGMAX_STREAMED_SOURCE,
    )


@lru_cache(maxsize=None)
def _target_verify_masked_qargmax_streamed_kernel(
    bits, group_size, dtype, verify_t, k_size, n_size
):
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_affine_masked_qargmax_st_"
            f"b{bits}_gs{group_size}_t{verify_t}_k{k_size}_n{n_size}_{_dtype_tag(dtype)}"
        ),
        input_names=["x", "w", "scales", "biases", "mask"],
        output_names=["tile_values", "tile_indices"],
        header=_target_verify_qlinear_header(bits, group_size, 1),
        source=_TARGET_VERIFY_MASKED_QARGMAX_STREAMED_SOURCE,
    )


@lru_cache(maxsize=None)
def _target_verify_fused_qmv_kernel(bits, group_size, dtype, verify_t, k_size, n_sizes):
    shape_name = "_".join(str(n) for n in n_sizes)
    input_names = ["x"]
    for index in range(len(n_sizes)):
        input_names.extend([f"w{index}", f"scales{index}", f"biases{index}"])
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_affine_fused_qmv_"
            f"b{bits}_gs{group_size}_t{verify_t}_k{k_size}_n{shape_name}_{_dtype_tag(dtype)}"
        ),
        input_names=input_names,
        output_names=["y"],
        header=_target_verify_qlinear_header(bits, group_size),
        source=_target_verify_fused_qmv_source(_TARGET_VERIFY_QMV_SOURCE, n_sizes),
    )


@lru_cache(maxsize=None)
def _target_verify_fused_qmv_streamed_kernel(
    bits, group_size, dtype, verify_t, k_size, n_sizes
):
    shape_name = "_".join(str(n) for n in n_sizes)
    input_names = ["x"]
    for index in range(len(n_sizes)):
        input_names.extend([f"w{index}", f"scales{index}", f"biases{index}"])
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_affine_fused_qmv_st_"
            f"b{bits}_gs{group_size}_t{verify_t}_k{k_size}_n{shape_name}_{_dtype_tag(dtype)}"
        ),
        input_names=input_names,
        output_names=["y"],
        header=_target_verify_qlinear_header(bits, group_size, 1),
        source=_target_verify_fused_qmv_source(
            _TARGET_VERIFY_QMV_STREAMED_SOURCE, n_sizes
        ),
    )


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


def _can_optimized_affine_linear(linear: Any, x: mx.array) -> bool:
    if (
        not supports_optimized_affine_head(linear)
        or x.ndim != 3
        or x.shape[1] < 1
        or (linear.bits in (2, 3, 6) and x.shape[1] > 4)
        or x.dtype != linear.scales.dtype
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return False
    k = linear.weight.shape[1] * 32 // linear.bits
    return x.shape[-1] == k


def optimized_affine_linear(linear: Any, x: mx.array) -> Optional[mx.array]:
    if not _can_optimized_affine_linear(linear, x):
        return None
    batch, seq_len, k = x.shape
    n = linear.weight.shape[0]
    x = mx.contiguous(x)
    streamed = linear.bits == 4 and 6 <= seq_len <= 8
    token_tiled = linear.bits == 4 and seq_len >= 6 and not streamed
    results_per_simdgroup = 1 if streamed else 4
    if streamed:
        factory = _target_verify_qmv_streamed_kernel
    elif token_tiled:
        factory = _target_verify_qmv_token_tiled_kernel
    else:
        factory = _target_verify_qmv_kernel
    kernel = factory(linear.bits, linear.group_size, x.dtype, seq_len, k, n)
    rows_per_tg = 2 * results_per_simdgroup
    out = kernel(
        inputs=[x, linear.weight, linear.scales, linear.biases],
        template=[
            ("T", x.dtype),
            ("VERIFY_T", int(seq_len)),
            ("K_SIZE", int(k)),
            ("N_SIZE", int(n)),
        ],
        grid=(
            32,
            2 * (n // rows_per_tg),
            batch * ((seq_len + 1) // 2) if token_tiled else batch,
        ),
        threadgroup=(32, 2, 1),
        output_shapes=[(batch, seq_len, n)],
        output_dtypes=[x.dtype],
    )[0]
    if "bias" in linear:
        out = out + linear["bias"]
    return out


def optimized_affine_argmax(
    linear: Any, x: mx.array, token_mask: Optional[mx.array] = None
) -> Optional[mx.array]:
    if not _can_optimized_affine_linear(linear, x) or "bias" in linear:
        return None
    batch, seq_len, k = x.shape
    n = linear.weight.shape[0]
    streamed = linear.bits == 4 and 6 <= seq_len <= 8
    token_tiled = linear.bits == 4 and seq_len >= 6 and not streamed
    results_per_simdgroup = 1 if streamed else 4
    rows_per_tg = 2 * results_per_simdgroup
    num_tiles = n // rows_per_tg

    x = mx.contiguous(x)
    if streamed:
        factory = (
            _target_verify_masked_qargmax_streamed_kernel
            if token_mask is not None
            else _target_verify_qargmax_streamed_kernel
        )
    elif token_tiled:
        factory = (
            _target_verify_masked_qargmax_token_tiled_kernel
            if token_mask is not None
            else _target_verify_qargmax_token_tiled_kernel
        )
    else:
        factory = (
            _target_verify_masked_qargmax_kernel
            if token_mask is not None
            else _target_verify_qargmax_kernel
        )
    kernel = factory(linear.bits, linear.group_size, x.dtype, seq_len, k, n)
    inputs = [x, linear.weight, linear.scales, linear.biases]
    if token_mask is not None:
        if token_mask.ndim == 1:
            token_mask = token_mask[None, :]
        if (
            token_mask.dtype != mx.int32
            or token_mask.shape[0] != batch * seq_len
            or token_mask.shape[1] < (n + 31) // 32
        ):
            raise ValueError(
                "packed token mask must be int32 with one complete row per token"
            )
        inputs.append(token_mask)
    tile_values, tile_indices = kernel(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("VERIFY_T", int(seq_len)),
            ("K_SIZE", int(k)),
            ("N_SIZE", int(n)),
            ("NUM_TILES", int(num_tiles)),
        ],
        grid=(
            32,
            2 * num_tiles,
            batch * ((seq_len + 1) // 2) if token_tiled else batch,
        ),
        threadgroup=(32, 2, 1),
        output_shapes=[(batch, seq_len, num_tiles), (batch, seq_len, num_tiles)],
        output_dtypes=[x.dtype, mx.int32],
    )
    best_tile = mx.argmax(tile_values, axis=-1)
    return mx.take_along_axis(tile_indices, best_tile[..., None], axis=-1).squeeze(-1)


def optimized_affine_linears(
    linears: Sequence[Any], x: mx.array
) -> Optional[tuple[mx.array, ...]]:
    bits = getattr(linears[0], "bits", None) if linears else None
    if (
        not 2 <= len(linears) <= 4
        or x.ndim != 3
        or not 1 < x.shape[1] <= 8
        or not all(
            isinstance(linear, nn.QuantizedLinear)
            and linear.bits == bits
            and linear.group_size == linears[0].group_size
            and linear.mode == linears[0].mode
            and "bias" not in linear
            and _can_optimized_affine_linear(linear, x)
            for linear in linears
        )
    ):
        return None
    batch, seq_len, k = x.shape
    n_sizes = tuple(int(linear.weight.shape[0]) for linear in linears)
    total_n = sum(n_sizes)
    x = mx.contiguous(x)
    streamed = bits == 4 and seq_len >= 6
    factory = (
        _target_verify_fused_qmv_streamed_kernel
        if streamed
        else _target_verify_fused_qmv_kernel
    )
    kernel = factory(bits, linears[0].group_size, x.dtype, seq_len, k, n_sizes)
    inputs = [x]
    for linear in linears:
        inputs.extend([linear.weight, linear.scales, linear.biases])
    out = kernel(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("VERIFY_T", int(seq_len)),
            ("K_SIZE", int(k)),
            ("N_SIZE", int(total_n)),
        ],
        grid=(32, 2 * (total_n // (2 if streamed else 8)), batch),
        threadgroup=(32, 2, 1),
        output_shapes=[(batch, seq_len, total_n)],
        output_dtypes=[x.dtype],
    )[0]
    split_indices = []
    offset = 0
    for n_size in n_sizes[:-1]:
        offset += n_size
        split_indices.append(offset)
    return tuple(mx.split(out, split_indices, axis=-1))


# ---------------------------------------------------------------------------
# NVFP4 argmax kernel
# ---------------------------------------------------------------------------

_NVFP4_ARGMAX_HEADER = r"""
    using namespace metal;

    constant constexpr int SIMD_SIZE = 32;
    constant constexpr int VALUES_PER_THREAD = 8;
    constant constexpr int BLOCK_SIZE = SIMD_SIZE * VALUES_PER_THREAD;
    constant constexpr int RESULTS_PER_SIMDGROUP = 4;
    constant constexpr int NUM_SIMDGROUPS = 2;
    constant constexpr int ROWS_PER_THREADGROUP =
        RESULTS_PER_SIMDGROUP * NUM_SIMDGROUPS;

    inline float decode_e2m1(uint value) {
        half decoded = as_type<half>(ushort((value & 7) << 9));
        decoded *= 16384.0h;
        return float(value & 8 ? -decoded : decoded);
    }

    inline float decode_e4m3(uint8_t value) {
        half decoded = as_type<half>(ushort((value & 127) << 7));
        decoded *= 256.0h;
        return float(value & 128 ? -decoded : decoded);
    }

    inline float nvfp4_dot(
        const device uint8_t* weight,
        const thread float* values,
        float scale) {
        const device uint16_t* packed =
            reinterpret_cast<const device uint16_t*>(weight);
        float result = 0.0f;
        for (int index = 0; index < 2; ++index) {
            uint word = packed[index];
            result +=
                values[4 * index] * decode_e2m1(word) +
                values[4 * index + 1] * decode_e2m1(word >> 4) +
                values[4 * index + 2] * decode_e2m1(word >> 8) +
                values[4 * index + 3] * decode_e2m1(word >> 12);
        }
        return scale * result;
    }
"""

_NVFP4_ARGMAX_SOURCE = r"""
    uint output_tile = threadgroup_position_in_grid.y;
    uint batch_index = threadgroup_position_in_grid.z;
    uint simd_group = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint output_row =
        output_tile * ROWS_PER_THREADGROUP +
        simd_group * RESULTS_PER_SIMDGROUP;

    threadgroup float group_values[VERIFY_T][NUM_SIMDGROUPS];
    threadgroup int group_indices[VERIFY_T][NUM_SIMDGROUPS];
    float results[VERIFY_T][RESULTS_PER_SIMDGROUP];
    float values[VERIFY_T][VALUES_PER_THREAD];
    for (int token = 0; token < VERIFY_T; ++token) {
        for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            results[token][row] = 0.0f;
        }
    }

    const device uint8_t* weight_bytes = reinterpret_cast<const device uint8_t*>(w);
    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
        int lane_start = k + int(lane) * VALUES_PER_THREAD;
        if (lane_start < K_SIZE) {
            for (int token = 0; token < VERIFY_T; ++token) {
                const device T* input =
                    x + (int(batch_index) * VERIFY_T + token) * K_SIZE + lane_start;
                for (int index = 0; index < VALUES_PER_THREAD; ++index) {
                    values[token][index] = float(input[index]);
                }
            }
            for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
                int n = int(output_row) + row;
                const device uint8_t* weight =
                    weight_bytes + n * (K_SIZE / 2) + lane_start / 2;
                float scale = decode_e4m3(
                    scales[n * (K_SIZE / 16) + lane_start / 16]
                );
                for (int token = 0; token < VERIFY_T; ++token) {
                    results[token][row] += nvfp4_dot(weight, values[token], scale);
                }
            }
        }
    }

    for (int token = 0; token < VERIFY_T; ++token) {
        float best_value = -3.4028234663852886e38f;
        int best_index = 0;
        for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
            int n = int(output_row) + row;
            float value = float(T(simd_sum(results[token][row])));
            if (value > best_value) {
                best_value = value;
                best_index = n;
            }
        }
        if (lane == 0) {
            group_values[token][simd_group] = best_value;
            group_indices[token][simd_group] = best_index;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0 && lane == 0) {
        for (int token = 0; token < VERIFY_T; ++token) {
            float best_value = group_values[token][0];
            int best_index = group_indices[token][0];
            for (int group = 1; group < NUM_SIMDGROUPS; ++group) {
                if (group_values[token][group] > best_value) {
                    best_value = group_values[token][group];
                    best_index = group_indices[token][group];
                }
            }
            int offset =
                (int(batch_index) * VERIFY_T + token) * NUM_TILES + int(output_tile);
            tile_values[offset] = T(best_value);
            tile_indices[offset] = best_index;
        }
    }
"""


@lru_cache(maxsize=None)
def _nvfp4_argmax_kernel(dtype, verify_length, input_size, output_size):
    return mx.fast.metal_kernel(
        name=(
            "heylook_verify_nvfp4_argmax_"
            f"t{verify_length}_k{input_size}_n{output_size}_{_dtype_tag(dtype)}"
        ),
        input_names=["x", "w", "scales"],
        output_names=["tile_values", "tile_indices"],
        header=_NVFP4_ARGMAX_HEADER,
        source=_NVFP4_ARGMAX_SOURCE,
    )


def optimized_nvfp4_argmax(
    linear: Any, hidden: mx.array, token_mask: Optional[mx.array] = None
) -> Optional[mx.array]:
    if token_mask is not None:
        return None
    if (
        not isinstance(linear, nn.QuantizedLinear)
        or linear.mode != "nvfp4"
        or linear.bits != 4
        or linear.group_size != 16
        or "bias" in linear
        or hidden.ndim != 3
        or hidden.dtype not in (mx.bfloat16, mx.float16)
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return None
    batch, length, input_size = hidden.shape
    output_size = linear.weight.shape[0]
    if input_size != linear.weight.shape[1] * 8 or input_size % 16 or output_size % 8:
        return None
    tile_count = output_size // 8
    kernel = _nvfp4_argmax_kernel(hidden.dtype, length, input_size, output_size)
    tile_values, tile_indices = kernel(
        inputs=[mx.contiguous(hidden), linear.weight, linear.scales],
        template=[
            ("T", hidden.dtype),
            ("VERIFY_T", int(length)),
            ("K_SIZE", int(input_size)),
            ("N_SIZE", int(output_size)),
            ("NUM_TILES", int(tile_count)),
        ],
        grid=(32, 2 * tile_count, batch),
        threadgroup=(32, 2, 1),
        output_shapes=[(batch, length, tile_count), (batch, length, tile_count)],
        output_dtypes=[hidden.dtype, mx.int32],
    )
    best_tile = mx.argmax(tile_values, axis=-1)
    return mx.take_along_axis(tile_indices, best_tile[..., None], axis=-1).squeeze(-1)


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
    out = optimized_affine_linear(linear, x)
    if out is not None:
        return out
    return singleton_quantized_linear(linear, x)


def target_verify_quantized_argmax(
    linear: Any, x: mx.array, token_mask: Optional[mx.array] = None
) -> Optional[mx.array]:
    out = optimized_affine_argmax(linear, x, token_mask=token_mask)
    if out is not None:
        return out
    out = optimized_nvfp4_argmax(linear, x, token_mask=token_mask)
    if out is not None:
        return out
    return singleton_quantized_argmax(linear, x, token_mask=token_mask)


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
    out = optimized_affine_linears(linears, x)
    if out is not None:
        return out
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


def decode_quantized_linear(linear: Any, x: mx.array) -> Optional[mx.array]:
    if not supports_quantization(linear):
        return None
    if x.ndim == 3 and x.shape[1] <= 1:
        return linear(x)
    return target_verify_quantized_linear(linear, x)


def decode_quantized_argmax(
    linear: Any, x: mx.array, token_mask: Optional[mx.array] = None
) -> Optional[mx.array]:
    if not supports_quantization(linear):
        return None
    if token_mask is None:
        if (
            x.ndim == 3
            and int(x.shape[0]) == 1
            and int(x.shape[1]) in (2, 3)
            and int(linear.weight.shape[0]) >= 32768
        ):
            t = int(x.shape[1])
            pad = mx.zeros((1, 4 - t, int(x.shape[2])), dtype=x.dtype)
            logits = linear(mx.concatenate([x, pad], axis=1))[:, :t, :]
        else:
            logits = linear(x)
        return mx.argmax(logits, axis=-1).astype(mx.int32)
    return target_verify_quantized_argmax(linear, x, token_mask=token_mask)


__all__ = [
    "AFFINE_BITS",
    "FIXED_FORMATS",
    "_target_verify_fused_qmv_kernel",
    "_target_verify_qmv_kernel",
    "decode_quantized_argmax",
    "decode_quantized_linear",
    "exact_speculative_verify_dense_available",
    "exact_speculative_verify_weight",
    "optimized_affine_argmax",
    "optimized_affine_linear",
    "optimized_affine_linears",
    "optimized_nvfp4_argmax",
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
