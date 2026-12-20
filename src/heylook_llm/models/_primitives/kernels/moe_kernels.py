"""Pure-MLX Metal kernels for MoE decode and verify windows (1..16 rows).

Zero ``mlx_vlm`` or ``providers/`` imports. Duck-types both native and upstream
``QuantizedSwitchLinear`` / ``SwiGLU`` blocks cleanly.
"""

from __future__ import annotations

from functools import lru_cache
import logging
from typing import Any, NamedTuple, Optional

import mlx.core as mx
import mlx.nn as nn

from ..capabilities import env_enabled
from ..moe import QuantizedSwitchLinear as NativeQuantizedSwitchLinear
from ..moe import SwiGLU as NativeSwiGLU
from .linear_kernels import DensePrefillQuantizedLinear, verified_one_expert_view

logger = logging.getLogger(__name__)

PATCH_QWEN4_MOE_FUSED = "heylook#qwen4-moe-fused"
PATCH_GEMMA4_MOE_FUSED = "heylook#gemma4-moe-fused"
_TOP_KS = (8, 10)
_GEMMA4_MAX_TOPK = 16
_GEMMA4_WINDOW_MAX_ROWS = 8
_BITS = (4, 5, 6, 8)
_GROUP_SIZES = (32, 64, 128)
_GATE_UP_ROWS = 2
_GATE_UP_SIMDGROUPS = 2
_TOPK_FOLD_MAX_ROWS = 3
WINDOW_MAX_ROWS = 16


def qwen4_moe_fused_enabled() -> bool:
    return env_enabled("HEYLOOK_QWEN4_MOE_FUSED", default=True)


def gemma4_moe_fused_enabled() -> bool:
    return env_enabled("HEYLOOK_GEMMA4_MOE_FUSED", default=True)


class _AffineFormat(NamedTuple):
    bits: int
    group_size: int
    fast: bool


def _qmv_fast_layout(k: int, n: int, bits: int, *, gathered: bool = False) -> bool:
    pack_factor = 8 if bits == 5 else (4 if bits == 6 else 32 // bits)
    return (not gathered or n % 8 == 0) and (k % (pack_factor * 2 * 32) == 0)


_QMV_HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int BITS = __BITS__;
constant constexpr int GS = __GS__;
constant constexpr int FAST = __FAST__;
constant constexpr int PACK_FACTOR =
    (BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS);
constant constexpr int BYTES_PER_PACK =
    ((BITS & (BITS - 1)) == 0) ? 4 : (BITS == 5 ? 5 : 3);
constant constexpr int PACKS_PER_THREAD = FAST ? 2 : 1;
constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;

template <typename T>
inline float load_vector(const device T* x, thread float* x_thread) {
  float sum = 0.0f;
  if (BITS == 4) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = float(x[i]);
      x_thread[i + 1] = float(x[i + 1]) / 16.0f;
      x_thread[i + 2] = float(x[i + 2]) / 256.0f;
      x_thread[i + 3] = float(x[i + 3]) / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = float(x[i]);
      x_thread[i + 1] = float(x[i + 1]) / 32.0f;
      x_thread[i + 2] = float(x[i + 2]) / 4.0f;
      x_thread[i + 3] = float(x[i + 3]) / 128.0f;
      x_thread[i + 4] = float(x[i + 4]) / 16.0f;
      x_thread[i + 5] = float(x[i + 5]) / 2.0f;
      x_thread[i + 6] = float(x[i + 6]) / 64.0f;
      x_thread[i + 7] = float(x[i + 7]) / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = float(x[i]);
      x_thread[i + 1] = float(x[i + 1]) / 64.0f;
      x_thread[i + 2] = float(x[i + 2]) / 16.0f;
      x_thread[i + 3] = float(x[i + 3]) / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      sum += float(x[i]);
      x_thread[i] = float(x[i]);
    }
  }
  return sum;
}

template <typename T>
inline float load_vector_safe(const device T* x, thread float* x_thread, int N) {
  float sum = 0.0f;
  if (BITS == 4) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = float(x[i]);
      x_thread[i + 1] = float(x[i + 1]) / 16.0f;
      x_thread[i + 2] = float(x[i + 2]) / 256.0f;
      x_thread[i + 3] = float(x[i + 3]) / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = float(x[i]);
      x_thread[i + 1] = float(x[i + 1]) / 32.0f;
      x_thread[i + 2] = float(x[i + 2]) / 4.0f;
      x_thread[i + 3] = float(x[i + 3]) / 128.0f;
      x_thread[i + 4] = float(x[i + 4]) / 16.0f;
      x_thread[i + 5] = float(x[i + 5]) / 2.0f;
      x_thread[i + 6] = float(x[i + 6]) / 64.0f;
      x_thread[i + 7] = float(x[i + 7]) / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = float(x[i]);
      x_thread[i + 1] = float(x[i + 1]) / 64.0f;
      x_thread[i + 2] = float(x[i + 2]) / 16.0f;
      x_thread[i + 3] = float(x[i + 3]) / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      sum += float(x[i]);
      x_thread[i] = float(x[i]);
    }
  }
  for (int i = N; i < VALUES_PER_THREAD; i++) {
    x_thread[i] = 0.0f;
  }
  return sum;
}

inline float qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int N) {
  float accum = 0.0f;
  if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if (BITS == 5) {
    for (int i = 0; i < (N / 8); i++) {
      const thread float* xt = x_thread + 8 * i;
      const device uint8_t* wp = w + 5 * i;
      accum += (wp[0] & 0x1f) * xt[0];
      accum += (wp[0] & 0xe0) * xt[1];
      accum += (wp[1] & 0x03) * (xt[1] * 256.0f);
      accum += (wp[1] & 0x7c) * xt[2];
      accum += (wp[1] & 0x80) * xt[3];
      accum += (wp[2] & 0x0f) * (xt[3] * 256.0f);
      accum += (wp[2] & 0xf0) * xt[4];
      accum += (wp[3] & 0x01) * (xt[4] * 256.0f);
      accum += (wp[3] & 0x3e) * xt[5];
      accum += (wp[3] & 0xc0) * xt[6];
      accum += (wp[4] & 0x07) * (xt[6] * 256.0f);
      accum += (wp[4] & 0xf8) * xt[7];
    }
  } else if (BITS == 6) {
    for (int i = 0; i < (N / 4); i++) {
      const thread float* xt = x_thread + 4 * i;
      const device uint8_t* wp = w + 3 * i;
      accum += (wp[0] & 0x3f) * xt[0];
      accum += (wp[0] & 0xc0) * xt[1];
      accum += (wp[1] & 0x0f) * (xt[1] * 256.0f);
      accum += (wp[1] & 0xf0) * xt[2];
      accum += (wp[2] & 0x03) * (xt[2] * 256.0f);
      accum += (wp[2] & 0xfc) * xt[3];
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}

template <typename T, int K, int NA, int NB>
METAL_FUNC void qmv_rows(
    const device uint8_t* wa,
    const device T* sa,
    const device T* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device T* sb,
    const device T* bb,
    size_t row_b,
    const device T* x,
    uint simd_lid,
    thread float* result) {
  constexpr size_t in_vec_size_w = size_t(K) * BYTES_PER_PACK / PACK_FACTOR;
  constexpr size_t in_vec_size_g = size_t(K) / GS;
  const size_t lane_w = size_t(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const size_t lane_g = size_t(simd_lid) / SCALE_STEP_PER_THREAD;
  wa += row_a * in_vec_size_w + lane_w;
  sa += row_a * in_vec_size_g + lane_g;
  ba += row_a * in_vec_size_g + lane_g;
  wb += row_b * in_vec_size_w + lane_w;
  sb += row_b * in_vec_size_g + lane_g;
  bb += row_b * in_vec_size_g + lane_g;
  x += size_t(simd_lid) * VALUES_PER_THREAD;

  float x_thread[VALUES_PER_THREAD];
  for (int row = 0; row < NA + NB; row++) {
    result[row] = 0.0f;
  }
  int k = 0;
  for (; k < (FAST ? K : K - BLOCK_SIZE); k += BLOCK_SIZE) {
    float sum = load_vector<T>(x, x_thread);
    for (int row = 0; row < NA + NB; row++) {
      const bool a = row < NA;
      const size_t r = size_t(a ? row : row - NA);
      const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
      float s = float((a ? sa : sb)[r * in_vec_size_g]);
      float b = float((a ? ba : bb)[r * in_vec_size_g]);
      result[row] += qdot_n(wl, x_thread, s, b, sum, VALUES_PER_THREAD);
    }
    wa += size_t(BLOCK_SIZE) * BYTES_PER_PACK / PACK_FACTOR;
    wb += size_t(BLOCK_SIZE) * BYTES_PER_PACK / PACK_FACTOR;
    sa += size_t(BLOCK_SIZE) / GS;
    ba += size_t(BLOCK_SIZE) / GS;
    sb += size_t(BLOCK_SIZE) / GS;
    bb += size_t(BLOCK_SIZE) / GS;
    x += BLOCK_SIZE;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      float sum = load_vector_safe<T>(x, x_thread, remaining);
      for (int row = 0; row < NA + NB; row++) {
        const bool a = row < NA;
        const size_t r = size_t(a ? row : row - NA);
        const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
        float s = float((a ? sa : sb)[r * in_vec_size_g]);
        float b = float((a ? ba : bb)[r * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, b, sum, remaining);
      }
    }
  }
  for (int row = 0; row < NA + NB; row++) {
    result[row] = simd_sum(result[row]);
  }
}
"""

_COMMON = r"""
using namespace metal;

template <typename U>
inline U hl_mlx_sigmoid(U x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

template <typename T, int RPS>
METAL_FUNC void swiglu_store(thread const float* result, device T* yp, uint simd_lid) {
  if (simd_lid == 0) {
    for (int row = 0; row < RPS; row++) {
      T g = static_cast<T>(result[row]);
      T u = static_cast<T>(result[row + RPS]);
      T t = g * hl_mlx_sigmoid<T>(g);
      yp[row] = t * u;
    }
  }
}

template <typename T, int RPS>
METAL_FUNC void geglu_store(thread const float* result, device T* yp, uint simd_lid) {
  if (simd_lid == 0) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    for (int row = 0; row < RPS; row++) {
      float g = float(static_cast<T>(result[row]));
      float u = float(static_cast<T>(result[row + RPS]));
      float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
      float th = (inner > 10.0f) ? 1.0f : ((inner < -10.0f) ? -1.0f : metal::precise::tanh(inner));
      float gelu = 0.5f * g * (1.0f + th);
      yp[row] = static_cast<T>(gelu * u);
    }
  }
}
"""

_TOPK_HEADER = r"""
template <typename T, int K>
METAL_FUNC void hl_router_topk_store(
    thread const float* sel_p, thread const uint* sel_i, uint lane,
    device uint32_t* indices, device T* scores) {
  if (lane == 0) {
    float total = 0.0f;
    for (uint j = 0; j < K; ++j) {
      total += sel_p[j];
    }
    float inv = 1.0f / total;
    for (uint j = 0; j < K; ++j) {
      indices[j] = sel_i[j];
      scores[j] = T(sel_p[j] * inv);
    }
  }
}

template <typename T, int NE>
METAL_FUNC void hl_router_softmax_row(
    const device T* logits, uint lane, thread float* vals) {
  constexpr int S = NE / 128;
  float ld[S][4];
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      ld[s][i] = float(logits[(s * 32 + int(lane)) * 4 + i]);
    }
  }
  float lane_max = -metal::numeric_limits<float>::infinity();
  for (int s = 0; s < S; s++) {
    float m = -metal::numeric_limits<float>::max();
    for (int i = 0; i < 4; i++) {
      m = (m < ld[s][i]) ? ld[s][i] : m;
    }
    m = simd_max(m);
    lane_max = int(lane) == s ? m : lane_max;
  }
  const float maxval = simd_max(lane_max);
  float lane_sum = 0.0f;
  for (int s = 0; s < S; s++) {
    float n = 0.0f;
    for (int i = 0; i < 4; i++) {
      const float e = metal::fast::exp(ld[s][i] - maxval);
      ld[s][i] = e;
      n += e;
    }
    n = simd_sum(n);
    lane_sum = int(lane) == s ? n : lane_sum;
  }
  const float normalizer = 1.0f / simd_sum(lane_sum);
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      vals[s * 4 + i] = float(static_cast<T>(ld[s][i] * normalizer));
    }
  }
}

template <typename T, int NE>
struct hl_router_topk {
  enum : uint { PER = uint(NE) / 32 };

  static METAL_FUNC void select(
      thread const float* vals, thread bool* taken, uint lane, thread float& p, thread uint& i) {
    float best = -INFINITY;
    uint best_i = uint(NE);
    uint best_k = 0;
    for (uint k = 0; k < PER; ++k) {
      if (!taken[k] && vals[k] >= best) {
        best = vals[k];
        best_i = ((k / 4) * 32 + lane) * 4 + (k % 4);
        best_k = k;
      }
    }
    float gbest = simd_max(best);
    uint cand = (best == gbest) ? best_i : 0u;
    uint gbest_i = simd_max(cand);
    if (best == gbest && best_i == gbest_i) {
      taken[best_k] = true;
    }
    p = gbest;
    i = gbest_i;
  }

  static METAL_FUNC uint nth(const device T* logits, uint lane, int n) {
    float vals[PER];
    hl_router_softmax_row<T, NE>(logits, lane, vals);
    bool taken[PER];
    for (uint k = 0; k < PER; ++k) {
      taken[k] = false;
    }
    float p;
    uint i = uint(NE);
    for (int j = 0; j <= n; ++j) {
      select(vals, taken, lane, p, i);
    }
    return i;
  }

  template <int K>
  static METAL_FUNC void write(
      const device T* logits, uint lane, device uint32_t* indices, device T* scores) {
    float vals[PER];
    hl_router_softmax_row<T, NE>(logits, lane, vals);
    bool taken[PER];
    for (uint k = 0; k < PER; ++k) {
      taken[k] = false;
    }
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      select(vals, taken, lane, sel_p[j], sel_i[j]);
    }
    hl_router_topk_store<T, K>(sel_p, sel_i, lane, indices, scores);
  }
};

template <int NE>
struct hl_router_topk<bfloat16_t, NE> {
  enum : uint { PER = uint(NE) / 32 };

  static METAL_FUNC void keys(const device bfloat16_t* logits, uint lane, thread uint* key) {
    float vals[PER];
    hl_router_softmax_row<bfloat16_t, NE>(logits, lane, vals);
    for (uint k = 0; k < PER; ++k) {
      const uint expert = ((k / 4) * 32 + lane) * 4 + (k % 4);
      key[k] = metal::isnan(vals[k])
          ? 0u
          : ((((as_type<uint>(vals[k]) >> 16) + 1u) << 16) | expert);
    }
  }

  static METAL_FUNC void top3(thread const uint* key, uint below, thread uint* head) {
    uint a = 0u, b = 0u, c = 0u;
    for (uint k = 0; k < PER; ++k) {
      const uint v = key[k] < below ? key[k] : 0u;
      const bool ga = v > a, gb = v > b, gc = v > c;
      c = gb ? b : (gc ? v : c);
      b = ga ? a : (gb ? v : b);
      a = ga ? v : a;
    }
    head[0] = a;
    head[1] = b;
    head[2] = c;
  }

  static METAL_FUNC uint step(thread const uint* key, thread uint* head, thread int& left) {
    const uint sel = simd_max(head[0]);
    if (sel != 0u && head[0] == sel) {
      head[0] = head[1];
      head[1] = head[2];
      head[2] = 0u;
      if (--left == 0) {
        top3(key, sel, head);
        left = 3;
      }
    }
    return sel;
  }

  static METAL_FUNC uint nth(const device bfloat16_t* logits, uint lane, int n) {
    uint key[PER];
    keys(logits, lane, key);
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    uint sel = 0u;
    for (int j = 0; j <= n; ++j) {
      sel = step(key, head, left);
    }
    return sel == 0u ? uint(NE) : (sel & 0xffffu);
  }

  template <int K>
  static METAL_FUNC void write(
      const device bfloat16_t* logits, uint lane, device uint32_t* indices,
      device bfloat16_t* scores) {
    uint key[PER];
    keys(logits, lane, key);
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      const uint sel = step(key, head, left);
      sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
      sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
    }
    hl_router_topk_store<bfloat16_t, K>(sel_p, sel_i, lane, indices, scores);
  }
};
"""

_SOFTMAX_TOPK_ROWS_SOURCE = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint window_row = threadgroup_position_in_grid.y;
    hl_router_topk<T, NE>::template write<K>(
        logits + size_t(window_row) * uint(NE),
        lane,
        indices + size_t(window_row) * uint(K),
        scores + size_t(window_row) * uint(K));
"""

_GATE_UP_SHARED = r"""
    if (b == 0) {
      if (simd_gid == 0) {
        gt::qmv_rows<T, K, 1, 0>(
            (const device uint8_t*)g_w, g_s, g_b, 0,
            (const device uint8_t*)g_w, g_s, g_b, 0,
            x, simd_lid, result);
        if (simd_lid == 0) {
          y[TOPK * NI + NS] = static_cast<T>(result[0]);
        }
      }
      return;
    }
    if (b <= NS / ROWS) {
      const int out_row = (b - 1) * ROWS + int(simd_gid) * RPS;
      st::qmv_rows<T, K, RPS, RPS>(
          (const device uint8_t*)sg_w, sg_s, sg_b, size_t(out_row),
          (const device uint8_t*)su_w, su_s, su_b, size_t(out_row),
          x, simd_lid, result);
      swiglu_store<T, RPS>(result, y + size_t(TOPK * NI + out_row), simd_lid);
      return;
    }
    b -= 1 + NS / ROWS;
"""

_GATE_UP_ROUTED_TEMPLATE = r"""
    const int slot = b / (NI / ROWS);
    const int out_row = (b % (NI / ROWS)) * ROWS + int(simd_gid) * RPS;
    const size_t expert = size_t(__EXPERT_EXPR__);
    rt::qmv_rows<T, K, RPS, RPS>(
        (const device uint8_t*)rg_w, rg_s, rg_b, expert * size_t(NI) + size_t(out_row),
        (const device uint8_t*)ru_w, ru_s, ru_b, expert * size_t(NI) + size_t(out_row),
        x, simd_lid, result);
    swiglu_store<T, RPS>(result, y + size_t(slot) * size_t(NI) + size_t(out_row), simd_lid);
"""

_GATE_UP_TOPK_HEAD = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    float result[2 * RPS];
    const auto x_row = x + size_t(window_row) * size_t(K);
    const auto logits_row = logits + size_t(window_row) * size_t(NE);
    const auto indices_row = indices + size_t(window_row) * size_t(TOPK);
    const auto scores_row = scores + size_t(window_row) * size_t(TOPK);
    const auto y_row = y + size_t(window_row) * size_t(TOPK * NI + NS + 1);
    {
    const auto x = x_row;
    const auto logits = logits_row;
    const auto indices = indices_row;
    const auto scores = scores_row;
    const auto y = y_row;
    if (b == 0 && simd_gid == 1) {
      hl_router_topk<T, NE>::template write<TOPK>(logits, simd_lid, indices, scores);
      return;
    }
"""

_GATE_UP_WINDOW_HEAD = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    float result[2 * RPS];
    const auto x_row = x + size_t(window_row) * size_t(K);
    const auto rhs_row = rhs + size_t(window_row) * size_t(TOPK);
    const auto y_row = y + size_t(window_row) * size_t(TOPK * NI + NS + 1);
    {
    const auto x = x_row;
    const auto rhs = rhs_row;
    const auto y = y_row;
"""

_DOWN_WINDOW_SOURCE = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int window_row = int(tid.y) % M;
    const int out_row = (int(tid.y) / M) * RPS;
    const int slot = int(simd_gid);
    threadgroup T part[NPART * RPS];
    float result[RPS];
    const auto x = x_in + size_t(window_row) * size_t(TOPK * K + KS + 1);
    const auto rhs = rhs_in + size_t(window_row) * size_t(TOPK);
    const auto scores = scores_in + size_t(window_row) * size_t(TOPK);
    const auto y = y_out + size_t(window_row) * size_t(N);
    if (slot == TOPK) {
      sd::qmv_rows<T, KS, RPS, 0>(
          (const device uint8_t*)sd_w, sd_s, sd_b, size_t(out_row),
          (const device uint8_t*)sd_w, sd_s, sd_b, size_t(out_row),
          x + size_t(TOPK * K), simd_lid, result);
    } else {
      const size_t expert = size_t(rhs[slot]);
      rd::qmv_rows<T, K, RPS, 0>(
          (const device uint8_t*)w, scales, biases, expert * size_t(N) + size_t(out_row),
          (const device uint8_t*)w, scales, biases, expert * size_t(N) + size_t(out_row),
          x + size_t(slot * K), simd_lid, result);
    }
    if (simd_lid == 0) {
      for (int row = 0; row < RPS; row++) {
        part[slot * RPS + row] = static_cast<T>(result[row]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0 && int(simd_lid) < RPS) {
      const int h = out_row + int(simd_lid);
      T lane[8];
      for (int l = 0; l < 8; ++l) {
        lane[l] = T(0.0f);
      }
      for (int j = 0; j < TOPK; ++j) {
        const T p = T(float(part[j * RPS + int(simd_lid)]) * float(scores[j]));
        lane[j % 8] = T(float(p) + float(lane[j % 8]));
      }
      T acc = lane[0];
      for (int l = 1; l < 8; ++l) {
        acc = T(float(lane[l]) + float(acc));
      }
      const T gate_val = x[TOPK * K + KS];
      T sg;
      if constexpr (metal::is_same<T, half>::value) {
        sg = hl_mlx_sigmoid<T>(gate_val);
      } else {
        const float g = float(gate_val);
        const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
        const T sy = T(metal::precise::divide(1.0f, float(e)));
        sg = g < 0.0f ? sy : T(1.0f - float(sy));
      }
      const T sh = T(float(sg) * float(part[TOPK * RPS + int(simd_lid)]));
      y[h] = T(float(acc) + float(sh));
    }
"""


def _fmt_header(ns: str, fmt: _AffineFormat) -> str:
    body = (
        _QMV_HEADER.replace("__BITS__", str(fmt.bits))
        .replace("__GS__", str(fmt.group_size))
        .replace("__FAST__", "1" if fmt.fast else "0")
    )
    return f"namespace {ns} {{\n{body}\n}}  // namespace {ns}\n"


def _fmt_tag(fmt: _AffineFormat) -> str:
    return f"b{fmt.bits}g{fmt.group_size}{'f' if fmt.fast else 's'}"


@lru_cache(maxsize=None)
def _softmax_topk_rows_kernel():
    return mx.fast.metal_kernel(
        name="heylook_qwen4_moe_softmax_topk_rows",
        input_names=["logits"],
        output_names=["indices", "scores"],
        header=_TOPK_HEADER,
        source=_SOFTMAX_TOPK_ROWS_SOURCE,
    )


@lru_cache(maxsize=None)
def _gate_up_topk_kernel(
    routed: _AffineFormat, shared: _AffineFormat, gate: _AffineFormat
):
    header = (
        _COMMON
        + _TOPK_HEADER
        + _fmt_header("rt", routed)
        + _fmt_header("st", shared)
        + _fmt_header("gt", gate)
    )
    routed_src = _GATE_UP_ROUTED_TEMPLATE.replace(
        "__EXPERT_EXPR__", "hl_router_topk<T, NE>::nth(logits, simd_lid, slot)"
    )
    return mx.fast.metal_kernel(
        name=f"heylook_qwen4_moe_gu_topk_{_fmt_tag(routed)}_{_fmt_tag(shared)}_{_fmt_tag(gate)}",
        input_names=[
            "x",
            "rg_w", "rg_s", "rg_b",
            "ru_w", "ru_s", "ru_b",
            "logits",
            "sg_w", "sg_s", "sg_b",
            "su_w", "su_s", "su_b",
            "g_w", "g_s", "g_b",
        ],
        output_names=["y", "indices", "scores"],
        header=header,
        source=_GATE_UP_TOPK_HEAD + _GATE_UP_SHARED + routed_src + "    }\n",
    )


@lru_cache(maxsize=None)
def _gate_up_window_kernel(
    routed: _AffineFormat, shared: _AffineFormat, gate: _AffineFormat
):
    header = (
        _COMMON
        + _fmt_header("rt", routed)
        + _fmt_header("st", shared)
        + _fmt_header("gt", gate)
    )
    routed_src = _GATE_UP_ROUTED_TEMPLATE.replace("__EXPERT_EXPR__", "rhs[slot]")
    return mx.fast.metal_kernel(
        name=f"heylook_qwen4_moe_gu_win_{_fmt_tag(routed)}_{_fmt_tag(shared)}_{_fmt_tag(gate)}",
        input_names=[
            "x",
            "rg_w", "rg_s", "rg_b",
            "ru_w", "ru_s", "ru_b",
            "rhs",
            "sg_w", "sg_s", "sg_b",
            "su_w", "su_s", "su_b",
            "g_w", "g_s", "g_b",
        ],
        output_names=["y"],
        header=header,
        source=_GATE_UP_WINDOW_HEAD + _GATE_UP_SHARED + routed_src + "    }\n",
    )


@lru_cache(maxsize=None)
def _down_window_kernel(routed: _AffineFormat, shared: _AffineFormat):
    header = _COMMON + _fmt_header("rd", routed) + _fmt_header("sd", shared)
    return mx.fast.metal_kernel(
        name=f"heylook_qwen4_moe_down_win_{_fmt_tag(routed)}_{_fmt_tag(shared)}",
        input_names=[
            "x_in",
            "w", "scales", "biases",
            "sd_w", "sd_s", "sd_b",
            "rhs_in", "scores_in",
        ],
        output_names=["y_out"],
        header=header,
        source=_DOWN_WINDOW_SOURCE,
    )


def _is_quantized_switch(layer: Any) -> bool:
    return isinstance(layer, NativeQuantizedSwitchLinear) or (
        type(layer).__name__ == "QuantizedSwitchLinear"
    )


def _is_swiglu_activation(act: Any) -> bool:
    return isinstance(act, NativeSwiGLU) or type(act).__name__ == "SwiGLU"


def _quantized_ok(layer: Any, *, switch: bool) -> bool:
    if switch:
        if not _is_quantized_switch(layer):
            return False
    # The loader re-classes plain quantized projections for dense prefill;
    # both classes hold the same buffers and decode path.
    elif type(layer) not in (nn.QuantizedLinear, DensePrefillQuantizedLinear):
        return False
    return (
        getattr(layer, "bits", None) in _BITS
        and getattr(layer, "group_size", None) in _GROUP_SIZES
        and getattr(layer, "mode", None) == "affine"
        and "biases" in layer
        and "bias" not in layer
        and layer["scales"].dtype in (mx.bfloat16, mx.float16)
        and layer["biases"].dtype == layer["scales"].dtype
    )


def _affine_format(layer: Any, k: int, n: int) -> Optional[_AffineFormat]:
    if (
        layer["weight"].shape[-2:] != (n, k * layer.bits // 32)
        or (k % layer.group_size) != 0
    ):
        return None
    if layer["scales"].shape[-2:] != (n, k // layer.group_size):
        return None
    return _AffineFormat(
        int(layer.bits),
        int(layer.group_size),
        _qmv_fast_layout(k, n, int(layer.bits), gathered=layer["weight"].ndim == 3),
    )


class _Qwen4MoEPlan(NamedTuple):
    hidden: int
    inter: int
    shared_width: int
    num_experts: int
    top_k: int
    dtype: mx.Dtype
    gate_up_topk_kernel: Any
    gate_up_window_kernel: Any
    down_window_kernel: Any
    routed_gu_operands: tuple
    routed_down_operands: tuple
    shared_gu_operands: tuple
    shared_down_operands: tuple
    blocks_per_row: int
    gu_width: int


def _weight_key(block: Any) -> Optional[tuple[int, ...]]:
    smlp = getattr(block, "switch_mlp", None)
    shared = getattr(block, "shared_expert", None)
    sgate = getattr(block, "shared_expert_gate", None)
    if smlp is None or shared is None or sgate is None:
        return None
    try:
        return (
            id(smlp.gate_proj.weight),
            id(smlp.up_proj.weight),
            id(smlp.down_proj.weight),
            id(shared.gate_proj.weight),
            id(shared.up_proj.weight),
            id(shared.down_proj.weight),
            id(sgate.weight),
        )
    except AttributeError:
        return None


def _build_plan(block: Any) -> Optional[_Qwen4MoEPlan]:
    if getattr(block, "training", False):
        return None
    top_k = getattr(block, "top_k", None)
    num_experts = getattr(block, "num_experts", None)
    if (
        top_k not in _TOP_KS
        or not isinstance(num_experts, int)
        or num_experts < 128
        or (num_experts % 128) != 0
        or not bool(getattr(block, "norm_topk_prob", True))
    ):
        return None

    smlp = getattr(block, "switch_mlp", None)
    if smlp is None or not _is_swiglu_activation(getattr(smlp, "activation", None)):
        return None
    r_gate = getattr(smlp, "gate_proj", None)
    r_up = getattr(smlp, "up_proj", None)
    r_down = getattr(smlp, "down_proj", None)
    if not all(_quantized_ok(m, switch=True) for m in (r_gate, r_up, r_down)):
        return None

    shared = getattr(block, "shared_expert", None)
    s_gate_lin = getattr(block, "shared_expert_gate", None)
    if shared is None or s_gate_lin is None:
        return None
    s_gate = getattr(shared, "gate_proj", None)
    s_up = getattr(shared, "up_proj", None)
    s_down = getattr(shared, "down_proj", None)
    if not all(
        _quantized_ok(m, switch=False) for m in (s_gate, s_up, s_down, s_gate_lin)
    ):
        return None

    dtype = r_gate["scales"].dtype
    if any(
        m["scales"].dtype != dtype
        for m in (r_up, r_down, s_gate, s_up, s_down, s_gate_lin)
    ):
        return None
    if r_gate["weight"].shape != r_up["weight"].shape:
        return None
    if (
        r_gate["weight"].shape[0] != num_experts
        or r_down["weight"].shape[0] != num_experts
    ):
        return None

    hidden = int(r_down["weight"].shape[1])
    inter = int(r_down["weight"].shape[-1]) * 32 // int(r_down.bits)
    shared_width = int(s_gate["weight"].shape[0])
    rows = _GATE_UP_ROWS * _GATE_UP_SIMDGROUPS
    if (inter % rows) != 0 or (shared_width % rows) != 0 or (hidden % 4) != 0:
        return None

    r_gu_fmt = _affine_format(r_gate, hidden, inter)
    r_up_fmt = _affine_format(r_up, hidden, inter)
    r_d_fmt = _affine_format(r_down, inter, hidden)
    s_gu_fmt = _affine_format(s_gate, hidden, shared_width)
    s_up_fmt = _affine_format(s_up, hidden, shared_width)
    s_d_fmt = _affine_format(s_down, shared_width, hidden)
    g_fmt = _affine_format(s_gate_lin, hidden, 1)

    if (
        r_gu_fmt is None
        or r_up_fmt != r_gu_fmt
        or not r_gu_fmt.fast
        or r_d_fmt is None
        or s_gu_fmt is None
        or s_up_fmt != s_gu_fmt
        or s_d_fmt is None
        or g_fmt is None
    ):
        return None

    routed_gu_ops = tuple(
        verified_one_expert_view(t)
        for m in (r_gate, r_up)
        for t in (m["weight"], m["scales"], m["biases"])
    )
    routed_down_ops = tuple(
        verified_one_expert_view(r_down[k]) for k in ("weight", "scales", "biases")
    )
    shared_gu_ops = tuple(
        m[k] for m in (s_gate, s_up, s_gate_lin) for k in ("weight", "scales", "biases")
    )
    shared_down_ops = tuple(s_down[k] for k in ("weight", "scales", "biases"))

    return _Qwen4MoEPlan(
        hidden=hidden,
        inter=inter,
        shared_width=shared_width,
        num_experts=num_experts,
        top_k=int(top_k),
        dtype=dtype,
        gate_up_topk_kernel=_gate_up_topk_kernel(r_gu_fmt, s_gu_fmt, g_fmt),
        gate_up_window_kernel=_gate_up_window_kernel(r_gu_fmt, s_gu_fmt, g_fmt),
        down_window_kernel=_down_window_kernel(r_d_fmt, s_d_fmt),
        routed_gu_operands=routed_gu_ops,
        routed_down_operands=routed_down_ops,
        shared_gu_operands=shared_gu_ops,
        shared_down_operands=shared_down_ops,
        blocks_per_row=1 + shared_width // rows + int(top_k) * inter // rows,
        gu_width=int(top_k) * inter + shared_width + 1,
    )


def get_qwen4_moe_plan(block: Any) -> Optional[_Qwen4MoEPlan]:
    key = _weight_key(block)
    if key is None:
        return None
    cached = getattr(block, "_heylook_qwen4_moe_plan", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    plan = _build_plan(block)
    block._heylook_qwen4_moe_plan = (key, plan)
    return plan


def run_fused_qwen4_moe(
    block: Any, x: mx.array, *, linear_fn: Any = None
) -> Optional[mx.array]:
    """Execute one Qwen4/Qwen3.5 MoE block for ``1..16`` rows in 2-3 Metal launches."""
    if (
        not qwen4_moe_fused_enabled()
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or getattr(x, "ndim", 0) != 3
        or x.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    hidden = int(x.shape[-1])
    rows = int(x.size) // hidden
    if not (1 <= rows <= WINDOW_MAX_ROWS):
        return None

    plan = get_qwen4_moe_plan(block)
    if plan is None or plan.hidden != hidden or plan.dtype != x.dtype:
        return None

    gate_mod = getattr(block, "gate", None)
    if gate_mod is None:
        return None
    logits = linear_fn(gate_mod, x) if linear_fn is not None else gate_mod(x)
    if logits.dtype != plan.dtype or int(logits.shape[-1]) != plan.num_experts:
        return None

    x_2d = mx.contiguous(x.reshape(rows, hidden))
    logits_2d = mx.contiguous(logits.reshape(rows, plan.num_experts))

    gu_template = [
        ("T", plan.dtype),
        ("K", plan.hidden),
        ("NI", plan.inter),
        ("NS", plan.shared_width),
        ("RPS", _GATE_UP_ROWS),
        ("NSG", _GATE_UP_SIMDGROUPS),
        ("TOPK", plan.top_k),
        ("M", rows),
    ]
    if rows <= _TOPK_FOLD_MAX_ROWS:
        h, indices, scores = plan.gate_up_topk_kernel(
            inputs=[
                x_2d,
                *plan.routed_gu_operands,
                logits_2d,
                *plan.shared_gu_operands,
            ],
            template=gu_template + [("NE", plan.num_experts)],
            grid=(32, _GATE_UP_SIMDGROUPS * plan.blocks_per_row * rows, 1),
            threadgroup=(32, _GATE_UP_SIMDGROUPS, 1),
            output_shapes=[
                (rows, plan.gu_width),
                (rows, plan.top_k),
                (rows, plan.top_k),
            ],
            output_dtypes=[plan.dtype, mx.uint32, plan.dtype],
        )
    else:
        indices, scores = _softmax_topk_rows_kernel()(
            inputs=[logits_2d],
            template=[
                ("T", plan.dtype),
                ("NE", plan.num_experts),
                ("K", plan.top_k),
            ],
            grid=(32, rows, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows, plan.top_k), (rows, plan.top_k)],
            output_dtypes=[mx.uint32, plan.dtype],
        )
        h = plan.gate_up_window_kernel(
            inputs=[
                x_2d,
                *plan.routed_gu_operands,
                indices,
                *plan.shared_gu_operands,
            ],
            template=gu_template,
            grid=(32, _GATE_UP_SIMDGROUPS * plan.blocks_per_row * rows, 1),
            threadgroup=(32, _GATE_UP_SIMDGROUPS, 1),
            output_shapes=[(rows, plan.gu_width)],
            output_dtypes=[plan.dtype],
        )[0]

    rps = 2 if rows == 1 else 4
    npart = plan.top_k + 1
    out = plan.down_window_kernel(
        inputs=[
            h,
            *plan.routed_down_operands,
            *plan.shared_down_operands,
            indices,
            scores,
        ],
        template=[
            ("T", plan.dtype),
            ("K", plan.inter),
            ("KS", plan.shared_width),
            ("N", plan.hidden),
            ("TOPK", plan.top_k),
            ("NPART", npart),
            ("RPS", rps),
            ("M", rows),
        ],
        grid=(32, npart * (plan.hidden // rps) * rows, 1),
        threadgroup=(32, npart, 1),
        output_shapes=[(rows, plan.hidden)],
        output_dtypes=[plan.dtype],
    )[0]
    return out.reshape(x.shape)


def bind_native_qwen4_moe_fused(lm: Any) -> bool:
    """Eagerly prebuild fused MoE plans on the load worker for native MoE models."""
    if not mx.metal.is_available():
        return False
    inner = getattr(lm, "model", None)
    layers = getattr(inner, "layers", None) or getattr(lm, "layers", None) or ()
    moe_blocks = [
        mlp
        for layer in layers
        if (mlp := getattr(layer, "mlp", None)) is not None
        and getattr(mlp, "switch_mlp", None) is not None
        and getattr(mlp, "shared_expert", None) is not None
    ]
    if not moe_blocks:
        return False
    built = 0
    for block in moe_blocks:
        if get_qwen4_moe_plan(block) is not None:
            block._heylook_moe_fused_bound = True
            built += 1
    if built == 0:
        return False
    logger.info(
        "%s bound: fused MoE decode+verify active on %d/%d blocks",
        PATCH_QWEN4_MOE_FUSED,
        built,
        len(moe_blocks),
    )
    return True


_GEMMA4_GATE_UP_SOURCE = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    const int b = int(threadgroup_position_in_grid.y) / M;
    const int slot = b / (NI / ROWS);
    const int out_row = (b % (NI / ROWS)) * ROWS + int(simd_gid) * RPS;
    const auto x_row = x + size_t(window_row) * size_t(K);
    const auto rhs_row = rhs + size_t(window_row) * size_t(TOPK);
    const auto y_row = y + size_t(window_row) * size_t(TOPK * NI);
    const size_t expert = size_t(rhs_row[slot]);
    float result[2 * RPS];
    rt::qmv_rows<T, K, RPS, RPS>(
        (const device uint8_t*)rg_w, rg_s, rg_b, expert * size_t(NI) + size_t(out_row),
        (const device uint8_t*)ru_w, ru_s, ru_b, expert * size_t(NI) + size_t(out_row),
        x_row, simd_lid, result);
    geglu_store<T, RPS>(result, y_row + size_t(slot) * size_t(NI) + size_t(out_row), simd_lid);
"""

_GEMMA4_DOWN_SOURCE = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int window_row = int(tid.y) % M;
    const int out_row = (int(tid.y) / M) * RPS;
    const int slot = int(simd_gid);
    threadgroup T part[TOPK * RPS];
    float result[RPS];
    const auto x = x_in + size_t(window_row) * size_t(TOPK * K);
    const auto rhs = rhs_in + size_t(window_row) * size_t(TOPK);
    const auto scores = scores_in + size_t(window_row) * size_t(TOPK);
    const auto y = y_out + size_t(window_row) * size_t(N);
    const size_t expert = size_t(rhs[slot]);
    rd::qmv_rows<T, K, RPS, 0>(
        (const device uint8_t*)w, scales, biases, expert * size_t(N) + size_t(out_row),
        (const device uint8_t*)w, scales, biases, expert * size_t(N) + size_t(out_row),
        x + size_t(slot * K), simd_lid, result);
    if (simd_lid == 0) {
      for (int row = 0; row < RPS; row++) {
        part[slot * RPS + row] = static_cast<T>(result[row]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0 && int(simd_lid) < RPS) {
      const int h = out_row + int(simd_lid);
      float acc = 0.0f;
      for (int j = 0; j < TOPK; ++j) {
        acc += float(T(float(part[j * RPS + int(simd_lid)]) * float(scores[j])));
      }
      y[h] = static_cast<T>(acc);
    }
"""


@lru_cache(maxsize=None)
def _gemma4_gate_up_kernel(routed: _AffineFormat):
    header = _COMMON + _fmt_header("rt", routed)
    return mx.fast.metal_kernel(
        name=f"heylook_gemma4_moe_gu_{_fmt_tag(routed)}",
        input_names=[
            "x",
            "rg_w", "rg_s", "rg_b",
            "ru_w", "ru_s", "ru_b",
            "rhs",
        ],
        output_names=["y"],
        header=header,
        source=_GEMMA4_GATE_UP_SOURCE,
    )


@lru_cache(maxsize=None)
def _gemma4_down_kernel(routed: _AffineFormat):
    header = _COMMON + _fmt_header("rd", routed)
    return mx.fast.metal_kernel(
        name=f"heylook_gemma4_moe_down_{_fmt_tag(routed)}",
        input_names=[
            "x_in",
            "w", "scales", "biases",
            "rhs_in", "scores_in",
        ],
        output_names=["y_out"],
        header=header,
        source=_GEMMA4_DOWN_SOURCE,
    )


class _Gemma4MoEPlan(NamedTuple):
    hidden: int
    inter: int
    num_experts: int
    dtype: mx.Dtype
    gate_up_kernel: Any
    down_kernel: Any
    routed_gu_operands: tuple
    routed_down_operands: tuple


def _gemma4_weight_key(experts_block: Any) -> Optional[tuple[int, ...]]:
    sglu = getattr(experts_block, "switch_glu", None)
    if sglu is None:
        return None
    try:
        return (
            id(sglu.gate_proj.weight),
            id(sglu.up_proj.weight),
            id(sglu.down_proj.weight),
        )
    except AttributeError:
        return None


def _is_geglu_activation(act: Any) -> bool:
    name = type(act).__name__
    return name in ("GeGLU", "Gemma4GeGLU")


def _build_gemma4_plan(experts_block: Any) -> Optional[_Gemma4MoEPlan]:
    if getattr(experts_block, "training", False):
        return None
    sglu = getattr(experts_block, "switch_glu", None)
    if sglu is None or not _is_geglu_activation(getattr(sglu, "activation", None)):
        return None
    r_gate = getattr(sglu, "gate_proj", None)
    r_up = getattr(sglu, "up_proj", None)
    r_down = getattr(sglu, "down_proj", None)
    if not all(_quantized_ok(m, switch=True) for m in (r_gate, r_up, r_down)):
        return None

    dtype = r_gate["scales"].dtype
    if r_up["scales"].dtype != dtype or r_down["scales"].dtype != dtype:
        return None
    if r_gate["weight"].shape != r_up["weight"].shape:
        return None

    num_experts = int(r_gate["weight"].shape[0])
    if int(r_down["weight"].shape[0]) != num_experts or num_experts <= 0:
        return None

    hidden = int(r_down["weight"].shape[1])
    inter = int(r_down["weight"].shape[-1]) * 32 // int(r_down.bits)
    rows = _GATE_UP_ROWS * _GATE_UP_SIMDGROUPS
    if (inter % rows) != 0 or (hidden % 4) != 0:
        return None

    r_gu_fmt = _affine_format(r_gate, hidden, inter)
    r_up_fmt = _affine_format(r_up, hidden, inter)
    r_d_fmt = _affine_format(r_down, inter, hidden)
    if r_gu_fmt is None or r_up_fmt != r_gu_fmt or r_d_fmt is None:
        return None

    routed_gu_ops = tuple(
        verified_one_expert_view(t)
        for m in (r_gate, r_up)
        for t in (m["weight"], m["scales"], m["biases"])
    )
    routed_down_ops = tuple(
        verified_one_expert_view(r_down[k]) for k in ("weight", "scales", "biases")
    )
    return _Gemma4MoEPlan(
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        dtype=dtype,
        gate_up_kernel=_gemma4_gate_up_kernel(r_gu_fmt),
        down_kernel=_gemma4_down_kernel(r_d_fmt),
        routed_gu_operands=routed_gu_ops,
        routed_down_operands=routed_down_ops,
    )


def get_gemma4_moe_plan(experts_block: Any) -> Optional[_Gemma4MoEPlan]:
    key = _gemma4_weight_key(experts_block)
    if key is None:
        return None
    cached = getattr(experts_block, "_heylook_gemma4_moe_plan", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    plan = _build_gemma4_plan(experts_block)
    experts_block._heylook_gemma4_moe_plan = (key, plan)
    return plan


def run_fused_gemma4_moe(
    experts_block: Any,
    x: mx.array,
    top_k_indices: mx.array,
    top_k_weights: mx.array,
) -> Optional[mx.array]:
    """Execute one Gemma 4 MoE Experts block for ``1..8`` rows in 2 Metal launches."""
    if (
        not gemma4_moe_fused_enabled()
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or getattr(x, "ndim", 0) != 3
        or x.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    hidden = int(x.shape[-1])
    rows = int(x.size) // hidden
    if not (1 <= rows <= _GEMMA4_WINDOW_MAX_ROWS):
        return None
    top_k = int(top_k_indices.shape[-1])
    if not (1 <= top_k <= _GEMMA4_MAX_TOPK):
        return None

    plan = get_gemma4_moe_plan(experts_block)
    if plan is None or plan.hidden != hidden or plan.dtype != x.dtype:
        return None

    x_2d = mx.contiguous(x.reshape(rows, hidden))
    idx_2d = mx.contiguous(top_k_indices.reshape(rows, top_k).astype(mx.uint32))
    scores_2d = mx.contiguous(top_k_weights.reshape(rows, top_k).astype(plan.dtype))

    block_rows = _GATE_UP_ROWS * _GATE_UP_SIMDGROUPS
    blocks_per_row = top_k * (plan.inter // block_rows)
    h = plan.gate_up_kernel(
        inputs=[x_2d, *plan.routed_gu_operands, idx_2d],
        template=[
            ("T", plan.dtype),
            ("K", plan.hidden),
            ("NI", plan.inter),
            ("RPS", _GATE_UP_ROWS),
            ("NSG", _GATE_UP_SIMDGROUPS),
            ("TOPK", top_k),
            ("M", rows),
        ],
        grid=(32, _GATE_UP_SIMDGROUPS * blocks_per_row * rows, 1),
        threadgroup=(32, _GATE_UP_SIMDGROUPS, 1),
        output_shapes=[(rows, top_k * plan.inter)],
        output_dtypes=[plan.dtype],
    )[0]

    rps = 2 if rows == 1 else 4
    out = plan.down_kernel(
        inputs=[h, *plan.routed_down_operands, idx_2d, scores_2d],
        template=[
            ("T", plan.dtype),
            ("K", plan.inter),
            ("N", plan.hidden),
            ("TOPK", top_k),
            ("RPS", rps),
            ("M", rows),
        ],
        grid=(32, top_k * (plan.hidden // rps) * rows, 1),
        threadgroup=(32, top_k, 1),
        output_shapes=[(rows, plan.hidden)],
        output_dtypes=[plan.dtype],
    )[0]
    return out.reshape(x.shape)


def bind_native_gemma4_moe_fused(lm: Any) -> bool:
    """Eagerly prebuild fused Gemma 4 MoE plans on the load worker."""
    if not mx.metal.is_available():
        return False
    inner = getattr(lm, "model", None)
    layers = getattr(inner, "layers", None) or getattr(lm, "layers", None) or ()
    experts_blocks = [
        experts
        for layer in layers
        if (experts := getattr(layer, "experts", None)) is not None
        and getattr(experts, "switch_glu", None) is not None
    ]
    if not experts_blocks:
        return False
    built = 0
    for block in experts_blocks:
        if get_gemma4_moe_plan(block) is not None:
            block._heylook_moe_fused_bound = True
            built += 1
    if built == 0:
        return False
    logger.info(
        "%s bound: fused Gemma 4 MoE decode+verify active on %d/%d blocks",
        PATCH_GEMMA4_MOE_FUSED,
        built,
        len(experts_blocks),
    )
    return True


__all__ = [
    "PATCH_GEMMA4_MOE_FUSED",
    "PATCH_QWEN4_MOE_FUSED",
    "WINDOW_MAX_ROWS",
    "_Gemma4MoEPlan",
    "_Qwen4MoEPlan",
    "bind_native_gemma4_moe_fused",
    "bind_native_qwen4_moe_fused",
    "gemma4_moe_fused_enabled",
    "get_gemma4_moe_plan",
    "get_qwen4_moe_plan",
    "qwen4_moe_fused_enabled",
    "run_fused_gemma4_moe",
    "run_fused_qwen4_moe",
]
