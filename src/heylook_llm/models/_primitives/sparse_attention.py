"""Shared Dynamic Sparse Attention (DSA), Lightning Indexer, and Fused Sparse Attention kernels.

Zero ``mlx_vlm`` or ``providers/`` imports. Stores ``index_keys`` concatenated
alongside MQA keys inside standard ``KVCache`` so CoW prefix caching,
trimming, rollback, and quantization work automatically without a bespoke
cache class.

Fused ``indexed_attention`` Metal kernels (``tensor_ops`` Metal 4 NAX on M5+
and ``simdgroup_matrix`` 8x8 MMA on M1+), shapeless-compiled ``head_sum``, and
bounded-memory ``blocked_topk`` are adapted from Apple's ``ml-explore/mlx-lm``
(``#2027``, ``#2046``, ``#2112``) and shared by both ``SparseMQAAttention``
(Mistral 5) and ``qwen4/qsa_kernel.py`` (Qwen4 QSA).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import math
import os
import platform
import re
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .caches import create_attention_mask
from .capabilities import env_enabled

_TOPK_KEY_BLOCK = 4096
_SPARSE_QUERY_BLOCK_FUSED = 128
_SPARSE_QUERY_BLOCK_GATHER = 32
# Minimum query length before routing SparseMQAAttention onto head-grouped
# ``indexed_attention``. For single-token decode and per-token verify (``q_len <= 8``),
# MLX's 2-pass ``sdpa_vector`` splits across KV length for higher GPU occupancy.
_SPARSE_MQA_FUSED_MIN_Q_LEN = 16


def sparse_attention_kernel_enabled() -> bool:
    """Whether the fused ``indexed_attention`` Metal kernel is enabled (default True)."""
    return env_enabled("HEYLOOK_SPARSE_ATTN_KERNEL", default=True)


# ── Fused indexed sparse attention Metal kernels (mlx-lm #2027 / #2112) ─────

_INDEXED_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#define SMLA_UNROLL _Pragma("clang loop unroll(full)")
#define SMLA_CONST static constant constexpr const

template <typename F>
METAL_FUNC short2 smla_coord(ushort lane) {
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * F::kCols;
  return short2{fn, fm};
}

template <typename F, short COLS>
struct SmlaTile {
  SMLA_CONST short kM = 16 / F::kSize;
  SMLA_CONST short kN = COLS / F::kSize;
  SMLA_CONST short kCols = COLS / 4;

  typename F::template frag<float> f[kM][kN];

  METAL_FUNC thread float& at(short r, short c) {
    thread float* v = reinterpret_cast<thread float*>(&f[r / F::kRows][c / F::kCols]);
    return v[(r % F::kRows) * F::kCols + c % F::kCols];
  }

  METAL_FUNC static short col(short c, short fn) {
    return (c / F::kCols) * F::kSize + fn + c % F::kCols;
  }
};

template <typename F, typename T>
METAL_FUNC void smla_score_step(
    thread SmlaTile<F, 32>& s,
    const thread metal::array<const device T*, 2>& q,
    const thread metal::array<const device T*, F::kKeys>& k,
    int c) {
  vec<T, F::kQVals> qv[2];
  vec<T, F::kKVals> kv[F::kKeys];
  SMLA_UNROLL for (short i = 0; i < 2; i++) {
    SMLA_UNROLL for (short j = 0; j < F::kQVals; j++) qv[i][j] = q[i][c + j];
  }
  SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
    SMLA_UNROLL for (short j = 0; j < F::kKVals; j++) kv[n][j] = k[n][c + j];
  }
  F::score(s, qv, kv);
}
"""

_INDEXED_TENSOR_OPS = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct SmlaFrag {
  SMLA_CONST short kSize = 16;
  SMLA_CONST short kRows = 2;
  SMLA_CONST short kCols = 4;
  template <typename U>
  using frag = vec<U, kRows * kCols>;

  SMLA_CONST short kStep = 16;
  SMLA_CONST short kKeys = 4;
  SMLA_CONST short kQVals = 4;
  SMLA_CONST short kKVals = 4;

  METAL_FUNC static short key(short n, short fn, short fm) {
    return (n / 2) * 16 + fm + 8 * (n % 2);
  }
  METAL_FUNC static short q_offset(short fn) { return fn; }
  METAL_FUNC static short k_offset(short fn, short fm) { return fn; }

  METAL_FUNC static short out_col(short c, short fn) {
    return SmlaTile<SmlaFrag, 32>::col(c, fn);
  }

  template <bool TB, typename AT, typename BT>
  METAL_FUNC static void mma(
      thread frag<float>& c0,
      thread frag<float>& c1,
      const thread frag<AT>& a,
      const thread frag<BT>& b0,
      const thread frag<BT>& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, TB, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
    auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>,
        metal::remove_addrspace_t<decltype(cb)>,
        float>();
    SMLA_UNROLL for (short i = 0; i < 8; i++) {
      ca[i] = a[i];
      cb[i] = b0[i];
      cb[8 + i] = b1[i];
      cc[i] = c0[i];
      cc[8 + i] = c1[i];
    }
    op.run(ca, cb, cc);
    SMLA_UNROLL for (short i = 0; i < 8; i++) {
      c0[i] = cc[i];
      c1[i] = cc[8 + i];
    }
  }

  template <typename T>
  METAL_FUNC static void score(
      thread SmlaTile<SmlaFrag, 32>& s,
      const thread vec<T, 4> (&q)[2],
      const thread vec<T, 4> (&k)[4]) {
    frag<T> a, b0, b1;
    SMLA_UNROLL for (short i = 0; i < 2; i++) {
      SMLA_UNROLL for (short j = 0; j < 4; j++) {
        a[i * 4 + j] = q[i][j];
        b0[i * 4 + j] = k[i][j];
        b1[i * 4 + j] = k[2 + i][j];
      }
    }
    mma<true>(s.f[0][0], s.f[0][1], a, b0, b1);
  }

  template <typename T, short N>
  METAL_FUNC static void accumulate(
      thread frag<float> (&o)[1][N],
      short n0,
      const thread frag<float> (&p)[1],
      const thread frag<T> (&v)[2]) {
    mma<false>(o[0][n0], o[0][n0 + 1], p[0], v[0], v[1]);
  }
};
"""

_INDEXED_SIMDGROUP_MATRIX = r"""
struct SmlaFrag {
  SMLA_CONST short kSize = 8;
  SMLA_CONST short kRows = 1;
  SMLA_CONST short kCols = 2;
  template <typename U>
  using frag = vec<U, kRows * kCols>;

  SMLA_CONST short kStep = 8;
  SMLA_CONST short kKeys = 8;
  SMLA_CONST short kQVals = 2;
  SMLA_CONST short kKVals = 1;

  METAL_FUNC static short key(short n, short fn, short fm) {
    return SmlaTile<SmlaFrag, 32>::col(n, fn);
  }
  METAL_FUNC static short q_offset(short fn) { return fn; }
  METAL_FUNC static short k_offset(short fn, short fm) { return fm; }

  METAL_FUNC static short out_col(short c, short fn) {
    return SmlaTile<SmlaFrag, 32>::col(c, fn);
  }

  METAL_FUNC static void mma(
      thread frag<float>& c,
      const thread frag<float>& a,
      const thread frag<float>& b) {
    simdgroup_matrix<float, 8, 8> ma, mb, mc;
    reinterpret_cast<thread frag<float>&>(ma.thread_elements()) = a;
    reinterpret_cast<thread frag<float>&>(mb.thread_elements()) = b;
    reinterpret_cast<thread frag<float>&>(mc.thread_elements()) = c;
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    c = reinterpret_cast<thread frag<float>&>(mc.thread_elements());
  }

  template <typename T>
  METAL_FUNC static void score(
      thread SmlaTile<SmlaFrag, 32>& s,
      const thread vec<T, 2> (&q)[2],
      const thread vec<T, 1> (&k)[8]) {
    frag<float> a[2], b[4];
    SMLA_UNROLL for (short i = 0; i < 2; i++) a[i] = frag<float>(q[i]);
    SMLA_UNROLL for (short n = 0; n < 4; n++) {
      b[n] = frag<float>(float(k[2 * n][0]), float(k[2 * n + 1][0]));
    }
    SMLA_UNROLL for (short i = 0; i < 2; i++) {
      SMLA_UNROLL for (short n = 0; n < 4; n++) mma(s.f[i][n], a[i], b[n]);
    }
  }

  template <typename T, short N>
  METAL_FUNC static void accumulate(
      thread frag<float> (&o)[2][N],
      short n0,
      const thread frag<float> (&p)[2],
      const thread frag<T> (&v)[4]) {
    SMLA_UNROLL for (short n = 0; n < 4; n++) {
      const frag<float> b = frag<float>(v[n]);
      SMLA_UNROLL for (short i = 0; i < 2; i++) mma(o[i][n0 + n], p[i], b);
    }
  }
};
"""

_INDEXED_SOURCE = r"""
  using F = SmlaFrag;
  using ScoreTile = SmlaTile<F, 32>;
  using OutTile = SmlaTile<F, R / WN>;
  constexpr int LATW = R / WN;
  constexpr int BLK = 32 * WN;
  constexpr short FE = F::kSize * F::kSize;
  constexpr short FV = FE / 32;
  constexpr short TM = ScoreTile::kM;

  const ushort lane = thread_index_in_simdgroup;
  const short g = simdgroup_index_in_threadgroup;
  const int L = q_shape[1];
  const uint N = uint(kv_shape[0]) / KVH;
  const int nhg = q_shape[0] / G;
  const int tgid = threadgroup_position_in_grid.y;
  const int qi = tgid / nhg;
  const int h0 = (tgid % nhg) * G;
  const short2 sc = smla_coord<F>(lane);
  const short fn = sc.x, fm = sc.y;
  const long kvh = long((tgid % nhg) * KVH / nhg) * N;
  const device T* vh = (SEPV ? v : kv) + kvh * R;

  metal::array<const device T*, 2> qrow, prow;
  SMLA_UNROLL for (short i = 0; i < 2; i++) {
    const short hr = fm + 8 * i;
    const long row = (long)(h0 + (hr < G ? hr : 0)) * L + qi;
    qrow[i] = q + row * R + F::q_offset(fn);
    prow[i] = q_pe + row * RP + F::q_offset(fn);
  }
  OutTile o;
  SMLA_UNROLL for (short i = 0; i < TM; i++) {
    SMLA_UNROLL for (short n = 0; n < OutTile::kN; n++) o.f[i][n] = 0;
  }
  float2 m = float2(-FLT_MAX);
  float2 l = 0;
  threadgroup float pbuf[BLK * 16];
  threadgroup float2 mbuf[WN * 32];
  threadgroup float2 lbuf[WN * 32];
  const device int* ip = idx + (long)qi * TOPK;
  const float sl2 = scale[0] * M_LOG2E_F;

  for (int kb = 0; kb < TOPK; kb += BLK) {
    const int k0 = kb + 32 * g;
    metal::array<const device T*, F::kKeys> kr, kpr;
    SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
      const int r = ip[k0 + F::key(n, fn, fm)];
      const long row = kvh + (uint(r) < N ? r : 0);
      kr[n] = kv + row * R + F::k_offset(fn, fm);
      kpr[n] = k_pe + row * RP + F::k_offset(fn, fm);
    }
    ScoreTile s;
    SMLA_UNROLL for (short i = 0; i < TM; i++) {
      SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) s.f[i][n] = 0;
    }
    QK_UNROLL for (int c = 0; c < R; c += F::kStep) {
      smla_score_step<F, T>(s, qrow, kr, c);
    }
    SMLA_UNROLL for (int c = 0; c < RP; c += F::kStep) {
      smla_score_step<F, T>(s, prow, kpr, c);
    }

    bool valid[ScoreTile::kCols];
    SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
      valid[c] = uint(ip[k0 + ScoreTile::col(c, fn)]) < N;
    }
    float2 rmax = float2(-FLT_MAX);
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
        s.at(r, c) = valid[c] ? s.at(r, c) * sl2 : -FLT_MAX;
        rmax[r] = max(rmax[r], s.at(r, c));
      }
      rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(1)));
      rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(8)));
    }
    mbuf[g * 32 + lane] = rmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 mn = m;
    SMLA_UNROLL for (short w = 0; w < WN; w++) mn = max(mn, mbuf[w * 32 + lane]);
    const float2 fac = float2(fast::exp2(m[0] - mn[0]), fast::exp2(m[1] - mn[1]));
    m = mn;
    float2 rs = 0;
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
        const float p = valid[c] ? fast::exp2(s.at(r, c) - mn[r]) : 0.f;
        s.at(r, c) = p;
        rs[r] += p;
      }
      rs[r] += simd_shuffle_xor(rs[r], ushort(1));
      rs[r] += simd_shuffle_xor(rs[r], ushort(8));
    }
    SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) {
      SMLA_UNROLL for (short i = 0; i < TM; i++) {
        threadgroup float* pw = pbuf + ((g * ScoreTile::kN + n) * TM + i) * FE + lane * FV;
        SMLA_UNROLL for (short e = 0; e < FV; e++) pw[e] = s.f[i][n][e];
      }
    }
    lbuf[g * 32 + lane] = rs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 rsum = 0;
    SMLA_UNROLL for (short w = 0; w < WN; w++) rsum += lbuf[w * 32 + lane];
    l = l * fac + rsum;
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) o.at(r, c) *= fac[r];
    }

    PV_UNROLL for (short t = 0; t < BLK / F::kSize; t++) {
      typename F::template frag<float> p[TM];
      SMLA_UNROLL for (short i = 0; i < TM; i++) {
        const threadgroup float* pr = pbuf + (t * TM + i) * FE + lane * FV;
        SMLA_UNROLL for (short e = 0; e < FV; e++) p[i][e] = pr[e];
      }
      const device T* vr[F::kRows];
      SMLA_UNROLL for (short i = 0; i < F::kRows; i++) {
        const int r = ip[kb + t * F::kSize + fm + 8 * i];
        vr[i] = vh + (uint(r) < N ? long(r) : 0) * R + g * LATW;
      }
      SMLA_UNROLL for (short c0 = 0; c0 < OutTile::kCols; c0 += 8) {
        typename F::template frag<T> v[8 / F::kCols];
        SMLA_UNROLL for (short c = 0; c < 8; c++) {
          SMLA_UNROLL for (short i = 0; i < F::kRows; i++) {
            v[c / F::kCols][i * F::kCols + c % F::kCols] = vr[i][F::out_col(c0 + c, fn)];
          }
        }
        F::accumulate(o.f, c0 / F::kCols, p, v);
      }
    }
  }

  SMLA_UNROLL for (short r = 0; r < 2; r++) {
    if (fm + 8 * r >= G) {
      continue;
    }
    const float inv = l[r] > 0 ? 1.f / l[r] : 0.f;
    device T* orow = out + ((long)(h0 + fm + 8 * r) * L + qi) * R + g * LATW;
    SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) {
      orow[F::out_col(c, fn)] = static_cast<T>(o.at(r, c) * inv);
    }
  }
"""


@dataclass(frozen=True)
class IndexedAttentionVariant:
    name: str
    header: str
    step: int
    qk_unroll: int
    pv_unroll: int


TENSOR_OPS = IndexedAttentionVariant(
    "tensor_ops", _INDEXED_TENSOR_OPS, 16, qk_unroll=4, pv_unroll=2
)
SIMDGROUP_MATRIX = IndexedAttentionVariant(
    "simdgroup_matrix", _INDEXED_SIMDGROUP_MATRIX, 8, qk_unroll=2, pv_unroll=1
)
INDEXED_ATTENTION_VARIANTS = {v.name: v for v in (TENSOR_OPS, SIMDGROUP_MATRIX)}


@lru_cache(maxsize=None)
def _indexed_attention_kernel(variant: IndexedAttentionVariant, separate_values: bool):
    pragma = '_Pragma("clang loop unroll_count({})")'
    source = _INDEXED_SOURCE.replace(
        "QK_UNROLL", pragma.format(variant.qk_unroll)
    ).replace("PV_UNROLL", pragma.format(variant.pv_unroll))
    return mx.fast.metal_kernel(
        name=(
            f"heylook_{'sparse_gqa' if separate_values else 'dsa_sparse_mla'}_"
            f"{variant.name}_u{variant.qk_unroll}_{variant.pv_unroll}"
        ),
        input_names=["q", "q_pe", "kv", "k_pe", "v", "idx", "scale"],
        output_names=["out"],
        header=_INDEXED_HEADER + variant.header,
        source=source,
    )


@lru_cache(maxsize=None)
def _gpu_architecture() -> str:
    if not mx.metal.is_available():
        return ""
    return str(mx.device_info(mx.gpu).get("architecture", ""))


def _gpu_generation() -> int:
    gen = re.search(r"applegpu_g(\d+)", _gpu_architecture())
    return int(gen.group(1)) if gen else 0


@lru_cache(maxsize=None)
def _macos_version() -> tuple[int, ...]:
    version = platform.mac_ver()[0]
    return tuple(int(v) for v in version.split(".")) if version else (0,)


def indexed_attention_available(variant: str) -> bool:
    """Whether this device can run ``variant`` (``tensor_ops``: M5+, macOS 26.2+)."""
    if variant == TENSOR_OPS.name:
        min_gen = 18 if _gpu_architecture().endswith("p") else 17
        return _gpu_generation() >= min_gen and _macos_version() >= (26, 2)
    return variant in INDEXED_ATTENTION_VARIANTS and mx.metal.is_available()


def indexed_attention_default_variant() -> Optional[str]:
    """Preferred ``indexed_attention`` variant on this device, or ``None``."""
    override = (os.environ.get("HEYLOOK_SPARSE_ATTN_VARIANT") or "").strip().lower()
    if override in INDEXED_ATTENTION_VARIANTS and indexed_attention_available(override):
        return override
    for variant in (TENSOR_OPS.name, SIMDGROUP_MATRIX.name):
        if indexed_attention_available(variant):
            return variant
    return None


def _indexed_simdgroups(dim: int) -> Optional[int]:
    for wn in (8, 4, 2):
        if dim % (32 * wn) == 0:
            return wn
    return None


def _indexed_group(heads: int, kv_heads: Optional[int]) -> Optional[int]:
    if kv_heads is None:
        group, kv_heads = 16, 1
    elif kv_heads > 0 and heads % kv_heads == 0:
        group = min(heads // kv_heads, 16)
    else:
        return None
    return group if heads > 0 and heads % (kv_heads * group) == 0 else None


def indexed_attention_supports(
    heads: int,
    dim: int,
    *dtypes: mx.Dtype,
    kv_heads: Optional[int] = None,
    rope: int = 0,
    variant: Optional[str] = None,
) -> bool:
    """Whether ``indexed_attention`` runs for these dimensions and dtypes."""
    variant = variant or indexed_attention_default_variant()
    return (
        variant in INDEXED_ATTENTION_VARIANTS
        and indexed_attention_available(variant)
        and set(dtypes) in ({mx.bfloat16}, {mx.float16})
        and _indexed_group(heads, kv_heads) is not None
        and rope % INDEXED_ATTENTION_VARIANTS[variant].step == 0
        and _indexed_simdgroups(dim) is not None
        and mx.default_device() == mx.gpu
    )


def indexed_attention(
    q: mx.array,
    k: mx.array,
    v: Optional[mx.array],
    indices: mx.array,
    scale: float,
    *,
    q_pe: Optional[mx.array] = None,
    k_pe: Optional[mx.array] = None,
    variant: Optional[str] = None,
) -> Optional[mx.array]:
    """Fused sparse attention over selected key rows, or ``None`` if unsupported.

    ``q`` has shape ``[heads, L, d]``; ``k`` has shape ``[N, d]`` or
    ``[kv_heads, N, d]``; ``v`` matches ``k`` (or ``None`` for MLA latent reuse);
    ``indices`` has shape ``[L, topk]`` with out-of-range entries (e.g. ``-1``)
    masked out. Returns ``[heads, L, d]`` in ``q.dtype``.
    """
    variant = variant or indexed_attention_default_variant()
    if q.ndim != 3 or k.ndim not in (2, 3) or (q_pe is None) != (k_pe is None):
        return None
    heads, seq_len, dim = q.shape
    kv_heads = k.shape[0] if k.ndim == 3 else None
    rope = 0 if q_pe is None else q_pe.shape[-1]
    arrays = [q, k] + [x for x in (v, q_pe, k_pe) if x is not None]
    dtypes = [x.dtype for x in arrays]
    if not indexed_attention_supports(
        heads, dim, *dtypes, kv_heads=kv_heads, rope=rope, variant=variant
    ):
        return None
    if (
        any(x.size == 0 for x in arrays)
        or k.shape[-1] != dim
        or (v is not None and v.shape != k.shape)
        or (q_pe is not None and q_pe.shape != (heads, seq_len, rope))
        or (k_pe is not None and k_pe.shape != k.shape[:-1] + (rope,))
        or indices.ndim != 2
        or indices.shape[0] != seq_len
        or indices.shape[-1] == 0
    ):
        return None

    group = _indexed_group(heads, kv_heads)
    wn = _indexed_simdgroups(dim)
    assert group is not None and wn is not None
    unused = mx.zeros((64,), q.dtype)
    if q_pe is not None and k_pe is not None:
        q_pe = mx.contiguous(q_pe)
        k_pe = mx.contiguous(k_pe.reshape(-1, rope))
    else:
        q_pe = k_pe = unused
    q = mx.contiguous(q)
    k_flat = mx.contiguous(k.reshape(-1, dim))
    v_flat = unused if v is None else mx.contiguous(v.reshape(-1, dim))
    indices = indices.astype(mx.int32)
    block = 32 * wn
    if indices.shape[-1] % block:
        pad = block - indices.shape[-1] % block
        indices = mx.concatenate(
            [indices, mx.full((seq_len, pad), -1, mx.int32)], axis=-1
        )
    indices = mx.contiguous(indices)
    return _indexed_attention_kernel(
        INDEXED_ATTENTION_VARIANTS[variant], v is not None
    )(
        inputs=[
            q,
            q_pe,
            k_flat,
            k_pe,
            v_flat,
            indices,
            mx.array([scale], mx.float32),
        ],
        template=[
            ("T", q.dtype),
            ("R", dim),
            ("RP", rope),
            ("TOPK", indices.shape[-1]),
            ("WN", wn),
            ("G", group),
            ("KVH", kv_heads or 1),
            ("SEPV", v is not None),
        ],
        grid=(32 * wn, seq_len * (heads // group), 1),
        threadgroup=(32 * wn, 1, 1),
        output_shapes=[(heads, seq_len, dim)],
        output_dtypes=[q.dtype],
    )[0]


# ── Compiled indexer head reduction & blocked top-k (mlx-lm #2046) ──────────

@partial(mx.compile, shapeless=True)
def _compiled_head_sum(
    scores: list[mx.array], weights: list[mx.array]
) -> mx.array:
    out: Any = 0
    for score, weight in zip(scores, weights):
        out = out + mx.maximum(score, 0) * weight
    return out


def head_sum(scores: mx.array, weights: mx.array) -> mx.array:
    """ReLU-weighted indexer reduction in stock head order: ``[B, H, S, N] -> [B, 1, S, N]``."""
    n_heads = int(scores.shape[1])
    return _compiled_head_sum(
        mx.split(scores, n_heads, axis=1),
        mx.split(weights, n_heads, axis=1),
    )


def round_fp8(
    x: mx.array, group_size: int = 32, scale: Optional[mx.array] = None
) -> mx.array:
    """E4M3 round-trip using a power-of-two scale per block."""
    blocks = x.astype(mx.float32).reshape(*x.shape[:-1], -1, group_size)
    if scale is None:
        amax = mx.max(mx.abs(blocks), axis=-1)
        scale = mx.power(2.0, mx.ceil(mx.log2(mx.maximum(amax / 448.0, 2.0**-126))))
    scale = scale[..., None]
    values = mx.to_fp8(mx.clip(blocks / scale, -448.0, 448.0))
    return (mx.from_fp8(values, mx.float32) * scale).reshape(x.shape).astype(x.dtype)


class DSALightningIndexer(nn.Module):
    """Top-k token scorer for Dynamic Sparse Attention (DSA)."""

    def __init__(
        self,
        *,
        hidden_size: int,
        n_heads: int,
        head_dim: int,
        norm_eps: float = 1e-6,
        fp8_indexer: bool = False,
        linear_cls: type[nn.Linear] = nn.Linear,
    ) -> None:
        super().__init__()
        self.heads = int(n_heads)
        self.dim = int(head_dim)
        self.fp8 = bool(fp8_indexer)
        self.q_input_norm = nn.LayerNorm(hidden_size, eps=norm_eps)
        self.wq_b = linear_cls(hidden_size, self.heads * self.dim, bias=False)
        self.wk = linear_cls(hidden_size, self.dim, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=norm_eps)
        self.weights_proj = linear_cls(hidden_size, self.heads, bias=False)

    def keys(self, x: mx.array) -> mx.array:
        k = self.k_norm(self.wk(x))
        return round_fp8(k, self.dim) if self.fp8 else k

    def _queries_and_weights(self, x: mx.array) -> tuple[mx.array, mx.array]:
        q = self.wq_b(self.q_input_norm(x)).reshape(*x.shape[:2], self.heads, self.dim)
        if self.fp8:
            q = round_fp8(q, self.dim)
        q = q.swapaxes(1, 2)  # [B, H, S, D]
        weights = (
            self.weights_proj(x).astype(mx.float32) * ((self.dim * self.heads) ** -0.5)
        )
        weights = weights.swapaxes(1, 2)[..., None]  # [B, H, S, 1]
        return q, weights

    def __call__(self, x: mx.array, keys: mx.array) -> mx.array:
        q, weights = self._queries_and_weights(x)
        return head_sum(q @ keys.swapaxes(-1, -2), weights)[:, 0]

    def blocked_topk(
        self,
        x: mx.array,
        keys: mx.array,
        *,
        topk: int,
        visible: Optional[mx.array] = None,
        block: int = _TOPK_KEY_BLOCK,
    ) -> tuple[mx.array, mx.array]:
        """Select top-k key indices one key block at a time with bounded memory.

        Returns ``(indices, valid_mask)`` with shape ``[B, S, topk]``.
        """
        q, weights = self._queries_and_weights(x)
        n = int(keys.shape[2])
        k_top = min(int(topk), n)
        step = max(int(block), k_top)

        best_v: Optional[mx.array] = None
        best_i: Optional[mx.array] = None
        for s0 in range(0, n, step):
            s1 = min(n, s0 + step)
            kb = keys[:, :, s0:s1]
            if best_v is not None:
                kb = mx.depends(kb, best_v)
            sc = head_sum(q @ kb.swapaxes(-1, -2), weights)[:, 0]  # [B, S, blk]
            if visible is not None:
                sc = mx.where(visible[..., s0:s1], sc, -mx.inf)
            ids = mx.broadcast_to(mx.arange(s0, s1, dtype=mx.int32), sc.shape)
            if best_v is not None and best_i is not None:
                sc = mx.concatenate([best_v, sc], axis=-1)
                ids = mx.concatenate([best_i, ids], axis=-1)
            k_cur = min(k_top, int(sc.shape[-1]))
            pos = mx.stop_gradient(
                mx.argpartition(-sc, k_cur - 1, axis=-1)[..., :k_cur]
            )
            best_v = mx.take_along_axis(sc, pos, axis=-1)
            best_i = mx.take_along_axis(ids, pos, axis=-1)

        assert best_v is not None and best_i is not None
        return best_i, best_v != -mx.inf


def single_tile_mqa_attention(
    q: mx.array, k: mx.array, v: mx.array, mask: Any
) -> mx.array:
    """Match a single 64-key MQA tile, rounding probabilities before multiplying V."""
    _, n, _, d = q.shape
    length = int(k.shape[2])
    qf = q.swapaxes(1, 2).astype(mx.float32)
    scores = (qf @ k.astype(mx.float32).swapaxes(-1, -2)) * (
        (d**-0.5) * math.log2(math.e)
    )
    if isinstance(mask, str):
        mask = mx.arange(length) <= mx.arange(length - n, length)[:, None]
    if mask is not None:
        scores = (
            mx.where(mask, scores, -mx.inf)
            if mask.dtype == mx.bool_
            else scores + mask
        )
    maximum = scores.max(-1, keepdims=True)
    maximum = mx.where(mx.isfinite(maximum), maximum, 0)
    weights = mx.exp((scores - maximum) * math.log(2))
    values = weights.astype(q.dtype).astype(mx.float32) @ v.astype(mx.float32)
    denom = mx.maximum(1, weights.sum(-1, keepdims=True))
    return (values / denom).astype(q.dtype).swapaxes(1, 2)


class SparseMQAAttention(nn.Module):
    """NoPE Multi-Query Attention with DSA Lightning Indexer top-k selection."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        head_dim: int,
        dsa: dict[str, Any],
        linear_cls: type[nn.Linear] = nn.Linear,
        dsa_mode: str = "full",
    ) -> None:
        super().__init__()
        self.heads = int(num_attention_heads)
        self.dim = int(head_dim)
        self.topk = int(dsa["topk"])
        self.fp8 = bool(dsa.get("fp8_kv_cache", False))
        self.dsa_mode = str(dsa_mode or "full")
        self.wq = linear_cls(hidden_size, self.heads * self.dim, bias=False)
        self.wk = linear_cls(hidden_size, self.dim, bias=False)
        self.wv = linear_cls(hidden_size, self.dim, bias=False)
        self.wo = linear_cls(self.heads * self.dim, hidden_size, bias=False)
        self.indexer: Optional[DSALightningIndexer] = (
            DSALightningIndexer(
                hidden_size=hidden_size,
                n_heads=int(dsa["n_heads"]),
                head_dim=int(dsa["head_dim"]),
                norm_eps=float(dsa.get("norm_eps", 1e-6)),
                fp8_indexer=bool(dsa.get("fp8_indexer", False)),
                linear_cls=linear_cls,
            )
            if self.dsa_mode == "full"
            else None
        )
        self._last_topk: Optional[tuple[mx.array, mx.array]] = None

    def __call__(
        self,
        x: mx.array,
        cache: Any = None,
        *,
        shared_topk: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        b, n, _ = x.shape
        q = self.wq(x).reshape(b, n, self.heads, self.dim)
        k, v = self.wk(x), self.wv(x)
        if self.fp8:
            k, v = round_fp8(k, 128), round_fp8(v, 128)
        if self.indexer is not None:
            # Concatenate index keys alongside MQA keys so standard KVCache
            # CoW slicing, rollback, and prefix cache operations move both together.
            k = mx.concatenate([k, self.indexer.keys(x)], axis=-1)[:, None]
        else:
            k = k[:, None]
        v = v[:, None]
        mask = create_attention_mask(x, cache)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
            if not isinstance(k, mx.array):
                k, v = cache.dequantize_for_apc()
                k, v = k.astype(q.dtype), v.astype(q.dtype)
        if self.indexer is not None:
            k, index_k = mx.split(k, [self.dim], axis=-1)
        else:
            index_k = None

        self._last_topk = None
        if self.dsa_mode == "off" or (self.indexer is None and shared_topk is None):
            y = mx.fast.scaled_dot_product_attention(
                q.swapaxes(1, 2), k, v, scale=self.dim**-0.5, mask=mask
            ).swapaxes(1, 2)
        elif 1 < n <= 8:
            # Match single-token decode across short verification blocks, even when
            # a block crosses the dense-to-sparse cutoff.
            offset = int(k.shape[2]) - n
            parts = []
            for i in range(n):
                end = offset + i + 1
                visible = (
                    mask[..., i : i + 1, :end] if isinstance(mask, mx.array) else None
                )
                step_shared = (
                    (shared_topk[0][:, i : i + 1], shared_topk[1][:, i : i + 1])
                    if shared_topk is not None
                    else None
                )
                parts.append(
                    self._attend(
                        x[:, i : i + 1],
                        q[:, i : i + 1],
                        k[:, :, :end],
                        v[:, :, :end],
                        index_k[:, :, :end] if index_k is not None else None,
                        visible,
                        shared_topk=step_shared,
                    )
                )
            y = mx.concatenate(parts, axis=1)
        else:
            y = self._attend(x, q, k, v, index_k, mask, shared_topk=shared_topk)
        return self.wo(y.reshape(b, n, -1))

    def _attend(
        self,
        x: mx.array,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        index_k: Optional[mx.array],
        mask: Any,
        *,
        shared_topk: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        if int(k.shape[2]) <= self.topk:
            if int(q.shape[1]) > 8 and int(k.shape[2]) <= 64 and q.dtype == mx.bfloat16:
                return single_tile_mqa_attention(q, k, v, mask)
            return mx.fast.scaled_dot_product_attention(
                q.swapaxes(1, 2), k, v, scale=self.dim**-0.5, mask=mask
            ).swapaxes(1, 2)

        batch = int(q.shape[0])
        q_len = int(q.shape[1])
        length = int(k.shape[2])
        offset = length - q_len
        use_fused = (
            batch == 1
            and q_len >= _SPARSE_MQA_FUSED_MIN_Q_LEN
            and sparse_attention_kernel_enabled()
            and indexed_attention_supports(
                self.heads, self.dim, q.dtype, k.dtype, v.dtype, kv_heads=1
            )
        )
        q_step = _SPARSE_QUERY_BLOCK_FUSED if use_fused else _SPARSE_QUERY_BLOCK_GATHER
        parts = []
        selected_all: list[tuple[mx.array, mx.array]] = []
        for start in range(0, q_len, q_step):
            end = min(start + q_step, q_len)
            if shared_topk is not None:
                ids = shared_topk[0][:, start:end]
                valid = shared_topk[1][:, start:end]
            else:
                if isinstance(mask, mx.array):
                    visible = mask[:, 0, start:end] if mask.ndim == 4 else mask[start:end]
                else:
                    visible = (
                        mx.arange(length)
                        <= mx.arange(offset + start, offset + end)[:, None]
                    )
                assert self.indexer is not None and index_k is not None
                ids, valid = self.indexer.blocked_topk(
                    x[:, start:end],
                    index_k,
                    topk=self.topk,
                    visible=visible,
                )
            selected_all.append((ids, valid))
            if use_fused:
                safe_ids = mx.where(valid[0], ids[0], mx.array(-1, dtype=mx.int32))
                out = indexed_attention(
                    q[0, start:end].swapaxes(0, 1),
                    k[0],
                    v[0],
                    safe_ids,
                    self.dim**-0.5,
                )
                if out is not None:
                    parts.append(out.swapaxes(0, 1)[None])
                    continue
            keys = mx.take_along_axis(k, ids[..., None], axis=2)
            values = mx.take_along_axis(v, ids[..., None], axis=2)
            parts.append(
                mx.fast.scaled_dot_product_attention(
                    q[:, start:end],
                    keys,
                    values,
                    scale=self.dim**-0.5,
                    mask=valid[:, :, None, :],
                )
            )
        if self.dsa_mode == "full" and selected_all:
            if len(selected_all) == 1:
                self._last_topk = selected_all[0]
            else:
                self._last_topk = (
                    mx.concatenate([p[0] for p in selected_all], axis=1),
                    mx.concatenate([p[1] for p in selected_all], axis=1),
                )
        return mx.concatenate(parts, axis=1)


__all__ = [
    "DSALightningIndexer",
    "INDEXED_ATTENTION_VARIANTS",
    "IndexedAttentionVariant",
    "SIMDGROUP_MATRIX",
    "SparseMQAAttention",
    "TENSOR_OPS",
    "head_sum",
    "indexed_attention",
    "indexed_attention_available",
    "indexed_attention_default_variant",
    "indexed_attention_supports",
    "round_fp8",
    "single_tile_mqa_attention",
    "sparse_attention_kernel_enabled",
]
