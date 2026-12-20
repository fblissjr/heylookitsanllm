"""Two-kernel FlashDecoding Metal cascade for shared-prefix multi-branch attention.

Stage 1 reads an immutable shared KV prefix ``[1, Hkv, P_cap, D]`` (with optional
zero-copy ``prefix_start`` offset for sliding-window caches) once per L2-ordered
query tile across ``B * gqa`` query rows (``B >= 1``, ``D in {64, 128, 256, 512}``),
using ``HPT = 1``, contiguous ``lane * ELEMS`` loads, zero threadgroup barriers,
and dtype-native ``part_o`` partials plus FP32 ``part_max``/``part_sum`` stats.

Stage 2 fuses the FP32 split reduction, optional attention sinks ``s_aux``
(applied exactly once so sinks are never double-counted), and online softmax
over the per-branch mutable suffix KV buffer in a single Metal launch.

Dynamic shapes (``L_PRE``, ``PRE_CAP``, ``PRE_START``, ``L_SUF``, ``SUF_CAP``,
``B``, ``GQA``, ``H_KV``, ``H_Q``, ``N_SPLITS``) are passed in a runtime
``uint32`` ``params`` buffer rather than ``template`` parameters so each
``(dtype, HEAD_DIM, N_WARPS, TK, K_EQ_V / HAS_SINKS)`` kernel compiles once per
process instead of recompiling on every decode step or prompt length.

Environment off-switch:
- ``HEYLOOK_SHARED_PREFIX_SDPA=0`` (or ``off``/``false``/``no``) disables
  ``ForkedPrefixKVCache`` and forces the pure-MLX fallback when called directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import mlx.core as mx

from ..capabilities import env_enabled

ENV_SHARED_PREFIX_SDPA = "HEYLOOK_SHARED_PREFIX_SDPA"
_SUPPORTED_HEAD_DIMS = frozenset((64, 128, 256, 512))
_STAGE2_MAX_SUFFIX_LEN = 512


@dataclass(frozen=True)
class SharedPrefixKV:
    """Split KV view: immutable ``[1, Hkv, P, D]`` prefix + optional ``[B, Hkv, S, D]`` suffix.

    Optional ``prefix_buf``/``prefix_start``/``suffix_buf`` let the Metal cascade
    read straight from ``ForkedPrefixKVCache`` backing buffers with zero copies.
    """

    prefix: mx.array
    suffix: Optional[mx.array] = None
    prefix_buf: Optional[mx.array] = None
    prefix_start: int = 0
    suffix_buf: Optional[mx.array] = None


def shared_prefix_sdpa_enabled() -> bool:
    """Whether shared-prefix FlashDecoding Metal attention is enabled."""
    return env_enabled(ENV_SHARED_PREFIX_SDPA, default=True)


# HPT=1, contiguous lane * ELEMS loads, zero barriers, L2-ordered (q_tile on grid.x).
# Overlapped 16-bit k0/v0 preload avoids register spills on D=512 K!=V.
# params = [b_sz, gqa, h_kv, pre_cap, pre_start, l_pre, n_splits]
_STAGE1_SOURCE = """
    constexpr uint ELEMS = uint(HEAD_DIM) / 32u;
    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    uint q_tile = threadgroup_position_in_grid.x;
    uint hkv = threadgroup_position_in_grid.y;
    uint split_id = threadgroup_position_in_grid.z;

    uint b_sz = params[0];
    uint gqa = params[1];
    uint h_kv = params[2];
    uint pre_cap = params[3];
    uint pre_start = params[4];
    uint l_pre = params[5];
    uint n_splits = params[6];
    uint r_count = b_sz * gqa;
    uint hq = h_kv * gqa;
    uint d_dim = uint(HEAD_DIM);

    uint r = q_tile * uint(N_WARPS) + sg;
    if (r >= r_count) return;

    uint b_idx = r / gqa;
    uint g_idx = r % gqa;
    uint row = b_idx * hq + hkv * gqa + g_idx;

    float q_reg[ELEMS];
    float o_acc[ELEMS];
    float sc = scale[0];
    uint q_off = row * d_dim + lane * ELEMS;
    for (uint e = 0; e < ELEMS; ++e) {
        q_reg[e] = float(Q[q_off + e]) * sc;
        o_acc[e] = 0.0f;
    }

    float m_acc = -INFINITY;
    float l_acc = 0.0f;

    uint chunk = (l_pre + n_splits - 1u) / n_splits;
    uint t_start = split_id * chunk;
    uint t_end = min(l_pre, t_start + chunk);
    uint kv_off = (hkv * pre_cap + pre_start + t_start) * d_dim + lane * ELEMS;

    uint t = t_start;
    if (TK == 2) {
        for (; t + 1u < t_end; t += 2u) {
            T k0[ELEMS];
            T k1[ELEMS];
            for (uint e = 0; e < ELEMS; ++e) k0[e] = K[kv_off + e];
            for (uint e = 0; e < ELEMS; ++e) k1[e] = K[kv_off + d_dim + e];
            if (K_EQ_V == 1) {
                float d0 = 0.0f;
                float d1 = 0.0f;
                for (uint e = 0; e < ELEMS; ++e) {
                    d0 += q_reg[e] * float(k0[e]);
                    d1 += q_reg[e] * float(k1[e]);
                }
                float s0 = simd_sum(d0);
                float s1 = simd_sum(d1);
                float m_new = max(m_acc, max(s0, s1));
                float alpha = (m_acc > -INFINITY) ? fast::exp(m_acc - m_new) : 0.0f;
                float p0 = (s0 > -INFINITY) ? fast::exp(s0 - m_new) : 0.0f;
                float p1 = (s1 > -INFINITY) ? fast::exp(s1 - m_new) : 0.0f;
                l_acc = l_acc * alpha + p0 + p1;
                m_acc = m_new;
                for (uint e = 0; e < ELEMS; ++e) {
                    o_acc[e] = o_acc[e] * alpha + p0 * float(k0[e]) + p1 * float(k1[e]);
                }
            } else {
                T v0[ELEMS];
                T v1[ELEMS];
                for (uint e = 0; e < ELEMS; ++e) v0[e] = V[kv_off + e];
                for (uint e = 0; e < ELEMS; ++e) v1[e] = V[kv_off + d_dim + e];
                float d0 = 0.0f;
                float d1 = 0.0f;
                for (uint e = 0; e < ELEMS; ++e) {
                    d0 += q_reg[e] * float(k0[e]);
                    d1 += q_reg[e] * float(k1[e]);
                }
                float s0 = simd_sum(d0);
                float s1 = simd_sum(d1);
                float m_new = max(m_acc, max(s0, s1));
                float alpha = (m_acc > -INFINITY) ? fast::exp(m_acc - m_new) : 0.0f;
                float p0 = (s0 > -INFINITY) ? fast::exp(s0 - m_new) : 0.0f;
                float p1 = (s1 > -INFINITY) ? fast::exp(s1 - m_new) : 0.0f;
                l_acc = l_acc * alpha + p0 + p1;
                m_acc = m_new;
                for (uint e = 0; e < ELEMS; ++e) {
                    o_acc[e] = o_acc[e] * alpha + p0 * float(v0[e]) + p1 * float(v1[e]);
                }
            }
            kv_off += 2u * d_dim;
        }
    }
    for (; t < t_end; ++t) {
        T k0[ELEMS];
        for (uint e = 0; e < ELEMS; ++e) k0[e] = K[kv_off + e];
        if (K_EQ_V == 1) {
            float d0 = 0.0f;
            for (uint e = 0; e < ELEMS; ++e) d0 += q_reg[e] * float(k0[e]);
            float s0 = simd_sum(d0);
            float m_new = max(m_acc, s0);
            float alpha = (m_acc > -INFINITY) ? fast::exp(m_acc - m_new) : 0.0f;
            float p0 = (s0 > -INFINITY) ? fast::exp(s0 - m_new) : 0.0f;
            l_acc = l_acc * alpha + p0;
            m_acc = m_new;
            for (uint e = 0; e < ELEMS; ++e) o_acc[e] = o_acc[e] * alpha + p0 * float(k0[e]);
        } else {
            T v0[ELEMS];
            for (uint e = 0; e < ELEMS; ++e) v0[e] = V[kv_off + e];
            float d0 = 0.0f;
            for (uint e = 0; e < ELEMS; ++e) d0 += q_reg[e] * float(k0[e]);
            float s0 = simd_sum(d0);
            float m_new = max(m_acc, s0);
            float alpha = (m_acc > -INFINITY) ? fast::exp(m_acc - m_new) : 0.0f;
            float p0 = (s0 > -INFINITY) ? fast::exp(s0 - m_new) : 0.0f;
            l_acc = l_acc * alpha + p0;
            m_acc = m_new;
            for (uint e = 0; e < ELEMS; ++e) o_acc[e] = o_acc[e] * alpha + p0 * float(v0[e]);
        }
        kv_off += d_dim;
    }

    uint out_slot = row * n_splits + split_id;
    float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    uint out_off = out_slot * d_dim + lane * ELEMS;
    for (uint e = 0; e < ELEMS; ++e) {
        part_o[out_off + e] = T(o_acc[e] * inv_l);
    }
    if (lane == 0u) {
        part_max[out_slot] = m_acc;
        part_sum[out_slot] = l_acc;
    }
"""

# Fuses FP32 split reduction, optional single-count attention sink, and suffix online softmax.
# params = [h_q, h_kv, n_splits, suf_cap, l_suf]
_STAGE2_SOURCE = """
    constexpr uint ELEMS = uint(HEAD_DIM) / 32u;
    uint lane = thread_position_in_threadgroup.x;
    uint hq_idx = threadgroup_position_in_grid.x;
    uint b_idx = threadgroup_position_in_grid.y;

    uint hq = params[0];
    uint hkv = params[1];
    uint n_splits = params[2];
    uint suf_cap = params[3];
    uint l_suf = params[4];
    uint gqa = hq / hkv;
    uint hkv_idx = hq_idx / gqa;
    uint d_dim = uint(HEAD_DIM);
    uint row = b_idx * hq + hq_idx;

    uint stat_base = row * n_splits;
    float m_max = -INFINITY;
    for (uint s = lane; s < n_splits; s += 32u) {
        float mv = part_max[stat_base + s];
        if (part_sum[stat_base + s] > 0.0f && isfinite(mv)) {
            m_max = max(m_max, mv);
        }
    }
    m_max = simd_max(m_max);

    float denom = 0.0f;
    for (uint s = lane; s < n_splits; s += 32u) {
        float sv = part_sum[stat_base + s];
        float mv = part_max[stat_base + s];
        if (sv > 0.0f && isfinite(mv)) {
            denom += sv * fast::exp(mv - m_max);
        }
    }
    denom = simd_sum(denom);

    float o_acc[ELEMS];
    for (uint e = 0; e < ELEMS; ++e) o_acc[e] = 0.0f;

    if (denom > 0.0f) {
        uint po_base = stat_base * d_dim + lane * ELEMS;
        for (uint s = 0; s < n_splits; ++s) {
            float sv = part_sum[stat_base + s];
            float mv = part_max[stat_base + s];
            if (sv > 0.0f && isfinite(mv)) {
                float w = sv * fast::exp(mv - m_max);
                uint off = po_base + s * d_dim;
                for (uint e = 0; e < ELEMS; ++e) {
                    o_acc[e] += w * float(part_o[off + e]);
                }
            }
        }
    }

    if (HAS_SINKS == 1) {
        float sk = sinks[hq_idx];
        if (isfinite(sk)) {
            float m_new = max(m_max, sk);
            float alpha = (denom > 0.0f && isfinite(m_max)) ? fast::exp(m_max - m_new) : 0.0f;
            float ps = fast::exp(sk - m_new);
            denom = denom * alpha + ps;
            m_max = m_new;
            for (uint e = 0; e < ELEMS; ++e) o_acc[e] *= alpha;
        }
    }

    if (l_suf > 0u) {
        float q_reg[ELEMS];
        float sc = scale[0];
        uint q_off = row * d_dim + lane * ELEMS;
        for (uint e = 0; e < ELEMS; ++e) q_reg[e] = float(Q[q_off + e]) * sc;

        uint suf_base = (b_idx * hkv + hkv_idx) * suf_cap * d_dim + lane * ELEMS;
        for (uint t = 0; t < l_suf; ++t) {
            uint off = suf_base + t * d_dim;
            float dot = 0.0f;
            for (uint e = 0; e < ELEMS; ++e) dot += q_reg[e] * float(K_suf[off + e]);
            float score = simd_sum(dot);
            float m_new = max(m_max, score);
            float alpha = (denom > 0.0f && isfinite(m_max)) ? fast::exp(m_max - m_new) : 0.0f;
            float p = (score > -INFINITY) ? fast::exp(score - m_new) : 0.0f;
            denom = denom * alpha + p;
            m_max = m_new;
            for (uint e = 0; e < ELEMS; ++e) {
                o_acc[e] = o_acc[e] * alpha + p * float(V_suf[off + e]);
            }
        }
    }

    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    uint out_off = row * d_dim + lane * ELEMS;
    for (uint e = 0; e < ELEMS; ++e) {
        out[out_off + e] = T(o_acc[e] * inv);
    }
"""

_STAGE1_KERNEL = None
_STAGE2_KERNEL = None
_ZERO_F32_1: Optional[mx.array] = None


def _get_stage1_kernel():
    global _STAGE1_KERNEL
    if _STAGE1_KERNEL is None:
        _STAGE1_KERNEL = mx.fast.metal_kernel(
            name="heylook_shared_prefix_sdpa_stage1",
            input_names=["Q", "K", "V", "scale", "params"],
            output_names=["part_o", "part_max", "part_sum"],
            source=_STAGE1_SOURCE,
        )
    return _STAGE1_KERNEL


def _get_stage2_kernel():
    global _STAGE2_KERNEL
    if _STAGE2_KERNEL is None:
        _STAGE2_KERNEL = mx.fast.metal_kernel(
            name="heylook_shared_prefix_sdpa_stage2_cascade",
            input_names=["Q", "K_suf", "V_suf", "part_o", "part_max", "part_sum", "scale", "sinks", "params"],
            output_names=["out"],
            source=_STAGE2_SOURCE,
        )
    return _STAGE2_KERNEL


def _get_zero_f32_1() -> mx.array:
    global _ZERO_F32_1
    if _ZERO_F32_1 is None:
        _ZERO_F32_1 = mx.zeros((1,), dtype=mx.float32)
    return _ZERO_F32_1


def _sanitize_lse(lse: mx.array) -> mx.array:
    return mx.where(lse == mx.inf, -mx.inf, lse)


def _select_launch_params(d: int, r_count: int, l_pre: int, k_is_v: bool) -> tuple[int, int, int]:
    tk = 2 if (d <= 256 or k_is_v) else 1
    if d == 512 and (not k_is_v) and l_pre < 8192:
        n_warps = min(4, r_count)
    else:
        n_warps = min(8, r_count)
    n_warps = max(1, n_warps)
    if l_pre >= 8192:
        n_splits = min(64, max(1, (l_pre + 127) // 128))
    else:
        n_splits = min(32, max(1, (l_pre + 31) // 32))
    return tk, n_warps, n_splits


def _resolve_prefix_buffers(
    k_pre: mx.array,
    v_pre: mx.array,
    k_buf: Optional[mx.array],
    v_buf: Optional[mx.array],
    prefix_start: int,
    hkv: int,
    l_pre: int,
    d: int,
) -> tuple[mx.array, mx.array, int, int]:
    use_buf = (
        k_buf is not None
        and v_buf is not None
        and prefix_start >= 0
        and k_buf.ndim == 4
        and v_buf.ndim == 4
        and int(k_buf.shape[0]) == 1
        and int(v_buf.shape[0]) == 1
        and int(k_buf.shape[1]) == hkv
        and int(v_buf.shape[1]) == hkv
        and int(k_buf.shape[2]) == int(v_buf.shape[2])
        and int(k_buf.shape[3]) == d
        and int(v_buf.shape[3]) == d
        and (prefix_start + l_pre) <= int(k_buf.shape[2])
    )
    if use_buf:
        kb = mx.contiguous(k_buf)
        vb = kb if (v_buf is k_buf) else mx.contiguous(v_buf)
        return kb, vb, int(kb.shape[2]), int(prefix_start)
    kb = mx.contiguous(k_pre)
    vb = kb if (v_pre is k_pre) else mx.contiguous(v_pre)
    return kb, vb, l_pre, 0


def _merge_part_stats_fp32(
    part_o: mx.array,
    part_max: mx.array,
    part_sum: mx.array,
) -> tuple[mx.array, mx.array]:
    """Merge ``[B, Hq, N_SPLITS, D]`` partials and ``[B, Hq, N_SPLITS]`` stats in FP32."""
    valid = (part_sum > 0.0) & mx.isfinite(part_max)
    masked_max = mx.where(valid, part_max, -mx.inf)
    m = mx.max(masked_max, axis=-1, keepdims=True)
    safe_m = mx.where(mx.isfinite(m), m, 0.0)
    w = mx.where(valid, part_sum * mx.exp(masked_max - safe_m), 0.0)
    denom = mx.sum(w, axis=-1, keepdims=True)
    has_mass = denom > 0.0
    norm_w = w / mx.where(has_mass, denom, 1.0)
    o_pre = mx.sum(part_o.astype(mx.float32) * norm_w[..., None], axis=2, keepdims=True)
    o_pre = mx.where(has_mass[..., None], o_pre, 0.0)
    lse_pre = mx.where(
        has_mass,
        safe_m + mx.log(mx.where(has_mass, denom, 1.0)),
        -mx.inf,
    )[..., None]
    return o_pre, _sanitize_lse(lse_pre)


def _shared_prefix_sdpa_lse_fallback(
    queries: mx.array,
    k_pre: mx.array,
    v_pre: mx.array,
    *,
    scale: float,
) -> tuple[mx.array, mx.array]:
    """Exact pure-MLX FP32 reference for ``shared_prefix_sdpa_lse``."""
    b, hq, q_len, d = (int(x) for x in queries.shape)
    hkv = int(k_pre.shape[1])
    l_pre = int(k_pre.shape[2])
    if l_pre == 0:
        return (
            mx.zeros((b, hq, q_len, d), dtype=mx.float32),
            mx.full((b, hq, q_len, 1), -mx.inf, dtype=mx.float32),
        )
    gqa = hq // hkv
    q_f = queries.astype(mx.float32).reshape(b, hkv, gqa, q_len, d) * float(scale)
    k_f = k_pre.astype(mx.float32).reshape(1, hkv, 1, l_pre, d)
    v_f = v_pre.astype(mx.float32).reshape(1, hkv, 1, l_pre, d)
    scores = mx.matmul(q_f, mx.swapaxes(k_f, -1, -2))
    lse = mx.logsumexp(scores, axis=-1, keepdims=True)
    weights = mx.exp(scores - lse)
    out = mx.matmul(weights, v_f)
    return out.reshape(b, hq, q_len, d), _sanitize_lse(lse.reshape(b, hq, q_len, 1))


def shared_prefix_sdpa_lse(
    queries: mx.array,
    k_pre: mx.array,
    v_pre: mx.array,
    *,
    scale: float,
) -> tuple[mx.array, mx.array]:
    """Compute FP32 ``(O_pre, lse_pre)`` over shared ``[1, Hkv, L_pre, D]`` KV."""
    b, hq, q_len, d = (int(x) for x in queries.shape)
    hkv = int(k_pre.shape[1])
    l_pre = int(k_pre.shape[2])
    can_metal = (
        shared_prefix_sdpa_enabled()
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and q_len == 1
        and b >= 1
        and l_pre > 0
        and hkv > 0
        and hq % hkv == 0
        and int(k_pre.shape[0]) == 1
        and int(v_pre.shape[0]) == 1
        and d in _SUPPORTED_HEAD_DIMS
        and queries.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and k_pre.dtype == queries.dtype
        and v_pre.dtype == queries.dtype
    )
    if not can_metal:
        return _shared_prefix_sdpa_lse_fallback(queries, k_pre, v_pre, scale=scale)

    gqa = hq // hkv
    r_count = b * gqa
    q_buf = mx.contiguous(queries)
    k_buf, v_buf, pre_cap, pre_start = _resolve_prefix_buffers(
        k_pre, v_pre, None, None, 0, hkv, l_pre, d
    )
    k_is_v = k_buf is v_buf
    tk, n_warps, n_splits = _select_launch_params(d, r_count, l_pre, k_is_v)
    n_q_tiles = (r_count + n_warps - 1) // n_warps
    scale_arr = mx.array([float(scale)], dtype=mx.float32)
    s1_params = mx.array([b, gqa, hkv, pre_cap, pre_start, l_pre, n_splits], dtype=mx.uint32)

    part_o, part_max, part_sum = _get_stage1_kernel()(
        inputs=[q_buf, k_buf, v_buf, scale_arr, s1_params],
        template=[
            ("T", q_buf.dtype),
            ("HEAD_DIM", d),
            ("N_WARPS", n_warps),
            ("TK", tk),
            ("K_EQ_V", 1 if k_is_v else 0),
        ],
        grid=(n_q_tiles * 32, hkv * n_warps, n_splits),
        threadgroup=(32, n_warps, 1),
        output_shapes=[(b, hq, n_splits, d), (b, hq, n_splits), (b, hq, n_splits)],
        output_dtypes=[q_buf.dtype, mx.float32, mx.float32],
    )
    return _merge_part_stats_fp32(part_o, part_max, part_sum)


def suffix_sdpa_lse(
    queries: mx.array,
    k_suf: Optional[mx.array],
    v_suf: Optional[mx.array],
    *,
    scale: float,
    sinks: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array]:
    """Compute FP32 ``(O_suf, lse_suf)`` on suffix KV with sinks applied ONLY here."""
    b, hq, q_len, d = (int(x) for x in queries.shape)
    l_suf = int(k_suf.shape[2]) if (k_suf is not None and k_suf.ndim == 4) else 0

    sink_col: Optional[mx.array] = None
    if sinks is not None:
        s_f = sinks.astype(mx.float32)
        if s_f.ndim == 1:
            s_f = s_f[None, :, None, None]
        sink_col = mx.broadcast_to(s_f, (b, hq, q_len, 1))

    if l_suf == 0 or k_suf is None or v_suf is None:
        zeros_o = mx.zeros((b, hq, q_len, d), dtype=mx.float32)
        if sink_col is not None:
            return zeros_o, _sanitize_lse(sink_col)
        return zeros_o, mx.full((b, hq, q_len, 1), -mx.inf, dtype=mx.float32)

    hkv = int(k_suf.shape[1])
    gqa = hq // hkv
    q_f = queries.astype(mx.float32).reshape(b, hkv, gqa, q_len, d) * float(scale)
    k_f = k_suf.astype(mx.float32).reshape(b, hkv, 1, l_suf, d)
    v_f = v_suf.astype(mx.float32).reshape(b, hkv, 1, l_suf, d)
    scores = mx.matmul(q_f, mx.swapaxes(k_f, -1, -2)).reshape(b, hq, q_len, l_suf)

    if sink_col is not None:
        scores_ext = mx.concatenate([scores, sink_col], axis=-1)
        lse = mx.logsumexp(scores_ext, axis=-1, keepdims=True)
    else:
        lse = mx.logsumexp(scores, axis=-1, keepdims=True)

    safe_lse = mx.where(mx.isfinite(lse), lse, 0.0)
    weights = mx.where(mx.isfinite(lse), mx.exp(scores - safe_lse), 0.0).reshape(
        b, hkv, gqa, q_len, l_suf
    )
    out = mx.matmul(weights, v_f).reshape(b, hq, q_len, d)
    return out, _sanitize_lse(lse)


def merge_prefix_suffix_lse(
    o_pre: mx.array,
    lse_pre: mx.array,
    o_suf: mx.array,
    lse_suf: mx.array,
    *,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Exact FP32 Cascade LSE merge with ``+inf -> -inf`` and ``m == -inf -> 0`` guards."""
    lp = _sanitize_lse(lse_pre.astype(mx.float32))
    ls = _sanitize_lse(lse_suf.astype(mx.float32))
    m = mx.maximum(lp, ls)
    safe_m = mx.where(mx.isfinite(m), m, 0.0)
    p_w = mx.where(mx.isfinite(lp), mx.exp(lp - safe_m), 0.0)
    s_w = mx.where(mx.isfinite(ls), mx.exp(ls - safe_m), 0.0)
    denom = p_w + s_w
    has_mass = denom > 0.0
    alpha = s_w / mx.where(has_mass, denom, 1.0)
    merged = o_pre.astype(mx.float32) + alpha * (
        o_suf.astype(mx.float32) - o_pre.astype(mx.float32)
    )
    return mx.where(has_mass, merged, 0.0).astype(out_dtype)


def shared_prefix_cascade_attention(
    queries: mx.array,
    shared_k: SharedPrefixKV,
    shared_v: SharedPrefixKV,
    *,
    scale: float,
    sinks: Optional[mx.array] = None,
) -> mx.array:
    """Run zero-copy 2-kernel Metal shared-prefix + suffix cascade attention."""
    b, hq, q_len, d = (int(x) for x in queries.shape)
    k_pre, v_pre = shared_k.prefix, shared_v.prefix
    k_suf, v_suf = shared_k.suffix, shared_v.suffix
    hkv = int(k_pre.shape[1])
    l_pre = int(k_pre.shape[2])
    l_suf = int(k_suf.shape[2]) if (k_suf is not None and k_suf.ndim == 4) else 0

    sinks_ok = (sinks is None) or (sinks.ndim == 1 and int(sinks.shape[0]) == hq)
    suf_dtypes_ok = (l_suf == 0) or (
        k_suf is not None
        and v_suf is not None
        and k_suf.dtype == queries.dtype
        and v_suf.dtype == queries.dtype
        and int(k_suf.shape[0]) == b
        and int(v_suf.shape[0]) == b
        and int(k_suf.shape[1]) == hkv
        and int(v_suf.shape[1]) == hkv
        and int(k_suf.shape[3]) == d
        and int(v_suf.shape[3]) == d
    )
    can_metal = (
        shared_prefix_sdpa_enabled()
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and q_len == 1
        and b >= 1
        and l_pre > 0
        and l_suf <= _STAGE2_MAX_SUFFIX_LEN
        and hkv > 0
        and hq % hkv == 0
        and int(k_pre.shape[0]) == 1
        and int(v_pre.shape[0]) == 1
        and d in _SUPPORTED_HEAD_DIMS
        and queries.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and k_pre.dtype == queries.dtype
        and v_pre.dtype == queries.dtype
        and suf_dtypes_ok
        and sinks_ok
    )
    if not can_metal:
        o_pre, lse_pre = shared_prefix_sdpa_lse(queries, k_pre, v_pre, scale=scale)
        o_suf, lse_suf = suffix_sdpa_lse(queries, k_suf, v_suf, scale=scale, sinks=sinks)
        return merge_prefix_suffix_lse(
            o_pre, lse_pre, o_suf, lse_suf, out_dtype=queries.dtype
        )

    gqa = hq // hkv
    r_count = b * gqa
    q_buf = mx.contiguous(queries)
    k_buf, v_buf, pre_cap, pre_start = _resolve_prefix_buffers(
        k_pre,
        v_pre,
        shared_k.prefix_buf,
        shared_v.prefix_buf,
        shared_k.prefix_start if shared_k.prefix_start == shared_v.prefix_start else -1,
        hkv,
        l_pre,
        d,
    )
    k_is_v = k_buf is v_buf
    tk, n_warps, n_splits = _select_launch_params(d, r_count, l_pre, k_is_v)
    n_q_tiles = (r_count + n_warps - 1) // n_warps
    scale_arr = mx.array([float(scale)], dtype=mx.float32)
    s1_params = mx.array([b, gqa, hkv, pre_cap, pre_start, l_pre, n_splits], dtype=mx.uint32)

    part_o, part_max, part_sum = _get_stage1_kernel()(
        inputs=[q_buf, k_buf, v_buf, scale_arr, s1_params],
        template=[
            ("T", q_buf.dtype),
            ("HEAD_DIM", d),
            ("N_WARPS", n_warps),
            ("TK", tk),
            ("K_EQ_V", 1 if k_is_v else 0),
        ],
        grid=(n_q_tiles * 32, hkv * n_warps, n_splits),
        threadgroup=(32, n_warps, 1),
        output_shapes=[(b, hq, n_splits, d), (b, hq, n_splits), (b, hq, n_splits)],
        output_dtypes=[q_buf.dtype, mx.float32, mx.float32],
    )

    if l_suf > 0 and k_suf is not None and v_suf is not None:
        ks_buf_cand = shared_k.suffix_buf
        vs_buf_cand = shared_v.suffix_buf
        use_suf_buf = (
            ks_buf_cand is not None
            and vs_buf_cand is not None
            and ks_buf_cand.ndim == 4
            and vs_buf_cand.ndim == 4
            and int(ks_buf_cand.shape[0]) == b
            and int(vs_buf_cand.shape[0]) == b
            and int(ks_buf_cand.shape[1]) == hkv
            and int(vs_buf_cand.shape[1]) == hkv
            and int(ks_buf_cand.shape[2]) == int(vs_buf_cand.shape[2])
            and int(ks_buf_cand.shape[3]) == d
            and int(vs_buf_cand.shape[3]) == d
            and l_suf <= int(ks_buf_cand.shape[2])
        )
        if use_suf_buf:
            ks_arg = mx.contiguous(ks_buf_cand)
            vs_arg = ks_arg if (vs_buf_cand is ks_buf_cand) else mx.contiguous(vs_buf_cand)
            suf_cap = int(ks_arg.shape[2])
        else:
            ks_arg = mx.contiguous(k_suf)
            vs_arg = ks_arg if (v_suf is k_suf) else mx.contiguous(v_suf)
            suf_cap = l_suf
    else:
        ks_arg = k_buf
        vs_arg = v_buf
        suf_cap = 1

    sinks_arg = (
        mx.contiguous(sinks.astype(mx.float32))
        if sinks is not None
        else _get_zero_f32_1()
    )
    s2_params = mx.array([hq, hkv, n_splits, suf_cap, l_suf], dtype=mx.uint32)
    (out,) = _get_stage2_kernel()(
        inputs=[q_buf, ks_arg, vs_arg, part_o, part_max, part_sum, scale_arr, sinks_arg, s2_params],
        template=[
            ("T", q_buf.dtype),
            ("HEAD_DIM", d),
            ("HAS_SINKS", 1 if sinks is not None else 0),
        ],
        grid=(hq * 32, b, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, hq, 1, d)],
        output_dtypes=[q_buf.dtype],
    )
    return out


__all__ = [
    "ENV_SHARED_PREFIX_SDPA",
    "SharedPrefixKV",
    "merge_prefix_suffix_lse",
    "shared_prefix_cascade_attention",
    "shared_prefix_sdpa_enabled",
    "shared_prefix_sdpa_lse",
    "suffix_sdpa_lse",
]
