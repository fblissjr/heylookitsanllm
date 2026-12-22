# src/heylook_llm/providers/common/fast_sampling.py
"""Fast Metal top-k, exact top-512 nucleus support, compile-free filters, and per-request RNG.

Self-contained MLX sampling primitives ported and adapted from:
- ``omlx/utils/sampling.py`` (2-stage chunked Metal top-k + fused logsumexp, Apache-2.0)
- ``omlx/patches/mlx_lm_mtp/batch_generator.py`` (exactness-checked top-512 nucleus support)
- ``vllm-metal`` ``sampling_filter.metal`` & ``sampling_batch.py`` (in-register temp-first
  logit scaling on load, zero-sort log-space min_p, stateless blake2b ``mx.random.key``)

Every primitive preserves Heylook's temperature-first semantics: temperature scales raw
logits BEFORE ``top_p`` / ``min_p`` / ``top_k`` truncation.

Environment off-switch:
- ``HEYLOOK_FAST_TOPK=off`` (or ``0``/``false``/``no``) disables the custom 2-stage
  Metal top-k kernel so ``scripts/perf_ab.py --arm-env`` can benchmark it against the
  pure-MLX fallback.
"""
from __future__ import annotations

import hashlib
import os
from typing import Any, Optional

import mlx.core as mx

_TOP_K_CHUNK = 128
_TOPK_METAL_MIN_VOCAB = 256
_TOPK_METAL_MAX_VOCAB = 262144
_TOPK_METAL_MAX_K = 64

NUCLEUS_CANDIDATES = 512

_OFF_VALUES = frozenset({"0", "off", "false", "no"})

# 2-stage chunked Metal top-k + fused logsumexp with optional in-register inv_temp scaling.
# The k largest entries of a row must lie in the k chunks with the largest maxima,
# so ranking ceil(V / 128) chunk maxima and then k * 128 candidates is exact without
# sorting or allocating a vocab-wide float32 buffer.
_TOPK_STAGE1_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    uint blk = threadgroup_position_in_grid.x * 8u + sg;
    uint row = threadgroup_position_in_grid.y;
    uint n_blk = (uint(V) + 127u) >> 7;
    if (blk >= n_blk) return;

    uint base = row * uint(V) + blk * 128u;
    uint rem = uint(V) - blk * 128u;
    uint lim = rem < 128u ? rem : 128u;
    float inv_t = (SCALE_LOGITS != 0) ? inv_temp[row] : 1.0f;

    float r0 = (lane < lim) ? float(logits[base + lane]) : -INFINITY;
    float r1 = (lane + 32u < lim) ? float(logits[base + lane + 32u]) : -INFINITY;
    float r2 = (lane + 64u < lim) ? float(logits[base + lane + 64u]) : -INFINITY;
    float r3 = (lane + 96u < lim) ? float(logits[base + lane + 96u]) : -INFINITY;

    float v0 = (SCALE_LOGITS != 0 && r0 > -INFINITY) ? (r0 * inv_t) : r0;
    float v1 = (SCALE_LOGITS != 0 && r1 > -INFINITY) ? (r1 * inv_t) : r1;
    float v2 = (SCALE_LOGITS != 0 && r2 > -INFINITY) ? (r2 * inv_t) : r2;
    float v3 = (SCALE_LOGITS != 0 && r3 > -INFINITY) ? (r3 * inv_t) : r3;

    float bm = simd_max(max(max(v0, v1), max(v2, v3)));

    float bs = 0.0f;
    if (COMPUTE_LSE != 0) {
        float s = 0.0f;
        if (bm > -INFINITY) {
            if (v0 > -INFINITY) s += exp(v0 - bm);
            if (v1 > -INFINITY) s += exp(v1 - bm);
            if (v2 > -INFINITY) s += exp(v2 - bm);
            if (v3 > -INFINITY) s += exp(v3 - bm);
        }
        bs = simd_sum(s);
    }

    if (lane == 0u) {
        uint out_idx = row * n_blk + blk;
        bmax[out_idx] = bm;
        if (COMPUTE_LSE != 0) {
            blse[out_idx] = (bm > -INFINITY && bs > 0.0f) ? (bm + log(bs)) : -INFINITY;
        }
    }
"""

_TOPK_STAGE2_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    uint row = threadgroup_position_in_grid.y;
    uint n_blk = (uint(V) + 127u) >> 7;
    uint row_blk_base = row * n_blk;
    float inv_t = (SCALE_LOGITS != 0) ? inv_temp[row] : 1.0f;

    threadgroup float tg_val[2][8];
    threadgroup int tg_idx[2][8];
    threadgroup float tg_sum[8];
    threadgroup int sel_blks[64];

    float log_z = 0.0f;
    int n_sel = min(K, int(n_blk));

    {
        float bm_reg[8];
        int bi_reg[8];
        float local_lse_max = -INFINITY;
        float local_lse_sum = 0.0f;
        float best_bm = -INFINITY;
        int best_bi = -1;
        int best_slot = -1;

        for (int i = 0; i < 8; ++i) {
            uint b = tid + uint(i) * 256u;
            if (b < n_blk) {
                float m = bmax[row_blk_base + b];
                bm_reg[i] = m;
                bi_reg[i] = int(b);
                if (best_bi < 0 || m > best_bm || (m == best_bm && int(b) < best_bi)) {
                    best_bm = m;
                    best_bi = int(b);
                    best_slot = i;
                }
                if (NORMALIZE != 0) {
                    float l = blse[row_blk_base + b];
                    if (l > -INFINITY) {
                        if (local_lse_max == -INFINITY) {
                            local_lse_max = l;
                            local_lse_sum = 1.0f;
                        } else if (l > local_lse_max) {
                            local_lse_sum = local_lse_sum * exp(local_lse_max - l) + 1.0f;
                            local_lse_max = l;
                        } else {
                            local_lse_sum += exp(l - local_lse_max);
                        }
                    }
                }
            } else {
                bm_reg[i] = -INFINITY;
                bi_reg[i] = -1;
            }
        }

        if (NORMALIZE != 0) {
            float sg_m = simd_max(local_lse_max);
            float adj = (local_lse_max > -INFINITY && sg_m > -INFINITY)
                            ? local_lse_sum * exp(local_lse_max - sg_m)
                            : 0.0f;
            float sg_s = simd_sum(adj);
            if (lane == 0u) {
                tg_val[0][sg] = sg_m;
                tg_sum[sg] = sg_s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gm = tg_val[0][0];
            for (int w = 1; w < 8; ++w) gm = max(gm, tg_val[0][w]);
            float gs = 0.0f;
            if (gm > -INFINITY) {
                for (int w = 0; w < 8; ++w) {
                    if (tg_val[0][w] > -INFINITY) gs += tg_sum[w] * exp(tg_val[0][w] - gm);
                }
            }
            log_z = (gm > -INFINITY && gs > 0.0f) ? (gm + log(gs)) : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int r = 0; r < n_sel; ++r) {
            int buf = r & 1;
            float sm = simd_max(best_bm);
            int cand_i = (best_bi >= 0 && best_bm == sm) ? best_bi : 0x7fffffff;
            int si = simd_min(cand_i);
            if (lane == 0u) {
                tg_val[buf][sg] = sm;
                tg_idx[buf][sg] = si;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gm = tg_val[buf][0];
            int gi = tg_idx[buf][0];
            for (int w = 1; w < 8; ++w) {
                if (tg_idx[buf][w] < 0x7fffffff &&
                    (gi == 0x7fffffff || tg_val[buf][w] > gm ||
                     (tg_val[buf][w] == gm && tg_idx[buf][w] < gi))) {
                    gm = tg_val[buf][w];
                    gi = tg_idx[buf][w];
                }
            }
            if (tid == 0u) sel_blks[r] = gi;
            if (best_bi == gi && best_slot >= 0) {
                bm_reg[best_slot] = -INFINITY;
                bi_reg[best_slot] = -1;
                best_bm = -INFINITY;
                best_bi = -1;
                best_slot = -1;
                for (int i = 0; i < 8; ++i) {
                    if (bi_reg[i] >= 0 &&
                        (best_bi < 0 || bm_reg[i] > best_bm ||
                         (bm_reg[i] == best_bm && bi_reg[i] < best_bi))) {
                        best_bm = bm_reg[i];
                        best_bi = bi_reg[i];
                        best_slot = i;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        constexpr int MAX_IT = (K + 1) >> 1;
        float ev_reg[MAX_IT];
        int ei_reg[MAX_IT];
        float best_ev = -INFINITY;
        int best_ei = -1;
        int best_eslot = -1;
        uint half_id = tid >> 7;
        uint in_blk = tid & 127u;
        uint row_base = row * uint(V);

        for (int it = 0; it < MAX_IT; ++it) {
            int sel_pos = it * 2 + int(half_id);
            if (sel_pos < n_sel) {
                int blk = sel_blks[sel_pos];
                uint col = uint(blk) * 128u + in_blk;
                if (col < uint(V)) {
                    float raw = float(logits[row_base + col]);
                    float val = (SCALE_LOGITS != 0 && raw > -INFINITY) ? (raw * inv_t) : raw;
                    ev_reg[it] = val;
                    ei_reg[it] = int(col);
                    if (best_ei < 0 || val > best_ev ||
                        (val == best_ev && int(col) < best_ei)) {
                        best_ev = val;
                        best_ei = int(col);
                        best_eslot = it;
                    }
                } else {
                    ev_reg[it] = -INFINITY;
                    ei_reg[it] = -1;
                }
            } else {
                ev_reg[it] = -INFINITY;
                ei_reg[it] = -1;
            }
        }

        for (int r = 0; r < K; ++r) {
            int buf = r & 1;
            float sm = simd_max(best_ev);
            int cand_i = (best_ei >= 0 && best_ev == sm) ? best_ei : 0x7fffffff;
            int si = simd_min(cand_i);
            if (lane == 0u) {
                tg_val[buf][sg] = sm;
                tg_idx[buf][sg] = si;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gm = tg_val[buf][0];
            int gi = tg_idx[buf][0];
            for (int w = 1; w < 8; ++w) {
                if (tg_idx[buf][w] < 0x7fffffff &&
                    (gi == 0x7fffffff || tg_val[buf][w] > gm ||
                     (tg_val[buf][w] == gm && tg_idx[buf][w] < gi))) {
                    gm = tg_val[buf][w];
                    gi = tg_idx[buf][w];
                }
            }
            if (tid == 0u) {
                out_ids[row * uint(K) + uint(r)] = gi;
                out_vals[row * uint(K) + uint(r)] = (gm > -INFINITY) ? (gm - log_z) : -INFINITY;
            }
            if (best_ei == gi && best_eslot >= 0) {
                ev_reg[best_eslot] = -INFINITY;
                ei_reg[best_eslot] = -1;
                best_ev = -INFINITY;
                best_ei = -1;
                best_eslot = -1;
                for (int it = 0; it < MAX_IT; ++it) {
                    if (ei_reg[it] >= 0 &&
                        (best_ei < 0 || ev_reg[it] > best_ev ||
                         (ev_reg[it] == best_ev && ei_reg[it] < best_ei))) {
                        best_ev = ev_reg[it];
                        best_ei = ei_reg[it];
                        best_eslot = it;
                    }
                }
            }
        }
    }
"""

_TOPK_STAGE1_KERNEL = None
_TOPK_STAGE2_KERNEL = None
_METAL_TOPK_LAUNCHES = 0


def fast_topk_enabled() -> bool:
    """Whether the custom 2-stage Metal top-k kernel is enabled (env off-switch)."""
    val = os.environ.get("HEYLOOK_FAST_TOPK", "1").strip().lower()
    return val not in _OFF_VALUES


def metal_topk_launch_count() -> int:
    """Total invocations of the 2-stage Metal top-k kernel in this process."""
    return _METAL_TOPK_LAUNCHES


def reset_metal_topk_launch_count() -> None:
    """Reset the Metal top-k launch counter (for unit tests)."""
    global _METAL_TOPK_LAUNCHES
    _METAL_TOPK_LAUNCHES = 0


def _get_topk_kernels():
    global _TOPK_STAGE1_KERNEL, _TOPK_STAGE2_KERNEL
    if _TOPK_STAGE1_KERNEL is None:
        _TOPK_STAGE1_KERNEL = mx.fast.metal_kernel(
            name="heylook_topk_block_max_lse",
            input_names=["logits", "inv_temp"],
            output_names=["bmax", "blse"],
            source=_TOPK_STAGE1_SOURCE,
        )
        _TOPK_STAGE2_KERNEL = mx.fast.metal_kernel(
            name="heylook_topk_merge_sorted",
            input_names=["logits", "inv_temp", "bmax", "blse"],
            output_names=["out_ids", "out_vals"],
            source=_TOPK_STAGE2_SOURCE,
        )
    return _TOPK_STAGE1_KERNEL, _TOPK_STAGE2_KERNEL


def _can_use_metal_topk(values: mx.array, k: int) -> bool:
    if not fast_topk_enabled():
        return False
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    vocab = int(values.shape[-1])
    return (
        1 <= k <= _TOPK_METAL_MAX_K
        and _TOPK_METAL_MIN_VOCAB <= vocab <= _TOPK_METAL_MAX_VOCAB
        and values.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and values.size > 0
    )


def _chunked_top_k(values: mx.array, k: int, chunk: int) -> mx.array:
    vocab = int(values.shape[-1])
    lead = values.shape[:-1]
    blocks = values.reshape(-1, vocab // chunk, chunk)
    best = mx.argpartition(-blocks.max(axis=-1), kth=k - 1, axis=-1)[:, :k]
    cand = mx.take_along_axis(blocks, best[:, :, None], axis=1)
    pick = mx.argpartition(-cand.reshape(-1, k * chunk), kth=k - 1, axis=-1)[:, :k]
    picked = mx.take_along_axis(best, pick // chunk, axis=-1)
    return (picked * chunk + pick % chunk).reshape(*lead, k)


def _normalize_inv_temp(inv_temp: float | mx.array, rows: int) -> tuple[mx.array, int]:
    """Return ``((rows,) float32 inv_temp, scale_flag)`` for Metal top-k."""
    if isinstance(inv_temp, mx.array):
        arr = inv_temp.astype(mx.float32).reshape(-1)
        if int(arr.size) == 1:
            arr = mx.broadcast_to(arr, (rows,))
        elif int(arr.size) != rows:
            raise ValueError(f"inv_temp length {int(arr.size)} does not match rows {rows}")
        return mx.contiguous(arr), 1
    scalar = float(inv_temp)
    scale_flag = 1 if scalar != 1.0 else 0
    return mx.full((rows,), scalar, dtype=mx.float32), scale_flag


def fused_topk_logprobs(
    values: mx.array,
    k: int,
    *,
    normalize: bool = True,
    inv_temp: float | mx.array = 1.0,
) -> tuple[mx.array, mx.array]:
    """Return descending top-``k`` ``(ids, vals)`` in float32 (temperature-first).

    Accepts scalar ``inv_temp`` or per-row ``mx.array`` of length ``rows``.
    When ``inv_temp != 1.0``, multiplies logits by ``inv_temp[row]`` on load
    without allocating a vocab-wide float32 buffer. When ``normalize`` is True,
    ``vals`` are exact full-vocab float32 log-probabilities (``val - logsumexp(scaled)``).
    """
    global _METAL_TOPK_LAUNCHES
    is_arr_temp = isinstance(inv_temp, mx.array)
    scale_flag = 1 if (is_arr_temp or float(inv_temp) != 1.0) else 0

    if _can_use_metal_topk(values, k):
        lead = values.shape[:-1]
        vocab = int(values.shape[-1])
        rows = int(values.size // vocab)
        flat = values.reshape(rows, vocab)
        n_blk = (vocab + _TOP_K_CHUNK - 1) // _TOP_K_CHUNK
        n_tg_x = (n_blk + 7) // 8
        inv_temp_arr, scale_flag = _normalize_inv_temp(inv_temp, rows)
        k1, k2 = _get_topk_kernels()
        norm_flag = 1 if normalize else 0
        bmax, blse = k1(
            inputs=[flat, inv_temp_arr],
            template=[
                ("V", vocab),
                ("COMPUTE_LSE", norm_flag),
                ("SCALE_LOGITS", scale_flag),
            ],
            grid=(n_tg_x * 256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, n_blk), (rows, n_blk)],
            output_dtypes=[mx.float32, mx.float32],
        )
        out_ids, out_vals = k2(
            inputs=[flat, inv_temp_arr, bmax, blse],
            template=[
                ("V", vocab),
                ("K", k),
                ("NORMALIZE", norm_flag),
                ("SCALE_LOGITS", scale_flag),
            ],
            grid=(256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, k), (rows, k)],
            output_dtypes=[mx.int32, mx.float32],
        )
        _METAL_TOPK_LAUNCHES += 1
        return out_ids.reshape(*lead, k), out_vals.reshape(*lead, k)

    scaled = values.astype(mx.float32)
    if is_arr_temp:
        lead = values.shape[:-1]
        t_arr = inv_temp.astype(mx.float32).reshape(*lead, 1)
        scaled = mx.where(scaled > -mx.inf, scaled * t_arr, scaled)
    elif float(inv_temp) != 1.0:
        scaled = mx.where(scaled > -mx.inf, scaled * float(inv_temp), scaled)
    source = (
        scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
        if normalize
        else scaled
    )
    vocab = int(source.shape[-1])
    if k <= 64 and vocab % _TOP_K_CHUNK == 0 and vocab >= 64 * _TOP_K_CHUNK:
        idx = _chunked_top_k(source, k, _TOP_K_CHUNK).astype(mx.int32)
    else:
        idx = mx.argpartition(-source, kth=k - 1, axis=-1)[..., :k].astype(mx.int32)
    vals = mx.take_along_axis(source, idx, axis=-1).astype(mx.float32)
    order = mx.argsort(-vals, axis=-1)
    return (
        mx.take_along_axis(idx, order, axis=-1),
        mx.take_along_axis(vals, order, axis=-1),
    )


def fast_top_k_indices(logits: mx.array, k: int) -> mx.array:
    """Return ``int32`` indices of the ``k`` largest entries along the last axis.

    Uses the 2-stage Metal top-k kernel when eligible (``1 <= k <= 64``,
    ``256 <= V <= 262144``), avoiding full-vocab ``mx.argpartition`` in
    callers like DFlash2's ``CandidateSelector``.
    """
    vocab = int(logits.shape[-1])
    if k >= vocab:
        return mx.broadcast_to(
            mx.arange(vocab, dtype=mx.int32), logits.shape
        )
    if _can_use_metal_topk(logits, k):
        return fused_topk_logprobs(logits, k, normalize=False, inv_temp=1.0)[0]
    if k <= 64 and vocab % _TOP_K_CHUNK == 0 and vocab >= 64 * _TOP_K_CHUNK:
        return _chunked_top_k(logits, k, _TOP_K_CHUNK).astype(mx.int32)
    return mx.argpartition(-logits, kth=k - 1, axis=-1)[..., :k].astype(mx.int32)


def top_k_indices_wide(values: mx.array, k: int) -> mx.array:
    """Top-``k`` indices for wider ``k`` (e.g. 512) using 64-wide chunks when divisible."""
    vocab = int(values.shape[-1])
    if vocab % 64 != 0 or vocab // 64 <= k:
        return mx.argpartition(-values, kth=k - 1, axis=-1)[..., :k].astype(mx.int32)
    return _chunked_top_k(values, k, 64).astype(mx.int32)


def apply_min_p_logspace(scaled_logits: mx.array, min_p: float) -> mx.array:
    """Zero-sort, compile-free log-space ``min_p`` mask (exact for ``min_tokens_to_keep=1``).

    Because ``0 < min_p <= 1`` implies ``log(min_p) <= 0``, the argmax token always
    satisfies ``logit >= max(row) + log(min_p)`` without sorting or softmax.
    """
    scaled = scaled_logits.astype(mx.float32)
    if min_p <= 0.0:
        return scaled
    max_val = mx.max(scaled, axis=-1, keepdims=True)
    threshold = max_val + mx.log(mx.array(float(min_p), dtype=mx.float32))
    return mx.where(scaled < threshold, -mx.inf, scaled)


def apply_top_p_dense(logprobs: mx.array, top_p: float) -> mx.array:
    """Compile-free dense nucleus truncation matching ``_sparse_top_k`` tie semantics.

    Expects ``logprobs`` to be normalized over the vocabulary (temp-scaled first).
    """
    lp = logprobs.astype(mx.float32)
    probs = mx.exp(lp)
    sorted_indices = mx.argsort(lp, axis=-1)
    sorted_probs = mx.take_along_axis(probs, sorted_indices, axis=-1)
    mass_above = mx.cumsum(sorted_probs, axis=-1, reverse=True, inclusive=False)
    num_dropped = (mass_above >= top_p).sum(axis=-1, keepdims=True)
    sorted_lp = mx.take_along_axis(lp, sorted_indices, axis=-1)
    threshold = mx.take_along_axis(sorted_lp, num_dropped, axis=-1)
    return mx.where(lp < threshold, -mx.inf, lp)


def nucleus_support_eligible(
    vocab: int,
    *,
    top_k: int,
    top_p: float,
    candidates: int = NUCLEUS_CANDIDATES,
) -> bool:
    """Whether top-512 sparse nucleus support applies (``top_k == 0, 0 < top_p < 1``)."""
    return int(vocab) > 2 * int(candidates) and int(top_k) == 0 and 0.0 < float(top_p) < 1.0


def apply_top_n_sigma(
    logits: mx.array,
    n_sigma: float | mx.array,
) -> mx.array:
    """Shift- and scale-invariant logit-space Top-NSigma filter (arXiv:2411.07641).

    Masks finite entries strictly below ``max(finite) - n_sigma * std(finite)``
    to ``-inf`` using a shifted two-pass float32 variance to avoid cancellation.
    Disabled per row when ``n_sigma <= 0.0`` or when fewer than 2 finite logits
    exist.
    """
    is_arr = isinstance(n_sigma, mx.array)
    if not is_arr and float(n_sigma) <= 0.0:
        return logits
    z = logits.astype(mx.float32)
    finite = mx.isfinite(z)
    cnt = mx.sum(finite.astype(mx.float32), axis=-1, keepdims=True)
    row_max = mx.max(mx.where(finite, z, -mx.inf), axis=-1, keepdims=True)
    safe_max = mx.where(cnt > 0.0, row_max, 0.0)
    shifted = mx.where(finite, z - safe_max, 0.0)
    safe_cnt = mx.maximum(cnt, 1.0)
    mean = mx.sum(shifted, axis=-1, keepdims=True) / safe_cnt
    diff = mx.where(finite, shifted - mean, 0.0)
    var = mx.sum(diff * diff, axis=-1, keepdims=True) / safe_cnt
    std = mx.sqrt(mx.maximum(var, 0.0))
    n_val = n_sigma.astype(mx.float32) if is_arr else mx.array(float(n_sigma), dtype=mx.float32)
    if is_arr and n_val.ndim == 1 and z.ndim == 2 and int(n_val.shape[0]) == int(z.shape[0]):
        n_val = n_val[:, None]
    cutoff = safe_max - n_val * std
    active = (cnt > 1.0) & (n_val > 0.0)
    keep = (~active) | (z >= cutoff)
    return mx.where(keep, z, -mx.inf)


def _normalize_logprobs_safe(log_probs: mx.array) -> mx.array:
    """Normalize log-probabilities along axis -1 without NaN on all-``-inf`` rows."""
    lse = mx.logsumexp(log_probs, axis=-1, keepdims=True)
    has_finite = mx.isfinite(lse)
    safe_lse = mx.where(has_finite, lse, 0.0)
    return mx.where(mx.isfinite(log_probs) & has_finite, log_probs - safe_lse, -mx.inf)


def apply_ss_xtc_logprobs(
    log_probs: mx.array,
    token_ids: mx.array | None,
    *,
    xtc_prob: float | mx.array,
    xtc_threshold: float | mx.array = 0.10,
    protected_mask: mx.array | None = None,
    reply_row_mask: mx.array | None = None,
) -> mx.array:
    """Deterministic expectation-averaged XTC (ExLlamaV3 ``SS_XTC``) in log-space.

    Normalizes the surviving truncated support before evaluating ``probs >= t``,
    protects control/newline tokens before selecting the least-likely qualifying
    token to retain, applies the division-free scale factor
    ``(1 - p)(1 - m) / max(1 - m(1 - p), 1e-30)``, and renormalizes so output
    log-probabilities remain exact for lossless Leviathan/block verification.
    """
    is_arr_p = isinstance(xtc_prob, mx.array)
    is_arr_t = isinstance(xtc_threshold, mx.array)
    if not is_arr_p and float(xtc_prob) <= 0.0:
        return log_probs
    if not is_arr_t and float(xtc_threshold) > 0.5:
        return log_probs

    base_lp = _normalize_logprobs_safe(log_probs.astype(mx.float32))
    probs = mx.exp(base_lp)
    prot: mx.array | None = None
    if protected_mask is not None:
        if token_ids is not None:
            prot = mx.take(protected_mask, token_ids, axis=0).astype(mx.bool_)
        elif int(protected_mask.shape[0]) == int(base_lp.shape[-1]):
            prot = mx.reshape(protected_mask, (1,) * (base_lp.ndim - 1) + (-1,)).astype(mx.bool_)

    p_val = xtc_prob.astype(mx.float32) if is_arr_p else mx.array(float(xtc_prob), dtype=mx.float32)
    t_val = (
        xtc_threshold.astype(mx.float32)
        if is_arr_t
        else mx.array(float(xtc_threshold), dtype=mx.float32)
    )
    if is_arr_p and p_val.ndim == 1 and base_lp.ndim == 2 and int(p_val.shape[0]) == int(base_lp.shape[0]):
        p_val = p_val[:, None]
    if is_arr_t and t_val.ndim == 1 and base_lp.ndim == 2 and int(t_val.shape[0]) == int(base_lp.shape[0]):
        t_val = t_val[:, None]
    active = (p_val > 0.0) & (t_val <= 0.5)
    if reply_row_mask is not None:
        rmask = reply_row_mask.astype(mx.bool_)
        if rmask.ndim == 1 and base_lp.ndim == 2:
            rmask = rmask[:, None]
        active = active & rmask

    qualifies = active & (probs >= t_val)
    if prot is not None:
        qualifies = qualifies & (~prot)
    min_qual = mx.min(mx.where(qualifies, probs, mx.inf), axis=-1, keepdims=True)
    is_min_tie = qualifies & (probs == min_qual)
    tie_count = mx.sum(is_min_tie.astype(mx.int32), axis=-1, keepdims=True)
    keep_one = is_min_tie & (mx.cumsum(is_min_tie.astype(mx.int32), axis=-1) == tie_count)
    excluded = qualifies & (~keep_one)

    m = mx.sum(mx.where(excluded, probs, 0.0), axis=-1, keepdims=True)
    one_minus_p = 1.0 - p_val
    scale = (one_minus_p * (1.0 - m)) / mx.maximum(1.0 - m * one_minus_p, 1e-30)
    log_scale = mx.where(scale > 0.0, mx.log(mx.maximum(scale, 1e-38)), -mx.inf)
    adjusted = mx.where(excluded, base_lp + log_scale, base_lp)
    return _normalize_logprobs_safe(adjusted)


_XTC_PROTECTED_MASK_CACHE: dict[tuple[int, int, int], mx.array] = {}
_NEWLINE_MARKERS = ("\n", "\r", "Ċ", "<0x0A>", "<0x0D>")


def build_xtc_protected_mask(
    processor: Any,
    model: Any,
    vocab_size: int,
) -> mx.array:
    """Build and cache a 1-D ``(vocab_size,)`` bool mask of control & newline tokens."""
    from . import layer_cd as _layer_cd

    tokenizer = getattr(processor, "tokenizer", processor)
    lm = getattr(model, "language_model", model)
    key = (id(tokenizer), id(lm), int(vocab_size))
    cached = _XTC_PROTECTED_MASK_CACHE.get(key)
    if cached is not None:
        return cached

    protected = {
        int(tid)
        for tid in _layer_cd.collect_control_token_ids(processor, lm)
        if 0 <= int(tid) < vocab_size
    }
    if tokenizer is not None:
        get_vocab = getattr(tokenizer, "get_vocab", None)
        if callable(get_vocab):
            try:
                vocab = get_vocab()
            except Exception:
                vocab = {}
            if isinstance(vocab, dict):
                for piece, tid in vocab.items():
                    if not isinstance(tid, int) or isinstance(tid, bool):
                        continue
                    if 0 <= tid < vocab_size and isinstance(piece, str):
                        if any(marker in piece for marker in _NEWLINE_MARKERS):
                            protected.add(tid)
        encode = getattr(tokenizer, "encode", None)
        if callable(encode):
            for text in ("\n", "\r\n", "\n\n"):
                try:
                    ids = encode(text, add_special_tokens=False)
                except Exception:
                    ids = []
                for tid in ids or ():
                    if isinstance(tid, int) and not isinstance(tid, bool) and 0 <= tid < vocab_size:
                        protected.add(tid)

    flags = [False] * int(vocab_size)
    for tid in protected:
        flags[tid] = True
    mask = mx.array(flags, dtype=mx.bool_)
    mx.eval(mask)
    if len(_XTC_PROTECTED_MASK_CACHE) >= 16:
        _XTC_PROTECTED_MASK_CACHE.pop(next(iter(_XTC_PROTECTED_MASK_CACHE)))
    _XTC_PROTECTED_MASK_CACHE[key] = mask
    return mask


def nucleus_support(
    logits_or_lp: mx.array,
    *,
    top_p: float,
    inv_temp: float | mx.array = 1.0,
    min_p_log: Optional[mx.array] = None,
    xtc_prob: float | mx.array = 0.0,
    xtc_threshold: float | mx.array = 0.10,
    protected_mask: Optional[mx.array] = None,
    reply_row_mask: Optional[mx.array] = None,
    candidates: int = NUCLEUS_CANDIDATES,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Compute temp-first top-``p`` (+ optional ``min_p`` / ``SS_XTC``) on top ``candidates``.

    Returns ``(ids, probs, masked_lp, exact)`` where ``exact`` is a boolean scalar
    ``mx.array`` that is True iff every row's nucleus lies strictly inside its top
    ``candidates`` tokens (``lp[..., -1:] < cutoff``). When ``exact`` is False on a
    flat-tail row, callers fall back to dense truncation for exactness.
    """
    scaled = logits_or_lp.astype(mx.float32)
    if isinstance(inv_temp, mx.array):
        lead = logits_or_lp.shape[:-1]
        t_arr = inv_temp.astype(mx.float32).reshape(*lead, 1)
        scaled = mx.where(scaled > -mx.inf, scaled * t_arr, scaled)
    elif float(inv_temp) != 1.0:
        scaled = mx.where(scaled > -mx.inf, scaled * float(inv_temp), scaled)
    log_z = mx.logsumexp(scaled, axis=-1, keepdims=True)
    ids = top_k_indices_wide(scaled, candidates)
    vals = mx.take_along_axis(scaled, ids, axis=-1)
    order = mx.argsort(-vals, axis=-1)
    vals = mx.take_along_axis(vals, order, axis=-1)
    ids = mx.take_along_axis(ids, order, axis=-1)

    lp = vals - log_z
    probs = mx.exp(lp)
    mass_above = mx.cumsum(probs, axis=-1, inclusive=False)
    num_kept = (mass_above < top_p).sum(axis=-1, keepdims=True).astype(mx.int32)
    cutoff = mx.take_along_axis(lp, mx.maximum(num_kept - 1, 0), axis=-1)
    exact = mx.all(lp[..., -1:] < cutoff)

    kept = mx.where(lp < cutoff, -mx.inf, lp)
    if min_p_log is not None:
        max_lp = kept[..., :1]
        kept = mx.where(kept < max_lp + min_p_log, -mx.inf, kept)
    if isinstance(xtc_prob, mx.array) or float(xtc_prob) > 0.0:
        kept = apply_ss_xtc_logprobs(
            kept,
            ids,
            xtc_prob=xtc_prob,
            xtc_threshold=xtc_threshold,
            protected_mask=protected_mask,
            reply_row_mask=reply_row_mask,
        )
    renorm_probs = mx.softmax(kept, axis=-1)
    return ids.astype(mx.int32), renorm_probs, kept, exact


def native_sampling_key(seed: int, step: int, *, domain: str = "seed") -> mx.array:
    """Stateless MLX PRNG key derived from ``(domain, seed, step)`` via blake2b.

    Avoids mutating MLX's global RNG state (``mx.random.seed``) so concurrent or
    interleaved requests never perturb each other's random stream.
    """
    digest = hashlib.blake2b(
        f"heylook-{domain}:{int(seed)}:{int(step)}".encode(),
        digest_size=8,
    ).digest()
    return mx.random.key(int.from_bytes(digest, "little"))


class RequestRNG:
    """Per-request stateless MLX key generator for seeded sampling and verification."""

    __slots__ = ("seed", "_step", "_domain")

    def __init__(self, seed: int, *, domain: str = "seed") -> None:
        self.seed = int(seed)
        self._step = 0
        self._domain = domain

    def next_key(self) -> mx.array:
        step = self._step
        self._step = step + 1
        return native_sampling_key(self.seed, step, domain=self._domain)

    def mark(self) -> int:
        return self._step

    def rewind(self, mark: int) -> None:
        """Take back the draws since ``mark``: their token was discarded."""
        self._step = int(mark)

    def next_keys(self, n: int) -> list[mx.array]:
        """Return ``n`` independent PRNG keys, preserving ``next_key()`` exactly when ``n == 1``."""
        count = int(n)
        if count <= 0:
            return []
        if count == 1:
            return [self.next_key()]
        return list(mx.random.split(self.next_key(), count))
