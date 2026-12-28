"""Indexed sparse attention Metal kernel for Qwen Sparse Attention (QSA)."""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from typing import Any, Callable, Optional

import mlx.core as mx

from .._primitives.attention import scaled_dot_product_attention
from .._primitives.capabilities import env_enabled
from .._primitives.sparse_attention import (
    indexed_attention,
    indexed_attention_supports,
    sparse_attention_kernel_enabled,
)


# Minimum query length before routing QSA onto the head-grouped ``indexed_attention``
# MMA kernel. Below this threshold each threadgroup covers ``G`` heads (fewer total
# threadgroups on wide GPUs), so the per-head / paired-head scalar kernel achieves
# higher occupancy.
_QSA_FUSED_MIN_Q_LEN = 24
_SIMD_SIZE = 32

ENV_QWEN4_QSA_SPARSE = "HEYLOOK_QWEN4_QSA_SPARSE"
ENV_QWEN4_QSA_PAIRED = "HEYLOOK_QWEN4_QSA_PAIRED"
ENV_QWEN4_QSA_QUANT_GATHER = "HEYLOOK_QWEN4_QSA_QUANT_GATHER"


def _qsa_sparse_enabled() -> bool:
    return env_enabled(ENV_QWEN4_QSA_SPARSE, True)


def _qsa_paired_enabled() -> bool:
    return env_enabled(ENV_QWEN4_QSA_PAIRED, True)


def _qsa_quant_gather_enabled() -> bool:
    return env_enabled(ENV_QWEN4_QSA_QUANT_GATHER, True)


def _pick_qsa_heads_per_tg(
    q_heads: int, kv_heads: int, query_length: int, d_size: int
) -> int:
    if (
        query_length <= 1
        or not _qsa_paired_enabled()
        or d_size > 256
        or q_heads % (2 * kv_heads) != 0
    ):
        return 1
    return 2


class QSAExecutionPlan(str, Enum):
    INDEXED_SPARSE_PREFILL = "indexed_sparse_prefill"
    DENSE_DECODE = "dense_decode"
    DENSE_MASKED = "dense_masked"
    DENSE_SHORT_CONTEXT = "dense_short_context"
    DENSE_UNSUPPORTED = "dense_unsupported"


_QSA_SPARSE_ATTENTION_SOURCE = r"""
    uint row_idx = threadgroup_position_in_grid.y;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int BN = 32;
    constexpr int stripes_per_simd = BN / NUM_SIMDGROUPS;
    constexpr int BD = 32;
    constexpr int qk_per_thread = D_SIZE / BD;
    constexpr int v_per_thread = D_SIZE / BD;
    constexpr int head_tiles = NUM_Q_HEADS / HEADS_PER_TG;

    using U = metal::conditional_t<HEADS_PER_TG == 2, float2, float>;
    thread U q[qk_per_thread];
    thread U partial[stripes_per_simd][v_per_thread] = {};
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    int key_length = int(k_size[0]);
    int query_idx = int(row_idx % Q_LEN);
    int batch_tile_idx = int(row_idx / Q_LEN);
    int batch_idx = batch_tile_idx / head_tiles;
    int q_head_idx = (batch_tile_idx - batch_idx * head_tiles) * HEADS_PER_TG;
    int kv_head_idx = q_head_idx / GQA_FACTOR;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);
    const int head_stride = Q_LEN * D_SIZE;

    const device T* qptr =
        queries + (((batch_idx * NUM_Q_HEADS + q_head_idx) * Q_LEN + query_idx) * D_SIZE) +
        int(simd_lid) * qk_per_thread;
    device T* optr =
        out + (((batch_idx * NUM_Q_HEADS + q_head_idx) * Q_LEN + query_idx) * D_SIZE);

    U s = U(scale[0]);
    for (int i = 0; i < qk_per_thread; ++i) {
        if constexpr (HEADS_PER_TG == 2) {
            q[i] = s * U(float(qptr[i]), float(qptr[head_stride + i]));
        } else {
            q[i] = s * static_cast<U>(qptr[i]);
        }
    }

    const int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    const int first_valid = max(TOPK_BLOCKS - query_end / BLOCK_SIZE, 0) * BLOCK_SIZE;
    const int tail_start = (query_end / BLOCK_SIZE) * BLOCK_SIZE;
    const int tail_end = min(query_end, key_length);

    #pragma clang loop unroll(full)
    for (int part = 0; part < stripes_per_simd; ++part) {
        const int stripe = int(simd_gid) + part * NUM_SIMDGROUPS;
        thread U* o = partial[part];
        U max_score = -3.4028234663852886e38f;
        U sum_exp_score = 0;

        for (int selected_idx = (first_valid / BN) * BN + stripe;
             selected_idx < SELECTED_LENGTH;
             selected_idx += BN) {
            int block_slot = selected_idx / BLOCK_SIZE;
            int block_offset = selected_idx - block_slot * BLOCK_SIZE;
            int block_idx = int(block_indices[blocks_offset + block_slot]);
            if (block_idx < 0) continue;
            int key_pos = block_idx * BLOCK_SIZE + block_offset;
            if (key_pos >= key_length || key_pos >= query_end) continue;

            const device T* kptr =
                keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                         key_pos) * D_SIZE) +
                int(simd_lid) * qk_per_thread;
            U score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j]);
            }
            score = simd_sum(score);

            U new_max = max(max_score, score);
            U factor = fast::exp(max_score - new_max);
            U exp_score = fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;

            const device T* vptr =
                values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                           key_pos) * D_SIZE) +
                int(simd_lid) * v_per_thread;
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
            }
        }

        for (int tail_pos = tail_start + stripe; tail_pos < tail_end;
             tail_pos += BN) {
            const device T* kptr =
                keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                         tail_pos) * D_SIZE) +
                int(simd_lid) * qk_per_thread;
            U score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j]);
            }
            score = simd_sum(score);

            U new_max = max(max_score, score);
            U factor = fast::exp(max_score - new_max);
            U exp_score = fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;

            const device T* vptr =
                values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                           tail_pos) * D_SIZE) +
                int(simd_lid) * v_per_thread;
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
            }
        }

        if (simd_lid == 0) {
            max_scores[stripe] = max_score;
            sum_exp_scores[stripe] = sum_exp_score;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    U max_score = max_scores[simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);
    U safe_denom = select(total_sum, U(1.0f), total_sum == U(0.0f));

    for (int i = 0; i < v_per_thread; ++i) {
        for (int part = 0; part < stripes_per_simd; ++part) {
            int stripe = int(simd_gid) + part * NUM_SIMDGROUPS;
            outputs[simd_lid * BD + stripe] = partial[part][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int part = 0; part < stripes_per_simd; ++part) {
            int col = int(simd_gid) + part * NUM_SIMDGROUPS;
            U sum_val = simd_sum(outputs[col * BD + simd_lid] * factor);
            U result = select(sum_val / safe_denom, U(0.0f), total_sum == U(0.0f));
            if (simd_lid == 0) {
                int dst = col * v_per_thread + i;
                if constexpr (HEADS_PER_TG == 2) {
                    optr[dst] = static_cast<T>(result.x);
                    optr[head_stride + dst] = static_cast<T>(result.y);
                } else {
                    optr[dst] = static_cast<T>(result);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


_QSA_GATHER_DEQUANT_SOURCE = r"""
    const int word_idx = int(thread_position_in_grid.x);
    const int m_idx = int(thread_position_in_grid.y);
    const int bh = int(thread_position_in_grid.z);
    const int kvh_count = int(w_shape[1]);
    const int m_count = int(indices_shape[1]);
    if (word_idx >= WORDS || m_idx >= m_count) {
        return;
    }
    const int b_idx = bh / kvh_count;
    const int kvh = bh - b_idx * kvh_count;

    const int64_t row = int64_t(indices[
        int64_t(b_idx) * int64_t(indices_strides[0])
        + int64_t(m_idx) * int64_t(indices_strides[1])
    ]);
    const int g = word_idx / (2 * BITS);

    const uint32_t packed = w[
        int64_t(b_idx) * int64_t(w_strides[0])
        + int64_t(kvh) * int64_t(w_strides[1])
        + row * int64_t(w_strides[2])
        + int64_t(word_idx) * int64_t(w_strides[3])
    ];
    const float sc = float(s[
        int64_t(b_idx) * int64_t(s_strides[0])
        + int64_t(kvh) * int64_t(s_strides[1])
        + row * int64_t(s_strides[2])
        + int64_t(g) * int64_t(s_strides[3])
    ]);
    const float bi = float(b[
        int64_t(b_idx) * int64_t(b_strides[0])
        + int64_t(kvh) * int64_t(b_strides[1])
        + row * int64_t(b_strides[2])
        + int64_t(g) * int64_t(b_strides[3])
    ]);

    constexpr int per_word = 32 / BITS;
    constexpr uint32_t mask = (1u << BITS) - 1u;
    const int64_t out_base =
        (int64_t(bh) * int64_t(m_count) + int64_t(m_idx)) * D_SIZE
        + int64_t(word_idx) * per_word;
    for (int i = 0; i < per_word; ++i) {
        out[out_base + i] = static_cast<OUT>(float((packed >> (BITS * i)) & mask) * sc + bi);
    }
"""


@lru_cache(maxsize=16)
def _qsa_gather_dequant_kernel():
    return mx.fast.metal_kernel(
        name="heylook_qwen4_gather_dequant_affine_kv_rows",
        input_names=["w", "s", "b", "indices"],
        output_names=["out"],
        source=_QSA_GATHER_DEQUANT_SOURCE,
        ensure_row_contiguous=False,
    )


def gather_dequant_affine_kv_rows(
    kv: tuple[mx.array, mx.array, mx.array],
    indices: mx.array,
    *,
    bits: int,
    group_size: int = 64,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Gather and affine-dequantize 4-bit or 8-bit KV rows in one Metal pass."""
    w, s, b = kv
    batch, kv_heads = int(w.shape[0]), int(w.shape[1])
    words = int(w.shape[-1])
    d_size = (words * 32) // int(bits)
    flat = mx.contiguous(indices.astype(mx.int32).reshape(batch, -1))
    m_count = int(flat.shape[1])

    if (
        _qsa_quant_gather_enabled()
        and bits in (4, 8)
        and group_size == 64
        and d_size % 64 == 0
        and words > 0
        and out_dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        (rows,) = _qsa_gather_dequant_kernel()(
            inputs=[w, s, b, flat],
            template=[
                ("OUT", out_dtype),
                ("BITS", int(bits)),
                ("WORDS", words),
                ("D_SIZE", d_size),
            ],
            grid=(words, m_count, batch * kv_heads),
            threadgroup=(min(words, 256), 1, 1),
            output_shapes=[(batch, kv_heads, m_count, d_size)],
            output_dtypes=[out_dtype],
        )
    else:
        gather_idx = flat[:, None, :, None]
        gathered = tuple(mx.take_along_axis(part, gather_idx, axis=2) for part in kv)
        rows = mx.dequantize(
            *gathered, group_size=group_size, bits=bits, mode="affine"
        ).astype(out_dtype)

    if indices.ndim == 2:
        return rows
    per_query, width = int(indices.shape[1]), int(indices.shape[2])
    return rows.reshape(batch, kv_heads, per_query, width, d_size).transpose(
        0, 2, 1, 3, 4
    )


def _quantized_kv_geometry(
    keys: Any, values: Any, cache: Any = None
) -> Optional[tuple[int, int, int, int, int]]:
    """Return ``(bits, group_size, key_length, kv_heads, d_size)`` for affine quantized KV."""
    if not (
        isinstance(keys, tuple)
        and isinstance(values, tuple)
        and len(keys) == 3
        and len(values) == 3
    ):
        return None
    kw, ks, kb = keys
    vw, vs, vb = values
    if not all(isinstance(t, mx.array) and t.ndim == 4 for t in (kw, ks, kb, vw, vs, vb)):
        return None
    if kw.shape != vw.shape or ks.shape != vs.shape or kb.shape != vb.shape:
        return None
    mode = str(getattr(cache, "mode", "affine") or "affine")
    if mode != "affine":
        return None
    groups = int(ks.shape[-1])
    words = int(kw.shape[-1])
    if groups <= 0 or words <= 0:
        return None
    group_size = int(getattr(cache, "group_size", 0) or 64)
    bits = int(getattr(cache, "bits", 0) or ((words * 32) // (groups * group_size)))
    if bits not in (4, 8) or group_size not in (32, 64):
        return None
    d_size = groups * group_size
    if (d_size * bits) != words * 32:
        return None
    return bits, group_size, int(kw.shape[2]), int(kw.shape[1]), d_size


@lru_cache(maxsize=None)
def _qsa_sparse_attention_kernel(
    dtype: Any,
    d_size: int,
    selected_length: int,
    block_size: int,
    topk_blocks: int,
    q_heads: int,
    kv_heads: int,
    heads_per_tg: int,
    simdgroups: int,
):
    dtype_name = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=(
            "heylook_qwen4_qsa_sparse_attention_"
            f"{dtype_name}_d{d_size}_s{selected_length}_b{block_size}_"
            f"k{topk_blocks}_qh{q_heads}_kh{kv_heads}_p{heads_per_tg}_sg{simdgroups}"
        ),
        input_names=[
            "queries",
            "keys",
            "values",
            "block_indices",
            "query_ends",
            "scale",
            "k_size",
        ],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_QSA_SPARSE_ATTENTION_SOURCE,
    )


@lru_cache(maxsize=128)
def _qsa_sparse_attention_scalars(scale: float, key_length: int) -> tuple[mx.array, mx.array]:
    return (
        mx.array([scale], dtype=mx.float32),
        mx.array([key_length], dtype=mx.int32),
    )


def select_qsa_execution_plan(
    queries: mx.array,
    keys: Any,
    values: Any,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    block_size: int,
    causal: bool,
    allow_sparse_decode: bool = False,
    cache: Any = None,
) -> QSAExecutionPlan:
    if not causal:
        return QSAExecutionPlan.DENSE_MASKED
    if not _qsa_sparse_enabled():
        return QSAExecutionPlan.DENSE_UNSUPPORTED
    if (
        not isinstance(queries, mx.array)
        or not isinstance(block_indices, mx.array)
        or not isinstance(query_ends, mx.array)
        or queries.ndim != 4
        or block_indices.ndim != 3
        or query_ends.ndim != 2
    ):
        return QSAExecutionPlan.DENSE_UNSUPPORTED

    batch, q_heads, query_length, d_size = queries.shape
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size
    q_meta = _quantized_kv_geometry(keys, values, cache)
    if q_meta is not None:
        _, _, key_length, kv_heads, kv_d = q_meta
        if int(keys[0].shape[0]) != batch or kv_d != d_size or key_length <= 0:
            return QSAExecutionPlan.DENSE_UNSUPPORTED
        if query_length <= 1 and not (allow_sparse_decode or _qsa_quant_gather_enabled()):
            return QSAExecutionPlan.DENSE_DECODE
    else:
        if (
            not isinstance(keys, mx.array)
            or not isinstance(values, mx.array)
            or keys.ndim != 4
            or values.ndim != 4
            or keys.dtype != queries.dtype
            or values.dtype != queries.dtype
            or values.shape != keys.shape
            or d_size != values.shape[-1]
        ):
            return QSAExecutionPlan.DENSE_UNSUPPORTED
        kv_heads = keys.shape[1]
        if query_length <= 1 and not allow_sparse_decode:
            return QSAExecutionPlan.DENSE_DECODE

    if kv_heads <= 0 or block_size <= 0 or selected_length <= 0:
        return QSAExecutionPlan.DENSE_SHORT_CONTEXT
    if (
        queries.dtype not in (mx.bfloat16, mx.float16)
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or batch != block_indices.shape[0]
        or batch != query_ends.shape[0]
        or query_length != block_indices.shape[1]
        or query_length != query_ends.shape[1]
        or q_heads % kv_heads != 0
        or d_size % 32 != 0
    ):
        return QSAExecutionPlan.DENSE_UNSUPPORTED
    return QSAExecutionPlan.INDEXED_SPARSE_PREFILL


def _expand_qsa_token_indices(
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    block_size: int,
    key_length: int,
) -> mx.array:
    """Expand ``[L, K]`` block indices + partial tail into ``[L, (K+1)*block_size]`` token IDs.

    Invalid, out-of-range, and non-causal slots are set to ``-1`` for ``indexed_attention``.
    """
    seq_len = int(block_indices.shape[0])
    sorted_blocks = mx.sort(block_indices.astype(mx.int32), axis=-1)
    offsets = mx.arange(block_size, dtype=mx.int32)
    q_end = query_ends.astype(mx.int32)[:, None]
    tail_start = (q_end // block_size) * block_size

    blk_pos = (sorted_blocks[..., None] * block_size + offsets).reshape(seq_len, -1)
    blk_valid = (
        mx.repeat(sorted_blocks >= 0, block_size, axis=-1)
        & (blk_pos < key_length)
        & (blk_pos < tail_start)
    )
    neg_one = mx.array(-1, dtype=mx.int32)
    blk_pos = mx.where(blk_valid, blk_pos, neg_one)

    tail_pos = tail_start + offsets[None, :]
    tail_valid = (tail_pos < key_length) & (tail_pos < q_end)
    tail_pos = mx.where(tail_valid, tail_pos, neg_one)
    return mx.concatenate([blk_pos, tail_pos], axis=-1)


def _expand_qsa_token_indices_batched(
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    block_size: int,
    key_length: int,
) -> mx.array:
    """Expand ``[B, L, K]`` block indices + causal tail into ``[B, L, (K+1)*block_size]`` token IDs."""
    batch, seq_len, _ = (int(d) for d in block_indices.shape)
    sorted_blocks = mx.sort(block_indices.astype(mx.int32), axis=-1)
    offsets = mx.arange(block_size, dtype=mx.int32)
    q_end = query_ends.astype(mx.int32)[:, :, None]
    tail_start = (q_end // block_size) * block_size

    blk_pos = (sorted_blocks[..., None] * block_size + offsets).reshape(batch, seq_len, -1)
    blk_valid = (
        mx.repeat(sorted_blocks >= 0, block_size, axis=-1)
        & (blk_pos < key_length)
        & (blk_pos < tail_start)
    )
    neg_one = mx.array(-1, dtype=mx.int32)
    blk_pos = mx.where(blk_valid, blk_pos, neg_one)

    tail_pos = tail_start + offsets[None, None, :]
    tail_valid = (tail_pos < key_length) & (tail_pos < q_end)
    tail_pos = mx.where(tail_valid, tail_pos, neg_one)
    return mx.concatenate([blk_pos, tail_pos], axis=-1)


def qsa_sparse_attention(
    queries: mx.array,
    keys: Any,
    values: Any,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    scale: float,
    block_size: int,
    allow_sparse_decode: bool = False,
    cache: Any = None,
    _plan: Optional[QSAExecutionPlan] = None,
) -> mx.array:
    plan = _plan or select_qsa_execution_plan(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        block_size=block_size,
        causal=True,
        allow_sparse_decode=allow_sparse_decode,
        cache=cache,
    )
    if plan is not QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        raise ValueError(f"Incompatible QSA execution plan: {plan.value}")

    batch, q_heads, query_length, d_size = (int(d) for d in queries.shape)
    topk_blocks = int(block_indices.shape[-1])
    selected_length = topk_blocks * int(block_size)

    q_meta = _quantized_kv_geometry(keys, values, cache)
    if q_meta is not None:
        bits, group_size, key_length, kv_heads, _ = q_meta
        selected_plus_tail = (topk_blocks + 1) * int(block_size)
        if query_length * selected_plus_tail <= key_length:
            tok_idx = _expand_qsa_token_indices_batched(
                block_indices,
                query_ends,
                block_size=int(block_size),
                key_length=key_length,
            )
            valid = tok_idx >= 0
            safe_idx = mx.maximum(tok_idx, 0)
            k_g = gather_dequant_affine_kv_rows(
                keys, safe_idx, bits=bits, group_size=group_size, out_dtype=queries.dtype
            )
            v_g = gather_dequant_affine_kv_rows(
                values, safe_idx, bits=bits, group_size=group_size, out_dtype=queries.dtype
            )
            gqa_factor = q_heads // kv_heads
            q_g = (
                queries.transpose(0, 2, 1, 3)
                .reshape(batch, query_length, kv_heads, gqa_factor, d_size)
                .astype(mx.float32)
                * float(scale)
            )
            scores = q_g @ k_g.astype(mx.float32).swapaxes(-1, -2)
            scores = mx.where(valid[:, :, None, None, :], scores, -mx.inf)
            any_valid = mx.any(valid, axis=-1)[:, :, None, None, None]
            safe_scores = mx.where(any_valid, scores, 0.0)
            probs = mx.where(
                any_valid, mx.softmax(safe_scores, axis=-1, precise=True), 0.0
            )
            out_g = (probs @ v_g.astype(mx.float32)).astype(queries.dtype)
            return out_g.reshape(batch, query_length, q_heads, d_size).transpose(
                0, 2, 1, 3
            )
        keys = mx.dequantize(
            *keys, group_size=group_size, bits=bits, mode="affine"
        ).astype(queries.dtype)
        values = mx.dequantize(
            *values, group_size=group_size, bits=bits, mode="affine"
        ).astype(queries.dtype)
    else:
        kv_heads = int(keys.shape[1])
        key_length = int(keys.shape[2])

    if (
        batch == 1
        and query_length >= _QSA_FUSED_MIN_Q_LEN
        and sparse_attention_kernel_enabled()
        and indexed_attention_supports(
            q_heads,
            d_size,
            queries.dtype,
            keys.dtype,
            values.dtype,
            kv_heads=kv_heads,
        )
    ):
        token_indices = _expand_qsa_token_indices(
            block_indices[0],
            query_ends[0],
            block_size=int(block_size),
            key_length=int(key_length),
        )
        fused = indexed_attention(
            queries[0],
            keys[0],
            values[0],
            token_indices,
            float(scale),
        )
        if fused is not None:
            return fused[None]

    heads_per_tg = _pick_qsa_heads_per_tg(q_heads, kv_heads, query_length, d_size)
    simdgroups = 16 if d_size * heads_per_tg > 256 else 32
    threads = _SIMD_SIZE * simdgroups

    queries = mx.contiguous(queries)
    keys = mx.contiguous(keys)
    values = mx.contiguous(values)
    block_indices = mx.contiguous(mx.sort(block_indices.astype(mx.int32), axis=-1))
    query_ends = mx.contiguous(query_ends.astype(mx.int32))
    scale_array, key_length_array = _qsa_sparse_attention_scalars(
        float(scale), int(key_length)
    )
    kernel = _qsa_sparse_attention_kernel(
        queries.dtype,
        int(d_size),
        int(selected_length),
        int(block_size),
        int(topk_blocks),
        int(q_heads),
        int(kv_heads),
        heads_per_tg,
        simdgroups,
    )
    return kernel(
        inputs=[
            queries,
            keys,
            values,
            block_indices,
            query_ends,
            scale_array,
            key_length_array,
        ],
        template=[
            ("T", queries.dtype),
            ("D_SIZE", int(d_size)),
            ("Q_LEN", int(query_length)),
            ("NUM_Q_HEADS", int(q_heads)),
            ("NUM_KV_HEADS", int(kv_heads)),
            ("GQA_FACTOR", int(q_heads // kv_heads)),
            ("HEADS_PER_TG", heads_per_tg),
            ("NUM_SIMDGROUPS", simdgroups),
            ("BLOCK_SIZE", int(block_size)),
            ("TOPK_BLOCKS", int(topk_blocks)),
            ("SELECTED_LENGTH", int(selected_length)),
        ],
        grid=(threads, batch * (q_heads // heads_per_tg) * query_length, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


def dispatch_qsa_attention(
    queries: mx.array,
    keys: Any,
    values: Any,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    cache: Any,
    scale: float,
    block_size: int,
    causal: bool,
    mask: Optional[mx.array],
    mask_factory: Callable[[], mx.array],
    allow_sparse_decode: bool = False,
) -> mx.array:
    plan = select_qsa_execution_plan(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        block_size=block_size,
        causal=causal,
        allow_sparse_decode=allow_sparse_decode,
        cache=cache,
    )
    if plan is QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        return qsa_sparse_attention(
            queries,
            keys,
            values,
            block_indices,
            query_ends,
            scale=scale,
            block_size=block_size,
            cache=cache,
            _plan=plan,
        )
    if mask is None:
        mask = mask_factory()
    return scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=cache,
        scale=scale,
        mask=mask,
    )
