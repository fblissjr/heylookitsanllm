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
# threadgroups on wide GPUs), so the per-head scalar kernel achieves higher occupancy.
_QSA_FUSED_MIN_Q_LEN = 24


def _qsa_sparse_enabled() -> bool:
    return env_enabled("HEYLOOK_QWEN4_QSA_SPARSE", True)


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
    constexpr int BD = 32;
    constexpr int qk_per_thread = D_SIZE / BD;
    constexpr int v_per_thread = D_SIZE / BD;

    typedef float U;
    thread U q[qk_per_thread];
    thread U o[v_per_thread];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    int key_length = int(k_size[0]);
    int query_idx = int(row_idx % Q_LEN);
    int batch_head_idx = int(row_idx / Q_LEN);
    int batch_idx = batch_head_idx / NUM_Q_HEADS;
    int q_head_idx = batch_head_idx - batch_idx * NUM_Q_HEADS;
    int kv_head_idx = q_head_idx / GQA_FACTOR;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);

    const device T* qptr =
        queries + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_lid) * qk_per_thread;
    device T* optr =
        out + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_gid) * v_per_thread;

    U s = U(scale[0]);
    for (int i = 0; i < qk_per_thread; ++i) {
        q[i] = s * static_cast<U>(qptr[i]);
    }
    for (int i = 0; i < v_per_thread; ++i) {
        o[i] = 0;
    }

    int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    U max_score = -3.4028234663852886e38f;
    U sum_exp_score = 0;

    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH;
         selected_idx += BN) {
        int block_slot = selected_idx / BLOCK_SIZE;
        int block_offset = selected_idx - block_slot * BLOCK_SIZE;
        int block_idx = int(block_indices[blocks_offset + block_slot]);
        int key_pos = block_idx * BLOCK_SIZE + block_offset;
        bool valid = block_idx >= 0 && key_pos < key_length && key_pos < query_end;

        U score = -3.4028234663852886e38f;
        if (valid) {
            const device T* kptr =
                keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                         key_pos) * D_SIZE) +
                int(simd_lid) * qk_per_thread;
            score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j]);
            }
            score = simd_sum(score);
        }

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        if (valid) {
            const device T* vptr =
                values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                           key_pos) * D_SIZE) +
                int(simd_lid) * v_per_thread;
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
            }
        } else {
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] *= factor;
            }
        }
    }

    int tail_start = (query_end / BLOCK_SIZE) * BLOCK_SIZE;
    int tail_end = min(query_end, key_length);
    for (int tail_pos = tail_start + int(simd_gid); tail_pos < tail_end;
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
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    max_score = max_scores[simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

    for (int i = 0; i < v_per_thread; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = total_sum == 0 ? U(0) : (o[i] / total_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < v_per_thread; ++i) {
            optr[i] = static_cast<T>(o[i]);
        }
    }
"""


@lru_cache(maxsize=None)
def _qsa_sparse_attention_kernel(
    dtype: Any,
    d_size: int,
    selected_length: int,
    block_size: int,
    topk_blocks: int,
    q_heads: int,
    kv_heads: int,
):
    dtype_name = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=(
            "heylook_qwen4_qsa_sparse_attention_"
            f"{dtype_name}_d{d_size}_s{selected_length}_b{block_size}_"
            f"k{topk_blocks}_qh{q_heads}_kh{kv_heads}"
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
    keys: mx.array,
    values: mx.array,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    block_size: int,
    causal: bool,
    allow_sparse_decode: bool = False,
) -> QSAExecutionPlan:
    if not causal:
        return QSAExecutionPlan.DENSE_MASKED
    if not _qsa_sparse_enabled():
        return QSAExecutionPlan.DENSE_UNSUPPORTED
    if (
        not isinstance(queries, mx.array)
        or not isinstance(keys, mx.array)
        or not isinstance(values, mx.array)
        or not isinstance(block_indices, mx.array)
        or not isinstance(query_ends, mx.array)
        or queries.ndim != 4
        or keys.ndim != 4
        or values.ndim != 4
        or block_indices.ndim != 3
        or query_ends.ndim != 2
    ):
        return QSAExecutionPlan.DENSE_UNSUPPORTED

    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size
    if query_length <= 1 and not allow_sparse_decode:
        return QSAExecutionPlan.DENSE_DECODE
    if kv_heads <= 0 or block_size <= 0 or selected_length <= 0:
        return QSAExecutionPlan.DENSE_SHORT_CONTEXT
    if (
        queries.dtype not in (mx.bfloat16, mx.float16)
        or keys.dtype != queries.dtype
        or values.dtype != queries.dtype
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or batch != block_indices.shape[0]
        or batch != query_ends.shape[0]
        or query_length != block_indices.shape[1]
        or query_length != query_ends.shape[1]
        or values.shape != keys.shape
        or q_heads % kv_heads != 0
        or d_size != values.shape[-1]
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


def qsa_sparse_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    scale: float,
    block_size: int,
    allow_sparse_decode: bool = False,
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
    )
    if plan is not QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        raise ValueError(f"Incompatible QSA execution plan: {plan.value}")

    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    key_length = keys.shape[2]
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size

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
            ("BLOCK_SIZE", int(block_size)),
            ("TOPK_BLOCKS", int(topk_blocks)),
            ("SELECTED_LENGTH", int(selected_length)),
        ],
        grid=(1024, batch * q_heads * query_length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


def dispatch_qsa_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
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
