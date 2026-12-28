"""Native ``B=1`` Qwen4 language model with all proven runtime optimizations baked in.

Zero ``mlx_vlm``, ``mlx_vlm_adapter``, or ``providers/`` imports: caches, SDPA,
M-RoPE kernels, PLE constants, HC/MoE kernels, and row-invariant quantized
verifier helpers come exclusively through ``src/heylook_llm/models/_primitives/``.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from functools import lru_cache, partial
import logging
import math
from types import SimpleNamespace
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.attention import (
    cache_position_offset,
    kv_sequence_length,
    project_logits,
    scaled_dot_product_attention,
    slice_kv_sequence,
)
from .._primitives.caches import (
    create_attention_mask,
    make_arrays_cache,
    make_qsa_kv_cache,
    rollback_speculative_cache as _rollback_speculative_cache,
    start_speculative_cache,
)
from .._primitives.capabilities import env_enabled as _env_enabled
from .._primitives.gated_delta import (
    GatedDeltaNetBase,
    decode_depthwise_conv,
    gated_delta_update,
)
from .._primitives.kernels.hc_verify import (
    build_fused_hc_down_inject,
    qwen4_dense_sdpa_exact_rows,
    qwen4_hc_exact_rows,
    qwen4_hc_fused_exact_rows,
    qwen4_hc_modules,
    qwen4_hc_split_gates,
    qwen4_qsa_attentions,
)
from .._primitives.kernels.linear_kernels import (
    FusedQuantizedLinears,
    fuse_quantized_linears,
    quantized_head_logits,
)
from .._primitives.kernels.moe_kernels import (
    WINDOW_MAX_ROWS,
    bind_native_qwen4_moe_fused,
    run_fused_qwen4_moe,
)
from .._primitives.moe import SwitchGLU, swiglu
from .._primitives.ple import (
    rebuild_layer_multipliers,
    rebuild_ngram_head_layout,
)
from .._primitives.protocol import (
    ModelRuntimeCapabilities,
    make_language_model_output,
)
from .._primitives.rope import (
    apply_mrope_single,
    apply_multimodal_rotary_pos_emb,
    build_mrope,
)
from .._primitives.verify_linear import (
    pad_verify_token_mask,
    singleton_quantized_linear,
    supports_optimized_affine_head,
    target_verify_embedding_as_linear,
    target_verify_linear,
    target_verify_quantized_argmax,
)
from .config import Qwen4ModelConfig, Qwen4TextConfig
from .qsa_kernel import dispatch_qsa_attention

_MAX_PLE_FAST_T = 256


def _row_invariant_quantized_projection(linear: Any, x: mx.array) -> mx.array:
    if x.ndim == 3 and x.shape[1] > 1:
        output = singleton_quantized_linear(linear, x)
        if output is not None:
            return output
    return linear(x)


def create_qwen4_attention_mask(h: mx.array, cache: Any) -> Any:
    """Create the attention mask for a Qwen4 ``B=1`` QSA/full-attention layer."""
    if cache is None:
        return "causal" if h.shape[1] > 1 else None
    return create_attention_mask(h, cache)


def create_qwen4_ssm_mask(h: mx.array, cache: Any) -> Any:
    """Create the recurrent SSM mask for a Qwen4 ``B=1`` Gated Delta layer."""
    if cache is not None and hasattr(cache, "make_mask"):
        return cache.make_mask(h.shape[1])
    return None


@lru_cache(maxsize=None)
def _qwen4_rms_norm(group_size: Optional[int], eps: float):
    @partial(mx.compile, shapeless=True)
    def _normalize_pointwise(y: mx.array, weight: mx.array) -> mx.array:
        dtype = y.dtype
        yf = y.astype(mx.float32)
        yf = yf * mx.rsqrt(mx.mean(mx.square(yf), axis=-1, keepdims=True) + eps)
        yf = yf * (1.0 + weight.astype(mx.float32))
        return yf.astype(dtype)

    if group_size is None:
        return _normalize_pointwise

    def normalize(x: mx.array, weight: mx.array) -> mx.array:
        orig_shape = x.shape
        y = x.reshape(*orig_shape[:-1], -1, group_size)
        w = weight.reshape(-1, group_size)
        return _normalize_pointwise(y, w).reshape(orig_shape)

    return normalize


class Qwen4RMSNorm(nn.Module):
    """Qwen4 RMSNorm whose checkpoint weights are centered at zero (``1 + w``)."""

    def __init__(
        self, dim: int, group_size: Optional[int] = None, eps: float = 1e-6
    ) -> None:
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        if group_size is not None and dim % group_size:
            raise ValueError(f"{dim=} must be divisible by {group_size=}")
        self.weight = mx.zeros(dim)

    def __call__(self, x: mx.array) -> mx.array:
        return _qwen4_rms_norm(self.group_size, self.eps)(x, self.weight)


class Qwen4RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float, activation: str) -> None:
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = mx.ones(dim)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        dtype = x.dtype
        y = mx.fast.rms_norm(x, self.weight, self.eps).astype(mx.float32)
        g = gate.astype(mx.float32)
        g = mx.sigmoid(g) if self.activation == "sigmoid" else nn.silu(g)
        return (y * g).astype(dtype)


@partial(mx.compile, shapeless=True)
def _qwen4_normalize_gated_delta_qk(
    q: mx.array, k: mx.array
) -> tuple[mx.array, mx.array]:
    scale = q.shape[-1] ** -0.5
    q = q * mx.rsqrt(mx.sum(mx.square(q), axis=-1, keepdims=True) + 1e-6)
    k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
    return q * scale, k


class Qwen4GatedDeltaNet(GatedDeltaNetBase):
    def __init__(self, config: Qwen4TextConfig) -> None:
        super().__init__(config)
        self.norm = Qwen4RMSNormGated(
            self.head_v_dim,
            eps=config.rms_norm_eps,
            activation=config.output_gate_type or config.hidden_act,
        )
        self._fused_in_proj_4: Optional[FusedQuantizedLinears] = None

    def try_fuse_inputs(self) -> bool:
        fused = fuse_quantized_linears(
            (self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a),
            rebind_slices=True,
        )
        self._fused_in_proj_4 = fused
        return fused is not None

    def _project_inputs(
        self, inputs: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        if self._fused_in_proj_4 is not None:
            qkv, z, b, a = self._fused_in_proj_4.project(inputs)
            return qkv, z, b, a
        return super()._project_inputs(inputs)

    def _normalize_qk(self, q: mx.array, k: mx.array) -> tuple[mx.array, mx.array]:
        return _qwen4_normalize_gated_delta_qk(q, k)

    def _project_gates(self, inputs: mx.array) -> tuple[mx.array, mx.array]:
        return (
            _row_invariant_quantized_projection(self.in_proj_b, inputs),
            _row_invariant_quantized_projection(self.in_proj_a, inputs),
        )


class Qwen4QSAIndexer(nn.Module):
    """Select compressed key blocks using Qwen Sparse Attention scores."""

    def __init__(self, config: Qwen4TextConfig, rotary_emb: Any) -> None:
        super().__init__()
        self.n_heads = config.indexer_n_heads
        self.kv_heads = config.indexer_kv_heads
        self.head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.rotary_emb = rotary_emb
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.n_heads + self.kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self._heylook_index_share_active = False
        self._heylook_index_share_state: Optional[tuple[mx.array, int]] = None

    @staticmethod
    def _default_position_ids(batch: int, start: Any, length: int) -> mx.array:
        steps = mx.arange(length, dtype=mx.int32)
        if isinstance(start, mx.array) and start.ndim > 0:
            return start[:batch, None].astype(mx.int32) + steps[None]
        if isinstance(start, mx.array):
            start = int(start.item())
        return mx.broadcast_to((int(start) + steps)[None], (batch, length))

    def _apply_rope(self, x: mx.array, position_ids: mx.array) -> mx.array:
        return apply_mrope_single(self.rotary_emb, x, position_ids)

    def select(
        self, hidden_states: mx.array, cache: Any, position_ids: Optional[mx.array]
    ) -> Optional[SimpleNamespace]:
        return self.select_from_projected(
            self.index_qk_proj(hidden_states), cache, position_ids
        )

    def from_projected(
        self, qk: mx.array, cache: Any, position_ids: Optional[mx.array]
    ) -> Optional[mx.array]:
        selection = self.select_from_projected(qk, cache, position_ids)
        return None if selection is None else self.build_mask(selection)

    def select_from_projected(
        self, qk: mx.array, cache: Any, position_ids: Optional[mx.array]
    ) -> Optional[SimpleNamespace]:
        batch, seq_len, _ = qk.shape
        past_len = cache.offset if cache is not None else 0
        past_index_len = getattr(cache, "index_offset", past_len)
        if position_ids is None:
            position_ids = self._default_position_ids(batch, past_len, seq_len)

        qk = qk.reshape(batch, seq_len, self.n_heads + self.kv_heads, self.head_dim)
        raw_keys = qk[:, :, self.n_heads :].squeeze(2)

        # Short-context fast skip: keep cache.update_indexer current while skipping
        # pooling, scoring, and mask creation whenever all complete blocks fit.
        if (
            _env_enabled("HEYLOOK_QWEN4_QSA_SHORT_SKIP", True)
            and isinstance(past_index_len, int)
            and ((past_index_len + seq_len) // self.compress_ratio) <= self.block_topk
        ):
            if cache is not None:
                cache.update_indexer(raw_keys, position_ids)
            return None

        # Round-scoped MTP IndexShare: reuse selected blocks when complete_count
        # has not advanced between consecutive T=1 chained draft steps.
        if (
            batch == 1
            and seq_len == 1
            and cache is not None
            and self._heylook_index_share_active
            and _env_enabled("HEYLOOK_QWEN4_MTP_INDEX_SHARE", True)
            and isinstance(past_index_len, int)
        ):
            key_len = past_index_len + 1
            complete_count = key_len // self.compress_ratio
            saved = self._heylook_index_share_state
            if saved is not None and saved[1] == complete_count:
                cache.update_indexer(raw_keys, position_ids)
                return SimpleNamespace(
                    selected_blocks=saved[0],
                    query_ends=mx.array([[key_len]], dtype=mx.int32),
                    complete_counts=mx.array([[complete_count]], dtype=mx.int32),
                    left_padding=mx.zeros((batch,), dtype=mx.int32),
                    key_len=key_len,
                    zero_padding=True,
                )

        query = self.q_layernorm(qk[:, :, : self.n_heads]).transpose(0, 2, 1, 3)
        if cache is not None:
            raw_keys, full_position_ids = cache.update_indexer(raw_keys, position_ids)
        else:
            full_position_ids = position_ids

        key_len = raw_keys.shape[1]
        max_complete_blocks = key_len // self.compress_ratio
        if seq_len == 1 and max_complete_blocks <= self.block_topk:
            return None

        query = self._apply_rope(query, position_ids)
        left_padding = mx.zeros((batch,), dtype=mx.int32)
        block_ids = mx.arange(max_complete_blocks, dtype=mx.int32)

        cached_block_keys = getattr(cache, "index_block_keys", None)
        cached_block_ratio = getattr(cache, "index_block_ratio", None)
        can_reuse = (
            isinstance(cached_block_keys, mx.array)
            and cached_block_keys.ndim == 4
            and cached_block_keys.shape[0] == batch
            and cached_block_keys.shape[1] == 1
            and cached_block_keys.shape[-1] == self.head_dim
            and cached_block_keys.shape[2] <= max_complete_blocks
            and cached_block_ratio == self.compress_ratio
        )
        first_new = cached_block_keys.shape[2] if can_reuse else 0
        if max_complete_blocks > first_new:
            new_start = first_new * self.compress_ratio
            complete_end = max_complete_blocks * self.compress_ratio
            pooled = raw_keys[:, new_start:complete_end].reshape(
                batch, max_complete_blocks - first_new, self.compress_ratio, self.head_dim
            )
            pooled = mx.expand_dims(
                self.k_layernorm(
                    mx.mean(pooled.astype(mx.float32), axis=2).astype(raw_keys.dtype)
                ),
                axis=1,
            )
            new_block_ids = mx.arange(first_new, max_complete_blocks, dtype=mx.int32)
            block_pos = full_position_ids[..., new_block_ids * self.compress_ratio]
            pooled = self._apply_rope(pooled, block_pos)
            if can_reuse and first_new > 0:
                pooled = mx.concatenate([cached_block_keys, pooled], axis=2)
        else:
            pooled = (
                cached_block_keys
                if cached_block_keys is not None
                else mx.zeros((batch, 1, 0, self.head_dim), dtype=raw_keys.dtype)
            )

        if cache is not None:
            cache.index_block_keys = pooled
            cache.index_block_ratio = self.compress_ratio

        scores = query.astype(mx.float32) @ pooled.astype(mx.float32).transpose(
            0, 1, 3, 2
        )
        scores = mx.sum(mx.maximum(scores, 0), axis=1) / math.sqrt(self.head_dim)

        query_ends = int(past_index_len) + mx.arange(seq_len, dtype=mx.int32) + 1
        visible_counts = mx.maximum(query_ends[None], 0)
        complete_counts = visible_counts // self.compress_ratio
        valid_blocks = block_ids[None, None] < complete_counts[..., None]
        scores = mx.where(valid_blocks, scores, -mx.inf)
        if max_complete_blocks < self.block_topk:
            scores = mx.pad(
                scores,
                [(0, 0), (0, 0), (0, self.block_topk - max_complete_blocks)],
                constant_values=-mx.inf,
            )
        selected_blocks = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[
            ..., -self.block_topk :
        ].astype(mx.int32)
        selected_blocks = mx.where(
            selected_blocks < complete_counts[..., None], selected_blocks, -1
        )
        selection = SimpleNamespace(
            selected_blocks=selected_blocks,
            query_ends=mx.broadcast_to(query_ends[None], (batch, seq_len)),
            complete_counts=complete_counts,
            left_padding=left_padding,
            key_len=key_len,
            zero_padding=True,
        )
        if (
            batch == 1
            and seq_len == 1
            and self._heylook_index_share_active
            and _env_enabled("HEYLOOK_QWEN4_MTP_INDEX_SHARE", True)
        ):
            self._heylook_index_share_state = (selected_blocks, max_complete_blocks)
        return selection

    def build_mask(self, selection: SimpleNamespace) -> mx.array:
        selected_blocks = selection.selected_blocks
        query_ends = selection.query_ends
        complete_counts = selection.complete_counts
        left_padding = selection.left_padding
        key_len = selection.key_len
        batch, seq_len, _ = selected_blocks.shape

        selected_token_indices = (
            left_padding[:, None, None, None]
            + selected_blocks[..., None] * self.compress_ratio
            + mx.arange(self.compress_ratio, dtype=mx.int32)[None, None, None]
        ).reshape(batch, seq_len, -1)
        valid = (selected_token_indices >= 0) & (selected_token_indices < key_len)
        selected_token_indices = mx.where(valid, selected_token_indices, key_len)
        selected_tokens = mx.put_along_axis(
            mx.zeros((batch, seq_len, key_len + 1), dtype=mx.bool_),
            selected_token_indices,
            valid,
            axis=-1,
        )[..., :key_len]

        token_indices = mx.arange(key_len)
        tail_starts = left_padding[:, None] + complete_counts * self.compress_ratio
        tail = (token_indices[None, None, :] >= tail_starts[..., None]) & (
            token_indices[None, None, :] < query_ends[..., None]
        )
        causal = (token_indices[None, None, :] >= left_padding[:, None, None]) & (
            token_indices[None, None, :] < query_ends[..., None]
        )
        use_sparse = complete_counts > self.block_topk
        return mx.where(use_sparse[..., None], selected_tokens | tail, causal)[:, None]


class Qwen4Attention(nn.Module):
    def __init__(self, config: Qwen4TextConfig) -> None:
        super().__init__()
        dim = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(
            dim, self.num_attention_heads * self.head_dim * 2, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            dim, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            dim, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim, dim, bias=config.attention_bias
        )
        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        rp = config.rope_parameters or {}
        self.rotary_emb = build_mrope(
            int(self.head_dim * float(rp["partial_rotary_factor"])),
            max_position_embeddings=config.max_position_embeddings,
            base=float(rp["rope_theta"]),
            mrope_section=rp["mrope_section"],
            rope_parameters=rp,
        )
        self.indexer = Qwen4QSAIndexer(config, self.rotary_emb)
        self._heylook_qsa_sdpa_rows = 0
        self._heylook_qsa_sdpa_dtype: Any = None
        self._fused_qkv: Optional[FusedQuantizedLinears] = None

    def try_fuse_qkv(self) -> bool:
        fused = fuse_quantized_linears(
            (self.q_proj, self.k_proj, self.v_proj), rebind_slices=True
        )
        self._fused_qkv = fused
        return fused is not None

    def _prepare_projected_qkv(
        self,
        q_proj_output: mx.array,
        keys: mx.array,
        values: mx.array,
        cache: Any,
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        mask: Any,
    ):
        batch, seq_len, _ = q_proj_output.shape
        queries, gate = mx.split(
            q_proj_output.reshape(batch, seq_len, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(batch, seq_len, -1)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(
            keys.reshape(batch, seq_len, self.num_key_value_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = values.reshape(batch, seq_len, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )

        cache_offset = int(cache.offset) if cache is not None else 0
        kv_seq_len = keys.shape[-2] + (cache_offset + 1 if cache is not None else 0)
        if position_ids is None:
            pos = mx.arange(cache_offset, cache_offset + seq_len)
            position_ids = mx.tile(mx.expand_dims(pos, axis=0), (3, batch, 1))

        if position_embeddings is None:
            queries, keys = self.rotary_emb.apply_rotary(
                queries, keys, position_ids, unsqueeze_dim=1
            )
        else:
            cos, sin = position_embeddings
            queries, keys = apply_multimodal_rotary_pos_emb(queries, keys, cos, sin)

        if isinstance(mask, mx.array):
            mask = mask[..., : int(kv_seq_len)]
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)
        return queries, keys, values, gate, mask

    def __call__(
        self,
        x: mx.array,
        mask: Any = None,
        cache: Any = None,
        position_ids: Optional[mx.array] = None,
        position_embeddings: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        batch, seq_len, _ = x.shape
        selection = self.indexer.select(x, cache, position_ids)
        if self._fused_qkv is not None:
            q_proj_out, keys, values = self._fused_qkv.project(x)
        else:
            q_proj_out, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        if selection is None:
            queries, keys, values, gate, mask = self._prepare_projected_qkv(
                q_proj_out, keys, values, cache, position_ids, position_embeddings, mask
            )
            out = scaled_dot_product_attention(
                queries, keys, values, cache=cache, scale=self.scale, mask=mask
            )
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1) * mx.sigmoid(gate))

        standard_causal = mask is None or mask == "causal"
        sparse_candidate = selection.zero_padding and standard_causal
        qsa_mask = None if sparse_candidate else self.indexer.build_mask(selection)
        if qsa_mask is not None:
            if standard_causal:
                mask = qsa_mask
            elif isinstance(mask, mx.array):
                mask = (
                    mask & qsa_mask
                    if mask.dtype == mx.bool_
                    else mask + mx.where(qsa_mask, 0.0, -mx.inf).astype(mask.dtype)
                )
        queries, keys, values, gate, mask = self._prepare_projected_qkv(
            q_proj_out,
            keys,
            values,
            cache,
            position_ids,
            position_embeddings,
            None if sparse_candidate else mask,
        )
        out = dispatch_qsa_attention(
            queries,
            keys,
            values,
            selection.selected_blocks,
            selection.query_ends,
            cache=cache,
            scale=self.scale,
            block_size=self.indexer.compress_ratio,
            causal=standard_causal,
            mask=mask,
            mask_factory=lambda: self.indexer.build_mask(selection),
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1) * mx.sigmoid(gate))


@lru_cache(maxsize=None)
def _qwen4_hyper_pointwise(hc_count: int, hidden_size: int):
    @partial(mx.compile, shapeless=True)
    def activate(projected: mx.array) -> mx.array:
        return nn.silu(projected / hc_count)

    @partial(mx.compile, shapeless=True)
    def _mix_streams_4d(proj_4d: mx.array, normed_4d: mx.array) -> mx.array:
        return mx.mean(mx.sigmoid(proj_4d) * normed_4d, axis=-2)

    def mix_streams(projected: mx.array, normed: mx.array) -> mx.array:
        proj_4d = projected.reshape(*projected.shape[:-1], hc_count, hidden_size)
        normed_4d = normed.reshape(*normed.shape[:-1], hc_count, hidden_size)
        return _mix_streams_4d(proj_4d, normed_4d)

    @partial(mx.compile, shapeless=True)
    def injection_gate(projected: mx.array) -> mx.array:
        return 2 * mx.sigmoid(projected / hc_count)

    return activate, mix_streams, injection_gate


@partial(mx.compile, shapeless=True)
def _qwen4_inject_4d(
    branch: mx.array, hyper_4d: mx.array, injection_weights: mx.array
) -> mx.array:
    return hyper_4d + branch[..., None, :] * injection_weights[..., None]


def _qwen4_inject(
    branch: mx.array, hyper_input: mx.array, injection_weights: mx.array
) -> mx.array:
    hyper_4d = hyper_input.reshape(
        *branch.shape[:-1], injection_weights.shape[-1], branch.shape[-1]
    )
    return _qwen4_inject_4d(branch, hyper_4d, injection_weights).reshape(
        *hyper_input.shape
    )


class Qwen4GatedResidual(nn.Module):
    def __init__(self, config: Qwen4TextConfig, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.input_mix_weight_down = nn.Linear(
            hc_hidden_size, config.hc_lowrank, bias=False
        )
        self.input_mix_weight_up = nn.Linear(
            config.hc_lowrank, hc_hidden_size, bias=False
        )
        if use_combine:
            self.block_inject_weight = nn.Linear(
                hc_hidden_size, self.hc_count, bias=False
            )
        self._heylook_hc_plain_rows = 0
        self._heylook_hc_plain_dtype: Any = None
        self._heylook_hc_fused: Any = None
        self._heylook_hc_fused_rows = 0
        self._heylook_hc_fused_dtype: Any = None

    def __call__(self, hyper_input: mx.array):
        normed = self.hc_norm(hyper_input)
        activate, mix_streams, injection_gate = _qwen4_hyper_pointwise(
            self.hc_count, self.hidden_size
        )
        fused = self._heylook_hc_fused
        seq_len = int(hyper_input.shape[1]) if hyper_input.ndim == 3 else 0
        if (
            not self.training
            and fused is not None
            and "block_inject_weight" in self
            and 1 <= seq_len <= self._heylook_hc_fused_rows
            and hyper_input.dtype == self._heylook_hc_fused_dtype
        ):
            raw = mx.quantized_matmul(
                normed,
                fused.weight,
                scales=fused.scales,
                biases=fused.biases,
                transpose=True,
                group_size=fused.group_size,
                bits=fused.bits,
                mode=fused.mode,
            )
            mix, injection_weights = qwen4_hc_split_gates(
                int(self.hc_count), fused.down_out
            )(raw)
            return mix_streams(self.input_mix_weight_up(mix), normed), hyper_input, injection_weights
        mix = activate(self.input_mix_weight_down(normed))
        mixed_input = mix_streams(self.input_mix_weight_up(mix), normed)
        if "block_inject_weight" not in self:
            return mixed_input
        injection = _row_invariant_quantized_projection(self.block_inject_weight, normed)
        return mixed_input, hyper_input, injection_gate(injection)


class Qwen4MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self._fused_gate_up: Optional[FusedQuantizedLinears] = None

    def try_fuse_gate_up(self) -> bool:
        fused = fuse_quantized_linears(
            (self.gate_proj, self.up_proj), rebind_slices=True
        )
        self._fused_gate_up = fused
        return fused is not None

    def __call__(self, x: mx.array) -> mx.array:
        if self._fused_gate_up is not None:
            gate, up = self._fused_gate_up.project(x)
            return self.down_proj(swiglu(gate, up))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class Qwen4SparseMoeBlock(nn.Module):
    def __init__(self, args: Qwen4TextConfig) -> None:
        super().__init__()
        dim = args.hidden_size
        self.num_experts = args.num_experts
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob
        self.gate = nn.Linear(dim, self.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(dim, args.moe_intermediate_size, self.num_experts)
        self.shared_expert = Qwen4MLP(dim, args.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(dim, 1, bias=False)
        self._heylook_moe_fused_bound = False

    def _shared_expert_scale(self, x: mx.array) -> mx.array:
        return mx.sigmoid(_row_invariant_quantized_projection(self.shared_expert_gate, x))

    def __call__(self, x: mx.array) -> mx.array:
        if (
            not self.training
            and self._heylook_moe_fused_bound
            and x.ndim == 3
            and 1 <= int(x.shape[0]) * int(x.shape[1]) <= WINDOW_MAX_ROWS
        ):
            out = run_fused_qwen4_moe(self, x)
            if out is not None:
                return out
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
        return y + self._shared_expert_scale(x) * self.shared_expert(x)


class ShardedEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, dims: int, num_shards: int) -> None:
        super().__init__()
        if num_shards <= 0 or num_shards > num_embeddings:
            raise ValueError("num_shards must be in [1, num_embeddings]")
        base, remainder = divmod(num_embeddings, num_shards)
        self.shard_sizes = tuple(
            base + (1 if i < remainder else 0) for i in range(num_shards)
        )
        self.shards = [nn.Embedding(size, dims) for size in self.shard_sizes]
        offsets = [0]
        for size in self.shard_sizes:
            offsets.append(offsets[-1] + size)
        self.shard_offsets = tuple(offsets)
        self.dims = dims

    def lookup_host_indices(
        self, host_indices: list[int], out_shape: tuple[int, ...]
    ) -> mx.array:
        if not host_indices:
            return self.shards[0](mx.array([], dtype=mx.int32)).reshape(
                *out_shape, self.dims
            )
        total = self.shard_offsets[-1]
        if any(idx < 0 or idx >= total for idx in host_indices):
            raise IndexError("embedding index is outside the sharded vocabulary")
        offsets = self.shard_offsets
        shards = self.shards
        shard_indices = [bisect_right(offsets, idx) - 1 for idx in host_indices]
        if len(set(shard_indices)) == len(shard_indices):
            rows = [
                shards[s](mx.array([idx - offsets[s]], dtype=mx.int32))
                for s, idx in zip(shard_indices, host_indices)
            ]
            return mx.concatenate(rows, axis=0).reshape(*out_shape, self.dims)
        by_shard: dict[int, list[tuple[int, int]]] = {}
        for pos, (s, idx) in enumerate(zip(shard_indices, host_indices)):
            by_shard.setdefault(s, []).append((pos, idx - offsets[s]))
        chunks = []
        inv_perm = [0] * len(host_indices)
        cursor = 0
        for s, pairs in by_shard.items():
            chunks.append(shards[s](mx.array([loc for _, loc in pairs], dtype=mx.int32)))
            for pos, _ in pairs:
                inv_perm[pos] = cursor
                cursor += 1
        stacked = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
        return mx.take(stacked, mx.array(inv_perm, dtype=mx.int32), axis=0).reshape(
            *out_shape, self.dims
        )

    def __call__(self, indices: mx.array) -> mx.array:
        flat = indices.reshape(-1)
        mx.eval(flat)
        return self.lookup_host_indices([int(i) for i in flat.tolist()], tuple(indices.shape))


class Qwen4NGramEmbedding(nn.Module):
    def __init__(
        self,
        config: Qwen4TextConfig,
        embedding_dim: int,
        layer_idx: int,
        ple_layer_index: int,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.seed = config.seed
        eos = config.eos_token_id
        self.eos_token_id = eos[0] if isinstance(eos, list) else eos

        head_vocab_sizes, head_offsets = rebuild_ngram_head_layout(
            config.ngram_vocab_size_base, self.ngram_heads, ple_layer_index
        )
        total_vocab_size = sum(head_vocab_sizes)

        self.layer_multipliers = mx.array(
            rebuild_layer_multipliers(
                self.unigram_vocab_size, self.ngram_size, ple_layer_index, self.seed
            ),
            dtype=mx.int64,
        )
        self.ngram_heads_vocab_sizes = mx.array(head_vocab_sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(head_offsets, dtype=mx.int64)
        self._heylook_ple_consts: Optional[tuple[tuple[int, ...], ...]] = None

        divisor = config.make_ngram_vocab_size_divisible_by
        padded_vocab_size = math.ceil(total_vocab_size / divisor) * divisor
        if config.ple_storage:
            from .ple_storage import QuantizedMMapNGramEmbedding

            manifest = config.ple_storage.get("manifest")
            if not manifest:
                raise ValueError("ple_storage requires a manifest path")
            self.ngram_embedding: Any = QuantizedMMapNGramEmbedding(
                manifest, cache_rows=config.ple_storage.get("cache_rows")
            )
            if self.ngram_embedding.row_count not in (total_vocab_size, padded_vocab_size):
                raise ValueError(
                    f"external PLE row count {self.ngram_embedding.row_count} does not "
                    f"match expected {total_vocab_size} or {padded_vocab_size}"
                )
            if self.ngram_embedding.row_width != embedding_dim // self.ngram_heads:
                raise ValueError("external PLE row width does not match config")
        else:
            self.ngram_embedding = ShardedEmbedding(
                padded_vocab_size,
                embedding_dim // self.ngram_heads,
                config.split_ngram_parts,
            )

    def _shift_right_ignore_eos(self, token_ids: mx.array, shift: int) -> mx.array:
        if shift == 0:
            return token_ids
        batch, seq_len = token_ids.shape
        positions = mx.arange(seq_len, dtype=mx.int64)
        eos_positions = mx.where(token_ids == self.eos_token_id, positions, -1)
        prev_eos_inc = mx.cummax(eos_positions, axis=1)
        prev_eos = mx.concatenate(
            [mx.full((batch, 1), -1, dtype=mx.int64), prev_eos_inc[:, :-1]], axis=1
        )
        pos_in_seg = positions[None] - (prev_eos + 1)
        src_pos = positions - shift
        gather_pos = mx.broadcast_to(mx.maximum(src_pos, 0)[None], (batch, seq_len))
        shifted = mx.take_along_axis(token_ids, gather_pos, axis=1)
        valid = (pos_in_seg >= shift) & (src_pos[None] >= 0)
        return mx.where(valid, shifted, self.eos_token_id)

    def __call__(self, input_ids: mx.array, cache: Any) -> mx.array:
        if (
            input_ids.ndim == 2
            and input_ids.shape[0] == 1
            and 1 <= input_ids.shape[1] <= _MAX_PLE_FAST_T
            and isinstance(self.ngram_embedding, ShardedEmbedding)
            and self.ngram_size >= 2
            and (cache is None or getattr(cache, "_lengths", None) is None)
        ):
            eos = int(self.eos_token_id)
            ctx_len = int(self.context_len)
            prev_ints = (
                [int(v) for v in cache[3][0].tolist()]
                if (cache is not None and cache[3] is not None)
                else [eos] * ctx_len
            )
            cur_ints = [int(v) for v in input_ids[0].tolist()]
            vocab_limit = int(self.unigram_vocab_size)
            if len(prev_ints) == ctx_len and all(
                0 <= t < vocab_limit for t in prev_ints + cur_ints
            ):
                history = prev_ints + cur_ints
                if cache is not None:
                    cache.update_window(3, mx.array([history], dtype=mx.int64), ctx_len)
                if self._heylook_ple_consts is None:
                    self._heylook_ple_consts = (
                        tuple(int(v) for v in self.layer_multipliers.tolist()),
                        tuple(int(v) for v in self.ngram_heads_vocab_sizes.tolist()),
                        tuple(int(v) for v in self.ngram_heads_offsets.tolist()),
                    )
                multipliers, head_sizes, head_offsets = self._heylook_ple_consts
                prev_eos = -1
                seg_starts = []
                for pos, tok in enumerate(history):
                    seg_starts.append(prev_eos + 1)
                    if tok == eos:
                        prev_eos = pos
                host_indices: list[int] = []
                for p in range(ctx_len, len(history)):
                    seg_start = seg_starts[p]
                    shifted = [
                        history[p - s] if (p - s >= seg_start and p - s >= 0) else eos
                        for s in range(self.ngram_size)
                    ]
                    mixed = shifted[0] * multipliers[0]
                    for ngram in range(2, self.ngram_size + 1):
                        mixed ^= shifted[ngram - 1] * multipliers[ngram - 1]
                        start = (ngram - 2) * self.heads_per_ngram
                        for h in range(start, start + self.heads_per_ngram):
                            host_indices.append((mixed % head_sizes[h]) + head_offsets[h])
                t_len = len(cur_ints)
                return self.ngram_embedding.lookup_host_indices(
                    host_indices, (1, t_len, self.ngram_heads)
                ).reshape(1, t_len, -1)

        input_ids = input_ids.astype(mx.int64)
        batch = input_ids.shape[0]
        previous_context = (
            cache[3]
            if (cache is not None and cache[3] is not None)
            else mx.full((batch, self.context_len), self.eos_token_id, dtype=mx.int64)
        )
        token_history = mx.concatenate([previous_context, input_ids], axis=-1)
        if cache is not None:
            cache.update_window(3, token_history, self.context_len)
        shifted_tokens = [
            self._shift_right_ignore_eos(token_history, s) for s in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mixed_ids = mx.bitwise_xor(
                    mixed_ids, shifted_tokens[pos] * self.layer_multipliers[pos]
                )
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            blocks.append((mixed_ids[..., None] % sizes[None, None]) + offsets[None, None])
        ngram_ids = mx.concatenate(blocks, axis=-1)[:, -input_ids.shape[1] :]
        embeddings = self.ngram_embedding(ngram_ids)
        return embeddings.reshape(*embeddings.shape[:-2], -1)


class Qwen4PLELayer(nn.Module):
    def __init__(
        self, config: Qwen4TextConfig, layer_idx: int, ple_layer_index: int
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4NGramEmbedding(
            config, config.ple_embed_dim or config.hidden_size, layer_idx, ple_layer_index
        )
        self.key_proj = nn.Linear(
            config.ple_embed_dim or config.hidden_size, hc_hidden_size, bias=False
        )
        self.value_proj = nn.Linear(
            config.ple_embed_dim or config.hidden_size, self.hidden_size, bias=False
        )
        self.norm_key = Qwen4RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.norm_query = Qwen4RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.norm_conv = Qwen4RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.conv_dilation = config.ngram_size
        self.short_conv_state_len = (config.ple_conv_kernel_size - 1) * self.conv_dilation
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=config.ple_conv_kernel_size,
            dilation=self.conv_dilation,
            groups=hc_hidden_size,
            bias=False,
        )

    def _short_conv(self, x: mx.array, cache: Any) -> mx.array:
        batch = x.shape[0]
        state = (
            cache[2]
            if (cache is not None and cache[2] is not None)
            else mx.zeros((batch, self.short_conv_state_len, x.shape[-1]), dtype=x.dtype)
        )
        conv_input = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache.update_window(2, conv_input, self.short_conv_state_len)
        return nn.silu(self.conv1d(conv_input))

    def __call__(
        self, hidden_states: mx.array, input_ids: mx.array, cache: Any, mask: Any
    ) -> mx.array:
        embeddings = self.ple_embedding(input_ids, cache)
        keys = self.norm_key(self.key_proj(embeddings)).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        values = self.value_proj(embeddings)
        queries = self.norm_query(hidden_states).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(self.hidden_size)
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated_values = (mx.sigmoid(gate) * values[..., None, :]).reshape(
            *hidden_states.shape
        )
        normed = self.norm_conv(gated_values)
        if isinstance(mask, mx.array) and mask.ndim == 2:
            gated_values = mx.where(mask[..., None], gated_values, 0)
            normed = mx.where(mask[..., None], normed, 0)
        return gated_values + self._short_conv(normed, cache)


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, config: Qwen4TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        if self.is_linear:
            self.linear_attn = Qwen4GatedDeltaNet(config)
        else:
            self.self_attn = Qwen4Attention(config)
        self.mlp: nn.Module = (
            Qwen4MLP(config.hidden_size, config.intermediate_size)
            if config.is_dense
            else Qwen4SparseMoeBlock(config)
        )
        ple_index = (
            config.ple_layer_ids.index(layer_idx + 1)
            if layer_idx + 1 in config.ple_layer_ids
            else None
        )
        if ple_index is not None:
            self.ple = Qwen4PLELayer(config, layer_idx, ple_index)
        self.attn_hyper_connection = Qwen4GatedResidual(config)
        self.mlp_hyper_connection = Qwen4GatedResidual(config)

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        mask: Any,
        cache: Any,
        position_ids: Optional[mx.array],
    ) -> mx.array:
        if "ple" in self:
            hidden_states = hidden_states + self.ple(
                hidden_states, input_ids, cache, mask
            )
        mixed, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
        branch = (
            self.linear_attn(mixed, mask=mask, cache=cache)
            if self.is_linear
            else self.self_attn(mixed, mask=mask, cache=cache, position_ids=position_ids)
        )
        hidden_states = _qwen4_inject(branch, hyper_input, injection_weights)
        mixed, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
        branch = self.mlp(mixed)
        return _qwen4_inject(branch, hyper_input, injection_weights)


class Qwen4Model(nn.Module):
    def __init__(self, config: Qwen4TextConfig) -> None:
        super().__init__()
        self.args = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            Qwen4DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        ]
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)
        self.ssm_idx = next((i for i, l in enumerate(self.layers) if l.is_linear), 0)
        self.fa_idx = next((i for i, l in enumerate(self.layers) if not l.is_linear), 0)
        self._heylook_dflash_capture_next_attn = False

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Any = None,
        cache: Any = None,
        position_ids: Optional[mx.array] = None,
        capture_layer_ids: Optional[Sequence[int]] = None,
        hidden_sink: Optional[list[mx.array]] = None,
        **kwargs: Any,
    ) -> mx.array:
        del kwargs
        hidden_states = (
            self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        )
        if cache is None:
            cache = [None] * len(self.layers)
        hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
        fa_mask = create_qwen4_attention_mask(hidden_states, cache[self.fa_idx])
        ssm_mask = create_qwen4_ssm_mask(hidden_states, cache[self.ssm_idx])
        if isinstance(mask, mx.array) and mask.ndim == 2:
            ssm_mask = mask

        capture = {int(i) for i in (capture_layer_ids or ())}
        want_next_attn = bool(
            hidden_sink is not None and capture and self._heylook_dflash_capture_next_attn
        )
        captured_by_id: dict[int, mx.array] = {}

        for index, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            if want_next_attn and (index - 1) in capture:
                if "ple" in layer:
                    hidden_states = hidden_states + layer.ple(
                        hidden_states, inputs, layer_cache, layer_mask
                    )
                mixed, hyper_input, injection_weights = layer.attn_hyper_connection(
                    hidden_states
                )
                captured_by_id[index - 1] = mixed
                branch = (
                    layer.linear_attn(mixed, mask=layer_mask, cache=layer_cache)
                    if layer.is_linear
                    else layer.self_attn(
                        mixed,
                        mask=layer_mask,
                        cache=layer_cache,
                        position_ids=position_ids,
                    )
                )
                hidden_states = _qwen4_inject(branch, hyper_input, injection_weights)
                mixed_mlp, hyper_input, injection_weights = layer.mlp_hyper_connection(
                    hidden_states
                )
                hidden_states = _qwen4_inject(
                    layer.mlp(mixed_mlp), hyper_input, injection_weights
                )
            else:
                hidden_states = layer(
                    hidden_states,
                    inputs,
                    mask=layer_mask,
                    cache=layer_cache,
                    position_ids=position_ids,
                )
                if hidden_sink is not None and not want_next_attn and index in capture:
                    captured_by_id[index] = self.hyper_connection_mixer(hidden_states)

        out = self.hyper_connection_mixer(hidden_states)
        if hidden_sink is not None:
            if capture_layer_ids == []:
                hidden_sink.append(hidden_states)
            elif capture:
                if want_next_attn and (len(self.layers) - 1) in capture:
                    captured_by_id[len(self.layers) - 1] = out
                for lid in capture_layer_ids or ():
                    if int(lid) in captured_by_id:
                        hidden_sink.append(captured_by_id[int(lid)])
        return out


class Qwen4BatchInvariantForward:
    """``B=1`` row-invariant Qwen4 forward path for decode and speculative verify."""

    @staticmethod
    def can_quantized_head(linear: Any) -> bool:
        return supports_optimized_affine_head(linear)

    @staticmethod
    def _linear(linear: Any, x: mx.array) -> mx.array:
        return quantized_head_logits(linear, x)

    @staticmethod
    def _linears(linears: Sequence[Any], x: mx.array) -> tuple[mx.array, ...]:
        return tuple(linear(x) for linear in linears)

    @staticmethod
    def _embedding_as_linear(embedding: Any, x: mx.array) -> mx.array:
        return target_verify_embedding_as_linear(embedding, x)

    def _hyper_connection_exact(self, module: Qwen4GatedResidual, hidden_states: mx.array):
        activate, mix_streams, injection_gate = _qwen4_hyper_pointwise(
            module.hc_count, module.hidden_size
        )
        normed = module.hc_norm(hidden_states)
        mix = activate(target_verify_linear(module.input_mix_weight_down, normed))
        mixed = mix_streams(target_verify_linear(module.input_mix_weight_up, mix), normed)
        if "block_inject_weight" not in module:
            return mixed
        injection = injection_gate(target_verify_linear(module.block_inject_weight, normed))
        return mixed, hidden_states, injection

    def _hyper_connection(self, module: Qwen4GatedResidual, hidden_states: mx.array):
        seq_len = int(hidden_states.shape[1]) if hidden_states.ndim == 3 else 0
        fused = module._heylook_hc_fused
        if (
            fused is not None
            and "block_inject_weight" in module
            and 1 <= seq_len <= module._heylook_hc_fused_rows
            and hidden_states.dtype == module._heylook_hc_fused_dtype
        ):
            normed = module.hc_norm(hidden_states)
            raw = mx.quantized_matmul(
                normed,
                fused.weight,
                scales=fused.scales,
                biases=fused.biases,
                transpose=True,
                group_size=fused.group_size,
                bits=fused.bits,
                mode=fused.mode,
            )
            mix, injection = qwen4_hc_split_gates(int(module.hc_count), fused.down_out)(raw)
            up_out = (
                module.input_mix_weight_up(mix)
                if 1 <= seq_len <= module._heylook_hc_plain_rows
                and hidden_states.dtype == module._heylook_hc_plain_dtype
                else self._linear(module.input_mix_weight_up, mix)
            )
            _, mix_streams, _ = _qwen4_hyper_pointwise(module.hc_count, module.hidden_size)
            return mix_streams(up_out, normed), hidden_states, injection

        if (
            2 <= seq_len <= module._heylook_hc_plain_rows
            and hidden_states.dtype == module._heylook_hc_plain_dtype
        ):
            activate, mix_streams, injection_gate = _qwen4_hyper_pointwise(
                module.hc_count, module.hidden_size
            )
            normed = module.hc_norm(hidden_states)
            mix = activate(module.input_mix_weight_down(normed))
            mixed = mix_streams(module.input_mix_weight_up(mix), normed)
            if "block_inject_weight" not in module:
                return mixed
            injection = injection_gate(module.block_inject_weight(normed))
            return mixed, hidden_states, injection

        return self._hyper_connection_exact(module, hidden_states)

    def _ple(
        self,
        module: Qwen4PLELayer,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: Any,
        mask: Any,
    ) -> mx.array:
        embeddings = module.ple_embedding(input_ids, cache)
        keys = module.norm_key(self._linear(module.key_proj, embeddings)).reshape(
            *hidden_states.shape[:-1], module.hc_count, module.hidden_size
        )
        values = self._linear(module.value_proj, embeddings)
        queries = module.norm_query(hidden_states).reshape(
            *hidden_states.shape[:-1], module.hc_count, module.hidden_size
        )
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(module.hidden_size)
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated_values = (mx.sigmoid(gate) * values[..., None, :]).reshape(*hidden_states.shape)
        normed = module.norm_conv(gated_values)
        if isinstance(mask, mx.array) and mask.ndim == 2:
            gated_values = mx.where(mask[..., None], gated_values, 0)
            normed = mx.where(mask[..., None], normed, 0)
        return gated_values + module._short_conv(normed, cache)

    def _gated_delta(
        self, layer: Qwen4GatedDeltaNet, inputs: mx.array, mask: Any, cache: Any
    ) -> mx.array:
        batch, seq_len, _ = inputs.shape
        if layer._fused_in_proj_4 is not None:
            mixed_qkv, z, b, a = layer._fused_in_proj_4.project(inputs)
        else:
            mixed_qkv, z, b, a = self._linears(
                (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a), inputs
            )
        z = z.reshape(batch, seq_len, -1, layer.head_v_dim)
        if cache is not None and cache[0] is not None and cache[0].shape[0] == batch:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (batch, layer.conv_kernel_size - 1, layer.conv_dim), dtype=inputs.dtype
            )
        if isinstance(mask, mx.array) and mask.shape[0] == batch:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        else:
            mask = None
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            cache.update_window(
                0, conv_input, layer.conv_kernel_size - 1, lengths=cache.lengths
            )
        if (
            seq_len == 1
            and conv_input.shape[1] == layer.conv_kernel_size
            and layer.conv1d.weight.dtype in (mx.bfloat16, mx.float16)
        ):
            conv_out = nn.silu(layer._causal_conv1d_decode(conv_input))
        elif seq_len > 1 and layer.conv1d.weight.dtype in (mx.bfloat16, mx.float16):
            weight = layer.conv1d.weight[:, :, 0].T.astype(mx.float32)
            conv_out = nn.silu(
                mx.concatenate(
                    [
                        decode_depthwise_conv(
                            conv_input[:, i : i + layer.conv_kernel_size], weight
                        )
                        for i in range(seq_len)
                    ],
                    axis=1,
                )
            )
        else:
            conv_out = nn.silu(layer.conv1d(conv_input))

        q_raw, k_raw, v_raw = mx.split(
            conv_out, [layer.key_dim, 2 * layer.key_dim], axis=-1
        )
        q = q_raw.reshape(batch, seq_len, layer.num_k_heads, layer.head_k_dim)
        k = k_raw.reshape(batch, seq_len, layer.num_k_heads, layer.head_k_dim)
        v = v_raw.reshape(batch, seq_len, layer.num_v_heads, layer.head_v_dim)
        q, k = _qwen4_normalize_gated_delta_qk(q, k)
        out, _ = gated_delta_update(
            q, k, v, a, b, layer.A_log, layer.dt_bias, mask=mask, use_kernel=True, cache=cache
        )
        if cache is not None and hasattr(cache, "advance"):
            cache.advance(seq_len)
        return self._linear(layer.out_proj, layer.norm(out, z).reshape(batch, seq_len, -1))

    def _attention(
        self,
        attention: Qwen4Attention,
        x: mx.array,
        mask: Any,
        cache: Any,
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
    ) -> mx.array:
        batch, seq_len, _ = x.shape
        if attention._fused_qkv is not None:
            q_proj_out, keys, values = attention._fused_qkv.project(x)
        else:
            q_proj_out, keys, values = self._linears(
                (attention.q_proj, attention.k_proj, attention.v_proj), x
            )
        queries, keys, values, gate, mask = attention._prepare_projected_qkv(
            q_proj_out, keys, values, cache, position_ids, position_embeddings, mask
        )
        kv_len = kv_sequence_length(keys)
        standard_causal = mask is None or mask == "causal"
        if seq_len == 1:
            out = scaled_dot_product_attention(
                queries, keys, values, cache=cache, scale=attention.scale, mask=mask
            )
        elif (
            standard_causal
            and 3 <= seq_len <= attention._heylook_qsa_sdpa_rows
            and queries.dtype == attention._heylook_qsa_sdpa_dtype
        ):
            q_pos = (kv_len - seq_len) + mx.arange(seq_len, dtype=mx.int32)[:, None]
            k_pos = mx.arange(kv_len, dtype=mx.int32)[None, :]
            bool_mask = (k_pos <= q_pos)[None, None, :, :]
            out = scaled_dot_product_attention(
                queries, keys, values, cache=cache, scale=attention.scale, mask=bool_mask
            )
        else:
            step_outs = []
            past = kv_len - seq_len
            for i in range(seq_len):
                end = past + i + 1
                step_mask = (
                    None
                    if standard_causal
                    else (mask[:, :, i : i + 1, :end] if isinstance(mask, mx.array) else mask)
                )
                step_outs.append(
                    scaled_dot_product_attention(
                        queries[:, :, i : i + 1, :],
                        slice_kv_sequence(keys, end),
                        slice_kv_sequence(values, end),
                        cache=cache,
                        scale=attention.scale,
                        mask=step_mask,
                    )
                )
            out = mx.concatenate(step_outs, axis=2)
        return self._linear(
            attention.o_proj,
            out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1) * mx.sigmoid(gate),
        )

    def _qsa_attention(
        self,
        attention: Qwen4Attention,
        hidden_states: mx.array,
        cache: Any,
        position_ids: Optional[mx.array],
        mask: Any,
    ) -> mx.array:
        past_index_len = getattr(cache, "index_offset", getattr(cache, "offset", 0))
        sparse_start = (attention.indexer.block_topk + 1) * attention.indexer.compress_ratio
        sparse_active = isinstance(past_index_len, int) and past_index_len + 1 >= sparse_start
        crosses_sparse = (
            isinstance(past_index_len, int)
            and past_index_len + 1 < sparse_start <= past_index_len + hidden_states.shape[1]
        )
        step = 1 if crosses_sparse else 2
        if hidden_states.shape[1] > step and (sparse_active or crosses_sparse):
            return mx.concatenate(
                [
                    self._qsa_attention(
                        attention,
                        hidden_states[:, i : i + step],
                        cache,
                        None if position_ids is None else position_ids[..., i : i + step],
                        None,
                    )
                    for i in range(0, hidden_states.shape[1], step)
                ],
                axis=1,
            )
        projected = self._linear(attention.indexer.index_qk_proj, hidden_states)
        if hidden_states.shape[1] > 2:
            qsa_mask = attention.indexer.from_projected(projected, cache, position_ids)
            if qsa_mask is not None:
                mask = (
                    qsa_mask
                    if (mask is None or mask == "causal")
                    else (
                        mask & qsa_mask
                        if isinstance(mask, mx.array) and mask.dtype == mx.bool_
                        else mask
                    )
                )
            return self._attention(attention, hidden_states, mask, cache, position_ids, None)

        selection = attention.indexer.select_from_projected(projected, cache, position_ids)
        if (
            selection is None
            or selection.key_len // attention.indexer.compress_ratio
            <= attention.indexer.block_topk
        ):
            return self._attention(attention, hidden_states, mask, cache, position_ids, None)

        batch, length, _ = hidden_states.shape
        if attention._fused_qkv is not None:
            q_proj, keys, values = attention._fused_qkv.project(hidden_states)
        else:
            q_proj, keys, values = self._linears(
                (attention.q_proj, attention.k_proj, attention.v_proj), hidden_states
            )
        queries, keys, values, gate, mask = attention._prepare_projected_qkv(
            q_proj, keys, values, cache, position_ids, None, None
        )
        out = dispatch_qsa_attention(
            queries,
            keys,
            values,
            selection.selected_blocks,
            selection.query_ends,
            cache=cache,
            scale=attention.scale,
            block_size=attention.indexer.compress_ratio,
            causal=True,
            mask=mask,
            mask_factory=lambda: attention.indexer.build_mask(selection),
            allow_sparse_decode=True,
        )
        return self._linear(
            attention.o_proj,
            out.transpose(0, 2, 1, 3).reshape(batch, length, -1) * mx.sigmoid(gate),
        )

    def _feed_forward(self, mlp: nn.Module, x: mx.array) -> mx.array:
        if isinstance(mlp, Qwen4SparseMoeBlock) and mlp._heylook_moe_fused_bound:
            out = run_fused_qwen4_moe(mlp, x, linear_fn=self._linear)
            if out is not None:
                return out
        if isinstance(mlp, Qwen4MLP):
            if mlp._fused_gate_up is not None:
                gate, up = mlp._fused_gate_up.project(x)
            else:
                gate, up = self._linears((mlp.gate_proj, mlp.up_proj), x)
            return self._linear(mlp.down_proj, swiglu(gate, up))
        if isinstance(mlp, Qwen4SparseMoeBlock):
            gates = mx.softmax(self._linear(mlp.gate, x), axis=-1, precise=True)
            k = mlp.top_k
            inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if mlp.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            y = (mlp.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
            if mlp.shared_expert._fused_gate_up is not None:
                sg, su = mlp.shared_expert._fused_gate_up.project(x)
                sgate = self._linear(mlp.shared_expert_gate, x)
            else:
                sg, su, sgate = self._linears(
                    (mlp.shared_expert.gate_proj, mlp.shared_expert.up_proj, mlp.shared_expert_gate),
                    x,
                )
            shared_y = self._linear(mlp.shared_expert.down_proj, swiglu(sg, su))
            return y + mx.sigmoid(sgate) * shared_y
        return mlp(x)

    def _run_model(
        self,
        model: Qwen4Model,
        inputs: mx.array,
        cache: Any,
        inputs_embeds: Optional[mx.array],
        position_ids: Optional[mx.array],
        *,
        capture_layer_ids: Optional[Sequence[int]] = None,
        capture_next_attn: bool = False,
    ) -> tuple[mx.array, dict[int, mx.array]]:
        hidden = model.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        hidden = mx.tile(hidden, (1, 1, model.args.hc_count))
        if cache is None:
            cache = [None] * len(model.layers)
        fa_mask = create_qwen4_attention_mask(hidden, cache[model.fa_idx])
        ssm_mask = create_qwen4_ssm_mask(hidden, cache[model.ssm_idx])
        capture = {int(i) for i in (capture_layer_ids or ())}
        captured_by_id: dict[int, mx.array] = {}
        for index, (layer, layer_cache) in enumerate(zip(model.layers, cache)):
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            if "ple" in layer:
                hidden = hidden + self._ple(layer.ple, hidden, inputs, layer_cache, layer_mask)
            mixed, hyper_input, injection = self._hyper_connection(
                layer.attn_hyper_connection, hidden
            )
            if capture_next_attn and (index - 1) in capture:
                captured_by_id[index - 1] = mixed
            branch = (
                self._gated_delta(layer.linear_attn, mixed, layer_mask, layer_cache)
                if layer.is_linear
                else self._qsa_attention(
                    layer.self_attn, mixed, layer_cache, position_ids, layer_mask
                )
            )
            hidden = _qwen4_inject(branch, hyper_input, injection)
            mixed_mlp, hyper_input, injection = self._hyper_connection(
                layer.mlp_hyper_connection, hidden
            )
            hidden = _qwen4_inject(self._feed_forward(layer.mlp, mixed_mlp), hyper_input, injection)
            if (not capture_next_attn) and index in capture:
                captured_by_id[index] = self._hyper_connection(
                    model.hyper_connection_mixer, hidden
                )
            mx.async_eval(hidden)
        return hidden, captured_by_id

    def __call__(
        self,
        language_model: "Qwen4LanguageModel",
        inputs: mx.array,
        *,
        cache: Any = None,
        inputs_embeds: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
        skip_logits: bool = False,
    ) -> Any:
        hidden, _ = self._run_model(
            language_model.model, inputs, cache, inputs_embeds, position_ids
        )
        logits_hidden = self._hyper_connection(
            language_model.model.hyper_connection_mixer, hidden
        )
        if skip_logits:
            logits = None
        elif language_model.args.tie_word_embeddings:
            logits = self._embedding_as_linear(
                language_model.model.embed_tokens, logits_hidden
            )
        else:
            logits = self._linear(language_model.lm_head, logits_hidden)
        return make_language_model_output(
            logits=logits, hidden_states=[hidden], shared_kv_states={}
        )


_FORWARD = Qwen4BatchInvariantForward()


class Qwen4LanguageModel(nn.Module):
    is_native_model = True
    runtime_capabilities = ModelRuntimeCapabilities(
        supports_mrope_suffix_embed=True,
        supports_dflash_verify=True,
    )
    _heylook_native_model = True
    _heylook_qwen4_suffix_embed = True

    def __init__(
        self, args: Qwen4TextConfig, config: Optional[Qwen4ModelConfig] = None
    ) -> None:
        super().__init__()
        self.args = args
        self.config = config
        self.model_type = args.model_type
        self.model = Qwen4Model(args)
        self._rope_deltas: Optional[mx.array] = None
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self._heylook_qwen4_dflash_bound = False
        self._kv_bits: Optional[int] = None
        self._kv_group_size: int = 64

    @property
    def layers(self) -> list[Qwen4DecoderLayer]:
        return self.model.layers

    def configure_kv_quantization(
        self, kv_bits: Optional[int], kv_group_size: int = 64
    ) -> bool:
        if kv_bits is not None and int(kv_bits) not in (4, 8):
            raise ValueError(f"kv_bits must be None, 4, or 8; got {kv_bits!r}")
        if int(kv_group_size) not in (32, 64):
            raise ValueError(
                f"kv_group_size must be 32 or 64; got {kv_group_size!r}"
            )
        self._kv_bits = None if kv_bits is None else int(kv_bits)
        self._kv_group_size = int(kv_group_size)
        return True

    def apc_key_dependencies(self) -> tuple[str, ...]:
        if self._kv_bits is None:
            return ()
        return (f"kv_bits={self._kv_bits}:gs={self._kv_group_size}",)

    def make_cache(self) -> list[Any]:
        return [
            make_arrays_cache(4 if "ple" in layer else 2)
            if layer.is_linear
            else make_qsa_kv_cache(
                kv_bits=self._kv_bits, kv_group_size=self._kv_group_size
            )
            for layer in self.layers
        ]

    def rollback_speculative_cache(
        self, caches: Sequence[Any], rollback_state: Any, accepted: Any, block_size: int
    ) -> int:
        return _rollback_speculative_cache(caches, rollback_state, accepted, block_size)

    def configure_dflash_capture(self, capture_mode: str = "next_attn") -> bool:
        self.model._heylook_dflash_capture_next_attn = capture_mode == "next_attn"
        self._heylook_qwen4_dflash_bound = True
        return True

    def bind_runtime_optimizations(self) -> bool:
        """Run load-time row-exact checks for HC plain/fused, dense SDPA, and fused MoE."""
        bound = False
        hc_modules = qwen4_hc_modules(self)
        if hc_modules:
            rows, dtype = qwen4_hc_exact_rows(
                _FORWARD, Qwen4BatchInvariantForward._hyper_connection_exact, hc_modules
            )
            for mod in hc_modules:
                mod._heylook_hc_plain_rows = rows
                mod._heylook_hc_plain_dtype = dtype
            if rows >= 2:
                logging.info(
                    "heylook#native-qwen4-hc-verify: row-exact up to %d positions in %s",
                    rows,
                    dtype,
                )
                bound = True
            pairs = [
                (m, f)
                for m in hc_modules
                if (f := build_fused_hc_down_inject(m)) is not None
            ]
            if pairs:
                frows, fdtype = qwen4_hc_fused_exact_rows(
                    _FORWARD,
                    Qwen4BatchInvariantForward._hyper_connection_exact,
                    pairs,
                    hyper_pointwise_fn=_qwen4_hyper_pointwise,
                )
                for mod, fused in pairs:
                    mod._heylook_hc_fused = fused if frows >= 1 else None
                    mod._heylook_hc_fused_rows = frows
                    mod._heylook_hc_fused_dtype = fdtype
                if frows >= 1:
                    logging.info(
                        "heylook#native-qwen4-hc-fused: exact up to %d positions across %d modules in %s",
                        frows,
                        len(pairs),
                        fdtype,
                    )
                    bound = True

        attns = qwen4_qsa_attentions(self)
        if attns:
            srows, sdtype = qwen4_dense_sdpa_exact_rows(attns)
            for attn in attns:
                attn._heylook_qsa_sdpa_rows = srows
                attn._heylook_qsa_sdpa_dtype = sdtype
            if srows >= 3:
                logging.info(
                    "heylook#native-qwen4-dense-verify-sdpa: exact up to %d positions in %s",
                    srows,
                    sdtype,
                )
                bound = True

        # Fuse sibling linears BEFORE bind_native_qwen4_moe_fused so MoE plans
        # record the final rebound shared-expert weight buffer IDs.
        for idx, layer in enumerate(self.model.layers):
            layer_fused = False
            if getattr(layer, "is_linear", False) and hasattr(layer, "linear_attn"):
                if layer.linear_attn.try_fuse_inputs():
                    bound = True
                    layer_fused = True
            elif hasattr(layer, "self_attn") and hasattr(layer.self_attn, "try_fuse_qkv"):
                if layer.self_attn.try_fuse_qkv():
                    bound = True
                    layer_fused = True
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, Qwen4MLP) and mlp.try_fuse_gate_up():
                bound = True
                layer_fused = True
            elif isinstance(mlp, Qwen4SparseMoeBlock) and mlp.shared_expert.try_fuse_gate_up():
                bound = True
                layer_fused = True
            if layer_fused and (idx + 1) % 4 == 0:
                mx.clear_cache()

        if not self.args.is_dense and bind_native_qwen4_moe_fused(self):
            bound = True

        if bound:
            mx.clear_cache()

        vc = getattr(self.config, "vision_config", None)
        if not getattr(vc, "deepstack_visual_indexes", None):
            self._heylook_qwen4_suffix_embed = True
            bound = True

        self._heylook_qwen4_runtime = bound
        return bound

    def get_rope_index(
        self,
        input_ids: mx.array,
        image_grid_thw: Optional[mx.array] = None,
        video_grid_thw: Optional[mx.array] = None,
        attention_mask: Optional[mx.array] = None,
    ) -> tuple[mx.array, mx.array]:
        batch_size, seq_length = input_ids.shape
        if self.config is None or (image_grid_thw is None and video_grid_thw is None):
            if attention_mask is not None:
                pos = mx.cumsum(attention_mask.astype(mx.int64), axis=-1) - 1
                max_pos = pos.max(axis=-1, keepdims=True)
                pos = mx.where(attention_mask == 0, mx.ones_like(pos), pos)
                deltas = max_pos + 1 - attention_mask.sum(axis=-1, keepdims=True)
            else:
                pos = mx.broadcast_to(
                    mx.arange(seq_length).reshape(1, -1), (batch_size, seq_length)
                )
                deltas = mx.zeros([batch_size, 1], dtype=input_ids.dtype)
            return pos, deltas

        spatial_merge = self.config.vision_config.spatial_merge_size
        image_tok = self.config.image_token_id
        video_tok = self.config.video_token_id
        vis_start = self.config.vision_start_token_id
        if video_grid_thw is not None:
            rows = []
            for thw in video_grid_thw.tolist():
                rows.extend([[1, thw[1], thw[2]]] * int(thw[0]))
            video_grid_thw = mx.array(rows, dtype=mx.int32)
        if attention_mask is None:
            attention_mask = mx.ones_like(input_ids)
        position_ids = mx.ones((3, batch_size, seq_length), dtype=input_ids.dtype)
        mrope_deltas = []
        img_i = vid_i = 0
        for i in range(batch_size):
            row_mask = attention_mask[i].tolist()
            toks = [t for t, keep in zip(input_ids[i].tolist(), row_mask) if keep == 1]
            vis_toks = [
                toks[idx + 1]
                for idx, t in enumerate(toks[:-1])
                if t == vis_start
            ]
            rem_img = sum(t == image_tok for t in vis_toks)
            rem_vid = sum(t == video_tok for t in vis_toks)
            pos_list: list[mx.array] = []
            st = 0
            for _ in range(rem_img + rem_vid):
                ed_img = toks.index(image_tok, st) if (rem_img > 0 and image_tok in toks) else len(toks) + 1
                ed_vid = toks.index(video_tok, st) if (rem_vid > 0 and video_tok in toks) else len(toks) + 1
                if ed_img < ed_vid:
                    t, h, w = image_grid_thw[img_i].tolist()
                    img_i += 1
                    rem_img -= 1
                    ed = ed_img
                else:
                    t, h, w = video_grid_thw[vid_i].tolist()
                    vid_i += 1
                    rem_vid -= 1
                    ed = ed_vid
                gt, gh, gw = int(t), int(h) // spatial_merge, int(w) // spatial_merge
                tlen = ed - st
                st_idx = pos_list[-1].max() + 1 if pos_list else 0
                pos_list.append(mx.broadcast_to(mx.arange(tlen).reshape(1, tlen), (3, tlen)) + st_idx)
                t_idx = mx.broadcast_to(mx.arange(gt).reshape(gt, 1), (gt, gh * gw)).flatten()
                h_idx = mx.broadcast_to(mx.arange(gh).reshape(1, gh, 1), (gt, gh, gw)).flatten()
                w_idx = mx.broadcast_to(mx.arange(gw).reshape(1, 1, gw), (gt, gh, gw)).flatten()
                pos_list.append(mx.stack([t_idx, h_idx, w_idx]) + tlen + st_idx)
                st = ed + gt * gh * gw
            if st < len(toks):
                st_idx = pos_list[-1].max() + 1 if pos_list else 0
                tlen = len(toks) - st
                pos_list.append(mx.broadcast_to(mx.arange(tlen).reshape(1, tlen), (3, tlen)) + st_idx)
            if not pos_list:
                mrope_deltas.append(0)
                continue
            llm_pos = mx.concatenate(pos_list, axis=1).reshape(3, -1)
            compact_max = llm_pos.max()
            compact = llm_pos.tolist()
            padded = [[1] * seq_length for _ in range(3)]
            ci = 0
            for col, keep in enumerate(row_mask):
                if keep == 1:
                    for d in range(3):
                        padded[d][col] = compact[d][ci]
                    ci += 1
            row_arr = mx.array(padded, dtype=position_ids.dtype)
            m = mx.broadcast_to(mx.array(row_mask, dtype=mx.bool_)[None, None, :], (3, 1, seq_length))
            new_row = mx.where(m, row_arr[:, None, :], position_ids[:, i : i + 1, :])
            position_ids = mx.concatenate(
                [position_ids[:, :i, :], new_row, position_ids[:, i + 1 :, :]], axis=1
            )
            mrope_deltas.append(compact_max + 1 - len(toks))
        return position_ids, mx.array(mrope_deltas).reshape(-1, 1)

    def _supports_batch_invariant_decode(self) -> bool:
        if self.args.tie_word_embeddings:
            return not isinstance(self.model.embed_tokens, nn.QuantizedEmbedding)
        return not isinstance(self.lm_head, nn.QuantizedLinear) or _FORWARD.can_quantized_head(
            self.lm_head
        )

    def _mtp_logits_hidden(self, hidden: mx.array) -> mx.array:
        hc_width = self.args.hc_count * self.args.hidden_size
        if hidden.shape[-1] == hc_width:
            return _FORWARD._hyper_connection(self.model.hyper_connection_mixer, hidden)
        return hidden

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        h = self._mtp_logits_hidden(hidden)
        head = (
            self.model.embed_tokens
            if self.args.tie_word_embeddings
            else self.lm_head
        )
        return quantized_head_logits(head, h)

    def speculative_argmax_from_hidden(self, hidden: mx.array) -> mx.array:
        h = self._mtp_logits_hidden(hidden)
        head = (
            self.model.embed_tokens
            if self.args.tie_word_embeddings
            else self.lm_head
        )
        return mx.argmax(quantized_head_logits(head, h), axis=-1).astype(mx.int32)

    def speculative_draft_hidden(self, hidden: mx.array) -> mx.array:
        expected = self.args.hc_count * self.args.hidden_size
        if hidden.ndim != 3 or hidden.shape[-1] != expected:
            raise ValueError(
                "Qwen4 MTP expects target hidden shape [batch, tokens, hc_count * hidden_size]."
            )
        return hidden

    def fused_greedy_decode(
        self, inputs: mx.array, cache: Any = None, logits_processors: Any = None, **kwargs: Any
    ) -> Optional[mx.array]:
        if (
            self.args.tie_word_embeddings
            or not _FORWARD.can_quantized_head(self.lm_head)
            or "bias" in self.lm_head
        ):
            return None
        token_mask = None
        if logits_processors:
            if not all(
                p and len(p) == 1 and callable(getattr(p[0], "prepare_next_token_mask", None))
                for p in logits_processors
            ):
                return None
            token_mask = mx.concatenate(
                [
                    p[0].prepare_next_token_mask(tok)
                    for p, tok in zip(logits_processors, inputs[:, -1].tolist())
                ],
                axis=0,
            )
            token_mask = pad_verify_token_mask(token_mask, self.lm_head.weight.shape[0])
        output = self(inputs, cache=cache, return_hidden=True, skip_logits=True, **kwargs)
        hidden = self._mtp_logits_hidden(output.hidden_states[-1])
        if token_mask is None:
            return mx.argmax(quantized_head_logits(self.lm_head, hidden), axis=-1).astype(
                mx.int32
            )
        sampled = target_verify_quantized_argmax(self.lm_head, hidden, token_mask=token_mask)
        if sampled is not None:
            return sampled
        raise RuntimeError("masked fused greedy decode became unsupported")

    def _verify_position_ids(self, inputs: mx.array, cache: Any) -> mx.array:
        batch, length = inputs.shape
        cache_offset = getattr(cache[self.model.fa_idx], "offset", 0)
        offsets = mx.full((batch,), int(cache_offset), dtype=mx.int64)
        if self._rope_deltas is not None:
            offsets = offsets + self._rope_deltas[:batch].reshape(-1).astype(mx.int64)
        pos = offsets[:, None] + mx.arange(length, dtype=mx.int64)[None]
        return pos

    def _speculative_verify(self, inputs: mx.array, cache: Any, sampler: Any = None):
        mx.async_eval([entry.state for entry in cache])
        pos = self._verify_position_ids(inputs, cache)
        transaction = start_speculative_cache(cache, inputs.shape[1])
        try:
            output = _FORWARD(
                self, inputs, cache=cache, position_ids=pos, skip_logits=sampler is None
            )
            hidden = output.hidden_states[-1]
            if sampler is None:
                return hidden, {}, transaction
            return hidden, {}, transaction, sampler(output.logits)
        except BaseException:
            transaction.abort()
            raise

    def speculative_verify_hidden(self, inputs: mx.array, cache: Any):
        return self._speculative_verify(inputs, cache)

    def speculative_verify_logits(self, inputs: mx.array, cache: Any, sampler: Any):
        return self._speculative_verify(inputs, cache, sampler)

    def chunked_prefill_policy(
        self,
        *,
        input_ids: Any = None,
        inputs_embeds: Any = None,
        prompt_cache: Any = None,
        draft_model: Any = None,
        draft_kind: Optional[str] = None,
        prefill_kwargs: Optional[dict[str, Any]] = None,
        span_safe_chunking: bool = False,
    ) -> bool:
        del (
            input_ids,
            inputs_embeds,
            prompt_cache,
            draft_model,
            draft_kind,
            prefill_kwargs,
            span_safe_chunking,
        )
        return True

    def verify_dflash(
        self,
        inputs: mx.array,
        cache: list[Any],
        capture_layer_ids: Sequence[int],
        *,
        skip_logits: bool = False,
    ):
        mx.async_eval([entry.state for entry in cache])
        pos = self._verify_position_ids(inputs, cache)
        transaction = start_speculative_cache(cache, inputs.shape[1])
        capture_next = bool(self.model._heylook_dflash_capture_next_attn)
        try:
            hidden, captured_by_id = _FORWARD._run_model(
                self.model,
                inputs,
                cache,
                None,
                pos,
                capture_layer_ids=capture_layer_ids,
                capture_next_attn=capture_next,
            )
            logits_hidden = _FORWARD._hyper_connection(
                self.model.hyper_connection_mixer, hidden
            )
            if capture_next and (len(self.model.layers) - 1) in {
                int(i) for i in capture_layer_ids
            }:
                captured_by_id[len(self.model.layers) - 1] = logits_hidden
            captured = [
                captured_by_id[int(i)]
                for i in capture_layer_ids
                if int(i) in captured_by_id
            ]
            if skip_logits:
                logits = None
            elif self.args.tie_word_embeddings:
                logits = _FORWARD._embedding_as_linear(
                    self.model.embed_tokens, logits_hidden
                )
            else:
                logits = _FORWARD._linear(self.lm_head, logits_hidden)
            return captured, logits_hidden, logits, transaction
        except BaseException:
            transaction.abort()
            raise

    _heylook_verify_dflash = verify_dflash

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Any = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> Any:
        position_ids = kwargs.pop("position_ids", None)
        pixel_values = kwargs.pop("pixel_values", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)
        video_grid_thw = kwargs.pop("video_grid_thw", None)
        attention_mask = kwargs.pop("attention_mask", None)
        capture_layer_ids = kwargs.pop("capture_layer_ids", None)
        speculative_verify = bool(kwargs.pop("speculative_verify", False))
        return_hidden = bool(kwargs.pop("return_hidden", False))
        return_shared_kv = bool(kwargs.pop("return_shared_kv", False))
        skip_logits = bool(kwargs.pop("skip_logits", False))
        rope_deltas_kw = kwargs.pop("rope_deltas", None)

        mtp_hidden = return_hidden and capture_layer_ids is None
        if mtp_hidden:
            capture_layer_ids = []

        if mask is None and attention_mask is not None and attention_mask.shape[-1] == inputs.shape[-1]:
            mask = attention_mask
        if pixel_values is not None:
            self._rope_deltas = None
        if rope_deltas_kw is not None:
            self._rope_deltas = rope_deltas_kw

        c0 = cache[self.model.fa_idx] if (cache and cache[self.model.fa_idx] is not None) else None
        cache_offset = int(cache_position_offset(c0)) if c0 is not None else 0

        if position_ids is not None:
            seq_len = inputs.shape[-1]
            if position_ids.shape[-1] > seq_len:
                position_ids = position_ids[..., cache_offset : cache_offset + seq_len]
        else:
            batch_size, seq_len = inputs.shape
            rope_mask = mask if (mask is not None and mask.shape[-1] == seq_len) else None
            if cache_offset == 0:
                position_ids, rope_deltas = self.get_rope_index(
                    inputs, image_grid_thw, video_grid_thw, rope_mask
                )
                if image_grid_thw is None and video_grid_thw is None:
                    rope_deltas = mx.zeros((batch_size, 1), dtype=rope_deltas.dtype)
                self._rope_deltas = rope_deltas
            else:
                # Positions continue from the cache offset, never from an earlier
                # call: a remembered copy put later prompt chunks at position 0.
                delta_src = self._rope_deltas if self._rope_deltas is not None else 0
                delta = mx.array(cache_offset + delta_src)
                if delta.ndim == 0:
                    delta = mx.expand_dims(delta, axis=0)
                if delta.shape[0] < batch_size:
                    delta = mx.tile(delta, (batch_size, 1))
                else:
                    delta = delta[:batch_size]
                position_ids = mx.add(
                    mx.broadcast_to(mx.arange(seq_len).reshape(1, -1), (batch_size, seq_len)),
                    delta,
                )
                if rope_deltas_kw is not None:
                    position_ids = mx.broadcast_to(position_ids[None, ...], (3, batch_size, seq_len))

        if (
            speculative_verify
            or (
                cache is not None
                and inputs.ndim == 2
                and inputs.shape[1] == 1
                and not capture_layer_ids
                and self._supports_batch_invariant_decode()
            )
        ):
            out = _FORWARD(
                self,
                inputs,
                cache=cache,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                skip_logits=skip_logits,
            )
            if not return_hidden:
                out.hidden_states = None
            return out

        hidden_sink: Optional[list[mx.array]] = [] if capture_layer_ids is not None else None
        out = self.model(
            inputs,
            mask=mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            capture_layer_ids=capture_layer_ids,
            hidden_sink=hidden_sink,
        )
        if return_hidden and not mtp_hidden:
            if hidden_sink is None:
                hidden_sink = []
            hidden_sink.append(out)
        if skip_logits:
            logits = None
        else:
            projection = (
                self.model.embed_tokens.as_linear
                if self.args.tie_word_embeddings
                else self.lm_head
            )
            logits = project_logits(out, projection, kwargs.get("logits_to_keep"))
        return make_language_model_output(
            logits=logits,
            hidden_states=hidden_sink,
            gdn_states=None,
            shared_kv_states={} if return_shared_kv else None,
        )

    @property
    def quant_predicate(self):
        def predicate(path: str, _module: Any):
            if ".ple.ple_embedding.ngram_embedding.shards." in path:
                return {"fallback_group_size": 32}
            if path.endswith("mlp.gate") or path.endswith("shared_expert_gate"):
                return {"group_size": 64, "bits": 8, "mode": "affine"}
            return True

        return predicate

    @property
    def cast_predicate(self):
        return lambda key: not key.endswith("A_log")


class Qwen4TextLanguageModel(Qwen4LanguageModel):
    def get_rope_index(
        self,
        input_ids: mx.array,
        image_grid_thw: Optional[mx.array] = None,
        video_grid_thw: Optional[mx.array] = None,
        attention_mask: Optional[mx.array] = None,
    ) -> tuple[mx.array, mx.array]:
        del image_grid_thw, video_grid_thw
        batch_size, seq_len = input_ids.shape
        if attention_mask is not None:
            pos = mx.cumsum(attention_mask.astype(mx.int64), axis=-1) - 1
            max_pos = pos.max(axis=-1, keepdims=True)
            pos = mx.where(attention_mask == 0, mx.ones_like(pos), pos)
            deltas = max_pos + 1 - attention_mask.sum(axis=-1, keepdims=True)
            return pos, deltas
        return (
            mx.broadcast_to(mx.arange(seq_len).reshape(1, -1), (batch_size, seq_len)),
            mx.zeros([batch_size, 1], dtype=input_ids.dtype),
        )
