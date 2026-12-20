"""Pure-MLX ``B=1`` Gemma 4 language model (31B Dense, 26B-A4B MoE, E2B/E4B PLE).

Zero ``mlx_vlm`` or ``providers/`` imports. Incorporates:
- Load-time QKV/QK and dense MLP ``gate_proj + up_proj`` weight fusion via
  ``fuse_quantized_linears(..., rebind_slices=True)`` (flat weight memory).
- Fused 2-launch Metal MoE kernel (``run_fused_gemma4_moe``) for ``1 <= M <= 8``
  with ``verified_one_expert_view`` (off-switch: ``HEYLOOK_GEMMA4_MOE_FUSED=0``).
- Adaptive multi-token QMV (4-bit split-K QMV + per-``T`` probed 8-bit QMV on
  wide MLPs and 262k tied ``embed_tokens`` head).
- Strict causal ``full_attention`` + SWA-only ``AND(sliding_window, OR(causal,
  blockwise))`` bidirectional vision overlay with span-safe chunked prefill.
- Native Metal ``window_size`` SDPA on ``BufferedRotatingKVCache`` without
  per-step ``.item()`` syncs or 4D mask materialization.
- FP32 router softmax (``mx.softmax(..., precise=True)``) + cached scaled norm.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.attention import (
    dequantize_kv_state,
    scaled_dot_product_attention,
)
from .._primitives.caches import (
    BufferedRotatingKVCache,
    ForkedPrefixKVCache,
    KVCache,
    RotatingKVCache,
    create_attention_mask,
    create_causal_mask,
    rollback_speculative_cache as _native_rollback_speculative_cache,
    start_speculative_cache,
)
from .._primitives.capabilities import mlx_sdpa_supports_window_size
from .._primitives.kernels.linear_kernels import (
    FusedQuantizedLinears,
    fuse_quantized_linears,
    quantized_head_logits,
)
from .._primitives.kernels.moe_kernels import (
    bind_native_gemma4_moe_fused,
    run_fused_gemma4_moe,
)
from .._primitives.moe import SwitchGLU
from .._primitives.protocol import LanguageModelOutput, ModelRuntimeCapabilities
from .._primitives.rope import initialize_rope
from .._primitives.verify_linear import (
    target_verify_embedding_as_linear,
    target_verify_linear,
)
from .config import Gemma4TextConfig, apply_per_layer_config


@partial(mx.compile, shapeless=True)
def geglu(gate: mx.array, x: mx.array) -> mx.array:
    return nn.gelu_approx(gate) * x


@partial(mx.compile, shapeless=True)
def logit_softcap(softcap: float, x: mx.array) -> mx.array:
    return mx.tanh(x / softcap) * softcap


class GeGLU(nn.Module):
    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return geglu(gate, x)


class RMSNormNoScale(nn.Module):
    """Parameter-free RMSNorm (``with_scale=False``)."""

    def __init__(self, dim: int = 0, eps: float = 1e-6) -> None:
        super().__init__()
        del dim
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, None, self.eps)


class RMSNormZeroShift(nn.Module):
    """Gemma 4 RMSNorm applying weight directly (no +1 offset)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


def _scalar_rope_offset(cache: Any) -> Any:
    if cache is None:
        return 0
    off = getattr(cache, "offset", None)
    if isinstance(off, int):
        return off
    return mx.array(off)


class Gemma4MLP(nn.Module):
    def __init__(self, config: Gemma4TextConfig, layer_idx: int = 0) -> None:
        super().__init__()
        first_kv_shared = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )
        is_kv_shared = layer_idx >= first_kv_shared > 0
        use_double = bool(getattr(config, "use_double_wide_mlp", False)) and is_kv_shared
        intermediate_size = (
            config.intermediate_size * 2 if use_double else config.intermediate_size
        )
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self._fused_gate_up: Optional[FusedQuantizedLinears] = None

    def try_fuse_gate_up(self) -> bool:
        fused = fuse_quantized_linears((self.gate_proj, self.up_proj), rebind_slices=True)
        self._fused_gate_up = fused
        return fused is not None

    def __call__(self, x: mx.array) -> mx.array:
        if self._fused_gate_up is not None:
            gate, up = self._fused_gate_up.project(x)
            return self.down_proj(geglu(gate, up))

        return self.down_proj(geglu(self.gate_proj(x), self.up_proj(x)))


class Gemma4Router(nn.Module):
    def __init__(self, config: Gemma4TextConfig) -> None:
        super().__init__()
        self.config = config
        self.eps = config.rms_norm_eps
        self.proj = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.scale = mx.ones((config.hidden_size,))
        self.per_expert_scale = mx.ones((config.num_experts,))
        self._root_size = float(config.hidden_size**-0.5)
        self._scaled_norm_weight: Optional[mx.array] = None
        self._scale_id: Optional[int] = None

    def precompute_scaled_norm(self) -> mx.array:
        norm_weight = self.scale * self._root_size
        mx.eval(norm_weight)
        self._scaled_norm_weight = norm_weight
        self._scale_id = id(self.scale)
        return norm_weight

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        if self._scale_id != id(self.scale) or self._scaled_norm_weight is None:
            norm_weight = self.scale * self._root_size
            self._scaled_norm_weight = norm_weight
            self._scale_id = id(self.scale)
        else:
            norm_weight = self._scaled_norm_weight

        x = mx.fast.rms_norm(x, norm_weight, self.eps)
        expert_scores = self.proj(x)
        top_k = int(self.config.top_k_experts)
        top_k_indices = mx.stop_gradient(
            mx.argpartition(expert_scores, kth=-top_k, axis=-1)[..., -top_k:]
        )
        top_k_weights = mx.take_along_axis(expert_scores, top_k_indices, axis=-1)
        top_k_weights = mx.softmax(top_k_weights, axis=-1, precise=True)
        top_k_weights = top_k_weights * self.per_expert_scale[top_k_indices]
        return top_k_indices, top_k_weights


class Gemma4Experts(nn.Module):
    def __init__(self, config: Gemma4TextConfig) -> None:
        super().__init__()
        self.switch_glu = SwitchGLU(
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts,
            activation=GeGLU(),
            bias=False,
            exact_tokenwise=True,
        )

    def __call__(
        self,
        x: mx.array,
        top_k_indices: mx.array,
        top_k_weights: mx.array,
    ) -> mx.array:
        fused = run_fused_gemma4_moe(self, x, top_k_indices, top_k_weights)
        if fused is not None:
            return fused
        out = self.switch_glu(x, top_k_indices)
        out = out * mx.expand_dims(top_k_weights, axis=-1)
        return out.sum(axis=-2)


class Gemma4Attention(nn.Module):
    def __init__(
        self,
        config: Gemma4TextConfig,
        layer_idx: int,
        *,
        kv_shared_only: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.sliding_window = int(config.sliding_window) if self.is_sliding else None

        dim = config.hidden_size
        self.head_dim = (
            config.global_head_dim
            if (not self.is_sliding and config.global_head_dim)
            else config.head_dim
        )
        self.use_k_eq_v = bool(config.attention_k_eq_v) and not self.is_sliding
        self.n_heads = config.num_attention_heads
        if (
            not self.is_sliding
            and config.num_global_key_value_heads is not None
            and (self.use_k_eq_v or config.per_layer_config is not None)
        ):
            self.n_kv_heads = config.num_global_key_value_heads
        else:
            self.n_kv_heads = config.num_key_value_heads
        self.scale = 1.0

        self.first_kv_shared_layer_idx = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )
        self.kv_shared_only = kv_shared_only
        self.is_kv_shared_layer = kv_shared_only or (
            layer_idx >= self.first_kv_shared_layer_idx
        )

        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if not self.is_kv_shared_layer:
            self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
            if not self.use_k_eq_v:
                self.v_proj = nn.Linear(
                    dim, self.n_kv_heads * self.head_dim, bias=False
                )
            self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.v_norm = RMSNormNoScale(self.head_dim, eps=config.rms_norm_eps)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)

        rope_params = (config.rope_parameters or {}).get(
            "sliding_attention" if self.is_sliding else "full_attention", {}
        )
        self.rope = initialize_rope(
            dims=self.head_dim,
            traditional=config.rope_traditional,
            base=rope_params.get("rope_theta", 10000.0),
            scaling_config=rope_params,
            max_position_embeddings=config.max_position_embeddings,
        )
        self._fused_qkv: Optional[FusedQuantizedLinears] = None

    def try_fuse_qkv(self) -> bool:
        if self.is_kv_shared_layer or not hasattr(self, "k_proj"):
            return False
        mods = (
            (self.q_proj, self.k_proj)
            if self.use_k_eq_v
            else (self.q_proj, self.k_proj, getattr(self, "v_proj", None))
        )
        if any(m is None for m in mods):
            return False
        fused = fuse_quantized_linears(mods, rebind_slices=True)
        self._fused_qkv = fused
        return fused is not None

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Any = None,
        shared_kv: Optional[tuple[mx.array, mx.array]] = None,
        offset: Any = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array], Any]:
        b, seq_len, _ = x.shape

        if shared_kv is None and self._fused_qkv is not None:
            parts = self._fused_qkv.project(x)
            queries = self.q_norm(
                parts[0].reshape(b, seq_len, self.n_heads, self.head_dim)
            )
            keys = parts[1].reshape(b, seq_len, self.n_kv_heads, self.head_dim)
            values = (
                keys
                if self.use_k_eq_v
                else parts[2].reshape(b, seq_len, self.n_kv_heads, self.head_dim)
            )
            offset = _scalar_rope_offset(cache)
            keys = self.rope(self.k_norm(keys).transpose(0, 2, 1, 3), offset=offset)
            values = self.v_norm(values).transpose(0, 2, 1, 3)
            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.q_norm(
                self.q_proj(x).reshape(b, seq_len, self.n_heads, self.head_dim)
            )
            if shared_kv is not None:
                keys, values = shared_kv
            else:
                keys = self.k_proj(x).reshape(b, seq_len, self.n_kv_heads, self.head_dim)
                values = (
                    keys
                    if self.use_k_eq_v
                    else self.v_proj(x).reshape(
                        b, seq_len, self.n_kv_heads, self.head_dim
                    )
                )
                offset = _scalar_rope_offset(cache)
                keys = self.rope(self.k_norm(keys).transpose(0, 2, 1, 3), offset=offset)
                values = self.v_norm(values).transpose(0, 2, 1, 3)
                if cache is not None:
                    keys, values = cache.update_and_fetch(keys, values)

        queries = self.rope(queries.transpose(0, 2, 1, 3), offset=offset)
        output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache=cache,
            scale=self.scale,
            mask=mask,
            window_size=self.sliding_window if self.is_sliding else None,
        )
        output = output.transpose(0, 2, 1, 3).reshape(b, seq_len, -1)
        return self.o_proj(output), (keys, values), offset


class Gemma4DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Gemma4TextConfig,
        layer_idx: int,
        *,
        kv_shared_only: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.enable_moe = bool(config.enable_moe_block)

        self.self_attn = Gemma4Attention(
            config, layer_idx, kv_shared_only=kv_shared_only
        )
        self.mlp = Gemma4MLP(config, layer_idx)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        if self.enable_moe:
            self.router = Gemma4Router(config)
            self.experts = Gemma4Experts(config)
            self.post_feedforward_layernorm_1 = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_feedforward_layernorm_2 = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.pre_feedforward_layernorm_2 = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

        self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        if self.hidden_size_per_layer_input:
            self.per_layer_input_gate = nn.Linear(
                config.hidden_size, self.hidden_size_per_layer_input, bias=False
            )
            self.per_layer_projection = nn.Linear(
                self.hidden_size_per_layer_input, config.hidden_size, bias=False
            )
            self.post_per_layer_input_norm = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

        self.layer_scalar = mx.ones((1,))

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Any = None,
        per_layer_input: Optional[mx.array] = None,
        shared_kv: Optional[tuple[mx.array, mx.array]] = None,
        offset: Any = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array], Any]:
        residual = x
        h, kvs, offset = self.self_attn(
            self.input_layernorm(x), mask, cache, shared_kv=shared_kv, offset=offset
        )
        h = residual + self.post_attention_layernorm(h)

        residual = h
        if self.enable_moe:
            h1 = self.post_feedforward_layernorm_1(
                self.mlp(self.pre_feedforward_layernorm(h))
            )
            top_k_indices, top_k_weights = self.router(residual)
            h2 = self.post_feedforward_layernorm_2(
                self.experts(
                    self.pre_feedforward_layernorm_2(residual),
                    top_k_indices,
                    top_k_weights,
                )
            )
            h = self.post_feedforward_layernorm(h1 + h2)
        else:
            h = self.post_feedforward_layernorm(
                self.mlp(self.pre_feedforward_layernorm(h))
            )
        h = residual + h

        if self.hidden_size_per_layer_input and per_layer_input is not None:
            residual = h
            gate = geglu(self.per_layer_input_gate(h), per_layer_input)
            h = self.post_per_layer_input_norm(self.per_layer_projection(gate))
            h = residual + h

        h = h * self.layer_scalar
        return h, kvs, offset


def _uses_bidirectional_vision(
    config: Gemma4TextConfig, token_types: Optional[mx.array]
) -> bool:
    """Return True when SWA layers apply bidirectional blockwise vision attention.

    Matches HF ``modeling_gemma4.get_block_sequence_ids_for_mask``: vision spans
    (``mm_token_type_ids`` in ``{1, 2}``) stay bidirectional even when causal
    audio tokens (``3``) are also present.
    """
    return (
        getattr(config, "use_bidirectional_attention", None) == "vision"
        and token_types is not None
        and bool(mx.any((token_types == 1) | (token_types == 2)).item())
    )


class Gemma4TextModel(nn.Module):
    def __init__(
        self, config: Gemma4TextConfig, *, kv_shared_only: bool = False
    ) -> None:
        super().__init__()
        apply_per_layer_config(config)
        self.config = config
        self.window_size = int(config.sliding_window)
        self.embed_scale = float(config.hidden_size**0.5)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        num_kv_shared = int(getattr(config, "num_kv_shared_layers", 0) or 0)
        first_kv_shared = config.num_hidden_layers - num_kv_shared
        self.layers = [
            Gemma4DecoderLayer(
                config,
                layer_idx=i,
                kv_shared_only=kv_shared_only
                or (num_kv_shared > 0 and i >= first_kv_shared),
            )
            for i in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.first_kv_shared_layer_idx = first_kv_shared
        self.previous_kvs = list(range(len(self.layers)))
        if num_kv_shared > 0:
            n_layers = len(self.layers)
            m = n_layers - num_kv_shared
            kvs_by_type: dict[str, int] = {}
            for i in range(m):
                kvs_by_type[self.layers[i].layer_type] = i
            for j in range(m, n_layers):
                self.previous_kvs[j] = kvs_by_type[self.layers[j].layer_type]

        self.hidden_size_per_layer_input = int(config.hidden_size_per_layer_input or 0)
        if self.hidden_size_per_layer_input:
            self.embed_tokens_per_layer = nn.Embedding(
                config.vocab_size_per_layer_input,
                config.num_hidden_layers * self.hidden_size_per_layer_input,
            )
            self.embed_tokens_per_layer_scale = float(
                self.hidden_size_per_layer_input**0.5
            )
            self.per_layer_input_scale = float(2.0**-0.5)
            self.per_layer_projection_scale = float(config.hidden_size**-0.5)
            self.per_layer_model_projection = nn.Linear(
                config.hidden_size,
                config.num_hidden_layers * self.hidden_size_per_layer_input,
                bias=False,
            )
            self.per_layer_projection_norm = RMSNormZeroShift(
                self.hidden_size_per_layer_input, eps=config.rms_norm_eps
            )
        else:
            self.embed_tokens_per_layer = None
            self.per_layer_input_scale = None
            self.per_layer_projection_scale = None
            self.per_layer_model_projection = None
            self.per_layer_projection_norm = None

    def get_per_layer_inputs(self, input_ids: mx.array) -> mx.array:
        result = self.embed_tokens_per_layer(input_ids) * self.embed_tokens_per_layer_scale
        return result.reshape(
            *input_ids.shape,
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )

    def project_per_layer_inputs(
        self,
        inputs_embeds: mx.array,
        per_layer_inputs: Optional[mx.array] = None,
    ) -> mx.array:
        proj = self.per_layer_model_projection(inputs_embeds) * self.per_layer_projection_scale
        proj = proj.reshape(
            *inputs_embeds.shape[:-1],
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )
        proj = self.per_layer_projection_norm(proj)
        if per_layer_inputs is None:
            return proj
        return (proj + per_layer_inputs) * self.per_layer_input_scale

    def _block_sequence_ids_for_mask(self, mm_token_type_ids: mx.array) -> mx.array:
        is_vision = (mm_token_type_ids == 1) | (mm_token_type_ids == 2)
        prev = mx.concatenate([mx.zeros_like(is_vision[:, :1]), is_vision[:, :-1]], axis=1)
        starts = is_vision & ~prev
        group_ids = mx.cumsum(starts.astype(mx.int32), axis=1) - 1
        return mx.where(is_vision, group_ids, mx.zeros_like(group_ids) - 1)

    def _apply_bidirectional_vision_overlay(
        self,
        base_mask: mx.array,
        mm_token_type_ids: mx.array,
    ) -> mx.array:
        """Apply HF Gemma 4's SWA-only ``AND(sliding_window, OR(causal, blockwise))`` mask."""
        q_len = int(mm_token_type_ids.shape[1])
        if int(base_mask.shape[-2]) != q_len:
            return base_mask
        k_len = int(base_mask.shape[-1])
        if k_len < q_len:
            return base_mask
        block_ids = self._block_sequence_ids_for_mask(mm_token_type_ids)
        q_blocks = mx.expand_dims(block_ids, -1)
        k_blocks = mx.expand_dims(block_ids, -2)
        same_block = (q_blocks != -1) & (q_blocks == k_blocks)
        if self.window_size > 0:
            q_idx = mx.arange(q_len)[:, None]
            k_idx = mx.arange(q_len)[None, :]
            # Matches HF masking_utils.sliding_window_overlay: kv_idx > q_idx - window.
            same_block = same_block & ((q_idx - k_idx) < self.window_size)
        if k_len > q_len:
            pad_cols = mx.zeros(
                (int(same_block.shape[0]), q_len, k_len - q_len), dtype=mx.bool_
            )
            full_overlay = mx.concatenate([pad_cols, same_block], axis=-1)
        else:
            full_overlay = same_block
        if base_mask.ndim == 4:
            full_overlay = mx.expand_dims(full_overlay, 1)
        elif base_mask.ndim == 2:
            full_overlay = full_overlay[0]
        return base_mask | full_overlay

    def _make_masks(
        self,
        h: mx.array,
        cache: list[Any],
        mm_token_type_ids: Optional[mx.array] = None,
    ) -> list[Any]:
        """Build deduplicated attention masks without per-step syncs or redundant 4D masks."""
        n = int(h.shape[1])
        use_bidirectional_vision = n > 1 and _uses_bidirectional_vision(
            self.config, mm_token_type_ids
        )
        native_window_sdpa = (
            not getattr(self.config, "exact_speculative_verify", False)
            and mlx_sdpa_supports_window_size()
        )
        mask: dict[str, Any] = {}
        masks: list[Any] = []
        for layer, c in zip(self.layers, cache):
            lt = layer.layer_type
            if lt not in mask:
                if lt == "full_attention":
                    # HF modeling_gemma4.py: full_attention stays strictly causal even on vision prompts.
                    if c is None or isinstance(c, KVCache) or (isinstance(c, ForkedPrefixKVCache) and n == 1):
                        m: Any = None if n == 1 else "causal"
                    else:
                        return_array = getattr(c, "left_padding", None) is not None
                        m = create_attention_mask(h, c, return_array=return_array)
                elif lt == "sliding_attention":
                    is_buf = (
                        isinstance(c, BufferedRotatingKVCache)
                        and c.max_size <= self.window_size
                        and c.keep == 0
                    )
                    is_plain = (
                        type(c) is RotatingKVCache
                        and c.max_size <= self.window_size
                        and c.keep == 0
                    )
                    unpadded_b1 = (not use_bidirectional_vision) and (
                        c is None
                        or is_buf
                        or is_plain
                        or (isinstance(c, ForkedPrefixKVCache) and n == 1)
                    )
                    can_native_win = (
                        native_window_sdpa
                        and (
                            c is None
                            or (not hasattr(c, "bits") and not hasattr(c, "dequantize"))
                        )
                    )
                    if unpadded_b1 and is_buf and n == 1:
                        drop = int(c._planned_drop(1))
                        buf_key_len = int(c._idx) - drop + 1
                        if buf_key_len <= self.window_size:
                            m = None
                        elif can_native_win:
                            m = "causal"
                        else:
                            m = create_attention_mask(
                                h, c, window_size=self.window_size, return_array=False
                            )
                    elif unpadded_b1 and (
                        n == 1
                        or can_native_win
                        or (
                            c is None
                            and n <= self.window_size
                        )
                        or (
                            is_buf
                            and (int(c._idx) - int(c._planned_drop(n)) + n)
                            <= self.window_size
                        )
                        or (
                            is_plain
                            and c.offset <= getattr(c, "_idx", 0)
                            and (min(c.max_size - 1, int(c.offset)) + n)
                            <= self.window_size
                        )
                    ):
                        m = None if n == 1 else "causal"
                    else:
                        c_pos = (
                            int(c.offset) > 0
                            if (c is not None and isinstance(getattr(c, "offset", 0), int))
                            else (
                                c is not None
                                and int(mx.max(mx.array(c.offset)).item()) > 0
                            )
                        )
                        return_array = (n > 1 and c_pos) or use_bidirectional_vision
                        m = create_attention_mask(
                            h, c, window_size=self.window_size, return_array=return_array
                        )
                else:
                    m = create_attention_mask(h, c, return_array=use_bidirectional_vision)

                if lt == "sliding_attention" and use_bidirectional_vision:
                    if isinstance(m, str) and m == "causal":
                        m = create_causal_mask(n, window_size=self.window_size)
                    if isinstance(m, mx.array):
                        m = self._apply_bidirectional_vision_overlay(m, mm_token_type_ids)
                mask[lt] = m
            masks.append(mask[lt])
        return masks

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[Any] = None,
        cache: Optional[list[Any]] = None,
        per_layer_inputs: Optional[mx.array] = None,
        mm_token_type_ids: Optional[mx.array] = None,
        token_type_ids: Optional[mx.array] = None,
        capture_layer_ids: Optional[list[int]] = None,
        hidden_sink: Optional[list[mx.array]] = None,
        shared_kv_sink: Optional[dict[str, Any]] = None,
        logits_to_keep: Optional[int] = None,
        **kwargs: Any,
    ) -> mx.array:
        if inputs_embeds is None:
            h = self.embed_tokens(inputs) * self.embed_scale
        else:
            h = inputs_embeds

        if self.hidden_size_per_layer_input:
            if inputs is not None and per_layer_inputs is None:
                per_layer_inputs = self.get_per_layer_inputs(inputs)
            elif per_layer_inputs is not None:
                target_len = int(h.shape[1])
                if int(per_layer_inputs.shape[1]) != target_len:
                    cache_offset = next(
                        (
                            int(c.offset)
                            for c in (cache or [])
                            if c is not None and hasattr(c, "offset")
                        ),
                        0,
                    )
                    max_start = max(int(per_layer_inputs.shape[1]) - target_len, 0)
                    start = min(cache_offset, max_start)
                    per_layer_inputs = per_layer_inputs[:, start : start + target_len]
            if per_layer_inputs is not None or inputs is not None:
                per_layer_inputs = self.project_per_layer_inputs(h, per_layer_inputs)

        if cache is None:
            cache = [None] * len(self.layers)
        elif len(cache) < len(self.layers):
            cache = list(cache) + [None] * (len(self.layers) - len(cache))

        if (
            isinstance(mask, mx.array)
            and mask.ndim == 2
            and int(mask.shape[0]) == int(h.shape[0])
            and int(mask.shape[1]) == int(h.shape[1])
            and int(h.shape[1]) > 1
            and int(h.shape[0]) != int(h.shape[1])
        ):
            mask = None
        if mask is None:
            if mm_token_type_ids is None:
                mm_token_type_ids = token_type_ids
            masks = self._make_masks(h, cache, mm_token_type_ids)
        else:
            masks = [mask] * len(self.layers)

        if per_layer_inputs is not None:
            pli_list: list[Optional[mx.array]] = [
                per_layer_inputs[:, :, i, :] for i in range(len(self.layers))
            ]
        else:
            pli_list = [None] * len(self.layers)

        capture_set = set(capture_layer_ids) if capture_layer_ids else set()
        keep = int(logits_to_keep) if logits_to_keep else 0
        trim_before_layer = self.first_kv_shared_layer_idx
        if hidden_sink is not None:
            if capture_set:
                trim_before_layer = max(trim_before_layer, max(capture_set) + 1)
            else:
                trim_before_layer = len(self.layers)

        trimmed_prefix = 0
        intermediates: list[tuple[Any, Any]] = [(None, None)] * len(self.layers)
        for idx, (layer, c, m, prev_idx, pli) in enumerate(
            zip(self.layers, cache, masks, self.previous_kvs, pli_list)
        ):
            if 0 < keep < int(h.shape[1]) and idx == trim_before_layer:
                trimmed_prefix = int(h.shape[1]) - keep
                h = h[:, -keep:, :]
            if pli is not None and int(pli.shape[1]) != int(h.shape[1]):
                pli = pli[:, -int(h.shape[1]) :, :]
            if isinstance(m, mx.array) and int(m.shape[-2]) != int(h.shape[1]):
                m = m[..., -int(h.shape[1]) :, :]
            kvs, offset = intermediates[prev_idx]
            if trimmed_prefix and offset is not None:
                offset = offset + trimmed_prefix
            h, kvs, offset = layer(
                h, m, c, per_layer_input=pli, shared_kv=kvs, offset=offset
            )
            intermediates[idx] = (kvs, offset)
            if hidden_sink is not None and idx in capture_set:
                hidden_sink.append(h)

        if shared_kv_sink is not None:
            for idx, layer in enumerate(self.layers):
                kvs, _ = intermediates[idx]
                if kvs is not None:
                    shared_kv_sink[layer.layer_type] = kvs

        if hidden_sink is not None and not capture_set:
            hidden_sink.append(h)

        if kwargs.pop("skip_final_norm", False):
            return h
        return self.norm(h)


class _ExactGemma4Verifier:
    """Singleton-equivalent Gemma 4 verification when ``exact_speculative_verify=True``."""

    def _attention(
        self,
        attn: Gemma4Attention,
        x: mx.array,
        mask: Any,
        cache: Any,
        shared_kv: Any = None,
        offset: Any = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array], Any]:
        b, length, _ = x.shape
        queries = attn.q_norm(
            target_verify_linear(attn.q_proj, x).reshape(
                b, length, attn.n_heads, attn.head_dim
            )
        )
        if shared_kv is not None:
            keys, values = shared_kv
        else:
            keys = target_verify_linear(attn.k_proj, x).reshape(
                b, length, attn.n_kv_heads, attn.head_dim
            )
            values = (
                keys
                if attn.use_k_eq_v
                else target_verify_linear(attn.v_proj, x).reshape(
                    b, length, attn.n_kv_heads, attn.head_dim
                )
            )
            offset = _scalar_rope_offset(cache)
            keys = attn.rope(attn.k_norm(keys).transpose(0, 2, 1, 3), offset=offset)
            values = attn.v_norm(values).transpose(0, 2, 1, 3)
            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)
        queries = attn.rope(queries.transpose(0, 2, 1, 3), offset=offset)
        if length > 1:
            prefix_length = int(keys.shape[-2]) - length
            steps = []
            for idx in range(length):
                end = prefix_length + idx + 1
                start = (
                    max(0, end - int(attn.sliding_window))
                    if attn.is_sliding and attn.sliding_window is not None
                    else 0
                )
                step_mask = (
                    mask[..., idx : idx + 1, start:end]
                    if isinstance(mask, mx.array) and mask.ndim >= 4
                    else None
                )
                steps.append(
                    scaled_dot_product_attention(
                        queries[:, :, idx : idx + 1, :],
                        keys[..., start:end, :],
                        values[..., start:end, :],
                        cache=cache,
                        scale=attn.scale,
                        mask=step_mask,
                    )
                )
            output = mx.concatenate(steps, axis=2)
        else:
            if (
                attn.is_sliding
                and attn.sliding_window is not None
                and int(keys.shape[-2]) > int(attn.sliding_window)
            ):
                start = int(keys.shape[-2]) - int(attn.sliding_window)
                k_step = keys[..., start:, :]
                v_step = values[..., start:, :]
                step_mask = (
                    mask[..., start:]
                    if isinstance(mask, mx.array) and mask.ndim >= 4
                    else mask
                )
            else:
                k_step, v_step, step_mask = keys, values, mask
            output = scaled_dot_product_attention(
                queries, k_step, v_step, cache=cache, scale=attn.scale, mask=step_mask
            )
        output = output.transpose(0, 2, 1, 3).reshape(b, length, -1)
        return target_verify_linear(attn.o_proj, output), (keys, values), offset

    def __call__(
        self,
        lm: "Gemma4LanguageModel",
        inputs: Optional[mx.array],
        *,
        cache: Optional[list[Any]] = None,
        inputs_embeds: Optional[mx.array] = None,
        per_layer_inputs: Optional[mx.array] = None,
        capture_layer_ids: Optional[list[int]] = None,
    ) -> LanguageModelOutput:
        model = lm.model
        hidden = (
            inputs_embeds
            if inputs_embeds is not None
            else model.embed_tokens(inputs) * model.embed_scale
        )
        if cache is None:
            cache = [None] * len(model.layers)
        elif len(cache) < len(model.layers):
            cache = list(cache) + [None] * (len(model.layers) - len(cache))

        if model.hidden_size_per_layer_input:
            if inputs is not None and per_layer_inputs is None:
                per_layer_inputs = model.get_per_layer_inputs(inputs)
            elif per_layer_inputs is not None:
                target_len = int(hidden.shape[1])
                if int(per_layer_inputs.shape[1]) != target_len:
                    cache_offset = next(
                        (
                            int(c.offset)
                            for c in cache
                            if c is not None and hasattr(c, "offset")
                        ),
                        0,
                    )
                    max_start = max(int(per_layer_inputs.shape[1]) - target_len, 0)
                    start = min(cache_offset, max_start)
                    per_layer_inputs = per_layer_inputs[:, start : start + target_len]
            if per_layer_inputs is not None or inputs is not None:
                per_layer_inputs = model.project_per_layer_inputs(hidden, per_layer_inputs)

        masks = model._make_masks(hidden, cache, None)
        capture_set = set(capture_layer_ids) if capture_layer_ids else set()
        sink: Optional[list[mx.array]] = [] if capture_layer_ids is not None else None
        intermediates: list[tuple[Any, Any]] = [(None, None)] * len(model.layers)
        for idx, (layer, c, m, prev_idx) in enumerate(
            zip(model.layers, cache, masks, model.previous_kvs)
        ):
            kvs, offset = intermediates[prev_idx]
            residual = hidden
            attn_out, kvs, offset = self._attention(
                layer.self_attn, layer.input_layernorm(hidden), m, c, kvs, offset
            )
            hidden = residual + layer.post_attention_layernorm(attn_out)
            residual = hidden
            if layer.enable_moe:
                h1 = layer.post_feedforward_layernorm_1(
                    layer.mlp(layer.pre_feedforward_layernorm(hidden))
                )
                top_k_indices, top_k_weights = layer.router(residual)
                h2 = layer.post_feedforward_layernorm_2(
                    layer.experts(
                        layer.pre_feedforward_layernorm_2(residual),
                        top_k_indices,
                        top_k_weights,
                    )
                )
                hidden = residual + layer.post_feedforward_layernorm(h1 + h2)
            else:
                normed = layer.pre_feedforward_layernorm(hidden)
                gate = target_verify_linear(layer.mlp.gate_proj, normed)
                up = target_verify_linear(layer.mlp.up_proj, normed)
                hidden = residual + layer.post_feedforward_layernorm(
                    target_verify_linear(layer.mlp.down_proj, geglu(gate, up))
                )
            if layer.hidden_size_per_layer_input and per_layer_inputs is not None:
                pli = per_layer_inputs[:, :, idx, :]
                residual = hidden
                gate = geglu(layer.per_layer_input_gate(hidden), pli)
                hidden = layer.post_per_layer_input_norm(layer.per_layer_projection(gate))
                hidden = residual + hidden
            if layer.layer_scalar is not None:
                hidden = hidden * layer.layer_scalar
            intermediates[idx] = (kvs, offset)
            if sink is not None and idx in capture_set:
                sink.append(hidden)
        if sink is not None and not capture_set:
            sink.append(hidden)
        hidden = model.norm(hidden)
        if getattr(lm, "lm_head", None) is not None:
            logits = target_verify_linear(lm.lm_head, hidden)
        else:
            logits = target_verify_embedding_as_linear(model.embed_tokens, hidden)
        if lm.final_logit_softcapping is not None:
            logits = logit_softcap(lm.final_logit_softcapping, logits)
        return LanguageModelOutput(logits=logits, hidden_states=sink)


_EXACT_VERIFIER = _ExactGemma4Verifier()


class Gemma4LanguageModel(nn.Module):
    is_native_model = True
    runtime_capabilities = ModelRuntimeCapabilities(
        prefers_buffered_rotating=True,
        uses_sdpa_window_size=True,
        supports_shared_kv_drafter=True,
    )
    _heylook_native_model = True
    _heylook_prefers_buffered_rotating = True
    _heylook_gemma4_runtime = True
    _heylook_uses_sdpa_window_size = True

    def __init__(self, config: Gemma4TextConfig) -> None:
        super().__init__()
        self.config = config
        self.args = config
        self.model_type = config.model_type
        self.model = Gemma4TextModel(config)
        self.tie_word_embeddings = bool(getattr(config, "tie_word_embeddings", True))
        self.lm_head: Optional[nn.Linear] = (
            None
            if self.tie_word_embeddings
            else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        )
        self.final_logit_softcapping = getattr(config, "final_logit_softcapping", None)

    def bind_runtime_optimizations(self) -> bool:
        """Fuse QKV/QK + dense MLP ``gate+up``, prebuild MoE plans, and cache router norm."""
        bound = False
        for idx, layer in enumerate(self.model.layers):
            layer_fused = False
            if layer.self_attn.try_fuse_qkv():
                bound = True
                layer_fused = True
            if layer.mlp.try_fuse_gate_up():
                bound = True
                layer_fused = True
            if layer.enable_moe:
                layer.router.precompute_scaled_norm()
                bound = True
            if layer_fused and (idx + 1) % 4 == 0:
                mx.clear_cache()
        if bind_native_gemma4_moe_fused(self):
            bound = True
        if bound:
            mx.clear_cache()
        return bound

    def logits_from_hidden(self, hidden: mx.array) -> mx.array:
        head = self.lm_head if self.lm_head is not None else self.model.embed_tokens
        logits = quantized_head_logits(head, hidden)
        if self.final_logit_softcapping is not None:
            logits = logit_softcap(self.final_logit_softcapping, logits)
        return logits

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        return self.logits_from_hidden(self.model.norm(hidden))

    def speculative_argmax_from_hidden(self, hidden: mx.array) -> mx.array:
        normed = self.model.norm(hidden)
        if self.final_logit_softcapping is not None and self.final_logit_softcapping <= 0:
            return mx.argmax(self.logits_from_hidden(normed), axis=-1).astype(mx.int32)
        head = self.lm_head if self.lm_head is not None else self.model.embed_tokens
        return mx.argmax(quantized_head_logits(head, normed), axis=-1).astype(mx.int32)

    def speculative_draft_hidden(self, hidden: mx.array) -> mx.array:
        return self.model.norm(hidden)

    def speculative_verify_hidden(
        self, inputs: mx.array, cache: list[Any]
    ) -> tuple[mx.array, dict[str, Any], Any]:
        transaction = start_speculative_cache(cache or [], int(inputs.shape[1]))
        shared_kv: dict[str, Any] = {}
        try:
            hidden = self.model(
                inputs,
                cache=cache,
                shared_kv_sink=shared_kv,
                skip_final_norm=True,
            )
            return hidden, shared_kv, transaction
        except BaseException:
            transaction.abort()
            raise

    def shared_kv_from_cache(self, caches: list[Any]) -> dict[str, Any]:
        selected = {
            layer.layer_type: c
            for layer, c in zip(self.model.layers, caches)
            if c is not None
        }
        shared: dict[str, Any] = {}
        for layer_type, c in selected.items():
            if getattr(c, "keys", None) is None or getattr(c, "values", None) is None:
                continue
            if isinstance(c, BufferedRotatingKVCache) and c.keep == 0:
                if isinstance(c.keys, tuple) or isinstance(c.values, tuple):
                    keys, values = dequantize_kv_state(c, *c.state[:2])
                    shared[layer_type] = (
                        keys[..., -c.max_size :, :],
                        values[..., -c.max_size :, :],
                    )
                else:
                    end = int(c._idx)
                    start = max(0, end - int(c.max_size))
                    shared[layer_type] = (
                        c.keys[..., start:end, :],
                        c.values[..., start:end, :],
                    )
            elif isinstance(c, RotatingKVCache):
                keys, values = c.state[:2]
                if keys is None or values is None:
                    continue
                keys, values = dequantize_kv_state(c, keys, values)
                keys = c._temporal_order(keys)[..., -int(c.max_size) :, :]
                values = c._temporal_order(values)[..., -int(c.max_size) :, :]
                shared[layer_type] = (keys, values)
            else:
                keys, values = c.state[:2]
                if keys is None or values is None:
                    continue
                shared[layer_type] = dequantize_kv_state(c, keys, values)
        return shared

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
        del input_ids, inputs_embeds, prompt_cache
        prefill_kwargs = prefill_kwargs or {}
        if getattr(self, "no_chunked_prefill", False):
            return False

        token_types = prefill_kwargs.get("mm_token_type_ids")
        if token_types is None:
            token_types = prefill_kwargs.get("token_type_ids")
        if _uses_bidirectional_vision(self.config, token_types):
            # Span-safe chunking guarantees no chunk boundary cuts an image span,
            # so SWA blockwise vision attention stays exact across chunked prefill.
            if not (
                span_safe_chunking
                or prefill_kwargs.get("_heylook_span_safe_chunking", False)
            ):
                return False

        if draft_model is not None:
            return (
                draft_kind == "mtp"
                and bool(prefill_kwargs.get("return_hidden", False))
                and bool(prefill_kwargs.get("return_shared_kv", False))
            )
        return True

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[Any] = None,
        cache: Optional[list[Any]] = None,
        per_layer_inputs: Optional[mx.array] = None,
        capture_layer_ids: Optional[list[int]] = None,
        **kwargs: Any,
    ) -> LanguageModelOutput:
        if kwargs.pop("speculative_verify", False):
            tokens = inputs if inputs is not None else inputs_embeds
            transaction = start_speculative_cache(cache or [], int(tokens.shape[1]))
            try:
                if getattr(self.config, "exact_speculative_verify", False):
                    output = _EXACT_VERIFIER(
                        self,
                        inputs,
                        cache=cache,
                        inputs_embeds=inputs_embeds,
                        per_layer_inputs=per_layer_inputs,
                        capture_layer_ids=capture_layer_ids,
                    )
                else:
                    output = self(
                        inputs,
                        inputs_embeds=inputs_embeds,
                        mask=mask,
                        cache=cache,
                        per_layer_inputs=per_layer_inputs,
                        capture_layer_ids=capture_layer_ids,
                        **kwargs,
                    )
                output.gdn_states = transaction
                return output
            except BaseException:
                transaction.abort()
                raise

        hidden_sink: Optional[list[mx.array]] = (
            []
            if capture_layer_ids is not None or kwargs.pop("return_hidden", False)
            else None
        )
        shared_kv_sink: Optional[dict[str, Any]] = (
            {} if kwargs.pop("return_shared_kv", False) else None
        )
        hidden_sink = kwargs.pop("hidden_sink", hidden_sink)
        shared_kv_sink = kwargs.pop("shared_kv_sink", shared_kv_sink)
        logits_to_keep = kwargs.pop("logits_to_keep", None)

        out = self.model(
            inputs,
            inputs_embeds=inputs_embeds,
            mask=mask,
            cache=cache,
            per_layer_inputs=per_layer_inputs,
            capture_layer_ids=capture_layer_ids,
            hidden_sink=hidden_sink,
            shared_kv_sink=shared_kv_sink,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )
        if logits_to_keep:
            out = out[:, -int(logits_to_keep) :, :]
        logits = self.logits_from_hidden(out)
        return LanguageModelOutput(
            logits=logits,
            hidden_states=hidden_sink,
            shared_kv_states=shared_kv_sink,
        )

    def rollback_speculative_cache(
        self,
        caches: list[Any],
        gdn_states: Any,
        accepted: Any,
        block_size: int,
    ) -> int:
        return _native_rollback_speculative_cache(caches, gdn_states, accepted, block_size)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        sanitized: dict[str, mx.array] = {}
        for k, v in weights.items():
            if "self_attn.rotary_emb" in k:
                continue
            if self._is_unused_shared_kv_weight(k):
                continue
            if any(
                s in k for s in ("input_max", "input_min", "output_max", "output_min")
            ):
                if "vision_tower" not in k and "audio_tower" not in k:
                    continue
            sanitized[k] = v
        return sanitized

    def _is_unused_shared_kv_weight(self, key: str) -> bool:
        prefix = "language_model.model.layers."
        if not key.startswith(prefix):
            return False
        parts = key[len(prefix) :].split(".")
        if len(parts) < 4 or parts[1] != "self_attn":
            return False
        try:
            layer_idx = int(parts[0])
        except ValueError:
            return False
        if layer_idx >= len(self.model.layers):
            return False
        attn = self.model.layers[layer_idx].self_attn
        if not getattr(attn, "is_kv_shared_layer", False):
            return False
        return parts[2] in {"k_proj", "v_proj", "k_norm", "v_norm"}

    @property
    def layers(self):
        return self.model.layers

    @property
    def head_dim(self) -> int:
        return self.config.head_dim

    @property
    def n_kv_heads(self) -> int:
        return self.config.num_key_value_heads

    @property
    def quant_predicate(self):
        def predicate(path: str, m: nn.Module):
            if not hasattr(m, "to_quantized"):
                return False
            if "router" in path:
                return {"group_size": 64, "bits": 8}
            return True

        return predicate

    def make_cache(self) -> list[Any]:
        caches: list[Any] = []
        for layer_type in self.config.layer_types[: self.model.first_kv_shared_layer_idx]:
            if layer_type == "full_attention":
                caches.append(KVCache())
            else:
                caches.append(
                    BufferedRotatingKVCache(
                        max_size=int(self.config.sliding_window),
                        keep=0,
                        buffer_size=256,
                    )
                )
        return caches


MLP = Gemma4MLP
Router = Gemma4Router
Experts = Gemma4Experts
Attention = Gemma4Attention
DecoderLayer = Gemma4DecoderLayer
LanguageModel = Gemma4LanguageModel

__all__ = [
    "Attention",
    "DecoderLayer",
    "Experts",
    "GeGLU",
    "Gemma4Attention",
    "Gemma4DecoderLayer",
    "Gemma4Experts",
    "Gemma4LanguageModel",
    "Gemma4MLP",
    "Gemma4Router",
    "Gemma4TextModel",
    "LanguageModel",
    "MLP",
    "RMSNormNoScale",
    "RMSNormZeroShift",
    "Router",
    "geglu",
    "logit_softcap",
]
