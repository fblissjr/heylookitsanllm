"""Pure-MLX Muse-Glimmer (1.0 & 1.5) language model.

Zero ``mlx_vlm`` or ``providers/`` imports. Incorporates:
- FP32-scale ``CenteredRMSNorm`` with ``shapeless=True`` fused residual/norm helpers.
- Load-time 4-way fused ``q_proj+k_proj+v_proj+gate_proj`` and 2-way fused
  ``gate_proj+up_proj`` with adaptive hoisted QMV for ``T=2..8``.
- ``BufferedRotatingKVCache`` + native Metal ``window_size`` SDPA on sliding layers.
- ``logits_to_keep`` slicing before ``lm_head``.
- Zero-materialization greedy ``speculative_argmax_from_hidden`` (valid because
  ``output_multiplier > 0`` and ``tanh(z / softcap) * softcap`` is strictly monotone).
- ``_heylook_verify_dflash`` atomic speculative transaction + multi-layer capture.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from .._primitives.attention import scaled_dot_product_attention
from .._primitives.caches import (
    BufferedRotatingKVCache,
    KVCache,
    RotatingKVCache,
    create_attention_mask,
    rollback_speculative_cache as _native_rollback_speculative_cache,
    start_speculative_cache,
)
from .._primitives.capabilities import mlx_sdpa_supports_window_size
from .._primitives.kernels.linear_kernels import (
    FusedQuantizedLinears,
    fuse_quantized_linears,
)
from .._primitives.moe import swiglu
from .._primitives.protocol import LanguageModelOutput, ModelRuntimeCapabilities
from .._primitives.rope import initialize_rope
from .._primitives.verify_linear import target_verify_quantized_argmax
from . import norm_kernels
from .config import MuseGlimmerTextConfig


@partial(mx.compile, shapeless=True)
def _centered_rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    dtype = x.dtype
    x_f32 = x.astype(mx.float32)
    variance = mx.mean(mx.square(x_f32), axis=-1, keepdims=True)
    x_f32 = x_f32 * mx.rsqrt(variance + eps)
    x_f32 = x_f32 * (1.0 + weight.astype(mx.float32))
    return x_f32.astype(dtype)


@partial(mx.compile, shapeless=True)
def _prepare_mlp_input(
    residual: mx.array,
    attention_output: mx.array,
    post_attention_weight: mx.array,
    pre_feedforward_weight: mx.array,
    post_attention_eps: float,
    pre_feedforward_eps: float,
) -> tuple[mx.array, mx.array]:
    hidden_states = residual + _centered_rms_norm(
        attention_output,
        post_attention_weight,
        post_attention_eps,
    )
    mlp_input = _centered_rms_norm(
        hidden_states,
        pre_feedforward_weight,
        pre_feedforward_eps,
    )
    return hidden_states, mlp_input


@partial(mx.compile, shapeless=True)
def _finish_mlp(
    residual: mx.array,
    mlp_output: mx.array,
    post_feedforward_weight: mx.array,
    post_feedforward_eps: float,
) -> mx.array:
    return residual + _centered_rms_norm(
        mlp_output,
        post_feedforward_weight,
        post_feedforward_eps,
    )


@partial(mx.compile, shapeless=True)
def _rescale_qk(x: mx.array, factor: float) -> mx.array:
    return (x.astype(mx.float32) * factor).astype(x.dtype)


class RMSNormNoScale(nn.Module):
    def __init__(self, eps: float) -> None:
        super().__init__()
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, None, self.eps)


class CenteredRMSNorm(nn.Module):
    """RMSNorm whose checkpoint scale is centered at zero (effective scale 1+w)."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = mx.zeros((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        if norm_kernels.fits(x, first=self):
            return norm_kernels.norm_add_norm(None, x, self)
        return _centered_rms_norm(x, self.weight, self.eps)


class MuseGlimmerMLP(nn.Module):
    def __init__(self, args: MuseGlimmerTextConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)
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


class MuseGlimmerAttention(nn.Module):
    def __init__(self, args: MuseGlimmerTextConfig, layer_idx: int) -> None:
        super().__init__()
        layer_types = args.layer_types or ()
        layer_thetas = args.layer_rope_theta or ()
        rope_params = args.rope_parameters or {}

        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.qk_scale_factor = float(args.qk_scale_factor)
        self.use_rope = bool(layer_thetas[layer_idx])
        self.is_sliding = layer_types[layer_idx] == "sliding_attention"
        self.sliding_window = int(args.sliding_window) if self.is_sliding else None

        dim = args.hidden_size
        self.q_proj = nn.Linear(
            dim, self.n_heads * self.head_dim, bias=args.attention_bias
        )
        self.k_proj = nn.Linear(
            dim, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.v_proj = nn.Linear(
            dim, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.gate_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, dim, bias=args.attention_bias
        )
        self.qk_norm = RMSNormNoScale(args.rms_norm_eps)

        theta = (
            float(layer_thetas[layer_idx])
            if self.use_rope
            else float(rope_params.get("rope_theta", 500000.0))
        )
        scaling_config = dict(rope_params) if self.use_rope else {"rope_type": "default"}
        scaling_config["rope_theta"] = theta
        rope_type = scaling_config.get("type") or scaling_config.get(
            "rope_type", "default"
        )
        self.rope = initialize_rope(
            self.head_dim,
            base=theta,
            traditional=False,
            scaling_config=scaling_config,
            max_position_embeddings=args.max_position_embeddings,
            implementation="eager" if rope_type in ("default", "linear") else "fast",
        )
        self._fused_qkv_gate: Optional[FusedQuantizedLinears] = None

    def try_fuse_qkv_gate(self) -> bool:
        fused = fuse_quantized_linears(
            (self.q_proj, self.k_proj, self.v_proj, self.gate_proj),
            rebind_slices=True,
        )
        self._fused_qkv_gate = fused
        return fused is not None

    def __call__(
        self,
        x: mx.array,
        mask: Any = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        batch, length, _ = x.shape
        if self._fused_qkv_gate is not None:
            q_raw, k_raw, v_raw, gate = self._fused_qkv_gate.project(x)
        else:
            q_raw = self.q_proj(x)
            k_raw = self.k_proj(x)
            v_raw = self.v_proj(x)
            gate = self.gate_proj(x)

        queries = _rescale_qk(
            self.qk_norm(q_raw.reshape(batch, length, self.n_heads, self.head_dim)),
            self.qk_scale_factor,
        )
        queries = queries.transpose(0, 2, 1, 3)
        keys = self.qk_norm(
            k_raw.reshape(batch, length, self.n_kv_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        values = v_raw.reshape(batch, length, self.n_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )

        if self.use_rope:
            offset = cache.offset if cache is not None else 0
            queries = self.rope(queries, offset=offset)
            keys = self.rope(keys, offset=offset)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache=cache,
            scale=self.scale,
            mask=mask,
            window_size=self.sliding_window if self.is_sliding else None,
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        output = output * mx.sigmoid(gate)
        return self.o_proj(output)


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(self, args: MuseGlimmerTextConfig, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = MuseGlimmerAttention(args, layer_idx)
        self.mlp = MuseGlimmerMLP(args)
        self.input_layernorm = CenteredRMSNorm(args.hidden_size, args.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(
            args.hidden_size, args.post_norm_eps
        )
        self.pre_feedforward_layernorm = CenteredRMSNorm(
            args.hidden_size, args.rms_norm_eps
        )
        self.post_feedforward_layernorm = CenteredRMSNorm(
            args.hidden_size, args.post_norm_eps
        )
        self.is_sliding = (args.layer_types or ())[layer_idx] == "sliding_attention"

    def __call__(
        self,
        x: mx.array,
        mask: Any = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        residual = x
        x = self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        if norm_kernels.fits(
            x,
            residual=residual,
            first=self.post_attention_layernorm,
            second=self.pre_feedforward_layernorm,
        ):
            residual, mlp_input = norm_kernels.norm_add_norm(
                residual,
                x,
                self.post_attention_layernorm,
                self.pre_feedforward_layernorm,
            )
        else:
            residual, mlp_input = _prepare_mlp_input(
                residual,
                x,
                self.post_attention_layernorm.weight,
                self.pre_feedforward_layernorm.weight,
                self.post_attention_layernorm.eps,
                self.pre_feedforward_layernorm.eps,
            )
        mlp_out = self.mlp(mlp_input)
        if norm_kernels.fits(
            mlp_out,
            residual=residual,
            first=self.post_feedforward_layernorm,
        ):
            return norm_kernels.norm_add_norm(
                residual,
                mlp_out,
                self.post_feedforward_layernorm,
            )
        return _finish_mlp(
            residual,
            mlp_out,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
        )


def _sliding_mask(
    h: mx.array,
    c: Any,
    window_size: int,
    native_window_sdpa: bool,
) -> Any:
    n = int(h.shape[1])
    is_buf = (
        isinstance(c, BufferedRotatingKVCache)
        and c.max_size <= window_size
        and c.keep == 0
    )
    is_plain = (
        type(c) is RotatingKVCache
        and c.max_size <= window_size
        and c.keep == 0
    )
    can_native_win = native_window_sdpa and (
        c is None or (not hasattr(c, "bits") and not hasattr(c, "dequantize"))
    )
    if is_buf and n == 1:
        buf_key_len = int(c._idx) - int(c._planned_drop(1)) + 1
        if buf_key_len <= window_size:
            return None
        if can_native_win:
            return "causal"
        return create_attention_mask(h, c, window_size=window_size, return_array=False)
    if (
        n == 1
        or can_native_win
        or (c is None and n <= window_size)
        or (is_buf and (int(c._idx) - int(c._planned_drop(n)) + n) <= window_size)
        or (
            is_plain
            and c.offset <= getattr(c, "_idx", 0)
            and (min(c.max_size - 1, int(c.offset)) + n) <= window_size
        )
    ):
        return None if n == 1 else "causal"
    return create_attention_mask(h, c, window_size=window_size)


class MuseGlimmerTextModel(nn.Module):
    def __init__(self, args: MuseGlimmerTextConfig) -> None:
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_norm = RMSNormNoScale(args.rms_norm_eps)
        self.layers = [
            MuseGlimmerDecoderLayer(args, idx) for idx in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layer_types = list(args.layer_types or ())
        self.sliding_window = int(args.sliding_window)

        self.full_attention_idx = (
            self.layer_types.index("full_attention")
            if "full_attention" in self.layer_types
            else None
        )
        self.sliding_attention_idx = (
            self.layer_types.index("sliding_attention")
            if "sliding_attention" in self.layer_types
            else None
        )

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache: Optional[list[Any]] = None,
        inputs_embeds: Optional[mx.array] = None,
        capture_layer_ids: Optional[Sequence[int]] = None,
        hidden_sink: Optional[list[mx.array]] = None,
    ) -> mx.array:
        hidden_states = inputs_embeds
        if hidden_states is None:
            hidden_states = self.embed_norm(self.embed_tokens(inputs))
        if cache is None:
            cache = [None] * len(self.layers)

        native_window_sdpa = mlx_sdpa_supports_window_size()
        full_mask = (
            create_attention_mask(hidden_states, cache[self.full_attention_idx])
            if self.full_attention_idx is not None
            else None
        )
        sliding_mask = (
            _sliding_mask(
                hidden_states,
                cache[self.sliding_attention_idx],
                self.sliding_window,
                native_window_sdpa,
            )
            if self.sliding_attention_idx is not None
            else None
        )

        capture_set = set(int(i) for i in capture_layer_ids) if capture_layer_ids else set()
        for layer_idx, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
            mask = sliding_mask if layer.is_sliding else full_mask
            hidden_states = layer(hidden_states, mask=mask, cache=layer_cache)
            if hidden_sink is not None and layer_idx in capture_set:
                hidden_sink.append(hidden_states)
        return self.norm(hidden_states)


class MuseGlimmerLanguageModel(nn.Module):
    is_native_model = True
    runtime_capabilities = ModelRuntimeCapabilities(
        prefers_buffered_rotating=True,
        uses_sdpa_window_size=True,
        supports_dflash_verify=True,
    )
    _heylook_native_model = True
    _heylook_prefers_buffered_rotating = True
    _heylook_uses_sdpa_window_size = True
    requires_uniform_batch_acceptance = True

    def __init__(self, args: MuseGlimmerTextConfig) -> None:
        super().__init__()
        self.args = args
        self.config = args
        self.model_type = args.model_type
        self.model = MuseGlimmerTextModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.final_logit_softcapping = args.final_logit_softcapping
        self.output_multiplier = float(args.output_multiplier)

    def bind_runtime_optimizations(self) -> bool:
        """Fuse 4-way ``qkv+gate`` and 2-way MLP ``gate+up`` across all layers."""
        bound = False
        for idx, layer in enumerate(self.model.layers):
            layer_fused = False
            if layer.self_attn.try_fuse_qkv_gate():
                bound = True
                layer_fused = True
            if layer.mlp.try_fuse_gate_up():
                bound = True
                layer_fused = True
            if layer_fused and (idx + 1) % 4 == 0:
                mx.clear_cache()
        if bound:
            mx.clear_cache()
        return bound

    def observed_kernels(self) -> tuple[str, ...]:
        out: list[str] = []
        if any(
            getattr(l.self_attn, "_fused_qkv_gate", None) is not None
            for l in self.model.layers
        ):
            out.append("fused_qkv_gate")
        if norm_kernels.muse_norm_kernel_enabled():
            out.append("muse_fused_norm")
        return tuple(out)

    def chunked_prefill_policy(
        self,
        *,
        input_ids: Any = None,
        inputs_embeds: Any = None,
        prompt_cache: Any = None,
        draft_model: Any = None,
        draft_kind: Any = None,
        prefill_kwargs: Any = None,
        span_safe_chunking: bool = False,
    ) -> bool:
        del input_ids, inputs_embeds, prompt_cache, span_safe_chunking
        if draft_model is None:
            return True
        prefill_kwargs = prefill_kwargs or {}
        if draft_kind in ("dflash", "eagle3"):
            return prefill_kwargs.get("capture_layer_ids") is not None
        return False

    def logits_from_hidden(self, hidden: mx.array) -> mx.array:
        logits = self.lm_head(hidden) * self.output_multiplier
        softcap = self.final_logit_softcapping
        if softcap is not None:
            logits = mx.tanh(logits / softcap) * softcap
        return logits

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        return self.logits_from_hidden(hidden)

    def speculative_argmax_from_hidden(
        self, hidden: mx.array, token_mask: Optional[mx.array] = None
    ) -> mx.array:
        # output_multiplier > 0 and tanh(z / softcap) * softcap is strictly monotone,
        # so greedy argmax matches raw lm_head without multiplier/softcap. Native MLX
        # quantized_matmul + argmax beats legacy hoisted QArgmax kernels by 5x-19x
        # across T=4..16 on MLX 0.33.0.
        if self.output_multiplier > 0 and (
            self.final_logit_softcapping is None or self.final_logit_softcapping > 0
        ):
            if token_mask is None:
                return mx.argmax(self.lm_head(hidden), axis=-1).astype(mx.int32)
            out = target_verify_quantized_argmax(
                self.lm_head, hidden, token_mask=token_mask
            )
            if out is not None:
                return out
        logits = self.logits_from_hidden(hidden)
        return mx.argmax(logits, axis=-1).astype(mx.int32)

    def verify_dflash(
        self,
        inputs: mx.array,
        cache: list[Any],
        capture_layer_ids: Sequence[int],
        *,
        skip_logits: bool = False,
    ) -> tuple[list[mx.array], mx.array, Optional[mx.array], Any]:
        transaction = start_speculative_cache(cache or [], int(inputs.shape[1]))
        captured: list[mx.array] = []
        try:
            hidden = self.model(
                inputs,
                cache=cache,
                capture_layer_ids=capture_layer_ids,
                hidden_sink=captured,
            )
            logits = None if skip_logits else self.logits_from_hidden(hidden)
            return captured, hidden, logits, transaction
        except BaseException:
            transaction.abort()
            raise

    _heylook_verify_dflash = verify_dflash

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        cache: Optional[list[Any]] = None,
        inputs_embeds: Optional[mx.array] = None,
        capture_layer_ids: Optional[Sequence[int]] = None,
        logits_to_keep: Optional[int] = None,
        skip_logits: bool = False,
        return_hidden: bool = False,
        **kwargs: Any,
    ) -> LanguageModelOutput:
        if inputs is None:
            inputs = kwargs.get("input_ids")
        hidden_sink: Optional[list[mx.array]] = (
            [] if capture_layer_ids is not None else None
        )
        hidden_states = self.model(
            inputs,
            cache=cache,
            inputs_embeds=inputs_embeds,
            capture_layer_ids=capture_layer_ids,
            hidden_sink=hidden_sink,
        )
        if logits_to_keep:
            hidden_states = hidden_states[:, -int(logits_to_keep) :, :]
        logits = None if skip_logits else self.logits_from_hidden(hidden_states)
        out_hidden: Any = (
            hidden_sink
            if capture_layer_ids is not None
            else (hidden_states if return_hidden else None)
        )
        return LanguageModelOutput(logits=logits, hidden_states=out_hidden)

    def rollback_speculative_cache(
        self,
        caches: list[Any],
        gdn_states: Any,
        accepted: Any,
        block_size: int,
    ) -> int:
        return _native_rollback_speculative_cache(
            caches, gdn_states, accepted, block_size
        )

    @property
    def layers(self):
        return self.model.layers

    @property
    def head_dim(self) -> int:
        return self.args.head_dim

    @property
    def n_kv_heads(self) -> int:
        return self.args.num_key_value_heads

    def make_cache(self) -> list[Any]:
        return [
            (
                BufferedRotatingKVCache(
                    max_size=int(self.args.sliding_window),
                    keep=0,
                    buffer_size=256,
                )
                if layer.is_sliding
                else KVCache()
            )
            for layer in self.layers
        ]


Attention = MuseGlimmerAttention
DecoderLayer = MuseGlimmerDecoderLayer
LanguageModel = MuseGlimmerLanguageModel
MLP = MuseGlimmerMLP

__all__ = [
    "Attention",
    "CenteredRMSNorm",
    "DecoderLayer",
    "LanguageModel",
    "MLP",
    "MuseGlimmerAttention",
    "MuseGlimmerDecoderLayer",
    "MuseGlimmerLanguageModel",
    "MuseGlimmerMLP",
    "MuseGlimmerTextModel",
    "RMSNormNoScale",
]
