"""Native ``B=1`` Mistral 5 language backbone (Nano 95B-A7B & Flash 422B-A24B).

Zero ``mlx_vlm`` or ``providers/`` imports. Composes shared core primitives:
- ``_primitives.gdp.GatedDeltaProduct`` (R-step Householder linear attention)
- ``_primitives.sparse_attention.SparseMQAAttention`` (NoPE MQA + DSA indexer)
- ``_primitives.mxfp4`` (``ShortBlockExactLinear``, ``FP32OutputProjection``,
  ``MXFP4ExpertLinear``, ``PartitionedMXFP4Down``, ``reduce_expert_partitions``)
- ``_primitives.caches`` (standard ``ArraysCache(2)`` + ``KVCache()``)
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from .._primitives.caches import ArraysCache, KVCache
from .._primitives.capabilities import env_enabled
from .._primitives.gdp import GatedDeltaProduct
from .._primitives.moe import QuantizedSwitchLinear, _gather_sort
from .._primitives.mxfp4 import (
    FP32OutputProjection,
    MXFP4ExpertLinear,
    PartitionedMXFP4Down,
    ShortBlockExactLinear,
    reduce_expert_partitions,
)
from .._primitives.protocol import LanguageModelOutput, ModelRuntimeCapabilities
from .._primitives.sparse_attention import SparseMQAAttention
from .config import Mistral5TextConfig, expert_partitions


class Mistral5RMSNorm(nn.RMSNorm):
    """Keep the normalized value in FP32 through the learned scale."""

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight.astype(mx.float32), self.eps).astype(
            x.dtype
        )


def _clamped_relu(x: mx.array, limit: float) -> mx.array:
    return nn.relu(limit * mx.tanh(x.astype(mx.float32) / limit))


@lru_cache(maxsize=8)
def _compiled_routed_activation(limit: float):
    lim = float(limit)

    @partial(mx.compile, shapeless=True)
    def _run(x: mx.array) -> mx.array:
        # Routed experts round clamped ReLU to model dtype before squaring.
        return mx.square(_clamped_relu(x, lim).astype(x.dtype))

    return _run


@lru_cache(maxsize=8)
def _compiled_clamped_relu2(limit: float):
    lim = float(limit)

    @partial(mx.compile, shapeless=True)
    def _run(x: mx.array) -> mx.array:
        # Dense and shared FFNs keep FP32 precision through the square.
        return mx.square(_clamped_relu(x, lim)).astype(x.dtype)

    return _run


def routed_activation(x: mx.array, limit: float) -> mx.array:
    return _compiled_routed_activation(float(limit))(x)


def clamped_relu2(x: mx.array, limit: float) -> mx.array:
    return _compiled_clamped_relu2(float(limit))(x)


class Mistral5FeedForward(nn.Module):
    def __init__(self, config: Mistral5TextConfig, intermediate: int) -> None:
        super().__init__()
        self.limit = float(config.squared_relu_tanh_clamp_scale)
        self.w1 = ShortBlockExactLinear(config.hidden_size, intermediate, bias=False)
        self.w2 = ShortBlockExactLinear(intermediate, config.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(clamped_relu2(self.w1(x), self.limit))


class PackedMXFP4Experts(nn.Module):
    """Keep activations in the model dtype through both MXFP4 projections."""

    def __init__(self, config: Mistral5TextConfig) -> None:
        super().__init__()
        moe = config.moe
        d = int(moe["expert_latent_dim"])
        h = int(moe["expert_hidden_dim"])
        kwargs: dict[str, Any] = dict(
            num_experts=int(moe["num_experts"]),
            bias=False,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        self.parts = expert_partitions(moe)
        self.fc1 = MXFP4ExpertLinear(d, h, **kwargs)
        self.fc2: nn.Module = (
            PartitionedMXFP4Down(h, d, self.parts, **kwargs)
            if self.parts > 1
            else QuantizedSwitchLinear(h, d, **kwargs)
        )
        self.limit = float(config.squared_relu_tanh_clamp_scale)

    def activation(self, x: mx.array) -> mx.array:
        return routed_activation(x, self.limit)

    def weighted(
        self, x: mx.array, indices: mx.array, weights: mx.array
    ) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        order: Optional[mx.array] = None
        if indices.size >= 64 and int(x.shape[1]) > 8:
            x, indices, order = _gather_sort(x, indices)
        if self.training:
            indices = mx.stop_gradient(indices)
        hidden = self.fc1(x, indices, sorted_indices=order is not None)
        hidden = self.activation(hidden)
        if self.parts == 1:
            y = self.fc2(hidden, indices, sorted_indices=order is not None)
            if order is not None:
                y = y[order]
            y = y.reshape(*weights.shape, -1)
            return (y * weights[..., None]).sum(axis=-2).astype(y.dtype)

        out = self.fc2.partials(hidden, indices, sorted_indices=order is not None)
        return reduce_expert_partitions(out, weights, order)


class ShortcutLatentMoE(nn.Module):
    """Latent-projected Shortcut MoE (pre-mixer routed path + post-mixer shared FFN)."""

    def __init__(
        self, config: Mistral5TextConfig, *, use_shortcut: bool = True
    ) -> None:
        super().__init__()
        moe = config.moe
        d = int(config.hidden_size)
        latent = int(moe["expert_latent_dim"])
        num_experts = int(moe["num_experts"])
        self.topk = int(moe["num_experts_per_tok"])
        self.scale = float(moe["routed_scale"])
        self.logit_bias = moe["router_bias_space"] == "logit"
        self.gate = ShortBlockExactLinear(d, num_experts, bias=False)
        self.router_biases = mx.zeros((num_experts,))
        self.routed_expert_down_proj = ShortBlockExactLinear(d, latent, bias=False)
        self.routed_expert_norm = Mistral5RMSNorm(latent, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ShortBlockExactLinear(latent, d, bias=False)
        self.experts = PackedMXFP4Experts(config)
        self.shared_experts = Mistral5FeedForward(config, int(moe["expert_hidden_dim"]))
        self.shortcut_moe_pre_norm: nn.Module = (
            Mistral5RMSNorm(d, eps=config.rms_norm_eps)
            if use_shortcut
            else nn.Identity()
        )

    def route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        logits = self.gate(x.astype(mx.float32))
        scores = mx.sigmoid(logits)
        # Bias affects expert selection only, never the mixing weights.
        keys = (logits if self.logit_bias else scores) + self.router_biases
        indices = mx.argpartition(-keys, self.topk - 1, axis=-1)[..., : self.topk]
        indices = mx.stop_gradient(indices)
        weights = mx.take_along_axis(scores, indices, axis=-1)
        return indices, weights / weights.sum(axis=-1, keepdims=True) * self.scale

    def __call__(self, x: mx.array, shortcut: mx.array) -> mx.array:
        shortcut = self.shortcut_moe_pre_norm(shortcut)
        indices, weights = self.route(shortcut)
        y = self.experts.weighted(
            self.routed_expert_down_proj(shortcut), indices, weights
        )
        y = self.routed_expert_up_proj(self.routed_expert_norm(y))
        return y.astype(mx.float32) + self.shared_experts(x)


@partial(mx.compile, shapeless=True)
def _read_streams(streams: mx.array, logits: mx.array) -> mx.array:
    # Read coefficients round to the stream dtype before the FP32 dot product.
    w = (
        mx.sigmoid(logits.astype(mx.float32))
        .astype(streams.dtype)
        .astype(mx.float32)
    )
    return (streams.astype(mx.float32) * w[:, None]).sum(axis=-2).astype(
        streams.dtype
    )


@lru_cache(maxsize=8)
def _compiled_write_streams(max_forget: float):
    mf = float(max_forget)

    @partial(mx.compile, shapeless=True)
    def _run(
        streams: mx.array,
        update: mx.array,
        retention: mx.array,
        write_logit: mx.array,
    ) -> mx.array:
        keep = 1.0 - mf * mx.sigmoid(-retention.astype(mx.float32))
        write = 2.0 * mx.sigmoid(write_logit.astype(mx.float32))
        return (
            streams * keep[:, None] + update[..., None, :] * write[:, None]
        ).astype(streams.dtype)

    return _run


class WideRead(nn.Module):
    def __init__(self, config: Mistral5TextConfig) -> None:
        super().__init__()
        self.num_residuals = int(config.num_residuals)
        self.read_logit = mx.zeros((self.num_residuals,))

    def __call__(self, streams: mx.array) -> mx.array:
        return _read_streams(streams, self.read_logit)


class WideResidualConnection(WideRead):
    def __init__(self, config: Mistral5TextConfig) -> None:
        super().__init__(config)
        self.max_forget = float(config.max_forget)
        self.write_logit = mx.zeros((self.num_residuals,))
        self.retention_logit = mx.zeros((self.num_residuals,))

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        return _compiled_write_streams(self.max_forget)(
            streams, update, self.retention_logit, self.write_logit
        )


def _make_gdp_mixer(config: Mistral5TextConfig) -> GatedDeltaProduct:
    gdp = config.gdp
    return GatedDeltaProduct(
        hidden_size=config.hidden_size,
        n_qk_heads=int(gdp["n_qk_heads"]),
        qk_head_dim=int(gdp["qk_head_dim"]),
        v_head_dim=int(gdp["v_head_dim"]),
        num_householder=int(gdp["num_householder"]),
        conv_kernel_size=int(gdp["conv_kernel_size"]),
        decay_lower_bound=gdp.get("decay", {}).get("lower_bound"),
        rms_norm_eps=config.rms_norm_eps,
        linear_cls=ShortBlockExactLinear,
    )


def _dsa_sharing_modes(config: Mistral5TextConfig) -> dict[int, str]:
    """Map raw mixer slot indices to ``full`` / ``shared`` / ``off`` DSA modes."""
    sharing = config.dsa.get("sharing") if isinstance(config.dsa, dict) else None
    if not isinstance(sharing, str) or not sharing.strip():
        return {}
    tokens = [tok.strip() for tok in sharing.split(",") if tok.strip()]
    if not tokens:
        return {}
    n_slots = len(config.hybrid_layer_pattern)
    if len(tokens) == 1:
        expanded = tokens * n_slots
    elif n_slots % len(tokens) == 0:
        expanded = tokens * (n_slots // len(tokens))
    elif len(tokens) == n_slots:
        expanded = tokens
    else:
        raise ValueError(
            f"DSA sharing pattern of length {len(tokens)} does not divide {n_slots} slots"
        )
    return {
        i: mode for i, (mode, ch) in enumerate(zip(expanded, config.hybrid_layer_pattern)) if ch == "*"
    }


def _make_sparse_mixer(
    config: Mistral5TextConfig,
    dsa: Optional[dict[str, Any]] = None,
    *,
    dsa_mode: str = "full",
) -> SparseMQAAttention:
    return SparseMQAAttention(
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        head_dim=config.head_dim,
        dsa=config.dsa if dsa is None else dsa,
        linear_cls=ShortBlockExactLinear,
        dsa_mode=dsa_mode,
    )


class Mistral5DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Mistral5TextConfig,
        mixer: str,
        ffn: Optional[str],
        *,
        dsa_mode: str = "full",
    ) -> None:
        super().__init__()
        self.is_linear = mixer == "M"
        self.attention: nn.Module = (
            _make_gdp_mixer(config)
            if self.is_linear
            else _make_sparse_mixer(config, dsa_mode=dsa_mode)
        )
        self.attention_connection = WideResidualConnection(config)
        self.attention_norm = Mistral5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.ffn: Optional[nn.Module] = None
        if ffn:
            self.ffn_connection = WideResidualConnection(config)
            self.ffn_norm = Mistral5RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            if ffn == "E":
                self.shortcut_moe_reader = WideRead(config)
                self.ffn = ShortcutLatentMoE(config)
            else:
                self.ffn = Mistral5FeedForward(config, config.intermediate_size)

    def __call__(
        self,
        streams: mx.array,
        cache: Any = None,
        gdn_states: Optional[list[Any]] = None,
        shared_topk: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        x = self.attention_norm(self.attention_connection(streams))
        if self.is_linear:
            attn_out = self.attention(x, cache, gdn_states=gdn_states)
        else:
            attn_out = self.attention(x, cache, shared_topk=shared_topk if getattr(self.attention, "dsa_mode", "full") == "shared" else None)
        y = self.attention_connection.write(streams, attn_out)
        if self.ffn is None:
            return y
        x = self.ffn_norm(self.ffn_connection(y))
        if isinstance(self.ffn, ShortcutLatentMoE):
            update = self.ffn(x, self.shortcut_moe_reader(streams))
        else:
            update = self.ffn(x)
        return self.ffn_connection.write(y, update)


_HAND_OFF_MIN_TOKENS = 256
_DECODE_HAND_OFF_LAYERS = 8
ENV_MISTRAL5_LAYER_HANDOFF = "HEYLOOK_MISTRAL5_LAYER_HANDOFF"


class Mistral5Model(nn.Module):
    def __init__(self, config: Mistral5TextConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        dsa_modes = _dsa_sharing_modes(config)
        self.layers = [
            Mistral5DecoderLayer(
                config,
                mixer,
                ffn,
                dsa_mode=dsa_modes.get(slot_idx, "full") if mixer == "*" else "full",
            )
            for slot_idx, mixer, ffn in config.blocks
        ]
        self.num_residuals = int(config.num_residuals)
        self.wide_residual_readout = WideRead(config)
        self.norm = Mistral5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache: Optional[list[Any]] = None,
        inputs_embeds: Optional[mx.array] = None,
        gdn_states: Optional[list[Any]] = None,
    ) -> mx.array:
        x = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        streams = mx.broadcast_to(
            x[..., None, :], (*x.shape[:2], self.num_residuals, x.shape[-1])
        )
        has_cache = cache is not None and any(c is not None for c in cache)
        if cache is None:
            cache = [None] * len(self.layers)
        hand_off = has_cache and env_enabled(ENV_MISTRAL5_LAYER_HANDOFF, default=True)
        prefill = hand_off and int(x.shape[1]) > _HAND_OFF_MIN_TOKENS
        num_layers = len(self.layers)
        shared_topk: Optional[tuple[mx.array, mx.array]] = None
        for idx, (layer, entry) in enumerate(zip(self.layers, cache, strict=True)):
            streams = layer(
                streams, cache=entry, gdn_states=gdn_states, shared_topk=shared_topk
            )
            if not layer.is_linear and getattr(layer.attention, "dsa_mode", "full") == "full":
                shared_topk = getattr(layer.attention, "_last_topk", None)
            if prefill and idx + 1 < num_layers and entry is not None:
                mx.async_eval(streams, entry.state)
            elif (
                hand_off
                and not prefill
                and (idx + 1) % _DECODE_HAND_OFF_LAYERS == 0
            ):
                mx.async_eval(streams)
        return self.norm(self.wide_residual_readout(streams))


class Mistral5LanguageModel(nn.Module):
    is_native_model = True
    runtime_capabilities = ModelRuntimeCapabilities()
    supports_logits_to_keep = True

    def __init__(self, config: Mistral5TextConfig) -> None:
        super().__init__()
        self.args = config
        self.config = config
        self.model_type = config.model_type
        self.model = Mistral5Model(config)
        self.lm_head = FP32OutputProjection(
            config.hidden_size, config.vocab_size, bias=False
        )

    @property
    def layers(self) -> list[Mistral5DecoderLayer]:
        return self.model.layers

    @property
    def quant_predicate(self):
        return lambda path, _m: ".experts." not in path and not path.endswith(".gate")

    def make_cache(self) -> list[Any]:
        return [
            ArraysCache(2) if layer.is_linear else KVCache() for layer in self.layers
        ]

    def chunked_prefill_policy(
        self,
        *,
        draft_model: Any = None,
        draft_kind: Optional[str] = None,
        prefill_kwargs: Optional[dict[str, Any]] = None,
        span_safe_chunking: bool = False,
        **kwargs: Any,
    ) -> bool:
        del kwargs, span_safe_chunking
        # MTP seeds from the final prompt chunk; keeping chunk boundaries
        # aligned with normal decoding preserves BF16 reduction parity.
        return draft_model is None or (
            draft_kind == "mtp" and bool((prefill_kwargs or {}).get("return_hidden"))
        )

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        cache: Optional[list[Any]] = None,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
        skip_logits: bool = False,
        logits_to_keep: int = 0,
        **kwargs: Any,
    ) -> LanguageModelOutput:
        del mask
        if inputs is None:
            inputs = kwargs.get("input_ids")
        h = self.model(inputs, cache, inputs_embeds)
        keep = int(logits_to_keep or 0)
        return LanguageModelOutput(
            logits=(
                None
                if skip_logits
                else self.speculative_logits_from_hidden(h[:, -keep:])
            ),
            hidden_states=[h] if return_hidden else None,
            shared_kv_states={} if return_shared_kv else None,
        )

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        return self.lm_head(hidden).astype(mx.float32)

    def speculative_argmax_from_hidden(self, hidden: mx.array) -> mx.array:
        return mx.argmax(self.speculative_logits_from_hidden(hidden), axis=-1)

    def speculative_verify_hidden(
        self, inputs: mx.array, cache: list[Any]
    ) -> tuple[mx.array, dict[str, Any], list[Any]]:
        states: list[Any] = []
        hidden = self.model(inputs, cache, None, gdn_states=states)
        return hidden, {}, states

    def rollback_speculative_cache(
        self,
        caches: Sequence[Any],
        gdn_states: Sequence[Any],
        accepted: Any,
        block_size: int,
    ) -> int:
        if isinstance(accepted, mx.array):
            accepted = accepted.reshape(-1).tolist()
        counts = [int(accepted)] if isinstance(accepted, int) else [int(v) for v in accepted]
        keep = [count + 1 for count in counts]
        width = max(keep)
        padding = [width - n for n in keep]
        states = iter(gdn_states)
        for layer, cache in zip(self.layers, caches, strict=True):
            if layer.is_linear:
                entry = next(states)
                if entry and entry[0] == "snapshot":
                    _, token_states, conv_input, kernel_size = entry
                    if not any(padding):
                        cache[0] = mx.contiguous(
                            conv_input[:, width : width + kernel_size - 1]
                        )
                        cache[1] = mx.contiguous(token_states[:, width - 1])
                    else:
                        keep_arr = mx.array(keep, dtype=mx.int32)
                        conv_idx = keep_arr[:, None] + mx.arange(kernel_size - 1)
                        cache[0] = mx.contiguous(
                            mx.take_along_axis(
                                conv_input, conv_idx[..., None], axis=1
                            )
                        )
                        state_idx = (keep_arr - 1)[:, None, None, None, None]
                        cache[1] = mx.contiguous(
                            mx.take_along_axis(token_states, state_idx, axis=1)[:, 0]
                        )
                    cache.finalize()
                else:
                    if entry and entry[0] == "recompute":
                        _, history, state, x = entry
                    else:
                        history, state, x = entry
                    cache[0], cache[1] = history, state
                    cache.finalize()
                    if any(padding):
                        cache.prepare(lengths=keep)
                    layer.attention(x[:, :width], cache)
                    cache.finalize()
            else:
                cache.trim(block_size - width)
                if any(padding):
                    cache.prepare(right_padding=padding)
                    cache.finalize()
        return width - 1


__all__ = [
    "Mistral5DecoderLayer",
    "Mistral5FeedForward",
    "Mistral5LanguageModel",
    "Mistral5Model",
    "Mistral5RMSNorm",
    "PackedMXFP4Experts",
    "ShortcutLatentMoE",
    "WideRead",
    "WideResidualConnection",
    "clamped_relu2",
    "routed_activation",
]
