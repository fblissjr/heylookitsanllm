"""Pure-MLX Gemma 4 DSpark drafter (with ``use_k_eq_v=True`` and ``VanillaMarkov`` head).

Zero ``mlx_vlm`` or ``providers/`` imports.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.dflash import (
    DFlashAttention,
    DFlashDraftModel,
    _is_strictly_increasing_ints,
    dflash_cached_layer_attend,
    validate_dflash_target,
)
from .._primitives.protocol import BaseModelConfig, config_kwargs
from .._primitives.rope import initialize_rope
from .language import Gemma4MLP


@dataclass
class Gemma4DSparkConfig(BaseModelConfig):
    """Configuration for Gemma 4 DSpark speculative drafters."""

    model_type: str = "gemma4_dspark"
    backbone_model_type: str = "gemma4"
    architectures: list[str] = field(default_factory=list)
    hidden_size: int = 3840
    intermediate_size: int = 15360
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 256
    global_head_dim: Optional[int] = 512
    num_global_key_value_heads: Optional[int] = 1
    attention_k_eq_v: bool = True
    num_kv_shared_layers: int = 0
    use_double_wide_mlp: bool = False
    enable_moe_block: bool = False
    hidden_activation: str = "gelu_pytorch_tanh"
    hidden_size_per_layer_input: int = 0
    rms_norm_eps: float = 1e-6
    vocab_size: int = 262144
    draft_vocab_size: Optional[int] = None
    max_position_embeddings: int = 131072
    final_logit_softcapping: Optional[float] = 30.0
    tie_word_embeddings: bool = False
    sliding_window: Optional[int] = 1024
    layer_types: list[str] = field(default_factory=list)
    is_causal: Optional[bool] = False
    attention_sink_bias: bool = False
    sample_from_anchor: bool = True
    rope_theta: float = 1000000.0
    rope_scaling: Optional[dict[str, Any]] = None
    rope_parameters: dict[str, Any] = field(default_factory=dict)
    rope_traditional: bool = False
    num_anchors: int = 512

    block_size: int = 0
    proposal_length: int = 0
    mask_token_id: int = -1
    target_layer_ids: list[int] = field(default_factory=list)
    num_target_layers: Optional[int] = None
    runtime_block_size: Optional[int] = None
    draft_window_size: Optional[int] = None
    block_size_policy: str = "fixed"
    dflash_initial_block_size: Optional[int] = None
    markov_rank: int = 256
    markov_head_type: str = "vanilla"
    enable_confidence_head: bool = False
    confidence_head_with_markov: bool = True
    quantization: Optional[dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.draft_vocab_size is None:
            self.draft_vocab_size = self.vocab_size
        if not self.layer_types:
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        self.validate()

    def validate(self) -> None:
        if self.model_type != "gemma4_dspark":
            raise ValueError(
                f"Gemma 4 DSpark requires model_type='gemma4_dspark', got {self.model_type!r}."
            )
        for key in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "max_position_embeddings",
            "block_size",
            "proposal_length",
            "markov_rank",
        ):
            value = getattr(self, key)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"Gemma 4 DSpark requires a positive integer {key}.")
        if self.num_target_layers is not None and (
            not isinstance(self.num_target_layers, int) or self.num_target_layers <= 0
        ):
            raise ValueError("Gemma 4 DSpark requires a positive integer num_target_layers.")
        if self.block_size != self.proposal_length + 1:
            raise ValueError(
                "Gemma 4 DSpark verification block_size must equal proposal_length + 1."
            )
        if self.markov_head_type != "vanilla":
            raise ValueError(
                "Gemma 4 DSpark currently supports only markov_head_type='vanilla'."
            )
        if not 0 <= self.mask_token_id < self.vocab_size:
            raise ValueError("Gemma 4 DSpark mask_token_id must be inside vocab_size.")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("Gemma 4 DSpark requires one layer type per draft layer.")
        if (
            not self.target_layer_ids
            or not _is_strictly_increasing_ints(self.target_layer_ids)
            or any(
                lid < 0
                or (
                    self.num_target_layers is not None
                    and lid >= self.num_target_layers
                )
                for lid in self.target_layer_ids
            )
        ):
            raise ValueError(
                "Gemma 4 DSpark target_layer_ids must be strictly increasing within target depth."
            )

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Gemma4DSparkConfig":
        flat = dict(params)
        nested = flat.pop("dflash_config", None)
        source: Mapping[str, Any] = nested if isinstance(nested, Mapping) else flat

        flat["backbone_model_type"] = str(flat.get("model_type", "gemma4"))
        flat["model_type"] = "gemma4_dspark"

        for key in (
            "mask_token_id",
            "target_layer_ids",
            "num_target_layers",
            "runtime_block_size",
            "draft_window_size",
            "block_size_policy",
            "dflash_initial_block_size",
            "markov_rank",
            "markov_head_type",
            "enable_confidence_head",
            "confidence_head_with_markov",
        ):
            if key in source:
                flat[key] = source[key]
        if "target_layer_ids" in flat:
            flat["target_layer_ids"] = list(flat["target_layer_ids"])

        raw_block_size = source.get("block_size", flat.get("block_size"))
        if raw_block_size is None:
            raise ValueError("Gemma 4 DSpark requires a checkpoint block_size.")
        flat["proposal_length"] = int(raw_block_size)
        flat["block_size"] = int(raw_block_size) + 1
        flat.setdefault("runtime_block_size", min(8, flat["block_size"]))
        flat.setdefault("block_size_policy", "fixed")
        return cls(**config_kwargs(cls, flat))

    from_hf_dict = from_dict


class VanillaMarkov(nn.Module):
    """Low-rank token-transition correction for DSpark proposals."""

    def __init__(
        self, vocab_size: int, rank: int, draft_vocab_size: Optional[int] = None
    ) -> None:
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.markov_w2 = nn.Linear(rank, draft_vocab_size or vocab_size, bias=False)

    def get_prev_embeddings(self, token_ids: mx.array) -> mx.array:
        return self.markov_w1(token_ids)

    def apply_step_logits(self, logits: mx.array, token_ids: mx.array) -> mx.array:
        return logits + self.markov_w2(self.get_prev_embeddings(token_ids))

    def sample_block(
        self,
        base_logits: mx.array,
        *,
        first_prev_tokens: mx.array,
        sampler: Callable[[mx.array], mx.array],
    ) -> mx.array:
        proposal_length = int(base_logits.shape[1])
        if proposal_length == 0:
            return mx.zeros((base_logits.shape[0], 0), dtype=mx.int32)
        previous_tokens = first_prev_tokens.reshape(-1)
        sampled = []
        for step in range(proposal_length):
            step_logits = self.apply_step_logits(base_logits[:, step], previous_tokens)
            previous_tokens = sampler(step_logits).reshape(-1)
            sampled.append(previous_tokens[:, None])
        return mx.concatenate(sampled, axis=1)


class DSparkConfidenceHead(nn.Module):
    def __init__(
        self, hidden_size: int, markov_rank: int, with_markov: bool = True
    ) -> None:
        super().__init__()
        self.with_markov = with_markov
        input_size = hidden_size + markov_rank if with_markov else hidden_size
        self.proj = nn.Linear(input_size, 1, bias=True)

    def __call__(
        self, hidden_states: mx.array, markov_embeddings: mx.array
    ) -> mx.array:
        features = (
            mx.concatenate([hidden_states, markov_embeddings], axis=-1)
            if self.with_markov
            else hidden_states
        )
        return mx.sigmoid(self.proj(features).squeeze(-1).astype(mx.float32))


def _build_gemma4_dspark_rope(config: Gemma4DSparkConfig) -> Any:
    layer_types = config.layer_types or ["full_attention"] * config.num_hidden_layers
    layer_key = (
        "sliding_attention"
        if layer_types[0] == "sliding_attention"
        else "full_attention"
    )
    params = dict(config.rope_parameters.get(layer_key) or {})
    dims = (
        config.global_head_dim
        if layer_key == "full_attention" and config.global_head_dim
        else config.head_dim
    )
    return initialize_rope(
        dims=dims,
        traditional=config.rope_traditional,
        base=params.get("rope_theta", 10000.0),
        scaling_config=params,
        max_position_embeddings=config.max_position_embeddings,
    )


class Gemma4DSparkAttention(DFlashAttention):
    """DFlash context/proposal attention with Gemma 4 ``k_eq_v`` and ``global_head_dim``."""

    def __init__(self, config: Gemma4DSparkConfig, layer_idx: int) -> None:
        nn.Module.__init__(self)
        layer_types = (
            config.layer_types or ["full_attention"] * config.num_hidden_layers
        )
        self.is_sliding = layer_types[layer_idx] == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None
        self.head_dim = (
            config.global_head_dim
            if (not self.is_sliding and config.global_head_dim)
            else config.head_dim
        )
        self.use_k_eq_v = bool(config.attention_k_eq_v) and not self.is_sliding
        self.n_heads = config.num_attention_heads
        if self.use_k_eq_v and config.num_global_key_value_heads is not None:
            self.n_kv_heads = config.num_global_key_value_heads
        else:
            self.n_kv_heads = config.num_key_value_heads
        self.scale = 1.0
        self.is_causal = bool(getattr(config, "is_causal", self.is_sliding))
        self.attention_sink_bias = (
            mx.zeros((self.n_heads,))
            if getattr(config, "attention_sink_bias", False)
            else None
        )

        dim = config.hidden_size
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        if not self.use_k_eq_v:
            self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _project_kv(self, x: mx.array) -> tuple[mx.array, mx.array]:
        keys = self.k_proj(x)
        return (keys, keys) if self.use_k_eq_v else (keys, self.v_proj(x))


class Gemma4DSparkDecoderLayer(nn.Module):
    def __init__(self, config: Gemma4DSparkConfig, layer_idx: int) -> None:
        super().__init__()
        eps = config.rms_norm_eps
        self.self_attn = Gemma4DSparkAttention(config, layer_idx)
        self.mlp = Gemma4MLP(config, layer_idx)  # type: ignore[arg-type]
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=eps)
        self.pre_feedforward_layernorm = nn.RMSNorm(config.hidden_size, eps=eps)
        self.post_feedforward_layernorm = nn.RMSNorm(config.hidden_size, eps=eps)
        self.layer_scalar = mx.ones((1,))

    def __call__(
        self,
        x: mx.array,
        x_ctx: mx.array,
        rope: Any,
        cache: Any,
        projected_context: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        residual = x
        h = self.self_attn(
            self.input_layernorm(x), x_ctx, rope, cache, projected_context
        )
        h = residual + self.post_attention_layernorm(h)

        residual = h
        h = self.post_feedforward_layernorm(
            self.mlp(self.pre_feedforward_layernorm(h))
        )
        h = residual + h
        return h * self.layer_scalar

    def forward_cached_block(
        self,
        x: mx.array,
        rope: Any,
        cache: Any,
        *,
        use_conv_kernel: bool = True,
    ) -> mx.array:
        del use_conv_kernel
        residual = x
        attended = dflash_cached_layer_attend(self, self.input_layernorm(x), rope, cache)
        h = residual + self.post_attention_layernorm(attended)
        residual = h
        ffw = self.post_feedforward_layernorm(
            self.mlp(self.pre_feedforward_layernorm(h))
        )
        return (residual + ffw) * self.layer_scalar


class Gemma4DSparkDraftModel(DFlashDraftModel):
    """Native Gemma 4 DSpark drafter (untied ``embed_tokens`` / ``lm_head``)."""

    layer_class = Gemma4DSparkDecoderLayer
    is_native_drafter = True
    _heylook_native_model = True
    _heylook_native_drafter = True

    def __init__(self, config: Gemma4DSparkConfig) -> None:
        super().__init__(config)  # type: ignore[arg-type]
        self.prefer_requested_block_size = config.block_size_policy == "fixed"
        self.dflash_initial_block_size = config.dflash_initial_block_size
        self.markov_head = VanillaMarkov(
            config.vocab_size, config.markov_rank, config.draft_vocab_size
        )
        self.d2t: Optional[mx.array] = (
            mx.zeros((config.draft_vocab_size,), dtype=mx.int32)
            if config.draft_vocab_size != config.vocab_size
            else None
        )
        self.confidence_head: Optional[DSparkConfidenceHead] = (
            DSparkConfidenceHead(
                config.hidden_size,
                config.markov_rank,
                with_markov=config.confidence_head_with_markov,
            )
            if config.enable_confidence_head
            else None
        )
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(
            config.hidden_size, config.draft_vocab_size or config.vocab_size, bias=False
        )
        self.embed_scale = float(config.hidden_size**0.5)
        self.rope = _build_gemma4_dspark_rope(config)

    def bind_runtime_optimizations(self) -> bool:
        bound = False
        for layer in self.layers:
            if layer.mlp.try_fuse_gate_up():
                bound = True
        return bound

    def validate_target_compatibility(self, target_model: Any) -> None:
        validate_dflash_target(self.config, target_model, "DSpark")

    def bind(self, target_model: Any) -> "Gemma4DSparkDraftModel":
        self.validate_target_compatibility(target_model)
        embed_tokens, lm_head, embed_scale = (
            self.embed_tokens,
            self.lm_head,
            self.embed_scale,
        )
        super().bind(target_model)
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.embed_scale = embed_scale
        return self

    def draft_block(
        self,
        last_bonus: Any,
        hidden: mx.array,
        cache: list[Any],
        block_size: int,
        sampler: Callable[[mx.array], mx.array],
        token_dtype: mx.Dtype = mx.int32,
    ) -> mx.array:
        proposal_length = int(block_size) - 1
        if proposal_length <= 0:
            batch = 1 if isinstance(last_bonus, int) else int(last_bonus.shape[0])
            return mx.zeros((batch, 0), dtype=token_dtype)

        anchor = (
            mx.array([last_bonus], dtype=token_dtype)
            if isinstance(last_bonus, int)
            else last_bonus.reshape(-1).astype(token_dtype)
        )
        mask_count = proposal_length - int(self.config.sample_from_anchor)
        masks = mx.full(
            (anchor.shape[0], mask_count),
            int(self.config.mask_token_id),
            dtype=token_dtype,
        )
        draft_inputs = mx.concatenate([anchor[:, None], masks], axis=1)
        draft_hidden = self._hidden(draft_inputs, hidden, cache)
        if not self.config.sample_from_anchor:
            draft_hidden = draft_hidden[:, 1:]
        base_logits = self._logits(draft_hidden)

        def sample_target_ids(logits: mx.array) -> mx.array:
            tokens = sampler(logits)
            return tokens if self.d2t is None else tokens + self.d2t[tokens]

        return self.markov_head.sample_block(
            base_logits,
            first_prev_tokens=anchor,
            sampler=sample_target_ids,
        ).astype(token_dtype)

    def sanitize(self, weights: Mapping[str, mx.array]) -> dict[str, mx.array]:
        normalized: dict[str, mx.array] = {}
        for key, value in weights.items():
            key = key.removeprefix("model.")
            if key == "t2d":
                continue
            if key == "d2t":
                value = value.astype(mx.int32)
            if key in normalized:
                raise ValueError(
                    f"Duplicate Gemma 4 DSpark weight key after sanitization: {key}"
                )
            normalized[key] = value
        return normalized


__all__ = [
    "DSparkConfidenceHead",
    "Gemma4DSparkAttention",
    "Gemma4DSparkConfig",
    "Gemma4DSparkDecoderLayer",
    "Gemma4DSparkDraftModel",
    "VanillaMarkov",
]
