"""Explicit ``B=1`` protocols, config mixins, output containers, and scatter helpers.

Self-contained over ``mlx`` and ``numpy`` with zero ``mlx_vlm`` or ``providers/``
imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
import inspect
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

import numpy as np


def config_kwargs(cls: type, params: Mapping[str, Any]) -> dict[str, Any]:
    """Filter ``params`` to keyword arguments accepted by ``cls.__init__``."""
    sig = inspect.signature(cls).parameters
    return {k: v for k, v in params.items() if k in sig}


def maybe_deserialize_config(
    cls: type,
    value: Any,
    *,
    require_all_fields: bool = False,
) -> Any:
    """Deserialize ``value`` with ``cls.from_dict`` when it is a mapping or None."""
    if isinstance(value, cls):
        return value
    if value is None:
        return cls.from_dict({}) if not require_all_fields else cls()
    if isinstance(value, Mapping):
        if hasattr(cls, "from_dict"):
            return cls.from_dict(dict(value))
        return cls(**config_kwargs(cls, value))
    return value


def _to_plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    return value


@dataclass
class BaseModelConfig:
    """Minimal dataclass config base compatible with HF/MLX ``config.json`` dicts."""

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]):
        return cls(**config_kwargs(cls, params))

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(self)


@dataclass
class InputEmbeddingsFeatures:
    """Multimodal input embeddings and metadata consumed by ``b1_runner``."""

    inputs_embeds: Any
    attention_mask_4d: Optional[Any] = None
    visual_pos_masks: Optional[Any] = None
    deepstack_visual_embeds: Optional[Any] = None
    per_layer_inputs: Optional[Any] = None
    cross_attention_states: Optional[Any] = None
    cross_attention_mask: Optional[Any] = None
    full_text_row_masked_out_mask: Optional[Any] = None
    decoder_inputs_embeds: Optional[Any] = None
    attention_mask: Optional[Any] = None
    position_ids: Optional[Any] = None
    pos_hw: Optional[Any] = None
    rope_deltas: Optional[Any] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs_embeds": self.inputs_embeds,
            "attention_mask_4d": self.attention_mask_4d,
            "visual_pos_masks": self.visual_pos_masks,
            "deepstack_visual_embeds": self.deepstack_visual_embeds,
            "per_layer_inputs": self.per_layer_inputs,
            "cross_attention_states": self.cross_attention_states,
            "cross_attention_mask": self.cross_attention_mask,
            "full_text_row_masked_out_mask": self.full_text_row_masked_out_mask,
            "decoder_inputs_embeds": self.decoder_inputs_embeds,
            "attention_mask": self.attention_mask,
            "position_ids": self.position_ids,
            "pos_hw": self.pos_hw,
            "rope_deltas": self.rope_deltas,
        }


@dataclass
class LanguageModelOutput:
    """Standard language-model forward output container."""

    logits: Any = None
    hidden_states: Optional[list[Any]] = None
    cross_attention_states: Optional[list[Any]] = None
    encoder_outputs: Optional[list[Any]] = None
    gdn_states: Any = None
    shared_kv_states: Optional[dict[str, Any]] = None


def make_language_model_output(
    *,
    logits: Any = None,
    hidden_states: Optional[list[Any]] = None,
    cross_attention_states: Optional[list[Any]] = None,
    encoder_outputs: Optional[list[Any]] = None,
    gdn_states: Any = None,
    shared_kv_states: Optional[dict[str, Any]] = None,
) -> LanguageModelOutput:
    """Construct a native :class:`LanguageModelOutput` instance."""
    return LanguageModelOutput(
        logits=logits,
        hidden_states=hidden_states,
        cross_attention_states=cross_attention_states,
        encoder_outputs=encoder_outputs,
        gdn_states=gdn_states,
        shared_kv_states=shared_kv_states,
    )


def module_compute_dtype(mod: Any, fallback: Any = None) -> Any:
    """Return the floating compute dtype of ``mod``, safe for quantized layers.

    Quantized ``nn.QuantizedEmbedding`` / ``nn.QuantizedLinear`` store packed
    ``uint32`` in ``.weight`` and floating values in ``.scales`` (or ``.biases``).
    Unquantized modules store floating weights directly in ``.weight``.
    """
    import mlx.core as mx

    default_fallback = mx.bfloat16 if fallback is None else fallback
    if mod is None:
        return default_fallback
    for attr in ("scales", "biases", "weight"):
        tensor = getattr(mod, attr, None)
        dtype = getattr(tensor, "dtype", None)
        if dtype is not None and mx.issubdtype(dtype, mx.floating):
            return dtype
    return default_fallback


def masked_scatter(
    final_embedding: Any,
    image_mask_expanded: Any,
    scaled_image_features: Any,
) -> Any:
    """Scatter whole token rows of features into ``final_embedding``.

    Scatters rows of the ``(-1, hidden)`` view instead of flattening the full
    tensor so long-context embeddings never overflow MLX's int32 1-D index limit.
    """
    import mlx.core as mx

    final_shape = final_embedding.shape
    hidden_size = final_shape[-1]
    embedding_rows = final_embedding.reshape(-1, hidden_size)
    token_mask = image_mask_expanded[..., 0].reshape(-1)
    image_positions = mx.array(np.where(token_mask)[0], mx.uint32)
    feature_rows = scaled_image_features.reshape(-1, hidden_size)
    if image_positions.size != feature_rows.shape[0]:
        raise ValueError(
            "Image features and image tokens do not match: "
            f"tokens={image_positions.size}, features={feature_rows.shape[0]}"
        )
    if image_positions.size:
        embedding_rows[image_positions] = feature_rows
    return embedding_rows.reshape(final_shape)


def masked_scatter_mlx(
    embeddings: Any,
    token_mask: Any,
    features: Any,
    *,
    allow_truncation: bool = False,
    cycle_features: bool = False,
) -> Any:
    """Scatter feature rows into ``embeddings`` on GPU without a host read."""
    import mlx.core as mx

    width = embeddings.shape[-1]
    rows = embeddings.reshape(-1, width)
    features = features.reshape(-1, width)
    count = int(features.shape[0])
    token_mask = token_mask.reshape(-1)
    if token_mask.size == 0 or count == 0:
        return embeddings

    if cycle_features:
        feature_ids = mx.cumsum(token_mask, inclusive=False) % count
        return mx.where(token_mask[:, None], features[feature_ids], rows).reshape(
            embeddings.shape
        )

    if allow_truncation:
        feature_ids = mx.full(token_mask.shape, count, dtype=mx.uint32)
        feature_ids[token_mask] = mx.arange(count, dtype=mx.uint32)
        positions = mx.argsort(feature_ids)[:count]
        features = mx.where(
            (feature_ids[positions] != count)[:, None],
            features[: positions.size],
            rows[positions],
        )
    else:
        positions = mx.searchsorted(mx.cumsum(token_mask), mx.arange(1, count + 1))
    rows[positions] = features
    return rows.reshape(embeddings.shape)


@runtime_checkable
class NativeLanguageModelProtocol(Protocol):
    args: Any
    model: Any

    def __call__(
        self,
        inputs: Any,
        inputs_embeds: Optional[Any] = None,
        mask: Optional[Any] = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> Any: ...

    def make_cache(self) -> list[Any]: ...

    def rollback_speculative_cache(
        self, caches: Sequence[Any], rollback_state: Any, accepted: Any, block_size: int
    ) -> int: ...


@runtime_checkable
class NativeVLMProtocol(Protocol):
    config: Any
    language_model: NativeLanguageModelProtocol

    def get_input_embeddings(
        self,
        input_ids: Optional[Any] = None,
        pixel_values: Optional[Any] = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures: ...

    def sanitize(self, weights: dict[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class NativeMTPDrafterProtocol(Protocol):
    config: Any

    def bind(self, target_model: Any) -> Any: ...

    def reset(self, target_model: Any) -> list[Any]: ...

    def draft_block(
        self,
        last_bonus: Any,
        hidden: Any,
        cache: Any,
        block_size: int,
        sampler: Any,
        token_dtype: Any = ...,
        greedy: bool = False,
    ) -> Any: ...


@runtime_checkable
class NativeDFlashDrafterProtocol(Protocol):
    config: Any

    def bind(self, target_model: Any) -> Any: ...

    def reset(self, target_model: Any) -> list[Any]: ...

    def make_cache(self) -> list[Any]: ...


__all__ = [
    "BaseModelConfig",
    "InputEmbeddingsFeatures",
    "LanguageModelOutput",
    "NativeDFlashDrafterProtocol",
    "NativeLanguageModelProtocol",
    "NativeMTPDrafterProtocol",
    "NativeVLMProtocol",
    "config_kwargs",
    "make_language_model_output",
    "masked_scatter",
    "masked_scatter_mlx",
    "maybe_deserialize_config",
    "module_compute_dtype",
]
