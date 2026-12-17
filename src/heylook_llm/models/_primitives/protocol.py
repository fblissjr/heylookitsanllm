"""Explicit ``B=1`` protocols, config mixins, and output containers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
import inspect
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from heylook_llm.providers.common import mlx_vlm_adapter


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
    """Multimodal input embeddings and M-RoPE position metadata for ``b1_runner``."""

    inputs_embeds: Any
    position_ids: Optional[Any] = None
    rope_deltas: Optional[Any] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs_embeds": self.inputs_embeds,
            "position_ids": self.position_ids,
            "rope_deltas": self.rope_deltas,
        }


@dataclass
class _FallbackLanguageModelOutput:
    logits: Any = None
    hidden_states: Optional[list[Any]] = None
    gdn_states: Any = None
    shared_kv_states: Optional[dict[str, Any]] = None


def make_language_model_output(
    *,
    logits: Any = None,
    hidden_states: Optional[list[Any]] = None,
    gdn_states: Any = None,
    shared_kv_states: Optional[dict[str, Any]] = None,
) -> Any:
    """Construct an upstream-compatible ``LanguageModelOutput`` instance."""
    try:
        cls = mlx_vlm_adapter.language_model_output_class()
    except Exception:
        cls = _FallbackLanguageModelOutput
    return cls(
        logits=logits,
        hidden_states=hidden_states,
        gdn_states=gdn_states,
        shared_kv_states=shared_kv_states,
    )


def masked_scatter(
    final_embedding: Any,
    image_mask_expanded: Any,
    scaled_image_features: Any,
) -> Any:
    """Scatter visual features into masked positions of ``final_embedding``."""
    import mlx.core as mx

    final_shape = final_embedding.shape
    flat_features = mx.flatten(scaled_image_features)
    flat_embedding = mx.flatten(final_embedding)
    flat_mask = mx.flatten(image_mask_expanded)
    image_positions = mx.array(np.where(flat_mask)[0], mx.uint32)
    flat_embedding[image_positions] = flat_features
    return mx.reshape(flat_embedding, final_shape)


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
