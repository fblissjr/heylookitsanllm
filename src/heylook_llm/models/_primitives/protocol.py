"""Explicit ``B=1`` protocols, config mixins, output containers, and scatter helpers.

Self-contained over ``mlx`` and ``numpy`` with zero ``mlx_vlm`` or ``providers/``
imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
import inspect
from typing import TYPE_CHECKING, Any, Optional, Protocol, Sequence, runtime_checkable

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


@dataclass(frozen=True)
class ModelRuntimeCapabilities:
    """Declarative runtime capability flags exposed by native language models."""

    prefers_buffered_rotating: bool = False
    uses_sdpa_window_size: bool = False
    supports_mrope_suffix_embed: bool = False
    supports_cached_image_features: bool = False
    supports_dflash_verify: bool = False
    supports_shared_kv_drafter: bool = False


def model_runtime_capabilities(obj: Any) -> ModelRuntimeCapabilities:
    """Return declarative :class:`ModelRuntimeCapabilities` for ``obj``.

    Uses ``obj.runtime_capabilities`` directly when present, and synthesizes an
    equivalent descriptor from legacy runtime markers for non-native upstream
    ``mlx_vlm`` models or lightweight test stubs.
    """
    caps = getattr(obj, "runtime_capabilities", None)
    if isinstance(caps, ModelRuntimeCapabilities):
        return caps
    return ModelRuntimeCapabilities(
        prefers_buffered_rotating=bool(
            getattr(obj, "_heylook_prefers_buffered_rotating", False)
        ),
        uses_sdpa_window_size=bool(
            getattr(obj, "_heylook_uses_sdpa_window_size", False)
        ),
        supports_mrope_suffix_embed=bool(
            getattr(obj, "_heylook_qwen3_5_suffix_embed", False)
            or getattr(obj, "_heylook_qwen4_suffix_embed", False)
        ),
        supports_cached_image_features=bool(
            getattr(obj, "supports_cached_image_features", False)
            or getattr(obj, "_heylook_supports_cached_image_features", False)
            or callable(getattr(obj, "plan_vision_cache_items", None))
        ),
        supports_dflash_verify=bool(
            callable(getattr(obj, "verify_dflash", None))
            or callable(getattr(obj, "_heylook_verify_dflash", None))
        ),
        supports_shared_kv_drafter=bool(
            callable(getattr(obj, "shared_kv_from_cache", None))
        ),
    )


def is_native_model(obj: Any) -> bool:
    """True when ``obj`` is a Heylook-owned native model or language model."""
    return bool(
        getattr(obj, "is_native_model", False)
        or getattr(obj, "_heylook_native_model", False)
    )


def native_model_type(obj: Any) -> Optional[str]:
    """Return canonical native ``model_type`` for ``obj``, or ``None``."""
    mt = getattr(obj, "native_model_type", None) or getattr(
        obj, "_heylook_native_model_type", None
    )
    return str(mt) if isinstance(mt, str) and mt else None


def is_native_drafter(obj: Any) -> bool:
    """True when ``obj`` is a Heylook-owned native MTP/DFlash drafter."""
    return bool(
        getattr(obj, "is_native_drafter", False)
        or getattr(obj, "_heylook_native_drafter", False)
    )


@dataclass(frozen=True)
class VisionCacheItem:
    """Single image/video cache entry planned by a ``VisionFeatureEncoderProtocol``."""

    sort_pos: int
    cache_key: str
    expected_tokens: Optional[int]
    span: Optional[tuple[int, int]]
    payload: Any


def plan_grid_vision_items(
    raw_inputs: Mapping[str, Any],
    *,
    per_image_keys: Sequence[str] = (),
    per_video_keys: Sequence[str] = (),
    image_spans: Sequence[tuple[int, int]] = (),
    video_spans: Sequence[tuple[int, int]] = (),
    merge_size: int = 2,
    video_compression_ratio: int = 1,
    image_key_prefix: str = "qwen_img",
    video_key_prefix: str = "qwen_vid",
    allow_video: bool = True,
) -> Optional[list[VisionCacheItem]]:
    """Plan per-item cache entries for grid-THW vision towers (Qwen / Muse-Glimmer).

    Returns ``None`` when the request layout is incompatible or unsupported so
    callers stand down cleanly onto the model's uncached forward path.
    """
    import mlx.core as mx

    pixel_values = raw_inputs.get("pixel_values")
    image_grid_thw = raw_inputs.get("image_grid_thw")
    pixel_values_videos = raw_inputs.get("pixel_values_videos")
    video_grid_thw = raw_inputs.get("video_grid_thw")

    if pixel_values_videos is not None and not allow_video:
        return None
    if pixel_values is not None and not isinstance(image_grid_thw, mx.array):
        return None
    if pixel_values_videos is not None and not isinstance(video_grid_thw, mx.array):
        return None

    n_images = len(per_image_keys) if pixel_values is not None else 0
    n_videos = len(per_video_keys) if pixel_values_videos is not None else 0
    if n_images == 0 and n_videos == 0:
        return None
    if n_images > 0 and n_videos > 0 and (
        len(image_spans) != n_images or len(video_spans) != n_videos
    ):
        return None

    merge_sq = max(1, int(merge_size)) * max(1, int(merge_size))
    items: list[VisionCacheItem] = []

    if n_images > 0:
        if (
            not isinstance(pixel_values, mx.array)
            or not isinstance(image_grid_thw, mx.array)
            or image_grid_thw.ndim != 2
            or int(image_grid_thw.shape[0]) != n_images
            or int(image_grid_thw.shape[1]) != 3
        ):
            return None
        img_grid_dtype = image_grid_thw.dtype
        img_rows = [[int(x) for x in row] for row in image_grid_thw.tolist()]
        img_patches = [t * h * w for t, h, w in img_rows]
        if sum(img_patches) != int(pixel_values.shape[0]) or any(
            p <= 0 or (p % merge_sq) != 0 for p in img_patches
        ):
            return None
        img_toks = [p // merge_sq for p in img_patches]
        eff_img_spans = image_spans if len(image_spans) == n_images else ()
        if eff_img_spans and any(
            (e - s) != tok_cnt for (s, e), tok_cnt in zip(eff_img_spans, img_toks)
        ):
            return None
        cur = 0
        for idx in range(n_images):
            t, h, w = img_rows[idx]
            p = img_patches[idx]
            sp = eff_img_spans[idx] if eff_img_spans else None
            sort_pos = sp[0] if sp is not None else idx
            items.append(
                VisionCacheItem(
                    sort_pos=sort_pos,
                    cache_key=f"{image_key_prefix}:{per_image_keys[idx]}:{t}x{h}x{w}",
                    expected_tokens=img_toks[idx],
                    span=sp,
                    payload=("image", pixel_values[cur : cur + p], [t, h, w], img_grid_dtype),
                )
            )
            cur += p

    if n_videos > 0:
        if (
            not isinstance(pixel_values_videos, mx.array)
            or not isinstance(video_grid_thw, mx.array)
            or video_grid_thw.ndim != 2
            or int(video_grid_thw.shape[0]) != n_videos
            or int(video_grid_thw.shape[1]) != 3
        ):
            return None
        vid_grid_dtype = video_grid_thw.dtype
        vid_rows = [[int(x) for x in row] for row in video_grid_thw.tolist()]
        vid_patches = [t * h * w for t, h, w in vid_rows]
        ratio = max(1, int(video_compression_ratio))
        vid_merge = merge_sq * ratio
        if sum(vid_patches) != int(pixel_values_videos.shape[0]) or any(
            p <= 0 or (p % vid_merge) != 0 for p in vid_patches
        ):
            return None
        vid_toks = [p // vid_merge for p in vid_patches]
        eff_vid_spans = video_spans if len(video_spans) == n_videos else ()
        ratio_tag = f":r{ratio}" if ratio > 1 else ""
        cur = 0
        for idx in range(n_videos):
            t, h, w = vid_rows[idx]
            p = vid_patches[idx]
            sp = eff_vid_spans[idx] if eff_vid_spans else None
            sort_pos = sp[0] if sp is not None else (n_images + idx)
            items.append(
                VisionCacheItem(
                    sort_pos=sort_pos,
                    cache_key=f"{video_key_prefix}:{per_video_keys[idx]}:{t}x{h}x{w}{ratio_tag}",
                    expected_tokens=vid_toks[idx],
                    span=sp,
                    payload=("video", pixel_values_videos[cur : cur + p], [t, h, w], vid_grid_dtype),
                )
            )
            cur += p

    items.sort(key=lambda entry: entry.sort_pos)
    return items


@runtime_checkable
class VisionFeatureEncoderProtocol(Protocol):
    """Protocol implemented by native VLMs supporting per-item vision caching."""

    supports_cached_image_features: bool

    def plan_vision_cache_items(
        self,
        raw_inputs: Mapping[str, Any],
        *,
        per_image_keys: Sequence[str] = (),
        per_video_keys: Sequence[str] = (),
        image_spans: Sequence[tuple[int, int]] = (),
        video_spans: Sequence[tuple[int, int]] = (),
    ) -> Optional[list[VisionCacheItem]]: ...

    def encode_vision_item(self, payload: Any) -> Any: ...

    def assemble_vision_features(self, items: Sequence[Any]) -> Any: ...


@runtime_checkable
class DFlashTargetProtocol(Protocol):
    """Protocol for language models exposing atomic DFlash verify + layer capture."""

    def verify_dflash(
        self,
        inputs: Any,
        cache: list[Any],
        capture_layer_ids: Sequence[int],
        *,
        skip_logits: bool = False,
    ) -> tuple[list[Any], Any, Optional[Any], Any]: ...


@runtime_checkable
class StatefulMTPDrafterProtocol(Protocol):
    """Protocol for autoregressive MTP drafters holding a KV cache across chunks."""

    is_stateful_mtp: bool

    @property
    def draft_cache(self) -> list[Any]: ...

    def restore_draft_cache(
        self, layers: Optional[list[Any]], position: int
    ) -> bool: ...

    def prefill_chunk(
        self, tokens: Any, hidden: Any, token_dtype: Any
    ) -> Any: ...

    def seed_from_first_token(
        self,
        first_token: int,
        prev_hidden: Any,
        sampler: Any,
        token_dtype: Any,
        greedy: bool,
    ) -> None: ...

    def clear_round_state(self) -> None: ...

    def snapshot_cache_state(
        self, pending_prev_hidden: Optional[Any]
    ) -> dict[str, Any]: ...


@runtime_checkable
class PrefixCacheableLayerProtocol(Protocol):
    """Protocol implemented by native cache layers for CoW ``PrefixCacheStore``."""

    cache_kind: str

    def is_recurrent_cache(self) -> bool: ...

    def is_rotating_cache(self) -> bool: ...

    def supports_prefix_snapshot(self) -> bool: ...

    def will_evict_on_append(
        self, incoming: int, target_len: int
    ) -> Optional[int]: ...

    def to_buffered_rotating(self, buffer_size: int) -> Any: ...

    def min_rotating_window(self) -> Optional[int]: ...

    def leaf_offsets(self) -> tuple[int, ...]: ...


@runtime_checkable
class NativeLanguageModelProtocol(Protocol):
    args: Any
    # mlx.nn.Module stores child modules in dict storage, which Python's
    # @runtime_checkable inspect.getattr_static check cannot see.
    if TYPE_CHECKING:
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
    ) -> bool: ...


@runtime_checkable
class NativeVLMProtocol(Protocol):
    config: Any
    if TYPE_CHECKING:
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

    def make_chronological_cache(self, *, buffer_size: int = 64) -> list[Any]: ...

    def project_context(self, captured: Sequence[Any]) -> Any: ...

    def draft_block_hidden(
        self,
        inputs: Any,
        draft_cache: list[Any],
        *,
        use_conv_kernel: Optional[bool] = None,
    ) -> Any: ...


__all__ = [
    "BaseModelConfig",
    "DFlashTargetProtocol",
    "InputEmbeddingsFeatures",
    "LanguageModelOutput",
    "ModelRuntimeCapabilities",
    "NativeDFlashDrafterProtocol",
    "NativeLanguageModelProtocol",
    "NativeMTPDrafterProtocol",
    "NativeVLMProtocol",
    "PrefixCacheableLayerProtocol",
    "StatefulMTPDrafterProtocol",
    "VisionCacheItem",
    "VisionFeatureEncoderProtocol",
    "config_kwargs",
    "is_native_drafter",
    "is_native_model",
    "make_language_model_output",
    "masked_scatter",
    "masked_scatter_mlx",
    "maybe_deserialize_config",
    "model_runtime_capabilities",
    "module_compute_dtype",
    "native_model_type",
    "plan_grid_vision_items",
]
