"""Pure-MLX Muse-Glimmer (1.0 & 1.5) VLM and text-only model wrappers.

Zero ``mlx_vlm`` or ``providers/`` imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.protocol import (
    InputEmbeddingsFeatures,
    VisionCacheItem,
    masked_scatter_mlx,
    module_compute_dtype,
    plan_grid_vision_items,
)
from .config import MuseGlimmerModelConfig, MuseGlimmerTextConfig
from .language import MuseGlimmerLanguageModel, RMSNormNoScale
from .vision import VisionModel, gelu

_NESTED_VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.perception_emb_norm.",
)


class VisionAdapter(nn.Module):
    def __init__(self, config: MuseGlimmerModelConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(
            config.out_hidden_size, config.projector_hidden_size, bias=False
        )
        self.fc2 = nn.Linear(
            config.projector_hidden_size, config.projector_hidden_size, bias=False
        )

    def __call__(self, x: mx.array) -> mx.array:
        return gelu(self.fc2(gelu(self.fc1(x))))


def _sanitize_muse_glimmer_weights(
    weights: dict[str, mx.array],
) -> dict[str, mx.array]:
    sanitized: dict[str, mx.array] = {}
    for key, value in weights.items():
        if "rotary_emb.inv_freq" in key:
            continue
        if key.startswith("model.language_model."):
            key = key.replace("model.language_model.", "language_model.model.", 1)
        elif key.startswith(_NESTED_VISION_PREFIXES):
            key = key[len("model.") :]
        elif key.startswith(("model.", "lm_head.")):
            key = "language_model." + key
        sanitized[key] = value
    return sanitized


def _insert_vision_features(
    embeddings: mx.array,
    mask: mx.array,
    features: mx.array,
    modality: str,
) -> mx.array:
    count = int(mask.sum().item())
    if count != int(features.shape[0]):
        raise ValueError(
            f"{modality} features and {modality.lower()} tokens do not match: "
            f"tokens={count}, features={features.shape[0]}"
        )
    return masked_scatter_mlx(embeddings, mask, features.astype(embeddings.dtype))


class MuseGlimmerModelWrapper(nn.Module):
    is_native_model = True
    supports_cached_image_features = True
    _heylook_native_model = True
    _heylook_supports_cached_image_features = True

    def __init__(self, config: MuseGlimmerModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = MuseGlimmerLanguageModel(config.text_config)
        self.vision_tower = VisionModel(config.vision_config)
        self.vision_adapter = VisionAdapter(config)
        self.vision_projection = nn.Linear(
            config.projector_hidden_size,
            config.text_config.hidden_size,
            bias=False,
        )
        self.perception_emb_norm = RMSNormNoScale(config.text_config.rms_norm_eps)

    def _encode_vision(
        self,
        pixel_values: mx.array,
        grid_thw: Optional[mx.array],
        *,
        is_video: bool = False,
    ) -> mx.array:
        if grid_thw is None:
            modality = "video" if is_video else "image"
            raise ValueError(
                f"{modality}_grid_thw is required to encode Muse Glimmer {modality}s."
            )
        dtype = module_compute_dtype(
            self.vision_tower.patch_embedder.patch_embedding, fallback=mx.bfloat16
        )
        features = self.vision_tower(
            pixel_values.astype(dtype), grid_thw, is_video=is_video
        )
        features = self.vision_adapter(features)
        features = self.vision_projection(features)
        return self.perception_emb_norm(features)

    def encode_image(
        self, pixel_values: mx.array, image_grid_thw: Optional[mx.array] = None
    ) -> mx.array:
        return self._encode_vision(pixel_values, image_grid_thw, is_video=False)

    def encode_video(
        self, pixel_values: mx.array, video_grid_thw: Optional[mx.array] = None
    ) -> mx.array:
        return self._encode_vision(pixel_values, video_grid_thw, is_video=True)

    @property
    def vision_hidden_size(self) -> Optional[int]:
        tc = getattr(self.config, "text_config", None)
        val = getattr(tc, "hidden_size", None)
        return int(val) if isinstance(val, int) and val > 0 else None

    @property
    def vision_feature_dtype(self) -> Any:
        emb_mod = getattr(getattr(self.language_model, "model", None), "embed_tokens", None)
        return module_compute_dtype(emb_mod, fallback=mx.bfloat16)

    def plan_vision_cache_items(
        self,
        raw_inputs: Mapping[str, Any],
        *,
        per_image_keys: Sequence[str] = (),
        per_video_keys: Sequence[str] = (),
        image_spans: Sequence[tuple[int, int]] = (),
        video_spans: Sequence[tuple[int, int]] = (),
    ) -> Optional[list[VisionCacheItem]]:
        vision_cfg = getattr(self.config, "vision_config", None)
        merge_size = int(
            getattr(vision_cfg, "merge_size", None)
            or getattr(vision_cfg, "spatial_merge_size", 2)
            or 2
        )
        video_ratio = int(getattr(vision_cfg, "video_compression_ratio", 1) or 1)
        return plan_grid_vision_items(
            raw_inputs,
            per_image_keys=per_image_keys,
            per_video_keys=per_video_keys,
            image_spans=image_spans,
            video_spans=video_spans,
            merge_size=merge_size,
            video_compression_ratio=video_ratio,
            image_key_prefix="grid_img",
            video_key_prefix="grid_vid",
            allow_video=True,
        )

    def encode_vision_item(self, payload: Any) -> Optional[mx.array]:
        kind, pixels, grid_row, grid_dtype = payload
        grid_i = mx.array([grid_row], dtype=grid_dtype)
        enc = (
            self.encode_video(pixels, video_grid_thw=grid_i)
            if kind == "video"
            else self.encode_image(pixels, image_grid_thw=grid_i)
        )
        if isinstance(enc, tuple):
            enc = enc[0]
        mx.eval(enc)
        if not isinstance(enc, mx.array):
            return None
        if enc.ndim == 3 and int(enc.shape[0]) == 1:
            enc = enc[0]
        if enc.ndim != 2:
            return None
        return mx.contiguous(enc)

    def assemble_vision_features(self, items: Sequence[Any]) -> mx.array:
        return items[0] if len(items) == 1 else mx.concatenate(list(items), axis=0)

    def _encode_image(
        self, pixel_values: mx.array, image_grid_thw: Optional[mx.array] = None
    ) -> mx.array:
        return self.encode_image(pixel_values, image_grid_thw=image_grid_thw)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures:
        inner = self.language_model.model
        inputs_embeds = inner.embed_norm(inner.embed_tokens(input_ids))
        cached = kwargs.get("cached_image_features")
        if cached is not None:
            # Assembled cached features already hold image and video spans in token order.
            token_mask = (input_ids == self.config.image_token_id) | (
                input_ids == self.config.video_token_id
            )
            return InputEmbeddingsFeatures(
                inputs_embeds=_insert_vision_features(
                    inputs_embeds, token_mask, cached, "Image"
                )
            )

        video_values = kwargs.get("pixel_values_videos")
        image_grid = kwargs.get("image_grid_thw")
        video_grid = kwargs.get("video_grid_thw")
        if video_values is None and video_grid is not None and image_grid is None:
            video_values, pixel_values = pixel_values, None
        if pixel_values is None and video_values is None:
            return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

        if pixel_values is not None:
            image_features = self.encode_image(pixel_values, image_grid_thw=image_grid)
            inputs_embeds = _insert_vision_features(
                inputs_embeds,
                input_ids == self.config.image_token_id,
                image_features,
                "Image",
            )
        if video_values is not None:
            video_features = self.encode_video(video_values, video_grid_thw=video_grid)
            inputs_embeds = _insert_vision_features(
                inputs_embeds,
                input_ids == self.config.video_token_id,
                video_features,
                "Video",
            )
        return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache: Optional[list[Any]] = None,
        **kwargs: Any,
    ):
        del mask
        capture_layer_ids = kwargs.pop("capture_layer_ids", None)
        logits_to_keep = kwargs.pop("logits_to_keep", None)
        skip_logits = bool(kwargs.pop("skip_logits", False))
        return_hidden = bool(kwargs.pop("return_hidden", False))
        embeddings = self.get_input_embeddings(
            input_ids=input_ids, pixel_values=pixel_values, **kwargs
        )
        return self.language_model(
            input_ids,
            cache=cache,
            inputs_embeds=embeddings.inputs_embeds,
            capture_layer_ids=capture_layer_ids,
            logits_to_keep=logits_to_keep,
            skip_logits=skip_logits,
            return_hidden=return_hidden,
        )

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def quantization_path_aliases(self, path: str) -> list[str]:
        aliases: list[str] = []
        if path.startswith("language_model.model."):
            aliases.append(path.replace("language_model.model.", "model.language_model.", 1))
        elif path == "language_model.lm_head":
            aliases.append("lm_head")
        elif path.startswith(("vision_tower.", "vision_adapter.", "vision_projection.")):
            aliases.append(f"model.{path}")
        return aliases

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return _sanitize_muse_glimmer_weights(weights)


class MuseGlimmerTextModelWrapper(nn.Module):
    is_native_model = True
    _heylook_native_model = True
    def __init__(self, config: MuseGlimmerTextConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = MuseGlimmerLanguageModel(config)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures:
        del pixel_values, kwargs
        inner = self.language_model.model
        return InputEmbeddingsFeatures(
            inputs_embeds=inner.embed_norm(inner.embed_tokens(input_ids))
        )

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        cache: Optional[list[Any]] = None,
        **kwargs: Any,
    ):
        return self.language_model(input_ids, cache=cache, **kwargs)

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def quantization_path_aliases(self, path: str) -> list[str]:
        aliases: list[str] = []
        if path.startswith("language_model.model."):
            aliases.append(path.replace("language_model.model.", "model.language_model.", 1))
        elif path == "language_model.lm_head":
            aliases.append("lm_head")
        return aliases

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        sanitized: dict[str, mx.array] = {}
        for key, value in weights.items():
            if "rotary_emb.inv_freq" in key:
                continue
            if key.startswith(("vision_tower.", "model.vision_tower.", "vision_adapter.", "model.vision_adapter.", "vision_projection.", "model.vision_projection.", "perception_emb_norm.", "model.perception_emb_norm.")):
                continue
            if key.startswith("model.language_model."):
                key = key.replace("model.language_model.", "language_model.model.", 1)
            elif key.startswith(("model.", "lm_head.")):
                key = "language_model." + key
            sanitized[key] = value
        return sanitized


Model = MuseGlimmerModelWrapper

__all__ = [
    "Model",
    "MuseGlimmerModelWrapper",
    "MuseGlimmerTextModelWrapper",
    "VisionAdapter",
    "_sanitize_muse_glimmer_weights",
]
