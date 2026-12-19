"""Top-level native ``B=1`` Qwen 3.5 / Qwen 3.8 multimodal & text wrappers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.moe import (
    move_expert_projection,
    split_expert_projection,
    stack_expert_projection,
)
from .._primitives.protocol import (
    InputEmbeddingsFeatures,
    VisionCacheItem,
    masked_scatter_mlx,
    module_compute_dtype,
    plan_grid_vision_items,
)
from .._primitives.vision_qwen import QwenVisionModel
from .config import Qwen3_5ModelConfig, Qwen3_5TextConfig, sanitize_qwen3_5_key
from .language import Qwen3_5LanguageModel

NORM_WEIGHT_SUFFIXES: tuple[str, ...] = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


def should_shift_norm_weights(weights: dict[str, mx.array]) -> bool:
    has_mtp_weights = any("mtp." in key for key in weights)
    has_unsanitized_conv1d = any(
        "conv1d.weight" in key and value.shape[-1] != 1
        for key, value in weights.items()
    )
    return has_mtp_weights or has_unsanitized_conv1d


def should_offset_norm_weight(
    original_key: str,
    shift_norm_weights: bool,
    *,
    has_sanitized_conv1d: bool = False,
) -> bool:
    if shift_norm_weights:
        return True
    if has_sanitized_conv1d:
        return False
    return not original_key.startswith("language_model.")


def _sanitize_qwen3_5_weights(
    weights: dict[str, mx.array],
    text_config: Qwen3_5TextConfig,
    *,
    vision_in_channels: Optional[int] = 3,
    text_only: bool = False,
) -> dict[str, mx.array]:
    # The MTP draft shard is separate from the base model. Its presence must not
    # select the base model's RMSNorm loading convention.
    weights = {
        k: v
        for k, v in weights.items()
        if "mtp." not in k and not k.endswith(".input_global_scale")
    }
    shift_norm_weights = should_shift_norm_weights(weights)
    has_sanitized_conv1d = any(
        "conv1d.weight" in key and value.shape[-1] == 1
        for key, value in weights.items()
    )

    if text_config.tie_word_embeddings:
        for suffix in ("weight", "scales", "biases"):
            weights.pop(f"lm_head.{suffix}", None)
            weights.pop(f"language_model.lm_head.{suffix}", None)

    if text_only:
        remapped: dict[str, mx.array] = {}
        for k, v in weights.items():
            if k.startswith(("vision_tower.", "model.visual.", "model.language_model.visual.")):
                continue
            remapped[k] = v
        weights = remapped

    if text_config.is_moe:
        for layer_idx in range(text_config.num_hidden_layers):
            for base in (
                f"model.language_model.layers.{layer_idx}.mlp",
                f"language_model.model.layers.{layer_idx}.mlp",
                f"model.layers.{layer_idx}.mlp",
            ):
                gate_up_key = f"{base}.experts.gate_up_proj"
                if gate_up_key in weights or f"{gate_up_key}.weight" in weights:
                    for name in ("gate_up_proj", "down_proj"):
                        key = f"{base}.experts.{name}"
                        if f"{key}_scales" in weights:
                            weights[f"{key}.scales"] = weights.pop(f"{key}_scales")
                    split_expert_projection(
                        weights,
                        gate_up_key,
                        [
                            f"{base}.switch_mlp.gate_proj",
                            f"{base}.switch_mlp.up_proj",
                        ],
                    )
                    move_expert_projection(
                        weights,
                        f"{base}.experts.down_proj",
                        f"{base}.switch_mlp.down_proj",
                    )
                elif f"{base}.experts.0.up_proj.weight" in weights:
                    for name in ("up_proj", "down_proj", "gate_proj"):
                        stack_expert_projection(
                            weights,
                            f"{base}.experts",
                            name,
                            f"{base}.switch_mlp.{name}",
                            text_config.num_experts,
                        )

    sanitized: dict[str, mx.array] = {}
    for key, value in weights.items():
        original_key = key
        if text_only and key.startswith("model.") and not key.startswith("model.language_model."):
            key = "language_model." + key
        else:
            key = sanitize_qwen3_5_key(key)

        if "conv1d.weight" in key and value.shape[-1] != 1:
            value = value.moveaxis(2, 1)
        if (
            vision_in_channels is not None
            and key.endswith("patch_embed.proj.weight")
            and value.ndim == 5
        ):
            if value.shape[-1] != vision_in_channels and value.shape[1] == vision_in_channels:
                value = value.transpose(0, 2, 3, 4, 1)
        if any(key.endswith(sfx) for sfx in NORM_WEIGHT_SUFFIXES):
            if value.ndim == 1 and should_offset_norm_weight(
                original_key,
                shift_norm_weights,
                has_sanitized_conv1d=has_sanitized_conv1d,
            ):
                value = value + 1.0
        sanitized[key] = value
    return sanitized


class Qwen3_5ModelWrapper(nn.Module):
    """Multimodal ``B=1`` Qwen 3.5 / Qwen 3.8 wrapper (``qwen3_5``, ``qwen3_5_moe``)."""

    is_native_model = True
    supports_cached_image_features = True
    _heylook_native_model = True
    _heylook_supports_cached_image_features = True

    def __init__(self, config: Qwen3_5ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.vision_tower = QwenVisionModel(config.vision_config)
        self.language_model = Qwen3_5LanguageModel(config.text_config, config)

    @property
    def vision_hidden_size(self) -> Optional[int]:
        vc = getattr(self.config, "vision_config", None)
        tc = getattr(self.config, "text_config", None)
        val = getattr(vc, "out_hidden_size", None) or getattr(tc, "hidden_size", None)
        return int(val) if isinstance(val, int) and val > 0 else None

    @property
    def vision_feature_dtype(self) -> Any:
        proj_mod = getattr(getattr(self.vision_tower, "patch_embed", None), "proj", None)
        return module_compute_dtype(proj_mod, fallback=mx.bfloat16)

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
        if getattr(vision_cfg, "deepstack_visual_indexes", None):
            return None
        proj_mod = getattr(getattr(self.vision_tower, "patch_embed", None), "proj", None)
        if getattr(proj_mod, "weight", None) is None:
            return None
        merge_size = int(
            getattr(vision_cfg, "spatial_merge_size", None)
            or getattr(self.vision_tower, "spatial_merge_size", 2)
            or 2
        )
        return plan_grid_vision_items(
            raw_inputs,
            per_image_keys=per_image_keys,
            per_video_keys=per_video_keys,
            image_spans=image_spans,
            video_spans=video_spans,
            merge_size=merge_size,
            image_key_prefix="qwen_img",
            video_key_prefix="qwen_vid",
            allow_video=True,
        )

    def encode_vision_item(self, payload: Any) -> Optional[mx.array]:
        _kind, pixels, grid_row, grid_dtype = payload
        proj_dtype = self.vision_feature_dtype
        grid = mx.array([grid_row], dtype=grid_dtype)
        out = self.vision_tower(pixels.astype(proj_dtype), grid)
        hidden = out[0] if isinstance(out, tuple) else out
        mx.eval(hidden)
        if not isinstance(hidden, mx.array) or hidden.ndim != 2:
            return None
        return mx.contiguous(hidden)

    def assemble_vision_features(self, items: Sequence[Any]) -> mx.array:
        return items[0] if len(items) == 1 else mx.concatenate(list(items), axis=0)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures:
        pixel_values_videos = kwargs.get("pixel_values_videos")
        image_grid_thw = kwargs.get("image_grid_thw")
        video_grid_thw = kwargs.get("video_grid_thw")
        mask = kwargs.get("mask")

        if pixel_values is None and pixel_values_videos is None:
            position_ids, rope_deltas = self.language_model.get_rope_index(
                input_ids, attention_mask=mask
            )
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids),
                position_ids=position_ids,
                rope_deltas=rope_deltas,
            )

        dtype = self.vision_tower.patch_embed.proj.weight.dtype
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        image_token_id = self.config.image_token_index
        video_token_id = self.config.video_token_index

        if pixel_values is not None:
            vision_cache = kwargs.get("vision_cache")
            cached = kwargs.get("cached_image_features")
            if cached is None and vision_cache is not None:
                cached = vision_cache.get(kwargs.get("_image_key"))
            if cached is not None:
                hidden_states = cached
            else:
                hidden_states, _ = self.vision_tower(
                    pixel_values.astype(dtype), image_grid_thw
                )
                if vision_cache is not None and kwargs.get("_image_key") is not None:
                    mx.eval(hidden_states)
                    vision_cache.put(kwargs["_image_key"], hidden_states)
            if pixel_values_videos is not None:
                inputs_embeds, _ = self.merge_input_ids_with_image_features(
                    hidden_states, inputs_embeds, input_ids, image_token_id, image_token_id
                )
            else:
                inputs_embeds, _ = self.merge_input_ids_with_image_features(
                    hidden_states, inputs_embeds, input_ids, image_token_id, video_token_id
                )

        if pixel_values_videos is not None:
            video_features, _ = self.vision_tower(
                pixel_values_videos.astype(dtype), video_grid_thw
            )
            img_tok = video_token_id if pixel_values is not None else image_token_id
            inputs_embeds, _ = self.merge_input_ids_with_image_features(
                video_features, inputs_embeds, input_ids, img_tok, video_token_id
            )

        position_ids, rope_deltas = self.language_model.get_rope_index(
            input_ids, image_grid_thw, video_grid_thw, mask
        )
        return InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            rope_deltas=rope_deltas,
        )

    @staticmethod
    def merge_input_ids_with_image_features(
        image_features: mx.array,
        inputs_embeds: mx.array,
        input_ids: mx.array,
        image_token_index: int,
        video_token_index: int,
    ) -> tuple[mx.array, mx.array]:
        special_mask = (input_ids == image_token_index) | (
            input_ids == video_token_index
        )
        n_image_tokens = int(special_mask.sum().item())
        flat_features = image_features.reshape(-1, image_features.shape[-1]).astype(
            inputs_embeds.dtype
        )
        if n_image_tokens != int(flat_features.shape[0]) or int(
            flat_features.shape[-1]
        ) != int(inputs_embeds.shape[-1]):
            raise ValueError(
                f"Image features and image tokens do not match: "
                f"tokens: {n_image_tokens}, features {flat_features.shape[0]}"
            )
        expanded = mx.broadcast_to(special_mask[..., None], inputs_embeds.shape)
        return masked_scatter_mlx(inputs_embeds, special_mask, flat_features), expanded

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[Any] = None,
        cache: Optional[list[Any]] = None,
        **kwargs: Any,
    ):
        features = self.get_input_embeddings(input_ids, pixel_values, mask=mask, **kwargs)
        return self.language_model(
            input_ids,
            inputs_embeds=features.inputs_embeds,
            mask=mask,
            cache=cache,
            position_ids=features.position_ids,
            rope_deltas=features.rope_deltas,
            **kwargs,
        )

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return _sanitize_qwen3_5_weights(
            weights,
            self.config.text_config,
            vision_in_channels=self.config.vision_config.in_channels,
            text_only=False,
        )

    def quantization_path_aliases(self, path: str) -> tuple[str, ...]:
        aliases: list[str] = []
        if path.startswith("vision_tower."):
            tail = path[len("vision_tower.") :]
            aliases.extend((f"model.visual.{tail}", f"model.vision_tower.{tail}"))
        elif path.startswith("language_model.model."):
            aliases.append("model.language_model." + path[len("language_model.model.") :])
        elif path.startswith("language_model.lm_head"):
            aliases.append(path[len("language_model.") :])
        return tuple(aliases)

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate


class Qwen3_5TextModelWrapper(nn.Module):
    """Text-only ``B=1`` Qwen 3.5 / Qwen 3.8 wrapper (``qwen3_5_text``, ``qwen3_5_moe_text``)."""

    is_native_model = True
    _heylook_native_model = True

    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.config = config
        self.language_model = Qwen3_5LanguageModel(config, None)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures:
        del pixel_values
        mask = kwargs.get("mask")
        position_ids, rope_deltas = self.language_model.get_rope_index(
            input_ids, attention_mask=mask
        )
        return InputEmbeddingsFeatures(
            inputs_embeds=self.language_model.model.embed_tokens(input_ids),
            position_ids=position_ids,
            rope_deltas=rope_deltas,
        )

    def __call__(
        self,
        input_ids: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[list[Any]] = None,
        **kwargs: Any,
    ):
        return self.language_model(input_ids, mask=mask, cache=cache, **kwargs)

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return _sanitize_qwen3_5_weights(
            weights,
            self.config,
            vision_in_channels=None,
            text_only=True,
        )

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate
