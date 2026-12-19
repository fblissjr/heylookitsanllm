"""Top-level ``B=1`` Gemma 4 multimodal and text-only model wrappers."""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.moe import (
    move_expert_projection,
    split_expert_projection,
    stack_expert_projection,
)
from .._primitives.protocol import InputEmbeddingsFeatures, masked_scatter_mlx
from .audio import AudioEncoder
from .config import Gemma4ModelConfig, Gemma4TextConfig
from .language import Gemma4LanguageModel, RMSNormNoScale
from .vision import Gemma4VisionModel


class Gemma4MultimodalEmbedder(nn.Module):
    """Projects vision or audio encoder outputs into the text hidden space."""

    def __init__(self, multimodal_config: Any, text_config: Gemma4TextConfig) -> None:
        super().__init__()
        self.multimodal_hidden_size = multimodal_config.hidden_size
        self.text_hidden_size = text_config.hidden_size
        self.eps = multimodal_config.rms_norm_eps
        self.embedding_projection = nn.Linear(
            self.multimodal_hidden_size, self.text_hidden_size, bias=False
        )
        self.embedding_pre_projection_norm = RMSNormNoScale(
            self.multimodal_hidden_size, eps=self.eps
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.embedding_projection(self.embedding_pre_projection_norm(x))


def _sanitize_gemma4_weights(
    model: Any,
    weights: dict[str, mx.array],
    *,
    is_text_only: bool,
) -> dict[str, mx.array]:
    remapped: dict[str, mx.array] = {}
    has_audio = getattr(model, "audio_tower", None) is not None
    has_vision = getattr(model, "vision_tower", None) is not None
    vc = getattr(model.config, "vision_config", None)
    use_clipped = bool(getattr(vc, "use_clipped_linears", False)) if vc else False

    for k, v in weights.items():
        if k.startswith("model."):
            k = k[6:]

        if not has_audio and (
            k.startswith("audio_tower.") or k.startswith("embed_audio.")
        ):
            continue
        if not has_vision and (
            k.startswith("vision_tower.") or k.startswith("embed_vision.")
        ):
            continue

        if is_text_only:
            if k.startswith("layers.") or k.startswith("embed_tokens") or k.startswith("norm.") or k.startswith("per_layer_"):
                k = "language_model.model." + k
            elif k.startswith("language_model.") and not k.startswith("language_model.model."):
                k = "language_model.model." + k[len("language_model.") :]
        else:
            if k.startswith("language_model.") and not k.startswith(
                "language_model.model."
            ):
                k = "language_model.model." + k[len("language_model.") :]

        if "rotary_emb" in k:
            continue
        if k == "embed_audio.embedding_projection.weight" and has_audio:
            ac = model.config.audio_config
            if ac is not None and ac.output_proj_dims is not None and v.shape[1] == ac.output_proj_dims:
                pass
        if (
            not use_clipped
            and "vision_tower" in k
            and any(
                s in k for s in ("input_max", "input_min", "output_max", "output_min")
            )
        ):
            continue
        if "audio_tower" in k and k.endswith(".conv.weight") and v.ndim == 4:
            # PyTorch Conv2d [out, in, kH, kW] -> MLX [out, kH, kW, in]
            if v.shape[1] in (1, 32, 128) and v.shape[2] == 3 and v.shape[3] == 3:
                v = v.transpose(0, 2, 3, 1)
        if "audio_tower" in k and "depthwise_conv1d.weight" in k and v.ndim == 3:
            # PyTorch [C, 1, K] -> MLX [C, K, 1]
            if v.shape[1] == 1 and v.shape[2] != 1:
                v = v.transpose(0, 2, 1)

        remapped[k] = v

    text_cfg = getattr(model.config, "text_config", model.config)
    if getattr(text_cfg, "enable_moe_block", False) and text_cfg.num_experts:
        for layer_idx in range(text_cfg.num_hidden_layers):
            prefix = f"language_model.model.layers.{layer_idx}.experts"
            for name in ("gate_proj", "up_proj", "down_proj"):
                stack_expert_projection(
                    remapped,
                    prefix,
                    name,
                    f"{prefix}.switch_glu.{name}",
                    int(text_cfg.num_experts),
                )
            gate_up_key = f"{prefix}.gate_up_proj"
            if gate_up_key in remapped or f"{gate_up_key}.weight" in remapped:
                split_expert_projection(
                    remapped,
                    gate_up_key,
                    [f"{prefix}.switch_glu.gate_proj", f"{prefix}.switch_glu.up_proj"],
                )
                move_expert_projection(
                    remapped,
                    f"{prefix}.down_proj",
                    f"{prefix}.switch_glu.down_proj",
                )

    return model.language_model.sanitize(remapped)


class Gemma4ModelWrapper(nn.Module):
    """Multimodal ``B=1`` Gemma 4 wrapper (``gemma4``)."""

    _heylook_native_model = True
    _heylook_supports_cached_image_features = True

    def __init__(
        self, config: Gemma4ModelConfig, *, skip_audio: bool = False
    ) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = Gemma4LanguageModel(config.text_config)

        if config.vision_config is not None:
            self.vision_tower: Optional[Gemma4VisionModel] = Gemma4VisionModel(
                config.vision_config
            )
            self.embed_vision: Optional[Gemma4MultimodalEmbedder] = (
                Gemma4MultimodalEmbedder(config.vision_config, config.text_config)
            )
        else:
            self.vision_tower = None
            self.embed_vision = None

        if config.audio_config is not None and not skip_audio:
            self.audio_tower: Optional[AudioEncoder] = AudioEncoder(config.audio_config)
            ac_for_embed = config.audio_config
            if ac_for_embed.output_proj_dims is not None:
                from dataclasses import replace

                ac_for_embed = replace(
                    ac_for_embed, hidden_size=ac_for_embed.output_proj_dims
                )
            self.embed_audio: Optional[Gemma4MultimodalEmbedder] = (
                Gemma4MultimodalEmbedder(ac_for_embed, config.text_config)
            )
        else:
            self.audio_tower = None
            self.embed_audio = None

    def encode_image(
        self,
        pixel_values: Any,
        pixel_position_ids: Any = None,
    ) -> mx.array:
        if self.vision_tower is None or self.embed_vision is None:
            raise ValueError("This Gemma 4 model has no vision_tower loaded.")
        vision_hidden = self.vision_tower(
            pixel_values, pixel_position_ids=pixel_position_ids
        )
        return self.embed_vision(vision_hidden)

    def _merge_multimodal_features(
        self,
        inputs_embeds: mx.array,
        input_ids: mx.array,
        features: mx.array,
        token_index: int,
    ) -> mx.array:
        mask = input_ids == token_index
        flat_features = features.reshape(-1, features.shape[-1]).astype(
            inputs_embeds.dtype
        )
        n_tokens = int(mask.sum().item())
        if n_tokens != int(flat_features.shape[0]) or int(flat_features.shape[-1]) != int(
            inputs_embeds.shape[-1]
        ):
            raise ValueError(
                f"Multimodal features and placeholder tokens do not match: "
                f"tokens={n_tokens}, features={flat_features.shape[0]}"
            )
        return masked_scatter_mlx(inputs_embeds, mask, flat_features)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Any = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures:
        text_model = self.language_model.model
        text_cfg = self.config.text_config

        per_layer_inputs = None
        if text_cfg.hidden_size_per_layer_input and input_ids is not None:
            per_layer_inputs = text_model.get_per_layer_inputs(input_ids)

        inputs_embeds = text_model.embed_tokens(input_ids) * text_model.embed_scale

        cached_image_features = kwargs.get("cached_image_features")
        vision_cache = kwargs.get("vision_cache")
        image_key = kwargs.get("_image_key")
        image_position_ids = kwargs.get("image_position_ids")

        if pixel_values is not None and self.vision_tower is not None:
            image_features = cached_image_features
            if image_features is None and vision_cache is not None and image_key:
                image_features = vision_cache.get(image_key)
            if image_features is None:
                image_features = self.encode_image(
                    pixel_values, pixel_position_ids=image_position_ids
                )
                if vision_cache is not None and image_key:
                    mx.eval(image_features)
                    vision_cache.put(image_key, image_features)
            inputs_embeds = self._merge_multimodal_features(
                inputs_embeds,
                input_ids,
                image_features,
                int(self.config.image_token_index),
            )

        pixel_values_videos = kwargs.get("pixel_values_videos")
        if pixel_values_videos is not None and self.vision_tower is not None:
            video_position_ids = kwargs.get("video_position_ids")
            video_features = self.encode_image(
                pixel_values_videos, pixel_position_ids=video_position_ids
            )
            vid_token = int(self.config.video_token_index)
            if bool(mx.any(input_ids == vid_token).item()):
                inputs_embeds = self._merge_multimodal_features(
                    inputs_embeds, input_ids, video_features, vid_token
                )
            else:
                inputs_embeds = self._merge_multimodal_features(
                    inputs_embeds,
                    input_ids,
                    video_features,
                    int(self.config.image_token_index),
                )

        input_features = kwargs.get("input_features")
        if input_features is None:
            input_features = kwargs.get("audio_features")
        if input_features is not None and self.audio_tower is not None and self.embed_audio is not None:
            audio_mask = kwargs.get("input_features_mask")
            if audio_mask is None:
                audio_mask = kwargs.get("audio_features_mask")
            if audio_mask is None:
                audio_mask = mx.zeros(input_features.shape[:2], dtype=mx.bool_)
            audio_enc, enc_mask = self.audio_tower(input_features, audio_mask)
            audio_embeds = self.embed_audio(audio_enc)
            valid = ~enc_mask
            valid_embeds = [
                audio_embeds[b, : int(valid[b].astype(mx.int32).sum().item())]
                for b in range(int(audio_embeds.shape[0]))
            ]
            audio_features = mx.concatenate(valid_embeds, axis=0)
            inputs_embeds = self._merge_multimodal_features(
                inputs_embeds,
                input_ids,
                audio_features,
                int(self.config.audio_token_id),
            )

        return InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
        )

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Any = None,
        mask: Optional[Any] = None,
        cache: Optional[list[Any]] = None,
        **kwargs: Any,
    ) -> Any:
        feats = self.get_input_embeddings(input_ids, pixel_values, mask=mask, **kwargs)
        if feats.per_layer_inputs is not None:
            kwargs.setdefault("per_layer_inputs", feats.per_layer_inputs)
        # Never forward a 2D (B, L) processor padding mask as an explicit
        # causal attention mask; Gemma4Model builds per-layer causal + SWA
        # bidirectional vision masks when mask is None.
        lm_mask = mask
        if (
            isinstance(lm_mask, mx.array)
            and lm_mask.ndim == 2
            and int(lm_mask.shape[0]) == int(input_ids.shape[0])
            and int(lm_mask.shape[1]) == int(input_ids.shape[1])
            and int(input_ids.shape[1]) > 1
        ):
            lm_mask = None
        return self.language_model(
            input_ids,
            inputs_embeds=feats.inputs_embeds,
            mask=lm_mask,
            cache=cache,
            **kwargs,
        )

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return _sanitize_gemma4_weights(self, weights, is_text_only=False)

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate


class Gemma4TextModelWrapper(nn.Module):
    """Text-only ``B=1`` Gemma 4 wrapper (``gemma4_text``)."""

    _heylook_native_model = True

    def __init__(self, config: Gemma4TextConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = Gemma4LanguageModel(config)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Any = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures:
        del pixel_values, kwargs
        text_model = self.language_model.model
        per_layer_inputs = (
            text_model.get_per_layer_inputs(input_ids)
            if (self.config.hidden_size_per_layer_input and input_ids is not None)
            else None
        )
        return InputEmbeddingsFeatures(
            inputs_embeds=text_model.embed_tokens(input_ids) * text_model.embed_scale,
            per_layer_inputs=per_layer_inputs,
        )

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Any = None,
        mask: Optional[Any] = None,
        cache: Optional[list[Any]] = None,
        **kwargs: Any,
    ) -> Any:
        del pixel_values
        return self.language_model(input_ids, mask=mask, cache=cache, **kwargs)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return _sanitize_gemma4_weights(self, weights, is_text_only=True)

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate


__all__ = [
    "Gemma4ModelWrapper",
    "Gemma4MultimodalEmbedder",
    "Gemma4TextModelWrapper",
]
