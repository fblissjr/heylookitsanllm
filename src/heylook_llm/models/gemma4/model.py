"""Top-level ``B=1`` Gemma 4 multimodal and text-only model wrappers."""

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
)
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

    text_cfg = getattr(model.config, "text_config", model.config)
    tie_word_embeddings = bool(getattr(text_cfg, "tie_word_embeddings", True))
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

        if k.startswith("lm_head.") or k.startswith("language_model.lm_head."):
            if tie_word_embeddings:
                continue
            if k.startswith("lm_head."):
                k = "language_model." + k
        elif is_text_only:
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

    is_native_model = True
    supports_cached_image_features = True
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

    @staticmethod
    def _trim_single_image(
        pv_i: mx.array, pos_i: Optional[mx.array]
    ) -> tuple[mx.array, Optional[mx.array]]:
        """Trim trailing ``-1`` padding patches on one Gemma 4 image slice."""
        if (
            isinstance(pos_i, mx.array)
            and isinstance(pv_i, mx.array)
            and pos_i.ndim == 3
            and pv_i.ndim == 3
            and pos_i.shape[0] == 1
            and pv_i.shape[0] == 1
            and pos_i.shape[1] == pv_i.shape[1]
        ):
            valid = int(mx.sum(mx.all(pos_i != -1, axis=-1)).item())
            if 0 < valid < pos_i.shape[1]:
                return pv_i[:, :valid, :], pos_i[:, :valid, :]
        return pv_i, pos_i

    @property
    def vision_hidden_size(self) -> Optional[int]:
        vc = getattr(self.config, "vision_config", None)
        tc = getattr(self.config, "text_config", None)
        val = getattr(vc, "out_hidden_size", None) or getattr(tc, "hidden_size", None)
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
        del per_video_keys, video_spans
        pixel_values = raw_inputs.get("pixel_values")
        if (
            self.vision_tower is None
            or pixel_values is None
            or raw_inputs.get("pixel_values_videos") is not None
        ):
            return None
        total = len(per_image_keys)
        if total == 0:
            return None
        is_list = isinstance(pixel_values, (list, tuple))
        if is_list:
            if len(pixel_values) != total:
                return None
        elif isinstance(pixel_values, mx.array):
            if pixel_values.ndim < 3 or int(pixel_values.shape[0]) != total:
                return None
        else:
            return None

        image_position_ids = raw_inputs.get("image_position_ids")
        pos_is_list = isinstance(image_position_ids, (list, tuple))
        if image_position_ids is not None:
            if pos_is_list and len(image_position_ids) != total:
                return None
            if isinstance(image_position_ids, mx.array) and (
                image_position_ids.ndim < 2 or int(image_position_ids.shape[0]) != total
            ):
                return None

        eff_spans = image_spans if len(image_spans) == total else ()
        items: list[VisionCacheItem] = []
        for idx in range(total):
            sp = eff_spans[idx] if eff_spans else None
            expected = (sp[1] - sp[0]) if sp is not None else None
            tok_tag = str(expected) if expected is not None else "auto"
            if is_list:
                pv_i = pixel_values[idx]
                if not isinstance(pv_i, mx.array):
                    pv_i = mx.array(pv_i)
                pos_i = image_position_ids[idx] if pos_is_list else None
                if pos_i is not None and not isinstance(pos_i, mx.array):
                    pos_i = mx.array(pos_i)
                if pos_i is not None and pv_i.ndim == 2:
                    pv_i = pv_i[None]
                if pos_i is not None and pos_i.ndim == 2:
                    pos_i = pos_i[None]
                if pos_i is None and pv_i.ndim == 3:
                    pv_i = pv_i[None]
            else:
                pv_i = pixel_values[idx : idx + 1]
                pos_i = (
                    image_position_ids[idx : idx + 1]
                    if isinstance(image_position_ids, mx.array)
                    else None
                )
            items.append(
                VisionCacheItem(
                    sort_pos=sp[0] if sp is not None else idx,
                    cache_key=f"gemma4_img:{per_image_keys[idx]}:{tok_tag}",
                    expected_tokens=expected,
                    span=sp,
                    payload=(pv_i, pos_i),
                )
            )
        return items

    def encode_vision_item(self, payload: Any) -> Optional[mx.array]:
        pv_i, pos_i = payload
        pv_i, pos_i = self._trim_single_image(pv_i, pos_i)
        enc = (
            self.encode_image(pv_i, pos_i)
            if pos_i is not None
            else self.encode_image(pv_i)
        )
        mx.eval(enc)
        if not isinstance(enc, mx.array) or enc.ndim != 3 or int(enc.shape[0]) != 1:
            return None
        return mx.contiguous(enc[0])

    def assemble_vision_features(self, items: Sequence[Any]) -> mx.array:
        return (
            items[0][None]
            if len(items) == 1
            else mx.concatenate(list(items), axis=0)[None]
        )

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
        if n_tokens == 0:
            return inputs_embeds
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
            # Mask multimodal placeholder IDs to 0 so PLE never embeds media token indices.
            text_mask = input_ids != int(self.config.image_token_index)
            if self.config.audio_token_id is not None:
                text_mask = text_mask & (input_ids != int(self.config.audio_token_id))
            if self.config.video_token_index is not None:
                text_mask = text_mask & (input_ids != int(self.config.video_token_index))
            ple_ids = mx.where(text_mask, input_ids, mx.zeros_like(input_ids))
            per_layer_inputs = text_model.get_per_layer_inputs(ple_ids)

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
            # AudioEncoder expects True = padding/invalid, whereas feature extractors
            # emit input_features_mask with True = valid.
            audio_mask = kwargs.get("audio_mask")
            if audio_mask is None:
                in_mask = kwargs.get("input_features_mask")
                if in_mask is None:
                    in_mask = kwargs.get("audio_features_mask")
                if in_mask is not None:
                    audio_mask = ~in_mask.astype(mx.bool_)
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

    is_native_model = True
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
