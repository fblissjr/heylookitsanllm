"""Top-level ``B=1`` Mistral 5 multimodal & text-only wrappers + weight sanitization.

Zero ``mlx_vlm`` or ``providers/`` imports. Composes ``Mistral5LanguageModel``
with shared Pixtral vision primitives (``_primitives.vision_pixtral``) and
MXFP4/FP8 weight adapters (``_primitives.mxfp4``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.mxfp4 import (
    apply_fp8_weight_scales,
    pack_mxfp4_experts,
    partition_mxfp4_experts,
)
from .._primitives.protocol import (
    InputEmbeddingsFeatures,
    VisionCacheItem,
    module_compute_dtype,
)
from .._primitives.vision_pixtral import (
    PixtralMultiModalAdapter,
    PixtralPatchMerger,
    PixtralVisionTower,
    sanitize_pixtral_vision_weight,
)
from .config import Mistral5ModelConfig, Mistral5TextConfig, expert_partitions
from .language import Mistral5LanguageModel

_VISION_PREFIXES = (
    "vision_encoder.",
    "vision_tower.",
    "multi_modal_projector.",
    "patch_merger.",
    "vision_language_adapter.",
    "pre_mm_projector_norm.",
)


def _normalize_presanitized_keys(
    weights: dict[str, mx.array], *, include_vision: bool
) -> dict[str, mx.array]:
    out: dict[str, mx.array] = {}
    for key, value in weights.items():
        if key.startswith(("mtp_", "mtp.", "language_model.mtp.", "model.mtp.")):
            continue
        if key.endswith((".qscale_weight", ".qscale_act")):
            continue
        if not include_vision and key.startswith(_VISION_PREFIXES):
            continue
        if key.startswith(("model.", "lm_head.")):
            key = "language_model." + key
        out[key] = value
    return out


def sanitize_mistral5_weights(
    weights: dict[str, mx.array],
    text_config: Mistral5TextConfig,
    *,
    vision_num_heads: Optional[int] = None,
    include_vision: bool = True,
) -> dict[str, mx.array]:
    """Map raw Mistral consolidated checkpoints (or pre-converted HF/MLX keys)."""
    parts = expert_partitions(text_config.moe)
    num_experts = int(text_config.moe["num_experts"])

    is_raw_consolidated = any(
        k == "tok_embeddings.weight"
        or k == "output.weight"
        or k.startswith(("layers.", "vision_encoder."))
        for k in weights
    )
    if not is_raw_consolidated:
        normalized = _normalize_presanitized_keys(
            weights, include_vision=include_vision
        )
        return partition_mxfp4_experts(normalized, num_experts, parts)

    weights = {
        k: v
        for k, v in weights.items()
        if not k.startswith("mtp_") and not k.endswith(".qscale_act")
    }
    apply_fp8_weight_scales(weights)

    out: dict[str, mx.array] = {}
    base = "language_model.model."
    slots: dict[int, str] = {}
    for idx, (i, mixer, ffn) in enumerate(text_config.blocks):
        block = f"{base}layers.{idx}."
        slots[i] = block
        if mixer == "M":
            src = f"layers.{i}.attention."
            dst = block + "attention."
            if f"{src}wq.weight" in weights:
                out[dst + "qkv.weight"] = mx.concatenate(
                    [weights.pop(src + f"w{proj}.weight") for proj in "qkv"]
                )
            if f"{src}q_conv1d.weight" in weights:
                out[dst + "conv.weight"] = mx.concatenate(
                    [weights.pop(src + f"{proj}_conv1d.weight") for proj in "qkv"]
                )[..., None]
        if ffn:
            slots[i + 1] = block
            if ffn == "E" and f"layers.{i}.experts.0.w1.weight" in weights:
                # Routed experts live on the preceding mixer slot in raw snapshots.
                pack_mxfp4_experts(
                    weights,
                    f"layers.{i}.",
                    block + "ffn.",
                    num_experts,
                    out,
                    fc2_parts=parts,
                )

    for k, v in weights.items():
        if k.startswith("vision_encoder."):
            if not include_vision or vision_num_heads is None:
                continue
            name, v = sanitize_pixtral_vision_weight(k, v, vision_num_heads)
        elif k.startswith(
            ("patch_merger.", "vision_language_adapter.", "pre_mm_projector_norm.")
        ):
            if not include_vision:
                continue
            name = k
        elif k.startswith("layers."):
            _, slot_str, rest = k.split(".", 2)
            block = slots[int(slot_str)]
            rest = (
                rest.replace(".reader.", ".")
                .replace(".writer.discount.", ".")
                .replace(".writer.", ".")
            )
            if rest.startswith("ffn.ffn."):
                rest = rest.removeprefix("ffn.")
            elif rest.startswith(
                (
                    "gate.",
                    "router_biases",
                    "routed_expert_",
                    "shared_experts.",
                    "shortcut_moe_pre_norm.",
                )
            ):
                rest = "ffn." + rest
            elif rest.startswith("attention."):
                rest = rest.replace("attention.decay.", "attention.").replace(
                    "attention.o_norm.weight", "attention.o_norm"
                )
            name = block + rest
        elif k == "output.weight":
            name = "language_model.lm_head.weight"
        else:
            name = base + k.replace("tok_embeddings.", "embed_tokens.")
        out[name] = v

    return partition_mxfp4_experts(out, num_experts, parts)


class Mistral5ModelWrapper(nn.Module):
    """Multimodal ``B=1`` Mistral 5 wrapper (Pixtral vision + GDP/DSA/MoE trunk)."""

    is_native_model = True
    _heylook_native_model = True

    def __init__(
        self, config: Mistral5ModelConfig, *, skip_vision: bool = False
    ) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = Mistral5LanguageModel(config.text_config)
        self.vision_tower: Optional[PixtralVisionTower] = None
        self.pre_mm_projector_norm: Optional[nn.RMSNorm] = None
        self.patch_merger: Optional[PixtralPatchMerger] = None
        self.vision_language_adapter: Optional[PixtralMultiModalAdapter] = None
        effective_skip_vision = bool(
            skip_vision
            or (
                config.vision_config is not None
                and getattr(config.vision_config, "skip_vision", False)
            )
        )
        if config.vision_config is not None and not effective_skip_vision:
            vc = config.vision_config
            self.vision_tower = PixtralVisionTower(vc)
            self.pre_mm_projector_norm = nn.RMSNorm(
                vc.hidden_size, eps=vc.rms_norm_eps
            )
            self.patch_merger = PixtralPatchMerger(
                vc.hidden_size, vc.patch_size, config.spatial_merge_size
            )
            self.vision_language_adapter = PixtralMultiModalAdapter(
                vc.hidden_size, config.text_config.hidden_size
            )
        self.supports_cached_image_features = self.vision_tower is not None
        self._heylook_supports_cached_image_features = self.vision_tower is not None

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
            if pixel_values.ndim == 3 and total == 1:
                pixel_values = pixel_values[None]
            if pixel_values.ndim != 4 or int(pixel_values.shape[0]) != total:
                return None
        else:
            return None

        raw_sizes = raw_inputs.get("image_sizes")
        size_rows: Optional[list[Any]] = None
        if raw_sizes is not None:
            size_rows = (
                raw_sizes.tolist()
                if isinstance(raw_sizes, mx.array)
                else list(raw_sizes)
            )
            if len(size_rows) != total:
                return None

        eff_spans = image_spans if len(image_spans) == total else ()
        items: list[VisionCacheItem] = []
        for idx in range(total):
            sp = eff_spans[idx] if eff_spans else None
            expected = (sp[1] - sp[0]) if sp is not None else None
            tok_tag = str(expected) if expected is not None else "auto"
            pv_i = pixel_values[idx] if is_list else pixel_values[idx : idx + 1]
            if not isinstance(pv_i, mx.array):
                pv_i = mx.array(pv_i)
            if pv_i.ndim == 3:
                pv_i = pv_i[None]
            sz_i = [tuple(int(s) for s in size_rows[idx])] if size_rows is not None else None
            items.append(
                VisionCacheItem(
                    sort_pos=sp[0] if sp is not None else idx,
                    cache_key=f"mistral_img:{per_image_keys[idx]}:{tok_tag}",
                    expected_tokens=expected,
                    span=sp,
                    payload=(pv_i, sz_i),
                )
            )
        return items

    def encode_vision_item(self, payload: Any) -> Optional[mx.array]:
        pv_i, sz_i = payload
        enc = self.encode_image(pv_i, image_sizes=sz_i)
        mx.eval(enc)
        if not isinstance(enc, mx.array):
            return None
        if enc.ndim == 3 and int(enc.shape[0]) == 1:
            enc = enc[0]
        if enc.ndim != 2:
            return None
        return mx.contiguous(enc)

    def assemble_vision_features(self, items: Sequence[Any]) -> mx.array:
        return (
            items[0][None]
            if len(items) == 1
            else mx.concatenate(list(items), axis=0)[None]
        )

    def encode_image(
        self,
        pixel_values: Any,
        image_sizes: Optional[Any] = None,
        **kwargs: Any,
    ) -> mx.array:
        del kwargs
        if (
            self.vision_tower is None
            or self.pre_mm_projector_norm is None
            or self.patch_merger is None
            or self.vision_language_adapter is None
        ):
            raise RuntimeError("Mistral 5 vision tower is not configured on this model.")
        if isinstance(pixel_values, (list, tuple)):
            raw_items = [
                pv if isinstance(pv, mx.array) else mx.array(pv)
                for pv in pixel_values
            ]
        else:
            pv_arr = (
                pixel_values
                if isinstance(pixel_values, mx.array)
                else mx.array(pixel_values)
            )
            if pv_arr.ndim == 3:
                pv_arr = pv_arr[None]
            raw_items = [pv_arr[i : i + 1] for i in range(int(pv_arr.shape[0]))]
        if not raw_items:
            raise ValueError("Mistral 5 encode_image requires at least one image.")
        norm_items = [pv[None] if pv.ndim == 3 else pv for pv in raw_items]
        if image_sizes is None:
            sizes_list = [
                (int(pv.shape[-2]), int(pv.shape[-1])) for pv in norm_items
            ]
        elif isinstance(image_sizes, mx.array):
            sizes_list = [tuple(int(s) for s in row) for row in image_sizes.tolist()]
        else:
            sizes_list = [
                tuple(int(s) for s in (row.tolist() if hasattr(row, "tolist") else row))
                for row in image_sizes
            ]
        if len(sizes_list) != len(norm_items):
            raise ValueError(
                f"Mistral 5 image_sizes length ({len(sizes_list)}) "
                f"must match image count ({len(norm_items)})"
            )
        adapted_parts: list[mx.array] = []
        for pv_i, sz_i in zip(norm_items, sizes_list, strict=True):
            features, _ = self.vision_tower(
                pv_i.transpose(0, 2, 3, 1), image_sizes=[sz_i]
            )
            merged = self.patch_merger(
                self.pre_mm_projector_norm(features), [sz_i]
            )
            adapted = self.vision_language_adapter(merged)
            if len(norm_items) > 1:
                mx.eval(adapted)
            adapted_parts.append(adapted)
        joined = (
            adapted_parts[0]
            if len(adapted_parts) == 1
            else mx.concatenate(adapted_parts, axis=0)
        )
        return joined[None]

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures:
        embeds = self.language_model.model.embed_tokens(input_ids)
        vision_cache = kwargs.get("vision_cache")
        features = kwargs.get("cached_image_features")
        if features is None and vision_cache is not None:
            features = vision_cache.get(kwargs.get("_image_key"))
        if features is None and pixel_values is not None:
            if self.vision_tower is None:
                raise RuntimeError(
                    "Mistral 5 vision tower is skipped or not configured on this model."
                )
            features = self.encode_image(pixel_values, **kwargs)
            if vision_cache is not None and kwargs.get("_image_key") is not None:
                mx.eval(features)
                vision_cache.put(kwargs["_image_key"], features)
        if features is not None and input_ids is not None:
            mask = input_ids == self.config.image_token_id
            features = features.reshape(-1, embeds.shape[-1]).astype(embeds.dtype)
            token_count = int(mask.sum().item())
            if token_count != int(features.shape[0]):
                raise ValueError(
                    f"Mistral 5 image token count ({token_count}) "
                    f"does not match image features ({int(features.shape[0])})"
                )
            idx = mx.maximum(
                mx.cumsum(mask.flatten().astype(mx.int32)) - 1, 0
            ).reshape(mask.shape)
            embeds = mx.where(mask[..., None], features[idx], embeds)
        return InputEmbeddingsFeatures(inputs_embeds=embeds)

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> Any:
        embeds = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
        return self.language_model(
            input_ids,
            cache=cache,
            inputs_embeds=embeds.inputs_embeds,
            mask=mask,
            **kwargs,
        )

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        vision_heads = (
            self.config.vision_config.num_attention_heads
            if self.config.vision_config is not None
            else None
        )
        return sanitize_mistral5_weights(
            weights,
            self.config.text_config,
            vision_num_heads=vision_heads,
            include_vision=self.vision_tower is not None,
        )

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate


class Mistral5TextModelWrapper(nn.Module):
    """Text-only ``B=1`` Mistral 5 wrapper (``mistral5_text``)."""

    is_native_model = True
    _heylook_native_model = True

    def __init__(self, config: Mistral5TextConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = Mistral5LanguageModel(config)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs: Any,
    ) -> InputEmbeddingsFeatures:
        del pixel_values, kwargs
        return InputEmbeddingsFeatures(
            inputs_embeds=self.language_model.model.embed_tokens(input_ids)
        )

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> Any:
        del pixel_values
        return self.language_model(input_ids, mask=mask, cache=cache, **kwargs)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return sanitize_mistral5_weights(
            weights,
            self.config,
            vision_num_heads=None,
            include_vision=False,
        )

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate


__all__ = [
    "Mistral5ModelWrapper",
    "Mistral5TextModelWrapper",
    "sanitize_mistral5_weights",
]
