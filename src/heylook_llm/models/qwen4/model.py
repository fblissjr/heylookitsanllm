"""Top-level ``B=1`` Qwen4 multimodal and text-only model wrappers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import accumulate
import re
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.fp8 import convert_qwen4_fp8_weights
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
from .config import Qwen4ModelConfig, Qwen4TextConfig, sanitize_qwen_key
from .language import Qwen4LanguageModel, Qwen4TextLanguageModel

_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)(?=\.)")
_LM_NGRAM_HEAD_RE = re.compile(r"\.ngram_embedding\.(\d+)(?=\.)")
_LM_FOLDED_NORMS = (
    ".q_layernorm.weight",
    ".k_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".hc_norm.weight",
    ".norm_key.weight",
    ".norm_query.weight",
    ".norm_conv.weight",
)
_NGRAM_CONSTANTS = (
    "layer_multipliers",
    "ngram_heads_vocab_sizes",
    "ngram_heads_offsets",
)


def _is_mlx_lm_layout(weights: dict[str, mx.array]) -> bool:
    return (
        any(k.startswith("model.layers.") for k in weights)
        and not any(
            k.startswith(("language_model.", "model.language_model.")) for k in weights
        )
        and not any(
            ".block_inject_weight." in k
            or ".mlp.experts." in k
            or ".ngram_embedding.shard_" in k
            for k in weights
        )
    )


def _from_mlx_lm_layout(
    model: nn.Module,
    weights: dict[str, mx.array],
    source_keys: dict[str, str],
) -> tuple[dict[str, mx.array], dict[str, str]]:
    out: dict[str, mx.array] = {}
    remapped_sources: dict[str, str] = {}
    derived: list[mx.array] = []
    has_vision = hasattr(model, "vision_tower") and model.vision_tower is not None
    for key, value in weights.items():
        if key.startswith("model.vision_tower."):
            if has_vision:
                out["vision_tower." + key[len("model.vision_tower.") :]] = value
            continue
        if key.startswith(("vision_tower.", "model.visual.")):
            if has_vision:
                out[key] = value
            continue
        if key.endswith(_LM_FOLDED_NORMS):
            value = value.astype(mx.float32) - 1.0
            derived.append(value)
        new_key = _LM_NGRAM_HEAD_RE.sub(r".ngram_embedding.shards.\1", key)
        if new_key.startswith(("model.", "lm_head.")):
            new_key = "language_model." + new_key
        if key in source_keys:
            remapped_sources[new_key] = source_keys[key]
        out[new_key] = value

    lm = getattr(model, "language_model", None)
    if lm is not None:
        for name, module in lm.named_modules():
            path = f"language_model.{name}" if name else "language_model"
            if "block_inject_weight" in module and "input_mix_weight_down" in module:
                down = f"{path}.input_mix_weight_down"
                if f"{down}.weight" not in out:
                    continue
                rows = module.input_mix_weight_down.weight.shape[0]
                inject_rows = module.block_inject_weight.weight.shape[0]
                if out[f"{down}.weight"].shape[0] != rows + inject_rows:
                    raise ValueError(
                        f"{down}.weight has {out[f'{down}.weight'].shape[0]} rows, "
                        f"expected {rows + inject_rows} for merged block_inject_weight"
                    )
                for part in ("weight", "scales", "biases"):
                    if (merged := out.pop(f"{down}.{part}", None)) is not None:
                        out[f"{down}.{part}"] = merged[:rows]
                        out[f"{path}.block_inject_weight.{part}"] = merged[rows:]
                        derived.extend(
                            (out[f"{down}.{part}"], out[f"{path}.block_inject_weight.{part}"])
                        )
            if name.endswith("ple_embedding"):
                for constant in _NGRAM_CONSTANTS:
                    out.setdefault(f"{path}.{constant}", getattr(module, constant))

    if derived:
        mx.eval(derived)
    return out, remapped_sources


def _bind_per_head_ngram_tables(
    model: nn.Module, weights: dict[str, mx.array], *, required: bool
) -> bool:
    lm = getattr(model, "language_model", None)
    if lm is None:
        return False
    bound = False
    for name, module in lm.named_modules():
        table = module.get("ngram_embedding") if name.endswith("ple_embedding") else None
        if table is None or not hasattr(table, "shard_offsets"):
            continue
        prefix = f"language_model.{name}.ngram_embedding.shards."
        sizes = module.ngram_heads_vocab_sizes.tolist()
        count = sum(k.startswith(prefix) and k.endswith(".weight") for k in weights)
        if count == 0:
            continue
        heads = [weights.get(f"{prefix}{h}.weight") for h in range(len(sizes))]
        if count != len(sizes) or any(
            t is None or t.shape[0] != s for t, s in zip(heads, sizes)
        ):
            if required:
                raise ValueError(
                    f"language_model.{name} n-gram tables do not match head sizes ({sizes})"
                )
            continue
        bound = True
        if table.shard_sizes == tuple(sizes):
            continue
        table.shard_sizes = tuple(sizes)
        table.shards = [nn.Embedding(size, table.dims) for size in sizes]
        table.shard_offsets = tuple(accumulate(sizes, initial=0))
    return bound


def _packed_like_mix_down(weights: dict[str, mx.array]) -> frozenset[str]:
    found: set[str] = set()
    for key in weights:
        if not key.endswith(".block_inject_weight.scales"):
            continue
        inject = key[: -len(".scales")]
        down = inject[: -len("block_inject_weight")] + "input_mix_weight_down"
        if (
            all(
                f"{down}.{part}" in weights
                and weights[f"{inject}.{part}"].shape[-1]
                == weights[f"{down}.{part}"].shape[-1]
                for part in ("weight", "scales")
            )
            and (f"{inject}.biases" in weights) == (f"{down}.biases" in weights)
            and weights[f"{inject}.scales"].dtype == weights[f"{down}.scales"].dtype
        ):
            found.add(inject)
    return frozenset(found)


def _merge_input_ids_with_image_features(
    image_features: mx.array,
    inputs_embeds: mx.array,
    input_ids: mx.array,
    image_token_index: int,
    video_token_index: int,
) -> tuple[mx.array, mx.array]:
    special_mask = (input_ids == image_token_index) | (input_ids == video_token_index)
    n_image_tokens = int(special_mask.sum().item())
    flat_features = image_features.reshape(-1, image_features.shape[-1]).astype(
        inputs_embeds.dtype
    )
    if n_image_tokens != int(flat_features.shape[0]) or int(
        flat_features.shape[-1]
    ) != int(inputs_embeds.shape[-1]):
        raise ValueError(
            f"Image features and image tokens do not match: "
            f"tokens={n_image_tokens}, features={flat_features.shape[0]}"
        )
    expanded = mx.broadcast_to(special_mask[..., None], inputs_embeds.shape)
    return masked_scatter_mlx(inputs_embeds, special_mask, flat_features), expanded


def _sanitize_qwen4_weights(
    model: Any, weights: dict[str, mx.array]
) -> dict[str, mx.array]:
    from .ple_storage import offload_ngram_embeddings

    text_config = getattr(model.config, "text_config", model.config)
    weights = {k: v for k, v in weights.items() if "mtp." not in k}
    weights = convert_qwen4_fp8_weights(weights)
    if text_config.ple_storage:
        weights = {
            k: v
            for k, v in weights.items()
            if ".ple.ple_embedding.ngram_embedding." not in k
        }
    if text_config.tie_word_embeddings:
        for suffix in ("weight", "scales", "biases", "global_scale"):
            weights.pop(f"lm_head.{suffix}", None)
            weights.pop(f"language_model.lm_head.{suffix}", None)

    source_keys = {k: k for k in weights if ".ngram_embedding." in k}
    lm_layout = _is_mlx_lm_layout(weights)
    if lm_layout:
        weights, source_keys = _from_mlx_lm_layout(model, weights, source_keys)
    model._per_head_ngram_tables = _bind_per_head_ngram_tables(
        model, weights, required=lm_layout
    )
    model._mlx_lm_block_inject_paths = _packed_like_mix_down(weights)

    if not hasattr(model.config, "text_config"):

        def _text_key(k: str) -> str:
            if k.startswith("model.") and not k.startswith("model.language_model."):
                return "model.language_model." + k[6:]
            return k

        source_keys = {_text_key(k): src for k, src in source_keys.items()}
        weights = {_text_key(k): v for k, v in weights.items()}

    if not text_config.is_dense:
        for layer_idx in range(text_config.num_hidden_layers):
            prefix = f"model.language_model.layers.{layer_idx}.mlp"
            for name in ("gate_proj", "up_proj", "down_proj"):
                stack_expert_projection(
                    weights,
                    f"{prefix}.experts",
                    name,
                    f"{prefix}.switch_mlp.{name}",
                    text_config.num_experts,
                )
            gate_up_key = f"{prefix}.experts.gate_up_proj"
            if gate_up_key in weights or f"{gate_up_key}.weight" in weights:
                for name in ("gate_up_proj", "down_proj"):
                    key = f"{prefix}.experts.{name}"
                    if f"{key}_scales" in weights:
                        weights[f"{key}.scales"] = weights.pop(f"{key}_scales")
                split_expert_projection(
                    weights,
                    gate_up_key,
                    [f"{prefix}.switch_mlp.gate_proj", f"{prefix}.switch_mlp.up_proj"],
                )
                move_expert_projection(
                    weights,
                    f"{prefix}.experts.down_proj",
                    f"{prefix}.switch_mlp.down_proj",
                )

    sanitized: dict[str, mx.array] = {}
    ngram_sources: dict[str, tuple[str, int]] = {}
    for key, value in weights.items():
        source_key = source_keys.get(key)
        key = sanitize_qwen_key(key)
        key = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1", key)
        if key.endswith(".ngram_embedding.weight"):
            base, remainder = divmod(value.shape[0], text_config.split_ngram_parts)
            offset = 0
            for index in range(text_config.split_ngram_parts):
                size = base + (index < remainder)
                shard_key = key.removesuffix("weight") + f"shards.{index}.weight"
                sanitized[shard_key] = value[offset : offset + size]
                if source_key is not None:
                    ngram_sources[shard_key] = (source_key, offset)
                offset += size
            continue
        if source_key is not None and key.endswith(".weight"):
            ngram_sources[key] = (source_key, 0)
        if "conv1d.weight" in key and value.shape[-1] != 1:
            value = value.moveaxis(2, 1)
        if key.endswith("patch_embed.proj.weight") and value.ndim == 5:
            vc = getattr(model.config, "vision_config", None)
            channels = vc.in_channels if vc is not None else 3
            if value.shape[-1] != channels and value.shape[1] == channels:
                value = value.transpose(0, 2, 3, 4, 1)
        sanitized[key] = value

    offload_ngram_embeddings(model, sanitized, ngram_sources)
    return sanitized


def _set_model_path_and_restore_ple(model: Any, value: Any) -> None:
    from .ple_storage import OffloadedNGramEmbedding

    model._model_path = value
    for layer in model.language_model.layers:
        ple = getattr(layer, "ple", None)
        if ple is not None:
            for shard in getattr(ple.ple_embedding.ngram_embedding, "shards", ()):
                if isinstance(shard, OffloadedNGramEmbedding):
                    shard.restore_parameters()


def _quantization_path_aliases(model: Any, path: str) -> tuple[str, ...]:
    aliases: list[str] = []
    short = path.removeprefix("language_model.")
    inject_paths = getattr(model, "_mlx_lm_block_inject_paths", ())
    if path in inject_paths:
        down = short[: -len("block_inject_weight")] + "input_mix_weight_down"
        aliases.append(down)
        if path.startswith("language_model."):
            aliases.append(f"language_model.{down}")
    if getattr(model, "_per_head_ngram_tables", False):
        head, sep, index = short.rpartition(".ngram_embedding.shards.")
        if sep and index.isdigit():
            aliases.append(f"{head}.ngram_embedding.{index}")
            if path.startswith("language_model."):
                aliases.append(f"language_model.{head}.ngram_embedding.{index}")
    if path.startswith("vision_tower."):
        aliases.append(f"model.{path}")
    return tuple(dict.fromkeys(aliases))


class Qwen4ModelWrapper(nn.Module):
    """Multimodal ``B=1`` Qwen4 wrapper (``qwen4_moe``, ``qwen4_exp``, ``qwen4``)."""

    is_native_model = True
    supports_cached_image_features = True
    _heylook_native_model = True
    _heylook_supports_cached_image_features = True

    def __init__(self, config: Qwen4ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.vision_tower: Optional[QwenVisionModel] = QwenVisionModel(
            config.vision_config
        )
        self.language_model = Qwen4LanguageModel(config.text_config, config)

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
        if self.vision_tower is None:
            return None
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
        if self.vision_tower is None:
            return None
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

    @property
    def model_path(self) -> Any:
        return getattr(self, "_model_path", None)

    @model_path.setter
    def model_path(self, value: Any) -> None:
        _set_model_path_and_restore_ple(self, value)

    def quantization_path_aliases(self, path: str) -> tuple[str, ...]:
        return _quantization_path_aliases(self, path)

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

        if (pixel_values is None and pixel_values_videos is None) or self.vision_tower is None:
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
        image_token_id = int(self.config.image_token_index or self.config.image_token_id)
        video_token_id = int(self.config.video_token_index or self.config.video_token_id)

        if pixel_values is not None:
            vision_cache = kwargs.get("vision_cache")
            cached = kwargs.get("cached_image_features")
            if cached is None and vision_cache is not None:
                cached = vision_cache.get(kwargs.get("_image_key"))
            if cached is not None:
                image_features = cached
            else:
                image_features, _ = self.vision_tower(pixel_values.astype(dtype), image_grid_thw)
                if vision_cache is not None and kwargs.get("_image_key") is not None:
                    mx.eval(image_features)
                    vision_cache.put(kwargs["_image_key"], image_features)
            if pixel_values_videos is not None:
                inputs_embeds, _ = _merge_input_ids_with_image_features(
                    image_features, inputs_embeds, input_ids, image_token_id, image_token_id
                )
            else:
                inputs_embeds, _ = _merge_input_ids_with_image_features(
                    image_features, inputs_embeds, input_ids, image_token_id, video_token_id
                )

        if pixel_values_videos is not None:
            video_features, _ = self.vision_tower(
                pixel_values_videos.astype(dtype), video_grid_thw
            )
            vid_tok = video_token_id if pixel_values is not None else video_token_id
            img_tok = video_token_id if pixel_values is not None else image_token_id
            inputs_embeds, _ = _merge_input_ids_with_image_features(
                video_features, inputs_embeds, input_ids, img_tok, vid_tok
            )

        position_ids, rope_deltas = self.language_model.get_rope_index(
            input_ids, image_grid_thw, video_grid_thw, mask
        )
        return InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            rope_deltas=rope_deltas,
        )

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> Any:
        feats = self.get_input_embeddings(input_ids, pixel_values, mask=mask, **kwargs)
        kwargs.setdefault("position_ids", feats.position_ids)
        kwargs.setdefault("rope_deltas", feats.rope_deltas)
        return self.language_model(
            input_ids,
            inputs_embeds=feats.inputs_embeds,
            mask=mask,
            cache=cache,
            pixel_values=pixel_values,
            **kwargs,
        )

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return _sanitize_qwen4_weights(self, weights)

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def configure_kv_quantization(
        self, kv_bits: Optional[int], kv_group_size: int = 64
    ) -> bool:
        return self.language_model.configure_kv_quantization(
            kv_bits, kv_group_size=kv_group_size
        )

    def apc_key_dependencies(self) -> tuple[str, ...]:
        return self.language_model.apc_key_dependencies()

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate


class Qwen4TextModelWrapper(nn.Module):
    """Text-only ``B=1`` Qwen4 wrapper (``qwen4_moe_text``, ``qwen4_text``)."""

    is_native_model = True
    _heylook_native_model = True

    def __init__(self, config: Qwen4TextConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = Qwen4TextLanguageModel(config, config)

    @property
    def model_path(self) -> Any:
        return getattr(self, "_model_path", None)

    @model_path.setter
    def model_path(self, value: Any) -> None:
        _set_model_path_and_restore_ple(self, value)

    def quantization_path_aliases(self, path: str) -> tuple[str, ...]:
        return _quantization_path_aliases(self, path)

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
        return _sanitize_qwen4_weights(self, weights)

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def configure_kv_quantization(
        self, kv_bits: Optional[int], kv_group_size: int = 64
    ) -> bool:
        return self.language_model.configure_kv_quantization(
            kv_bits, kv_group_size=kv_group_size
        )

    def apc_key_dependencies(self) -> tuple[str, ...]:
        return self.language_model.apc_key_dependencies()

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate
