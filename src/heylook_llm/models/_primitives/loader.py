"""Architecture-agnostic ``.safetensors`` loader for native ``B=1`` models."""

from __future__ import annotations

import glob
import json
import logging
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .kernels.linear_kernels import adopt_dense_prefill_linears

_MULTIMODAL_MODULES = (
    "vision",
    "aligner",
    "vision_model",
    "vision_tower",
    "vl_connector",
    "sam_model",
    "audio_model",
    "audio_tower",
    "embed_audio",
    "code_predictor",
    "img_projector",
    "multi_modal_projector",
    "patch_merge_mlp",
)
_TOP_LEVEL_QUANT_KEYS = frozenset({"group_size", "bits", "mode"})


def skip_multimodal_module(path: str) -> bool:
    return any(module in path for module in _MULTIMODAL_MODULES)


def _has_quantized_weights(path: str, weights: Optional[dict[str, mx.array]]) -> bool:
    return weights is not None and f"{path}.scales" in weights


def load_checkpoint_config(model_path: Path) -> dict[str, Any]:
    """Read ``config.json`` (or ``params.json``) and merge ``generation_config.json`` defaults."""
    config_file = "config.json" if (model_path / "config.json").exists() else "params.json"
    cfg_path = model_path / config_file
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found at {model_path}")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if config_file == "params.json":
        from heylook_llm.modality_detect import (
            is_mistral5_params,
            normalize_mistral5_params,
        )

        if is_mistral5_params(config):
            config = normalize_mistral5_params(config)

    gen_cfg_path = model_path / "generation_config.json"
    if gen_cfg_path.exists():
        try:
            gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            gen_cfg = {}
        if isinstance(gen_cfg, dict):
            existing_gen = config.setdefault("generation_config", {})
            if isinstance(existing_gen, dict):
                for key, value in gen_cfg.items():
                    existing_gen.setdefault(key, value)
            for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
                if config.get(key) is None and gen_cfg.get(key) is not None:
                    config[key] = gen_cfg[key]

    if "llm_config" in config and "text_config" not in config:
        config["text_config"] = config.pop("llm_config")
    config.setdefault("text_config", {})
    config.setdefault("vision_config", {})

    text_cfg = config.get("text_config")
    if isinstance(text_cfg, dict):
        ple_storage = text_cfg.get("ple_storage")
        if isinstance(ple_storage, dict) and (manifest := ple_storage.get("manifest")):
            manifest_path = Path(manifest)
            if not manifest_path.is_absolute():
                ple_storage = dict(ple_storage)
                ple_storage["manifest"] = str(model_path / manifest_path)
                text_cfg["ple_storage"] = ple_storage
    return config


def load_checkpoint_weights(
    model_path: Path,
) -> tuple[dict[str, mx.array], set[str]]:
    """Load all checkpoint ``.safetensors`` shards via ``mx.load``.

    Uses ``mx.load`` directly so ``mlx_pipeline.selective_safetensors_load_scope``
    filters off-rank keys and shards without duplicating filtering logic.
    """
    weight_files: list[str] = []
    declared_keys: set[str] = set()
    for index_name in (
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
    ):
        index_file = model_path / index_name
        if not index_file.exists():
            continue
        try:
            weight_map = json.loads(index_file.read_text(encoding="utf-8")).get(
                "weight_map", {}
            )
            if isinstance(weight_map, dict):
                declared_keys = set(weight_map)
                weight_files = [
                    str(model_path / shard)
                    for shard in sorted(set(weight_map.values()))
                    if (model_path / shard).exists()
                ]
                if weight_files:
                    break
        except (OSError, ValueError):
            weight_files = []
            declared_keys = set()

    unindexed = not weight_files
    if unindexed:
        all_shards = sorted(glob.glob(str(model_path / "*.safetensors")))
        non_monolithic = [
            wf for wf in all_shards if not wf.endswith("/consolidated.safetensors")
        ]
        weight_files = non_monolithic or all_shards

    if not weight_files:
        raise FileNotFoundError(f"No safetensors found in {model_path}")

    weights: dict[str, mx.array] = {}
    weight_sources: dict[str, str] = {}
    for wf in weight_files:
        shard_weights = mx.load(wf)
        if unindexed:
            for key in shard_weights:
                if key in weight_sources:
                    raise ValueError(
                        f"Duplicate weight {key!r} in {weight_sources[key]!r} and {wf!r}."
                    )
                weight_sources[key] = wf
        weights.update(shard_weights)
        del shard_weights
    return weights, declared_keys


def quantization_for_module_path(
    quantization: dict[str, Any],
    path: str,
    model: nn.Module,
) -> Optional[dict[str, Any] | bool]:
    """Resolve a per-module quantization override (or ``False`` to skip)."""
    candidates = [path]
    if path.startswith("language_model."):
        candidates.append(path[len("language_model."):])
    alias_fn = getattr(model, "quantization_path_aliases", None)
    if callable(alias_fn):
        candidates.extend(alias_fn(path))
    for candidate in candidates:
        if candidate in _TOP_LEVEL_QUANT_KEYS:
            continue
        if candidate in quantization:
            val = quantization[candidate]
            if isinstance(val, (dict, bool)):
                return val
    return None


def drop_modules_without_weights(
    model: nn.Module,
    weights: dict[str, mx.array],
    declared_keys: Optional[set[str]] = None,
) -> None:
    """Disable top-level non-``language_model`` children omitted by the checkpoint."""
    weighted_modules = {key.partition(".")[0] for key in weights}
    declared_modules = {key.partition(".")[0] for key in (declared_keys or weights)}
    dropped: list[str] = []
    for name, child in list(model.items()):
        if name == "language_model" or not isinstance(child, nn.Module):
            continue
        if not tree_flatten(child.parameters()) or name in weighted_modules:
            continue
        if name in declared_modules:
            continue
        setattr(model, name, None)
        dropped.append(name)
    if dropped:
        logging.warning(
            "Checkpoint has no weights for module(s): %s. Disabling them.",
            ", ".join(dropped),
        )


def materialize_model_parameters(model: nn.Module) -> None:
    """Materialize model parameters layer-by-layer to bound peak unified memory.

    Evaluating each decoder layer sequentially prevents lazy ``mx.stack`` /
    weight-repack graphs across all layers (e.g. 400B+ MoE checkpoints) from
    coexisting simultaneously in Metal memory before intermediates are freed.
    """
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", None)
    if isinstance(layers, list) and len(layers) > 1:
        for layer in layers:
            params = layer.parameters()
            if params:
                mx.eval(params)
        mx.clear_cache()
    mx.eval(model.parameters())


def install_model_weights(
    model: nn.Module,
    config: dict[str, Any],
    weights: dict[str, mx.array],
    model_path: Path,
    *,
    lazy: bool = False,
    strict: bool = True,
    declared_keys: Optional[set[str]] = None,
) -> nn.Module:
    """Apply quantization, load sanitized weights, and materialize resident tensors."""
    q_primary = config.get("quantization")
    q_secondary = config.get("quantization_config")
    if isinstance(q_primary, dict) and isinstance(q_secondary, dict):
        quantization: Optional[dict[str, Any]] = {**q_secondary, **q_primary}
    else:
        quantization = q_primary or q_secondary
    _mode_defaults = {
        "affine": (64, 4),
        "mxfp4": (32, 4),
        "nvfp4": (16, 4),
        "mxfp8": (32, 8),
    }
    mode = str(quantization.get("mode", "affine")) if isinstance(quantization, dict) else "affine"
    has_quant_spec = isinstance(quantization, dict) and (
        ("bits" in quantization and "group_size" in quantization)
        or mode in ("mxfp4", "mxfp8", "nvfp4")
    )
    if has_quant_spec and isinstance(quantization, dict):
        default_gs, default_bits = _mode_defaults.get(mode, (64, 4))
        skip_vision = bool((config.get("vision_config") or {}).get("skip_vision", False))

        def _class_predicate(path: str, module: nn.Module):
            if not hasattr(module, "to_quantized"):
                return False
            per_mod = quantization_for_module_path(quantization, path, model)
            if per_mod is False:
                return False
            if (
                skip_multimodal_module(path)
                and skip_vision
                and not _has_quantized_weights(path, weights)
            ):
                return False
            if isinstance(per_mod, dict):
                if not _has_quantized_weights(path, weights):
                    return False
                return per_mod
            return _has_quantized_weights(path, weights)

        nn.quantize(
            model,
            group_size=int(quantization.get("group_size") or default_gs),
            bits=int(quantization.get("bits") or default_bits),
            mode=mode,
            class_predicate=_class_predicate,
        )
        adopt_dense_prefill_linears(model)

    if declared_keys is not None:
        drop_modules_without_weights(model, weights, declared_keys)

    model.load_weights(list(weights.items()), strict=strict)

    if not lazy:
        # Materialize on the loading worker so mmap views never stay bound to a
        # transient thread-local stream when served across request workers.
        materialize_model_parameters(model)

    model.model_path = model_path
    model.eval()
    return model
