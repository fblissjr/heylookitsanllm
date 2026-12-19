"""Two-tier MLX model & drafter registry (native ``B=1`` modules + ``mlx_vlm`` fallback).

This module intentionally avoids importing ``mlx`` or concrete model modules at
import time so ``mlx_describe.py`` and CPU-only / mocked-MLX unit tests can query
``resolve_loader_backend``, ``native_models_enabled``, and ``has_bundled_native_mtp``
without touching Metal or ``mlx_vlm``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
from typing import Any, Optional

NATIVE_MODEL_TYPE_ALIASES: dict[str, str] = {
    "qwen4_exp_text": "qwen4_moe_text",
    "nemochonk": "mistral5",
    "mistral_large5": "mistral5",
    "nemochonk_text": "mistral5_text",
    "mistral_large5_text": "mistral5_text",
}
NATIVE_VLM_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen4_moe",
        "qwen4_exp",
        "qwen4",
        "qwen3_5",
        "qwen3_5_moe",
        "mistral5",
        "gemma4",
        "muse_glimmer",
    }
)
NATIVE_TEXT_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen4_moe_text",
        "qwen4_text",
        "qwen3_5_text",
        "qwen3_5_moe_text",
        "mistral5_text",
        "gemma4_text",
        "muse_glimmer_text",
    }
)
_CANONICAL_NATIVE_MODEL_TYPES: frozenset[str] = (
    NATIVE_VLM_MODEL_TYPES | NATIVE_TEXT_MODEL_TYPES
)
NATIVE_MODEL_TYPES: frozenset[str] = _CANONICAL_NATIVE_MODEL_TYPES | frozenset(
    NATIVE_MODEL_TYPE_ALIASES
)
NATIVE_DRAFTER_KIND_BY_MODEL_TYPE: dict[str, str] = {
    "qwen4_exp_mtp": "mtp",
    "qwen3_5_mtp": "mtp",
    "mistral5_mtp": "mtp",
    "nemochonk_mtp": "mtp",
    "gemma4_assistant": "mtp",
    "gemma4_dspark": "dflash",
    "dflash2": "dflash",
    "qwen3_dflash": "dflash",
}
_MTP_WEIGHT_PREFIXES = ("language_model.mtp.", "model.mtp.", "mtp.", "mtp_")


def native_models_enabled() -> bool:
    """Whether native ``src/heylook_llm/models/`` loaders are active (default True)."""
    raw = os.environ.get("HEYLOOK_NATIVE_MODELS")
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "off", "false", "no", "disabled")


def canonical_native_model_type(model_type: Optional[str]) -> Optional[str]:
    """Return canonical native ``model_type`` for ``model_type``, or ``None``."""
    if not isinstance(model_type, str) or not model_type:
        return None
    mt = model_type.strip().lower()
    mt = NATIVE_MODEL_TYPE_ALIASES.get(mt, mt)
    return mt if mt in _CANONICAL_NATIVE_MODEL_TYPES else None


def read_checkpoint_model_type(path_or_repo: str | Path) -> Optional[str]:
    """Read ``model_type`` from a local checkpoint directory, or ``None``."""
    if not path_or_repo:
        return None
    try:
        path = Path(str(path_or_repo)).expanduser()
    except Exception:
        return None
    if not path.is_dir():
        return None
    from heylook_llm.modality_detect import read_model_config_json

    cfg = read_model_config_json(path)
    if not isinstance(cfg, dict) and (path / "params.json").is_file():
        try:
            cfg = json.loads((path / "params.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = None
    if isinstance(cfg, dict):
        mt = cfg.get("model_type")
        if isinstance(mt, str) and mt:
            return mt
    return None


def resolve_loader_backend(
    path_or_repo: str | Path, *, model_type: Optional[str] = None
) -> tuple[str, Optional[str]]:
    """Return ``("native", canonical_mt)`` or ``("mlx_vlm", raw_mt)``."""
    mt = model_type or read_checkpoint_model_type(path_or_repo)
    if native_models_enabled():
        canon = canonical_native_model_type(mt)
        if canon is not None:
            return "native", canon
    return "mlx_vlm", mt


def has_bundled_native_mtp(
    path: Path, config_data: Optional[dict[str, Any]] = None
) -> bool:
    """Pure JSON/safetensors-header check for bundled ``mtp.*`` tensors in a native checkpoint."""
    if not path or not path.is_dir():
        return False
    mt = (config_data or {}).get("model_type") if isinstance(config_data, dict) else None
    if mt is None:
        mt = read_checkpoint_model_type(path)
    if canonical_native_model_type(mt) is None:
        return False
    for index_name in (
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
    ):
        index_file = path / index_name
        if index_file.is_file():
            try:
                weight_map = json.loads(index_file.read_text(encoding="utf-8")).get(
                    "weight_map", {}
                )
                if isinstance(weight_map, dict):
                    return any(
                        isinstance(k, str) and k.startswith(_MTP_WEIGHT_PREFIXES)
                        for k in weight_map
                    )
            except (OSError, ValueError):
                pass
    for shard in sorted(path.glob("*.safetensors")):
        try:
            with shard.open("rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(hlen))
            if isinstance(header, dict) and any(
                k.startswith(_MTP_WEIGHT_PREFIXES) for k in header
            ):
                return True
        except Exception:
            continue
    return False


def _resolve_local_dir(path_or_repo: str | Path) -> Optional[Path]:
    candidate = Path(str(path_or_repo)).expanduser()
    return candidate if candidate.is_dir() else None


def load_model_and_processor(
    path_or_repo: str | Path,
    *,
    adapter_path: Optional[str] = None,
    lazy: bool = False,
    strict: bool = True,
    skip_audio: bool = False,
    skip_vision: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Load an MLX model + processor via Heylook's native loader or ``mlx_vlm``."""
    from heylook_llm.providers.common import mlx_vlm_adapter

    resolved_dir = _resolve_local_dir(path_or_repo)
    if resolved_dir is None:
        return mlx_vlm_adapter.load_model_and_processor(
            str(path_or_repo),
            adapter_path=adapter_path,
            lazy=lazy,
            strict=strict,
            skip_audio=skip_audio,
            **kwargs,
        )
    backend, canon_mt = resolve_loader_backend(resolved_dir)
    if backend != "native" or canon_mt is None:
        return mlx_vlm_adapter.load_model_and_processor(
            str(path_or_repo),
            adapter_path=adapter_path,
            lazy=lazy,
            strict=strict,
            skip_audio=skip_audio,
            **kwargs,
        )

    from ._primitives.loader import (
        install_model_weights,
        load_checkpoint_config,
        load_checkpoint_weights,
    )

    raw_cfg = load_checkpoint_config(resolved_dir)
    weights, declared_keys = load_checkpoint_weights(resolved_dir)

    if canon_mt in ("gemma4", "gemma4_text"):
        from .gemma4 import (
            Gemma4ModelConfig,
            Gemma4ModelWrapper,
            Gemma4TextConfig,
            Gemma4TextModelWrapper,
        )

        if canon_mt == "gemma4":
            cfg = Gemma4ModelConfig.from_dict(raw_cfg)
            cfg.model_path = str(resolved_dir)
            model = Gemma4ModelWrapper(cfg, skip_audio=skip_audio)
        else:
            nested_text = raw_cfg.get("text_config")
            text_raw = (
                dict(nested_text)
                if isinstance(nested_text, dict) and nested_text
                else dict(raw_cfg)
            )
            text_raw.setdefault("model_type", canon_mt)
            for key in ("quantization", "quantization_config", "eos_token_id", "tie_word_embeddings"):
                if text_raw.get(key) is None and raw_cfg.get(key) is not None:
                    text_raw[key] = raw_cfg[key]
            cfg = Gemma4TextConfig.from_dict(text_raw)
            cfg.model_path = str(resolved_dir)
            model = Gemma4TextModelWrapper(cfg)
    elif canon_mt in ("qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"):
        from .qwen3_5 import (
            Qwen3_5ModelConfig,
            Qwen3_5ModelWrapper,
            Qwen3_5TextConfig,
            Qwen3_5TextModelWrapper,
        )

        if canon_mt in ("qwen3_5", "qwen3_5_moe"):
            cfg = Qwen3_5ModelConfig.from_dict(raw_cfg)
            cfg.model_path = str(resolved_dir)
            model = Qwen3_5ModelWrapper(cfg)
        else:
            nested_text = raw_cfg.get("text_config")
            text_raw = (
                dict(nested_text)
                if isinstance(nested_text, dict) and nested_text
                else dict(raw_cfg)
            )
            text_raw.setdefault("model_type", canon_mt)
            for key in ("quantization", "quantization_config", "eos_token_id", "tie_word_embeddings"):
                if text_raw.get(key) is None and raw_cfg.get(key) is not None:
                    text_raw[key] = raw_cfg[key]
            cfg = Qwen3_5TextConfig.from_dict(text_raw)
            cfg.model_path = str(resolved_dir)
            model = Qwen3_5TextModelWrapper(cfg)
    elif canon_mt in ("mistral5", "mistral5_text"):
        from .mistral5 import (
            Mistral5ModelConfig,
            Mistral5ModelWrapper,
            Mistral5TextConfig,
            Mistral5TextModelWrapper,
        )

        if canon_mt == "mistral5" and raw_cfg.get("vision_config"):
            cfg: Any = Mistral5ModelConfig.from_dict(raw_cfg)
            cfg.model_path = str(resolved_dir)
            model: Any = Mistral5ModelWrapper(cfg, skip_vision=skip_vision)
        else:
            cfg = Mistral5TextConfig.from_dict(raw_cfg)
            cfg.model_path = str(resolved_dir)
            model = Mistral5TextModelWrapper(cfg)
    elif canon_mt in ("muse_glimmer", "muse_glimmer_text"):
        from .muse_glimmer import (
            MuseGlimmerModelConfig,
            MuseGlimmerModelWrapper,
            MuseGlimmerTextConfig,
            MuseGlimmerTextModelWrapper,
        )

        if canon_mt == "muse_glimmer" and raw_cfg.get("vision_config"):
            cfg = MuseGlimmerModelConfig.from_dict(raw_cfg)
            cfg.model_path = str(resolved_dir)
            model = MuseGlimmerModelWrapper(cfg)
        else:
            nested_text = raw_cfg.get("text_config")
            text_raw = (
                dict(nested_text)
                if isinstance(nested_text, dict) and nested_text
                else dict(raw_cfg)
            )
            text_raw.setdefault("model_type", canon_mt)
            for key in ("quantization", "quantization_config", "eos_token_id", "tie_word_embeddings"):
                if text_raw.get(key) is None and raw_cfg.get(key) is not None:
                    text_raw[key] = raw_cfg[key]
            cfg = MuseGlimmerTextConfig.from_dict(text_raw)
            cfg.model_path = str(resolved_dir)
            model = MuseGlimmerTextModelWrapper(cfg)
    else:
        from .qwen4 import (
            Qwen4ModelConfig,
            Qwen4ModelWrapper,
            Qwen4TextConfig,
            Qwen4TextModelWrapper,
        )

        if canon_mt in NATIVE_VLM_MODEL_TYPES:
            cfg = Qwen4ModelConfig.from_dict(raw_cfg)
            cfg.model_path = str(resolved_dir)
            model = Qwen4ModelWrapper(cfg)
        else:
            nested_text = raw_cfg.get("text_config")
            text_raw = (
                dict(nested_text)
                if isinstance(nested_text, dict) and nested_text
                else dict(raw_cfg)
            )
            text_raw.setdefault("model_type", canon_mt)
            for key in ("quantization", "quantization_config", "eos_token_id", "tie_word_embeddings"):
                if text_raw.get(key) is None and raw_cfg.get(key) is not None:
                    text_raw[key] = raw_cfg[key]
            cfg = Qwen4TextConfig.from_dict(text_raw)
            cfg.model_path = str(resolved_dir)
            model = Qwen4TextModelWrapper(cfg)

    weights = model.sanitize(weights)
    install_model_weights(
        model,
        raw_cfg,
        weights,
        resolved_dir,
        lazy=lazy,
        strict=strict,
        declared_keys=declared_keys,
    )
    # Release the load-time weight dictionary before projection fusion so old
    # pre-fusion slabs can be freed immediately as each layer rebinds slices.
    weights.clear()
    del weights
    import mlx.core as mx

    mx.clear_cache()

    if adapter_path:
        model = mlx_vlm_adapter.apply_lora_layers(model, adapter_path)
        model.eval()

    model._heylook_native_model = True
    model._heylook_native_model_type = canon_mt
    model.language_model._heylook_native_model = True
    model.language_model._heylook_native_model_type = canon_mt

    if not lazy and callable(getattr(model.language_model, "bind_runtime_optimizations", None)):
        model.language_model.bind_runtime_optimizations()

    if canon_mt in ("mistral5", "mistral5_text") and (resolved_dir / "tekken.json").is_file():
        from .mistral5.processor import load_mistral5_processor

        processor = load_mistral5_processor(resolved_dir)
        processor = mlx_vlm_adapter.attach_processor_detokenizer(
            processor,
            resolved_dir,
            eos_token_ids=getattr(cfg, "eos_token_id", None),
        )
    else:
        processor = mlx_vlm_adapter.load_processor_for_checkpoint(
            resolved_dir,
            model_type=canon_mt,
            eos_token_ids=getattr(cfg, "eos_token_id", None),
        )
    return model, processor


def load_drafter(path_or_repo: str | Path, *, lazy: bool = False) -> tuple[Any, str]:
    """Load an MTP or DFlash drafter natively when supported, else via ``mlx_vlm``."""
    from heylook_llm.providers.common import mlx_vlm_adapter

    resolved_dir = _resolve_local_dir(path_or_repo)
    if native_models_enabled() and resolved_dir is not None:
        from ._primitives.dflash import (
            DFlash2Config,
            DFlash2DraftModel,
            DFlashConfig,
            DFlashDraftModel,
        )
        from ._primitives.fp8 import convert_qwen4_fp8_weights
        from ._primitives.loader import (
            install_model_weights,
            load_checkpoint_config,
            load_checkpoint_weights,
        )
        from .qwen4.mtp import (
            Qwen4ExpMTPConfig,
            Qwen4ExpMTPDraftModel,
            has_bundled_qwen4_mtp,
            load_bundled_qwen4_mtp,
        )
        import mlx.core as mx

        raw_cfg = load_checkpoint_config(resolved_dir)
        mt = str(raw_cfg.get("model_type") or "")
        architectures = raw_cfg.get("architectures") or ()
        dflash_cfg = raw_cfg.get("dflash_config")

        if mt == "gemma4_assistant":
            from .gemma4.assistant import (
                Gemma4AssistantConfig,
                Gemma4AssistantDraftModel,
            )

            cfg = Gemma4AssistantConfig.from_dict(raw_cfg)
            drafter = Gemma4AssistantDraftModel(cfg)
            weights, _ = load_checkpoint_weights(resolved_dir)
            weights = drafter.sanitize(weights)
            install_model_weights(
                drafter, raw_cfg, weights, resolved_dir, lazy=lazy, strict=True
            )
            weights.clear()
            del weights
            if not lazy:
                drafter.bind_runtime_optimizations()
                mx.clear_cache()
            drafter._heylook_native_drafter = True
            return drafter, "mtp"

        if mt == "gemma4_dspark" or "Gemma4DSparkModel" in architectures:
            from .gemma4.dspark import Gemma4DSparkConfig, Gemma4DSparkDraftModel

            cfg = Gemma4DSparkConfig.from_dict(raw_cfg)
            drafter = Gemma4DSparkDraftModel(cfg)
            weights, _ = load_checkpoint_weights(resolved_dir)
            weights = drafter.sanitize(weights)
            install_model_weights(
                drafter, raw_cfg, weights, resolved_dir, lazy=lazy, strict=True
            )
            weights.clear()
            del weights
            if not lazy:
                drafter.bind_runtime_optimizations()
                mx.clear_cache()
            drafter._heylook_native_drafter = True
            return drafter, "dflash"

        if isinstance(dflash_cfg, dict) or mt in ("dflash2", "qwen3_dflash"):
            is_dflash2 = mt == "dflash2" or (
                isinstance(dflash_cfg, dict) and "selector_top_k" in dflash_cfg
            )
            cfg: Any = (
                DFlash2Config.from_dict(raw_cfg)
                if is_dflash2
                else DFlashConfig.from_dict(raw_cfg)
            )
            drafter: Any = (
                DFlash2DraftModel(cfg) if is_dflash2 else DFlashDraftModel(cfg)
            )
            weights, _ = load_checkpoint_weights(resolved_dir)
            weights = drafter.sanitize(weights)
            install_model_weights(drafter, raw_cfg, weights, resolved_dir, lazy=lazy, strict=True)
            weights.clear()
            del weights
            if not lazy and callable(getattr(drafter, "bind_runtime_optimizations", None)):
                drafter.bind_runtime_optimizations()
                mx.clear_cache()
            drafter._heylook_native_drafter = True
            return drafter, "dflash"

        if mt == "qwen3_5_mtp":
            from .qwen3_5.mtp import Qwen3_5MTPConfig, Qwen3_5MTPDraftModel

            cfg = Qwen3_5MTPConfig.from_dict(raw_cfg)
            drafter = Qwen3_5MTPDraftModel(cfg)
            weights, _ = load_checkpoint_weights(resolved_dir)
            weights = drafter.sanitize(weights)
            install_model_weights(
                drafter, raw_cfg, weights, resolved_dir, lazy=lazy, strict=True
            )
            weights.clear()
            del weights
            if not lazy:
                drafter.bind_runtime_optimizations()
                mx.clear_cache()
            drafter._heylook_native_drafter = True
            return drafter, "mtp"

        if mt == "qwen4_exp_mtp":
            cfg = Qwen4ExpMTPConfig.from_dict(raw_cfg)
            drafter = Qwen4ExpMTPDraftModel(cfg)
            weights, _ = load_checkpoint_weights(resolved_dir)
            weights = convert_qwen4_fp8_weights(weights)
            weights = drafter.sanitize(weights)
            install_model_weights(drafter, raw_cfg, weights, resolved_dir, lazy=lazy, strict=True)
            weights.clear()
            del weights
            if not lazy:
                drafter.bind_runtime_optimizations()
                mx.clear_cache()
            drafter._heylook_native_drafter = True
            return drafter, "mtp"

        if mt in ("mistral5_mtp", "nemochonk_mtp"):
            from .mistral5.mtp import Mistral5MTPConfig, Mistral5MTPDraftModel

            cfg = Mistral5MTPConfig.from_dict(raw_cfg)
            drafter = Mistral5MTPDraftModel(cfg)
            weights, _ = load_checkpoint_weights(resolved_dir)
            weights = drafter.sanitize(weights)
            install_model_weights(
                drafter, raw_cfg, weights, resolved_dir, lazy=lazy, strict=True
            )
            drafter._heylook_native_drafter = True
            return drafter, "mtp"

        canon_mt = canonical_native_model_type(mt)
        if canon_mt in ("mistral5", "mistral5_text"):
            from .mistral5.mtp import (
                has_bundled_mistral5_mtp,
                load_bundled_mistral5_mtp,
            )

            if has_bundled_mistral5_mtp(resolved_dir):
                drafter = load_bundled_mistral5_mtp(resolved_dir, lazy=lazy)
                drafter._heylook_native_drafter = True
                return drafter, "mtp"

        if canon_mt in ("qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"):
            from .qwen3_5.mtp import (
                has_bundled_qwen3_5_mtp,
                load_bundled_qwen3_5_mtp,
            )

            if has_bundled_qwen3_5_mtp(resolved_dir):
                drafter = load_bundled_qwen3_5_mtp(resolved_dir, lazy=lazy)
                drafter._heylook_native_drafter = True
                return drafter, "mtp"

        if canon_mt in ("qwen4_moe", "qwen4_exp", "qwen4", "qwen4_moe_text", "qwen4_text") and has_bundled_qwen4_mtp(resolved_dir):
            drafter = load_bundled_qwen4_mtp(resolved_dir, lazy=lazy)
            drafter._heylook_native_drafter = True
            return drafter, "mtp"

    if lazy:
        return mlx_vlm_adapter.load_drafter(str(path_or_repo), lazy=True)
    return mlx_vlm_adapter.load_drafter(str(path_or_repo))


def validate_drafter_compatibility(target_model: Any, drafter: Any, kind: str) -> None:
    """Validate that ``drafter`` fits ``target_model``."""
    from heylook_llm.providers.common import mlx_vlm_adapter

    if getattr(target_model, "_heylook_native_model", False) or getattr(
        drafter, "_heylook_native_drafter", False
    ):
        validate_fn = getattr(drafter, "validate_target_compatibility", None)
        if callable(validate_fn):
            validate_fn(target_model)
        target_args = getattr(
            getattr(target_model, "language_model", target_model), "args", None
        )
        t_hidden = getattr(target_args, "hidden_size", None)
        if kind == "mtp":
            d_hidden = getattr(getattr(drafter, "args", None), "hidden_size", None)
            if t_hidden is not None and d_hidden is not None and int(t_hidden) != int(d_hidden):
                raise ValueError(
                    f"MTP hidden_size ({d_hidden}) does not match target ({t_hidden})."
                )
        elif kind == "dflash":
            d_hidden = getattr(getattr(drafter, "config", None), "hidden_size", None)
            if t_hidden is not None and d_hidden is not None and int(t_hidden) != int(d_hidden):
                raise ValueError(
                    f"DFlash hidden_size ({d_hidden}) does not match target ({t_hidden})."
                )
        return
    mlx_vlm_adapter.validate_drafter_compatibility(target_model, drafter, kind)
