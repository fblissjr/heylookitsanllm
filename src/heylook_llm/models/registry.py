"""Two-tier MLX model & drafter registry (native ``B=1`` modules + ``mlx_vlm`` fallback).

This module intentionally avoids importing ``mlx`` or concrete model modules at
import time so ``mlx_describe.py`` and CPU-only / mocked-MLX unit tests can query
``resolve_loader_backend``, ``native_models_enabled``, and ``has_bundled_native_mtp``
without touching Metal or ``mlx_vlm``.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import struct
from typing import Any, Optional

from ._primitives.protocol import is_native_drafter, is_native_model


@dataclass(frozen=True)
class NativeModelSpec:
    """Declarative descriptor for one native ``B=1`` MLX model family."""

    family: str
    vlm_types: tuple[str, ...]
    text_types: tuple[str, ...]
    module: str
    vlm_config: str
    vlm_model: str
    text_config: str
    text_model: str
    aliases: tuple[tuple[str, str], ...] = ()
    require_vision_config_for_vlm: bool = False
    passes_skip_audio: bool = False
    passes_skip_vision: bool = False
    flatten_text_config_for_text: bool = True
    custom_processor_loader: Optional[str] = None
    custom_processor_sentinel: Optional[str] = None
    bundled_mtp_module: Optional[str] = None
    bundled_mtp_probe: Optional[str] = None
    bundled_mtp_loader: Optional[str] = None


@dataclass(frozen=True)
class NativeDrafterSpec:
    """Declarative descriptor for one standalone native MTP or DFlash drafter."""

    model_types: tuple[str, ...]
    kind: str
    module: str
    config_cls: str
    model_cls: str
    architectures: tuple[str, ...] = ()
    convert_qwen4_fp8: bool = False
    bind_and_clear_cache: bool = True
    default_runtime_block_size: Optional[int] = None


NATIVE_MODEL_SPECS: tuple[NativeModelSpec, ...] = (
    NativeModelSpec(
        family="gemma4",
        vlm_types=("gemma4",),
        text_types=("gemma4_text",),
        module="gemma4",
        vlm_config="Gemma4ModelConfig",
        vlm_model="Gemma4ModelWrapper",
        text_config="Gemma4TextConfig",
        text_model="Gemma4TextModelWrapper",
        passes_skip_audio=True,
    ),
    NativeModelSpec(
        family="qwen3_5",
        vlm_types=("qwen3_5", "qwen3_5_moe"),
        text_types=("qwen3_5_text", "qwen3_5_moe_text"),
        module="qwen3_5",
        vlm_config="Qwen3_5ModelConfig",
        vlm_model="Qwen3_5ModelWrapper",
        text_config="Qwen3_5TextConfig",
        text_model="Qwen3_5TextModelWrapper",
        bundled_mtp_module="qwen3_5.mtp",
        bundled_mtp_probe="has_bundled_qwen3_5_mtp",
        bundled_mtp_loader="load_bundled_qwen3_5_mtp",
    ),
    NativeModelSpec(
        family="qwen4",
        vlm_types=("qwen4_moe", "qwen4_exp", "qwen4"),
        text_types=("qwen4_moe_text", "qwen4_text"),
        aliases=(("qwen4_exp_text", "qwen4_moe_text"),),
        module="qwen4",
        vlm_config="Qwen4ModelConfig",
        vlm_model="Qwen4ModelWrapper",
        text_config="Qwen4TextConfig",
        text_model="Qwen4TextModelWrapper",
        bundled_mtp_module="qwen4.mtp",
        bundled_mtp_probe="has_bundled_qwen4_mtp",
        bundled_mtp_loader="load_bundled_qwen4_mtp",
    ),
    NativeModelSpec(
        family="mistral5",
        vlm_types=("mistral5",),
        text_types=("mistral5_text",),
        aliases=(
            ("nemochonk", "mistral5"),
            ("mistral_large5", "mistral5"),
            ("nemochonk_text", "mistral5_text"),
            ("mistral_large5_text", "mistral5_text"),
        ),
        module="mistral5",
        vlm_config="Mistral5ModelConfig",
        vlm_model="Mistral5ModelWrapper",
        text_config="Mistral5TextConfig",
        text_model="Mistral5TextModelWrapper",
        require_vision_config_for_vlm=True,
        passes_skip_vision=True,
        flatten_text_config_for_text=False,
        custom_processor_loader="mistral5.processor:load_mistral5_processor",
        custom_processor_sentinel="tekken.json",
        bundled_mtp_module="mistral5.mtp",
        bundled_mtp_probe="has_bundled_mistral5_mtp",
        bundled_mtp_loader="load_bundled_mistral5_mtp",
    ),
    NativeModelSpec(
        family="muse_glimmer",
        vlm_types=("muse_glimmer",),
        text_types=("muse_glimmer_text",),
        module="muse_glimmer",
        vlm_config="MuseGlimmerModelConfig",
        vlm_model="MuseGlimmerModelWrapper",
        text_config="MuseGlimmerTextConfig",
        text_model="MuseGlimmerTextModelWrapper",
        require_vision_config_for_vlm=True,
    ),
)

NATIVE_DRAFTER_SPECS: tuple[NativeDrafterSpec, ...] = (
    NativeDrafterSpec(
        model_types=("gemma4_assistant",),
        kind="mtp",
        module="gemma4.assistant",
        config_cls="Gemma4AssistantConfig",
        model_cls="Gemma4AssistantDraftModel",
        default_runtime_block_size=5,
    ),
    NativeDrafterSpec(
        model_types=("gemma4_dspark",),
        kind="dflash",
        module="gemma4.dspark",
        config_cls="Gemma4DSparkConfig",
        model_cls="Gemma4DSparkDraftModel",
        architectures=("Gemma4DSparkModel",),
    ),
    NativeDrafterSpec(
        model_types=("dflash2",),
        kind="dflash",
        module="_primitives.dflash",
        config_cls="DFlash2Config",
        model_cls="DFlash2DraftModel",
    ),
    NativeDrafterSpec(
        model_types=("qwen3_dflash",),
        kind="dflash",
        module="_primitives.dflash",
        config_cls="DFlashConfig",
        model_cls="DFlashDraftModel",
    ),
    NativeDrafterSpec(
        model_types=("qwen3_5_mtp",),
        kind="mtp",
        module="qwen3_5.mtp",
        config_cls="Qwen3_5MTPConfig",
        model_cls="Qwen3_5MTPDraftModel",
        default_runtime_block_size=4,
    ),
    NativeDrafterSpec(
        model_types=("qwen4_exp_mtp",),
        kind="mtp",
        module="qwen4.mtp",
        config_cls="Qwen4ExpMTPConfig",
        model_cls="Qwen4ExpMTPDraftModel",
        convert_qwen4_fp8=True,
        default_runtime_block_size=4,
    ),
    NativeDrafterSpec(
        model_types=("mistral5_mtp", "nemochonk_mtp"),
        kind="mtp",
        module="mistral5.mtp",
        config_cls="Mistral5MTPConfig",
        model_cls="Mistral5MTPDraftModel",
        bind_and_clear_cache=False,
        default_runtime_block_size=4,
    ),
)

NATIVE_MODEL_TYPE_ALIASES: dict[str, str] = {
    alias: target
    for spec in NATIVE_MODEL_SPECS
    for alias, target in spec.aliases
}
NATIVE_VLM_MODEL_TYPES: frozenset[str] = frozenset(
    mt for spec in NATIVE_MODEL_SPECS for mt in spec.vlm_types
)
NATIVE_TEXT_MODEL_TYPES: frozenset[str] = frozenset(
    mt for spec in NATIVE_MODEL_SPECS for mt in spec.text_types
)
_CANONICAL_NATIVE_MODEL_TYPES: frozenset[str] = (
    NATIVE_VLM_MODEL_TYPES | NATIVE_TEXT_MODEL_TYPES
)
NATIVE_MODEL_TYPES: frozenset[str] = _CANONICAL_NATIVE_MODEL_TYPES | frozenset(
    NATIVE_MODEL_TYPE_ALIASES
)
NATIVE_DRAFTER_KIND_BY_MODEL_TYPE: dict[str, str] = {
    mt: spec.kind
    for spec in NATIVE_DRAFTER_SPECS
    for mt in spec.model_types
}
_MODEL_SPEC_BY_CANON: dict[str, NativeModelSpec] = {
    mt: spec
    for spec in NATIVE_MODEL_SPECS
    for mt in (*spec.vlm_types, *spec.text_types)
}
_DRAFTER_SPEC_BY_TYPE: dict[str, NativeDrafterSpec] = {
    mt: spec
    for spec in NATIVE_DRAFTER_SPECS
    for mt in spec.model_types
}
_MTP_WEIGHT_PREFIXES = ("language_model.mtp.", "model.mtp.", "mtp.", "mtp_")


def get_native_model_spec(model_type: Optional[str]) -> Optional[NativeModelSpec]:
    """Return the declarative :class:`NativeModelSpec` for ``model_type``, or ``None``."""
    canon = canonical_native_model_type(model_type)
    return _MODEL_SPEC_BY_CANON.get(canon) if canon is not None else None


def get_native_drafter_spec(model_type: Optional[str]) -> Optional[NativeDrafterSpec]:
    """Return the declarative :class:`NativeDrafterSpec` for ``model_type``, or ``None``."""
    if not isinstance(model_type, str) or not model_type:
        return None
    return _DRAFTER_SPEC_BY_TYPE.get(model_type.strip().lower())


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


def _import_attr(relative_module: str, attr: str) -> Any:
    mod = importlib.import_module(f".{relative_module}", __package__)
    return getattr(mod, attr)


def _build_nested_text_config_dict(raw_cfg: dict[str, Any], canon_mt: str) -> dict[str, Any]:
    nested_text = raw_cfg.get("text_config")
    text_raw = (
        dict(nested_text)
        if isinstance(nested_text, dict) and nested_text
        else dict(raw_cfg)
    )
    text_raw.setdefault("model_type", canon_mt)
    for key in (
        "quantization",
        "quantization_config",
        "eos_token_id",
        "tie_word_embeddings",
    ):
        if text_raw.get(key) is None and raw_cfg.get(key) is not None:
            text_raw[key] = raw_cfg[key]
    return text_raw


def _instantiate_native_model(
    spec: NativeModelSpec,
    canon_mt: str,
    raw_cfg: dict[str, Any],
    resolved_dir: Path,
    *,
    skip_audio: bool,
    skip_vision: bool,
) -> tuple[Any, Any]:
    use_vlm = canon_mt in spec.vlm_types and (
        not spec.require_vision_config_for_vlm or bool(raw_cfg.get("vision_config"))
    )
    if use_vlm:
        cfg_cls = _import_attr(spec.module, spec.vlm_config)
        model_cls = _import_attr(spec.module, spec.vlm_model)
        cfg = cfg_cls.from_dict(raw_cfg)
        cfg.model_path = str(resolved_dir)
        init_kw: dict[str, Any] = {}
        if spec.passes_skip_audio:
            init_kw["skip_audio"] = skip_audio
        if spec.passes_skip_vision:
            init_kw["skip_vision"] = skip_vision
        return cfg, model_cls(cfg, **init_kw)

    cfg_cls = _import_attr(spec.module, spec.text_config)
    model_cls = _import_attr(spec.module, spec.text_model)
    text_raw = (
        _build_nested_text_config_dict(raw_cfg, canon_mt)
        if spec.flatten_text_config_for_text
        else raw_cfg
    )
    cfg = cfg_cls.from_dict(text_raw)
    cfg.model_path = str(resolved_dir)
    return cfg, model_cls(cfg)


def match_native_drafter_spec(raw_cfg: dict[str, Any]) -> Optional[NativeDrafterSpec]:
    """Match a drafter checkpoint config.json dict to its :class:`NativeDrafterSpec`, or ``None``."""
    if not isinstance(raw_cfg, dict):
        return None
    mt = str(raw_cfg.get("model_type") or "").strip().lower()
    architectures = set(raw_cfg.get("architectures") or ())
    dflash_cfg = raw_cfg.get("dflash_config")
    for spec in NATIVE_DRAFTER_SPECS:
        if mt in spec.model_types and mt not in ("dflash2", "qwen3_dflash"):
            return spec
        if spec.architectures and architectures.intersection(spec.architectures):
            return spec
    if isinstance(dflash_cfg, dict) or mt in ("dflash2", "qwen3_dflash"):
        is_dflash2 = mt == "dflash2" or (
            isinstance(dflash_cfg, dict) and "selector_top_k" in dflash_cfg
        )
        return _DRAFTER_SPEC_BY_TYPE["dflash2" if is_dflash2 else "qwen3_dflash"]
    return None


_match_drafter_spec = match_native_drafter_spec


def _load_standalone_drafter(
    spec: NativeDrafterSpec,
    raw_cfg: dict[str, Any],
    resolved_dir: Path,
    *,
    lazy: bool,
) -> tuple[Any, str]:
    import mlx.core as mx

    from ._primitives.loader import install_model_weights, load_checkpoint_weights

    cfg_cls = _import_attr(spec.module, spec.config_cls)
    model_cls = _import_attr(spec.module, spec.model_cls)
    cfg = cfg_cls.from_dict(raw_cfg)
    drafter = model_cls(cfg)
    weights, _ = load_checkpoint_weights(resolved_dir)
    if spec.convert_qwen4_fp8:
        from ._primitives.fp8 import convert_qwen4_fp8_weights

        weights = convert_qwen4_fp8_weights(weights)
    weights = drafter.sanitize(weights)
    install_model_weights(
        drafter, raw_cfg, weights, resolved_dir, lazy=lazy, strict=True
    )
    if spec.bind_and_clear_cache:
        weights.clear()
        del weights
        if not lazy and callable(getattr(drafter, "bind_runtime_optimizations", None)):
            drafter.bind_runtime_optimizations()
            mx.clear_cache()
    drafter.is_native_drafter = True
    drafter._heylook_native_drafter = True
    return drafter, spec.kind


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
    spec = get_native_model_spec(canon_mt) if backend == "native" else None
    if spec is None or canon_mt is None:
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
    cfg, model = _instantiate_native_model(
        spec,
        canon_mt,
        raw_cfg,
        resolved_dir,
        skip_audio=skip_audio,
        skip_vision=skip_vision,
    )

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

    model.is_native_model = True
    model.native_model_type = canon_mt
    model._heylook_native_model = True
    model._heylook_native_model_type = canon_mt
    model.language_model.is_native_model = True
    model.language_model.native_model_type = canon_mt
    model.language_model._heylook_native_model = True
    model.language_model._heylook_native_model_type = canon_mt

    if not lazy and callable(getattr(model.language_model, "bind_runtime_optimizations", None)):
        model.language_model.bind_runtime_optimizations()

    if (
        spec.custom_processor_loader
        and spec.custom_processor_sentinel
        and (resolved_dir / spec.custom_processor_sentinel).is_file()
    ):
        mod_path, fn_name = spec.custom_processor_loader.split(":", 1)
        loader_fn = _import_attr(mod_path, fn_name)
        processor = loader_fn(resolved_dir)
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
        from ._primitives.loader import load_checkpoint_config

        raw_cfg = load_checkpoint_config(resolved_dir)
        drafter_spec = _match_drafter_spec(raw_cfg)
        if drafter_spec is not None:
            return _load_standalone_drafter(
                drafter_spec, raw_cfg, resolved_dir, lazy=lazy
            )

        mt = str(raw_cfg.get("model_type") or "")
        model_spec = get_native_model_spec(mt)
        if (
            model_spec is not None
            and model_spec.bundled_mtp_module
            and model_spec.bundled_mtp_probe
            and model_spec.bundled_mtp_loader
        ):
            probe_fn = _import_attr(
                model_spec.bundled_mtp_module, model_spec.bundled_mtp_probe
            )
            if probe_fn(resolved_dir):
                load_fn = _import_attr(
                    model_spec.bundled_mtp_module, model_spec.bundled_mtp_loader
                )
                drafter = load_fn(resolved_dir, lazy=lazy)
                drafter.is_native_drafter = True
                drafter._heylook_native_drafter = True
                return drafter, "mtp"

    if lazy:
        return mlx_vlm_adapter.load_drafter(str(path_or_repo), lazy=True)
    return mlx_vlm_adapter.load_drafter(str(path_or_repo))


def validate_drafter_compatibility(target_model: Any, drafter: Any, kind: str) -> None:
    """Validate that ``drafter`` fits ``target_model``."""
    from heylook_llm.providers.common import mlx_vlm_adapter

    if is_native_model(target_model) or is_native_drafter(drafter):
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
