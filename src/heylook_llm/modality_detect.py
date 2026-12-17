# src/heylook_llm/modality_detect.py
#
# Modality detection from a model dir's own files -- the vendor ground truth
# (Wave 1 / 6a derive-at-load, 2026-07-28). Extracted from ModelImporter so
# BOTH consumers share one implementation: the importer (scan-time display)
# and MLXModelConfig._resolve_modalities (load-time derivation for thin
# entries that materialize no `modalities`). Stdlib-only on purpose --
# config.py imports this, so it must never pull providers/ or heavy deps.

import json
from pathlib import Path
from typing import Optional

# mtime-keyed parse cache. This reader runs inside MLXModelConfig validation,
# and AppConfig is rebuilt wholesale on every admin write (reload_config), so
# without a cache one "toggle model" call re-reads every model's config.json.
# Keyed on (resolved path, mtime) so an in-place dir swap invalidates.
_CONFIG_CACHE: dict[str, tuple[float, Optional[dict]]] = {}


def read_model_config_json(path: Path) -> Optional[dict]:
    """Parse ``<path>/config.json``; None on missing/unreadable/invalid."""
    config_path = Path(path) / "config.json"
    try:
        mtime = config_path.stat().st_mtime
    except OSError:
        return None
    key = str(config_path)
    cached = _CONFIG_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        with open(config_path) as f:
            parsed = json.load(f)
    except Exception:
        parsed = None
    _CONFIG_CACHE[key] = (mtime, parsed)
    return parsed


def has_vision_weight_files(path: Path) -> bool:
    """Vision-tower / mmproj sidecar files -- the fallback signal for sparse
    checkpoints (GGUF/split) whose config.json lacks a vision block."""
    vision_files = ["mmproj", "vision_tower", "image_encoder", "visual_encoder"]
    try:
        return any(
            any(v in f.name.lower() for v in vision_files) for f in Path(path).iterdir()
        )
    except OSError:
        return False


def detect_modalities(path: Path, config_data: Optional[dict] = None) -> list[str]:
    """The model's author-declared modality set, ``text`` always first.

    Primary signal is the config's OWN structure -- ``vision_config`` /
    ``audio_config`` sub-blocks and ``*_token_id`` keys are how the model
    declares which modalities it routes (ground truth). ``mmproj``-style
    weight files are a vision fallback for sparse checkpoints. Pure
    description: whether mlx-vlm can *load* it (the loader=auto gate) is a
    separate, library-aware decision made in the provider.

    Robust by construction -- a draft/MTP head or a dir with no/odd
    config.json yields ``["text"]`` rather than raising.
    """
    if config_data is None:
        config_data = read_model_config_json(path)
    cfg = config_data or {}

    mods = ["text"]
    if (
        bool(cfg.get("vision_config"))
        or "image_token_id" in cfg
        or "image_token_index" in cfg   # LLaVA/Mistral/Pixtral spelling of the above
        or "vision_start_token_id" in cfg
        or "image_size" in cfg          # legacy signal, kept as a weak fallback
        or has_vision_weight_files(path)
    ):
        mods.append("vision")
    if (
        bool(cfg.get("audio_config"))
        or bool(cfg.get("audio_encoder_config"))
        or "audio_token_id" in cfg
        or "audio_vocab_size" in cfg
    ):
        mods.append("audio")
    if bool(cfg.get("video_config")) or "video_token_id" in cfg:
        mods.append("video")
    return mods


def is_decision_checkpoint(config_data: Optional[dict]) -> bool:
    """True for LiquidAI d1 calibrated-decision checkpoints (``D1Model``).

    d1-2B, d1-omni-2B, and d1-3B reuse ``lfm3_vl`` / ``lfm3_omni`` /
    ``lfm2_vl`` ``model_type`` with no causal chat head; ``mlx-vlm`` refuses
    them at load. Shared by ``ModelImporter`` (discovery) and
    ``MLXModelConfig`` (explicit ``heylook.toml`` entries).
    """
    if not isinstance(config_data, dict):
        return False
    architectures = config_data.get("architectures") or ()
    auto_model = str((config_data.get("auto_map") or {}).get("AutoModel", ""))
    return "D1Model" in architectures or auto_model.endswith("D1Model")
