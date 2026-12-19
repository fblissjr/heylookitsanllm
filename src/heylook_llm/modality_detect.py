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


def is_mistral5_params(data: Optional[dict]) -> bool:
    """True for native Mistral 5 (NemoChonk) ``params.json`` manifests."""
    return (
        isinstance(data, dict)
        and bool(data.get("gdp"))
        and bool(data.get("hybrid_layer_pattern"))
        and "dim" in data
        and "n_layers" in data
    )


def normalize_mistral5_params(params: dict) -> dict:
    """Adapt raw Mistral 5 ``params.json`` into HF-shaped config metadata (zero MLX)."""
    wide = (params.get("residual") or {}).get("wide_residual") or {}
    retention = wide.get("retention") or {}
    vision = params.get("vision_encoder") or {}
    model_type = "mistral5" if vision else "mistral5_text"
    text_cfg = {
        "model_type": model_type,
        "hidden_size": params["dim"],
        "intermediate_size": params.get("hidden_dim", params["dim"] * 4),
        "vocab_size": params["vocab_size"],
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params.get("n_kv_heads", 1),
        "head_dim": params["head_dim"],
        "hybrid_layer_pattern": params["hybrid_layer_pattern"],
        "gdp": params["gdp"],
        "dsa": params.get("dsa") or {},
        "moe": params.get("moe") or {},
        "num_residuals": wide.get("num_residuals", 3),
        "max_forget": retention.get("max_forget", 0.1),
        "rms_norm_eps": params.get("norm_eps", 1e-5),
        "squared_relu_tanh_clamp_scale": params.get("squared_relu_tanh_clamp_scale", 16.0),
        "max_position_embeddings": params.get("max_position_embeddings", 1048576),
        "mtp": params.get("mtp"),
    }
    out: dict = {
        "model_type": model_type,
        "text_config": text_cfg,
        "eos_token_id": 2,
    }
    if vision:
        out["vision_config"] = {
            **vision,
            "model_type": "pixtral",
            "head_dim": vision.get(
                "head_dim",
                vision["hidden_size"] // max(1, vision["num_attention_heads"]),
            ),
        }
        out["spatial_merge_size"] = vision.get("spatial_merge_size", 2)
        out["image_token_id"] = vision.get("image_token_id", 10)
    if params.get("quantization"):
        out["source_quantization"] = params["quantization"]
    return out


def read_model_config_json(path: Path) -> Optional[dict]:
    """Parse ``<path>/config.json`` (or raw Mistral ``params.json``); None on missing/invalid."""
    base = Path(path)
    config_path = base / "config.json"
    is_params = False
    try:
        mtime = config_path.stat().st_mtime
    except OSError:
        config_path = base / "params.json"
        is_params = True
        try:
            mtime = config_path.stat().st_mtime
        except OSError:
            return None
    key = str(config_path)
    cached = _CONFIG_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        with open(config_path, encoding="utf-8") as f:
            parsed = json.load(f)
    except Exception:
        parsed = None
    if is_params and is_mistral5_params(parsed):
        parsed = normalize_mistral5_params(parsed)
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


_DIFFUSION_MODEL_TYPES = frozenset({"diffusion_gemma", "diffusion_gemma_text"})


def is_diffusion_checkpoint(config_data: Optional[dict]) -> bool:
    """True for retired text-diffusion MLX checkpoints (e.g. DiffusionGemma)."""
    if not isinstance(config_data, dict):
        return False
    mt = str(config_data.get("model_type") or "").strip().lower()
    if mt in _DIFFUSION_MODEL_TYPES:
        return True
    architectures = config_data.get("architectures") or ()
    return any("diffusion" in str(a).lower() for a in architectures)
