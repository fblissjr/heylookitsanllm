"""Embedding recognition and semantic metadata. No MLX imports.

Architecture support is deliberately positive knowledge. Extend this table only
with an upstream-supported architecture and its reference fixtures.
"""
import json
from functools import lru_cache
from pathlib import Path

from .schema.embeddings import (
    GEMMA2_VISION_TOKENS,
    MAX_AUDIO_WINDOW_SECONDS,
    MAX_AUDIO_WINDOWS,
    MAX_VIDEO_WINDOWS,
    request_limits,
)

EMBEDDING_GEMMA2 = {"mlx": "embedding_gemma2", "gguf": "gemma-embedding2"}
# Published Matryoshka training contract, not inferred from the hidden width.
GEMMA2_DIMENSIONS = (128, 256, 512, 768)
GEMMA2_CONTEXT = 8192
# Fallback ANE text context when compiled metadata.json is absent; compiled
# Multi-Function EmbeddingGemma2TextANE.mlmodelc derives buckets (e.g. seq_128..seq_2048) dynamically.
ANE_GEMMA2_CONTEXT = 1024

_ANE_TEXT_SENTINELS = (
    "coreml/EmbeddingGemma2TextANE.mlmodelc/coremldata.bin",
    "ane/EmbeddingGemma2TextANE.mlmodelc/coremldata.bin",
    "EmbeddingGemma2TextANE.mlmodelc/coremldata.bin",
    "coreml/EmbeddingGemma2TextANE.mlpackage/Manifest.json",
    "ane/EmbeddingGemma2TextANE.mlpackage/Manifest.json",
    "EmbeddingGemma2TextANE.mlpackage/Manifest.json",
)
_ANE_VISION_SENTINELS = (
    "coreml/EmbeddingGemma2VisionANE.mlmodelc/coremldata.bin",
    "ane/EmbeddingGemma2VisionANE.mlmodelc/coremldata.bin",
    "EmbeddingGemma2VisionANE.mlmodelc/coremldata.bin",
    "coreml/EmbeddingGemma2VisionANE.mlpackage/Manifest.json",
    "ane/EmbeddingGemma2VisionANE.mlpackage/Manifest.json",
    "EmbeddingGemma2VisionANE.mlpackage/Manifest.json",
)
_ANE_AUDIO_SENTINELS = (
    "coreml/EmbeddingGemma2AudioANE.mlmodelc/coremldata.bin",
    "ane/EmbeddingGemma2AudioANE.mlmodelc/coremldata.bin",
    "EmbeddingGemma2AudioANE.mlmodelc/coremldata.bin",
    "coreml/EmbeddingGemma2AudioANE.mlpackage/Manifest.json",
    "ane/EmbeddingGemma2AudioANE.mlpackage/Manifest.json",
    "EmbeddingGemma2AudioANE.mlpackage/Manifest.json",
)
_ANE_TOKEN_TABLES = (
    "coreml/embed_tokens_fp16.bin",
    "ane/embed_tokens_fp16.bin",
    "embed_tokens_fp16.bin",
)


def _has_any_file(root: Path, rels: tuple[str, ...]) -> bool:
    return any((root / rel).is_file() for rel in rels)


def _has_root_safetensors(root: Path) -> bool:
    try:
        return any(root.glob("*.safetensors"))
    except OSError:
        return False


def _has_ane_text_assets(root: Path) -> bool:
    return (
        _has_any_file(root, _ANE_TEXT_SENTINELS)
        and _has_any_file(root, _ANE_TOKEN_TABLES)
        and ((root / "tokenizer.json").is_file() or (root / "tokenizer" / "tokenizer.json").is_file())
    )


def _entry_input_schemas(entry: dict) -> list[list]:
    """Return inputSchema lists from a CoreML metadata entry (Multi-Function or single)."""
    schemas: list[list] = []
    fns = entry.get("functions")
    if isinstance(fns, list) and fns:
        for fn in fns:
            if isinstance(fn, dict) and isinstance(fn.get("inputSchema"), list):
                schemas.append(fn["inputSchema"])
    if not schemas and isinstance(entry.get("inputSchema"), list):
        schemas.append(entry["inputSchema"])
    return schemas


def _ane_text_max_tokens(root: Path) -> int:
    """Derive the max sequence length of ``EmbeddingGemma2TextANE`` from its compiled ``metadata.json``.

    Compiled CoreML text towers can be exported as a single fixed shape
    (e.g. ``[1, 512, 513]``), enumerated shapes, or a Multi-Function MLProgram
    (``functions: [{name: "seq_128", inputSchema: ...}, ...]``).
    Falls back to ``ANE_GEMMA2_CONTEXT`` when ``metadata.json`` is absent.
    """
    for rel in _ANE_TEXT_SENTINELS:
        sentinel = root / rel
        if not sentinel.is_file():
            continue
        meta_path = sentinel.parent / "metadata.json"
        if not meta_path.is_file():
            continue
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        entries = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
        lengths: list[int] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for schema in _entry_input_schemas(entry):
                for inp in schema:
                    if not isinstance(inp, dict) or inp.get("name") != "packed_input":
                        continue
                    found_enum = False
                    enum_str = inp.get("enumeratedShapes")
                    if isinstance(enum_str, str):
                        try:
                            shapes = json.loads(enum_str)
                            if isinstance(shapes, list):
                                for s in shapes:
                                    if isinstance(s, list) and len(s) >= 2 and isinstance(s[1], int) and s[1] > 0:
                                        lengths.append(s[1])
                                        found_enum = True
                        except ValueError:
                            pass
                    if not found_enum:
                        shape_str = inp.get("shape")
                        if isinstance(shape_str, str):
                            try:
                                shape = json.loads(shape_str)
                                if isinstance(shape, list) and len(shape) >= 2 and isinstance(shape[1], int) and shape[1] > 0:
                                    lengths.append(shape[1])
                            except ValueError:
                                pass
        if lengths:
            return max(lengths)
    return ANE_GEMMA2_CONTEXT


def _ane_vision_token_buckets(root: Path) -> list[int]:
    """Derive canonical EmbeddingGemma 2 vision_tokens tiers from EmbeddingGemma2VisionANE metadata."""
    for rel in _ANE_VISION_SENTINELS:
        sentinel = root / rel
        if not sentinel.is_file():
            continue
        meta_path = sentinel.parent / "metadata.json"
        if not meta_path.is_file():
            return [140, 280]
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return [140, 280]
        entries = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
        shapes: list[tuple[int, int]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for schema in _entry_input_schemas(entry):
                for inp in schema:
                    if not isinstance(inp, dict) or inp.get("name") != "pixels":
                        continue
                    found_enum = False
                    enum_str = inp.get("enumeratedShapes")
                    if isinstance(enum_str, str):
                        try:
                            parsed = json.loads(enum_str)
                            if isinstance(parsed, list):
                                for s in parsed:
                                    if isinstance(s, list) and len(s) >= 4 and isinstance(s[2], int) and isinstance(s[3], int):
                                        shapes.append((s[2], s[3]))
                                        found_enum = True
                        except ValueError:
                            pass
                    if not found_enum:
                        shape_str = inp.get("shape")
                        if isinstance(shape_str, str):
                            try:
                                s = json.loads(shape_str)
                                if isinstance(s, list) and len(s) >= 4 and isinstance(s[2], int) and isinstance(s[3], int):
                                    shapes.append((s[2], s[3]))
                            except ValueError:
                                pass
        tiers: set[int] = set()
        for h, w in shapes:
            toks = (h // 48) * (w // 48)
            for tier in GEMMA2_VISION_TOKENS:
                if tier >= toks:
                    tiers.add(tier)
                    break
        return sorted(tiers) if tiers else [140, 280]
    return []


def is_coreai_embedding_dir(path: Path | str) -> bool:
    """True for a standalone CoreML ANE EmbeddingGemma 2 bundle directory.

    Standalone ANE bundles carry ``config.json`` (``model_type == embedding_gemma2``),
    ``tokenizer.json``, compiled ``EmbeddingGemma2TextANE`` CoreML assets, and
    ``embed_tokens_fp16.bin``, without root ``*.safetensors`` weights so an
    adjacent MLX GPU checkpoint keeps serving on MLX without weight duplication.
    """
    root = Path(path).expanduser()
    if not root.is_dir() or _has_root_safetensors(root):
        return False
    cfg = read_json(root / "config.json")
    if cfg.get("model_type") != EMBEDDING_GEMMA2["mlx"]:
        return False
    return _has_ane_text_assets(root)


def is_coreai_embedding(info: dict | None) -> bool:
    """True when ``embedding_info`` describes a non-evicting CoreAI ANE bundle."""
    return bool(info and info.get("compute") == "ane")


def read_json(path):
    path = Path(path)
    try:
        stat = path.stat()
        return _read_json(str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return {}


@lru_cache(maxsize=256)
def _read_json(path, mtime, size):
    try:
        value = json.loads(Path(path).read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def embedding_info(provider, config):
    if provider not in EMBEDDING_GEMMA2:
        return None
    path = Path(str(config.get("model_path") or "")).expanduser()
    is_ane = False
    max_input_tokens = GEMMA2_CONTEXT
    if provider == "gguf":
        from . import gguf_metadata
        if gguf_metadata.architecture(path) != EMBEDDING_GEMMA2[provider]:
            return None
        root = path.parent
        modalities = gguf_metadata.detect_modalities(path, Path(config["mmproj_path"]) if config.get("mmproj_path") else None)
        modalities = ["image" if m == "vision" else m for m in modalities]
        if "image" in modalities:
            modalities.append("video")
    else:
        root = path
        cfg = read_json(root / "config.json")
        if cfg.get("model_type") != EMBEDDING_GEMMA2.get(provider):
            return None
        has_ane_text = _has_ane_text_assets(root)
        is_ane = has_ane_text and not _has_root_safetensors(root)
        modalities = ["text"]
        if is_ane:
            max_input_tokens = _ane_text_max_tokens(root)
            if cfg.get("vision_config") is not None and _has_any_file(root, _ANE_VISION_SENTINELS):
                modalities.extend(("image", "video"))
            if cfg.get("audio_config") is not None and _has_any_file(root, _ANE_AUDIO_SENTINELS):
                modalities.append("audio")
        else:
            if cfg.get("vision_config") is not None:
                modalities.extend(("image", "video"))
            if cfg.get("audio_config") is not None:
                modalities.append("audio")
    prompts = read_json(root / "config_sentence_transformers.json").get("prompts", {})
    vision_tokens: list[int] | None = None
    if provider == "mlx" and "image" in modalities:
        vision_tokens = _ane_vision_token_buckets(root) if is_ane else list(GEMMA2_VISION_TOKENS)
    info = {
        "modalities": modalities, "dimensions": list(GEMMA2_DIMENSIONS),
        "native_dimensions": GEMMA2_DIMENSIONS[-1], "max_input_tokens": max_input_tokens,
        "prompts": {k: v for k, v in prompts.items() if isinstance(v, str)},
        "normalization": "l2", "video_audio": "separate_audio_block",
        "video_windows": _video_windows(
            provider, root, modalities, is_ane=is_ane, ane_max_tokens=max_input_tokens
        ),
        "audio_windows": _audio_windows(provider, modalities),
        "vision_tokens": vision_tokens,
        "limits": request_limits(),
        "provenance": "model_files_and_architecture_contract",
    }
    if is_ane:
        info["compute"] = "ane"
    return info


def _audio_windows(provider, modalities):
    """Windowed audio embedding is MLX/CoreAI-only (30s per window, sliding stride)."""
    if provider != "mlx" or "audio" not in modalities:
        return None
    return {
        "max_seconds": MAX_AUDIO_WINDOW_SECONDS,
        "supports_stride": True,
        "max_windows": MAX_AUDIO_WINDOWS,
    }


def _video_windows(provider, root, modalities, *, is_ane: bool = False, ane_max_tokens: int = ANE_GEMMA2_CONTEXT):
    """Windowed video embedding is MLX/CoreAI-only: it steers frame sampling,
    which llama-server does not expose. The longest window is the checkpoint's
    own frame budget at its own rate (processor_config.json video_processor),
    clamped to the compiled text bucket on CoreAI ANE."""
    if provider != "mlx" or "video" not in modalities:
        return None
    video = read_json(root / "processor_config.json").get("video_processor") or {}
    fps, max_frames = video.get("fps"), video.get("max_frames")
    if not fps or not max_frames:
        return None
    effective_frames = max_frames
    if is_ane:
        video_soft_tokens = int(video.get("max_soft_tokens") or 140)
        ane_budget = max(1, (ane_max_tokens - 64) // max(1, video_soft_tokens + 2))
        effective_frames = min(max_frames, ane_budget)
    return {
        "max_seconds": effective_frames / fps,
        "sampling": ["fps", "content"],
        "default_sampling": "fps",
        "supports_stride": True,
        "max_windows": MAX_VIDEO_WINDOWS,
    }


def gguf_embedding_profile(config):
    """One non-causal batch must accommodate the whole expanded input."""
    context = config.get("ctx_size") or GEMMA2_CONTEXT
    if context > GEMMA2_CONTEXT:
        raise ValueError(f"EmbeddingGemma 2 context cannot exceed {GEMMA2_CONTEXT}")
    batch = config.get("n_batch") or context
    ubatch = config.get("n_ubatch") or context
    if not context <= ubatch <= batch:
        raise ValueError("Embeddings require ctx_size <= n_ubatch <= n_batch")
    if config.get("draft_model_path") or config.get("spec_type") or config.get("extra_args"):
        raise ValueError("Embedding models do not accept drafting or extra_args")
    return {"ctx_size": context, "n_batch": batch, "n_ubatch": ubatch}
