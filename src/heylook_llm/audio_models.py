"""Audio model recognition, voice discovery, and semantic metadata. No MLX imports.

Mirrors ``embedding_models.py``: positive architecture recognition from the
checkpoint's own files, shared across model discovery (ModelImporter),
ModelConfig._resolve_kind, capabilities.derived_model_facts, providers/contract,
and the audio routes so no two surfaces can disagree.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from .schema.audio import stt_limits, tts_limits

# Supported mlx-audio checkpoint families (positive knowledge only).
PARAKEET_STT_MODEL_TYPES = frozenset({"parakeet", "parakeet_tdt"})
NEMOTRON_STT_MODEL_TYPES = frozenset({"nemotron_asr", "nemotron_asr_streaming"})
COHERE_ASR_STT_MODEL_TYPES = frozenset({"cohere_asr", "cohere_asr_v2"})
COREAI_STT_ARCHITECTURES = frozenset({
    "parakeet_tdt",
    "parakeet",
    "whisper",
    "cohere_asr_v2",
    "cohere_asr",
})
STT_MODEL_TYPES = (
    PARAKEET_STT_MODEL_TYPES | NEMOTRON_STT_MODEL_TYPES | COHERE_ASR_STT_MODEL_TYPES
)
TTS_MODEL_TYPES = frozenset({"qwen3_tts"})


def is_coreai_audio(info: Optional[dict[str, Any]]) -> bool:
    """True when ``audio_info`` describes a CoreAI ANE speech bundle."""
    return bool(info and str(info.get("architecture") or "").startswith("coreai_"))

# Special voice aliases that resolve to the model's default voice rather than
# failing as an unknown speaker name.
DEFAULT_VOICE_ALIASES = frozenset({"", "default"})

# Strict character-voice slug pattern for server-side named voices.
VOICE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")

# Default PCM streaming chunk cadence for Qwen3-TTS (12.5 Hz codec frames:
# 0.16 s = 2 codec frames = 160 ms chunks; verified live artifact-free).
DEFAULT_TTS_STREAMING_INTERVAL_S = 0.16


def validate_voice_name(name: str) -> str:
    """Validate and normalize a server-side named voice slug.

    Rejects blank names, path separators, ``..`` traversal, and control chars.
    """
    clean = (name or "").strip()
    if not clean or ".." in clean or not VOICE_NAME_RE.match(clean):
        raise ValueError(
            f"Invalid voice name {name!r}: must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{{0,63}}$ "
            "and must not contain '..'"
        )
    return clean


def audio_runtime_available() -> bool:
    """True on macOS when ``mlx-audio`` is importable."""
    if sys.platform != "darwin":
        return False
    return importlib.util.find_spec("mlx_audio") is not None


def _read_json(path: Path) -> dict:
    try:
        st = path.stat()
        return _read_json_cached(str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return {}


@lru_cache(maxsize=256)
def _read_json_cached(path: str, mtime_ns: int, size: int) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _is_nemotron_asr_config(cfg: dict) -> bool:
    """Recognize Nemotron 3.5 streaming ASR checkpoints."""
    if not cfg:
        return False
    mtype = str(cfg.get("model_type") or "").lower()
    return mtype in NEMOTRON_STT_MODEL_TYPES


def _is_cohere_asr_config(cfg: dict) -> bool:
    """Recognize Cohere Transcribe (``cohere_asr`` / ``cohere_asr_v2``) STT checkpoints."""
    if not cfg:
        return False
    mtype = str(cfg.get("model_type") or "").lower()
    return mtype in COHERE_ASR_STT_MODEL_TYPES


def _is_parakeet_config(cfg: dict) -> bool:
    """Recognize Parakeet STT checkpoints with or without ``model_type``.

    NeMo-converted Parakeet config.json files (e.g. parakeet-tdt-0.6b-v3) often
    omit ``model_type`` and carry ``preprocessor`` + ``encoder`` + ``decoding``
    (with ``decoding.model_type`` in {tdt, rnnt, ctc}).
    """
    if not cfg or _is_nemotron_asr_config(cfg) or _is_cohere_asr_config(cfg):
        return False
    mtype = str(cfg.get("model_type") or "").lower()
    if mtype in PARAKEET_STT_MODEL_TYPES:
        return True
    target = str(cfg.get("target") or "").lower()
    if "encdecrnnt" in target or "parakeet" in target:
        return True
    decoding = cfg.get("decoding")
    if (
        isinstance(cfg.get("preprocessor"), dict)
        and isinstance(cfg.get("encoder"), dict)
        and isinstance(decoding, dict)
        and str(decoding.get("model_type") or "").lower() in {"tdt", "rnnt", "ctc"}
    ):
        return True
    return False


def _is_qwen3_tts_config(cfg: dict) -> bool:
    if not cfg:
        return False
    mtype = str(cfg.get("model_type") or "").lower()
    return mtype in TTS_MODEL_TYPES


def _coreai_speech_metadata(root: Path) -> Optional[tuple[dict[str, Any], str]]:
    """Recognize Apple CoreAI / CoreML ANE speech_recognizer bundles.

    Checks ``metadata.json`` (``kind == "speech_recognizer"``) and confirms at
    least one ``*.aimodel`` or ``*.mlmodelc`` entry sits directly in ``root``
    so arbitrary JSON files are never misclassified.
    """
    meta = _read_json(root / "metadata.json")
    if not meta:
        return None
    if str(meta.get("kind") or "").lower() != "speech_recognizer":
        return None
    try:
        has_compiled = any(
            entry.name.endswith((".aimodel", ".mlmodelc")) for entry in root.iterdir()
        )
    except OSError:
        return None
    if not has_compiled:
        return None
    nested_cfg = meta.get("config") if isinstance(meta.get("config"), dict) else {}
    arch = str(meta.get("architecture") or nested_cfg.get("architecture") or "").lower()
    if arch in {"parakeet_tdt", "parakeet"}:
        coreai_arch = "coreai_parakeet"
    elif arch == "whisper":
        coreai_arch = "coreai_whisper"
    elif arch:
        coreai_arch = f"coreai_{arch}"
    else:
        coreai_arch = "coreai_speech"
    return meta, coreai_arch


def discover_named_voices(model_dir: Path) -> dict[str, dict[str, Any]]:
    """Discover server-side named voices stored under ``<model_dir>/voices/``.

    Each ``<name>.wav`` (case-insensitive stem) defines a server-side voice; an
    optional sibling ``<name>.txt`` supplies its ICL ``ref_text`` transcript.
    """
    voices_dir = model_dir / "voices"
    if not voices_dir.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    try:
        entries = sorted(voices_dir.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return {}
    for entry in entries:
        if not entry.is_file() or entry.suffix.lower() != ".wav":
            continue
        name = entry.stem.strip()
        if not name:
            continue
        txt_path = entry.with_suffix(".txt")
        ref_text = None
        if txt_path.is_file():
            try:
                content = txt_path.read_text(encoding="utf-8").strip()
                if content:
                    ref_text = content
            except OSError:
                ref_text = None
        out[name] = {
            "ref_audio_path": str(entry),
            "ref_text": ref_text,
        }
    return out


def _qwen3_builtin_speakers(cfg: dict) -> list[str]:
    talker = cfg.get("talker_config")
    if isinstance(talker, dict) and isinstance(talker.get("spk_id"), dict):
        return sorted(str(k) for k in talker["spk_id"].keys())
    return []


def audio_info(provider: str, config: dict) -> Optional[dict[str, Any]]:
    """Return public ``engine.audio`` metadata for an STT or TTS checkpoint, or None.

    Never returns absolute filesystem paths (``/v1/models`` is read by LAN clients).
    """
    if provider != "mlx":
        return None
    raw_path = config.get("model_path")
    if not raw_path:
        return None
    root = Path(str(raw_path)).expanduser()
    coreai = _coreai_speech_metadata(root)
    if coreai is not None:
        _meta, coreai_arch = coreai
        return {
            "kind": "stt",
            "architecture": coreai_arch,
            "compute": "ane",
            "sample_rate": 16000,
            "channels": 1,
            "supported_formats": ["wav"],
            "supports_streaming_pcm": False,
            "supports_ref_audio": False,
            "supports_instruct": False,
            "voices": [],
            "limits": stt_limits(),
            "provenance": "model_files_and_architecture_contract",
        }
    cfg = _read_json(root / "config.json")
    if not cfg:
        return None

    if _is_nemotron_asr_config(cfg) or _is_cohere_asr_config(cfg) or _is_parakeet_config(cfg):
        if _is_nemotron_asr_config(cfg):
            arch = "nemotron_asr"
        elif _is_cohere_asr_config(cfg):
            arch = str(cfg.get("model_type") or "cohere_asr_v2").lower()
        else:
            arch = "parakeet"
        pre = cfg.get("preprocessor") if isinstance(cfg.get("preprocessor"), dict) else {}
        proc_cfg = _read_json(root / "processor_config.json") if not pre else {}
        fe = (
            proc_cfg.get("feature_extractor")
            if isinstance(proc_cfg.get("feature_extractor"), dict)
            else {}
        )
        sample_rate = int(
            pre.get("sample_rate")
            or fe.get("sampling_rate")
            or cfg.get("sample_rate")
            or 16000
        )
        return {
            "kind": "stt",
            "architecture": arch,
            "sample_rate": sample_rate,
            "channels": 1,
            "supported_formats": ["wav"],
            "supports_streaming_pcm": False,
            "supports_ref_audio": False,
            "supports_instruct": False,
            "voices": [],
            "limits": stt_limits(),
            "provenance": "model_files_and_architecture_contract",
        }

    if _is_qwen3_tts_config(cfg):
        tts_model_type = str(cfg.get("tts_model_type") or "base").lower()
        tts_model_size = str(cfg.get("tts_model_size") or "").lower()
        sample_rate = int(cfg.get("sample_rate") or 24000)
        builtin_speakers = _qwen3_builtin_speakers(cfg)
        file_voices = discover_named_voices(root)
        # Preserve deterministic voice list: server-side named voices + built-in speakers.
        seen: set[str] = set()
        voices: list[str] = []
        for v in [*file_voices.keys(), *builtin_speakers]:
            key = v.lower()
            if key not in seen:
                seen.add(key)
                voices.append(v)
        supports_ref_audio = tts_model_type == "base"
        # Matches mlx_audio qwen3_tts: VoiceDesign and >=1.7B CustomVoice
        # honour `instruct`; Base and 0.6B checkpoints do not.
        supports_instruct = (
            tts_model_type == "voice_design"
            or (tts_model_type == "custom_voice" and tts_model_size != "0b6")
        )
        return {
            "kind": "tts",
            "architecture": "qwen3_tts",
            "tts_model_type": tts_model_type,
            "sample_rate": sample_rate,
            "channels": 1,
            "supported_formats": ["pcm", "wav"],
            "supports_streaming_pcm": True,
            "supports_ref_audio": supports_ref_audio,
            "supports_instruct": supports_instruct,
            "voices": voices,
            "limits": tts_limits(),
            "provenance": "model_files_and_architecture_contract",
        }

    return None


def audio_capabilities(info: dict[str, Any]) -> list[str]:
    """Derived ``/v1/models`` capability tags for an audio model (never includes ``chat``)."""
    kind = info.get("kind")
    if kind == "stt":
        return ["stt"]
    if kind == "tts":
        caps = ["tts"]
        if info.get("supports_streaming_pcm"):
            caps.append("tts_streaming")
        if info.get("supports_ref_audio"):
            caps.append("voice_cloning")
        if info.get("supports_instruct"):
            caps.append("tts_instruct")
        return caps
    return []


def resolve_tts_voice(
    model_dir: Path,
    info: dict[str, Any],
    requested_voice: Optional[str],
    *,
    has_ref_audio: bool,
) -> dict[str, Any]:
    """Resolve a requested voice against server-side named voices and built-in speakers.

    Rules:
    - ``voice in (None, "", "default")`` resolves to the model default:
      1. If caller supplied explicit ``ref_audio``: leave speaker unset so cloning runs.
      2. Else if ``<model_dir>/voices/default.wav`` exists: use that server-side reference.
      3. Else if the checkpoint has built-in speakers (CustomVoice): use the first speaker.
      4. Else (unconditioned Base): return ``speaker=None, ref_audio_path=None``.
    - Any explicit non-default voice name must match either a server-side
      ``<model_dir>/voices/<name>.wav`` or a checkpoint built-in speaker
      (case-insensitive); otherwise raises ``ValueError`` (mapped to HTTP 422).
    """
    file_voices = discover_named_voices(model_dir)
    file_voices_ci = {k.lower(): (k, v) for k, v in file_voices.items()}
    cfg = _read_json(model_dir / "config.json")
    builtin_speakers = _qwen3_builtin_speakers(cfg)
    builtin_ci = {s.lower(): s for s in builtin_speakers}

    norm = "" if requested_voice is None else requested_voice.strip()
    if norm.lower() in DEFAULT_VOICE_ALIASES:
        if has_ref_audio:
            return {"mode": "ref_audio", "speaker": None, "ref_audio_path": None, "ref_text": None}
        if "default" in file_voices_ci:
            _, entry = file_voices_ci["default"]
            return {
                "mode": "server_voice",
                "speaker": None,
                "ref_audio_path": entry["ref_audio_path"],
                "ref_text": entry["ref_text"],
            }
        if builtin_speakers:
            return {
                "mode": "builtin_speaker",
                "speaker": builtin_speakers[0],
                "ref_audio_path": None,
                "ref_text": None,
            }
        return {"mode": "unconditioned", "speaker": None, "ref_audio_path": None, "ref_text": None}

    key = norm.lower()
    if key in file_voices_ci:
        _, entry = file_voices_ci[key]
        return {
            "mode": "server_voice",
            "speaker": None,
            "ref_audio_path": entry["ref_audio_path"],
            "ref_text": entry["ref_text"],
        }
    if key in builtin_ci:
        return {
            "mode": "builtin_speaker",
            "speaker": builtin_ci[key],
            "ref_audio_path": None,
            "ref_text": None,
        }

    offered = info.get("voices") or []
    hint = f"Available voices: {offered}" if offered else "Use voice='default' or supply ref_audio"
    raise ValueError(f"Unknown voice {requested_voice!r}. {hint}")
