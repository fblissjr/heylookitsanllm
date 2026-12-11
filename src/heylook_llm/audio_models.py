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


def qwen3_builtin_speakers(model_dir: Path) -> list[str]:
    """Return sorted built-in speaker names declared in ``<model_dir>/config.json``."""
    return _qwen3_builtin_speakers(_read_json(model_dir / "config.json"))


def _read_safetensors_header(path: Path) -> Optional[dict[str, Any]]:
    """Read and parse only the 8-byte + JSON safetensors header without loading weights."""
    try:
        with path.open("rb") as f:
            head = f.read(8)
            if len(head) < 8:
                return None
            header_len = int.from_bytes(head, "little", signed=False)
            if header_len <= 0 or header_len > 32 * 1024 * 1024:
                return None
            meta = json.loads(f.read(header_len).decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
        return None
    return meta if isinstance(meta, dict) else None


def _safetensors_has_prefix(path: Path, prefix: str) -> bool:
    """Inspect only the 8-byte + JSON safetensors header for keys matching ``prefix``."""
    meta = _read_safetensors_header(path)
    return meta is not None and any(
        isinstance(k, str) and k.startswith(prefix) for k in meta.keys()
    )


def _donor_speaker_encoder_shards(
    donor_dir: Path,
    donor_cfg: dict,
    *,
    required_enc_dim: int,
) -> Optional[tuple[list[str], dict[str, Any]]]:
    """Locate safetensors shard(s) holding ``speaker_encoder.*`` in ``donor_dir``."""
    spk_cfg = donor_cfg.get("speaker_encoder_config")
    if not isinstance(spk_cfg, dict):
        return None
    enc_dim = int(spk_cfg.get("enc_dim") or 0)
    if required_enc_dim > 0 and enc_dim != required_enc_dim:
        return None

    index_data = _read_json(donor_dir / "model.safetensors.index.json")
    weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
    if isinstance(weight_map, dict):
        shards = sorted({
            str(shard_name)
            for key, shard_name in weight_map.items()
            if str(key).startswith("speaker_encoder.") and shard_name
        })
        if shards and all((donor_dir / s).is_file() for s in shards):
            return [str(donor_dir / s) for s in shards], spk_cfg

    single = donor_dir / "model.safetensors"
    if single.is_file() and _safetensors_has_prefix(single, "speaker_encoder."):
        return [str(single)], spk_cfg
    return None


def resolve_qwen3_speaker_encoder_source(
    model_dir: Path,
    cfg: Optional[dict] = None,
) -> Optional[dict[str, Any]]:
    """Resolve ``speaker_encoder`` weights for a Qwen3-TTS checkpoint (no MLX imports).

    Checks in deterministic order:
    1. ``bundled``: ``speaker_encoder_config`` and ``speaker_encoder.*`` weights in ``model_dir``.
    2. ``sidecar``: ``<model_dir>/speaker_encoder/model.safetensors`` (+ optional ``config.json``).
    3. ``sibling_base``: a sibling Qwen3-TTS ``base`` checkpoint in ``model_dir.parent`` whose
       ``speaker_encoder_config.enc_dim`` matches ``talker_config.hidden_size``.
    """
    eff_cfg = cfg if isinstance(cfg, dict) else _read_json(model_dir / "config.json")
    if not _is_qwen3_tts_config(eff_cfg):
        return None

    talker_cfg = eff_cfg.get("talker_config") if isinstance(eff_cfg.get("talker_config"), dict) else {}
    required_dim = int(talker_cfg.get("hidden_size") or 0)

    bundled = _donor_speaker_encoder_shards(model_dir, eff_cfg, required_enc_dim=required_dim)
    if bundled is not None:
        shards, spk_cfg = bundled
        return {
            "source": "bundled",
            "shard_paths": shards,
            "speaker_encoder_config": spk_cfg,
        }

    sidecar_weights = model_dir / "speaker_encoder" / "model.safetensors"
    has_sidecar = sidecar_weights.is_file() and _safetensors_has_prefix(
        sidecar_weights, "speaker_encoder."
    )
    if has_sidecar:
        sc_cfg = _read_json(model_dir / "speaker_encoder" / "config.json")
        if not sc_cfg:
            sc_cfg = {
                "enc_dim": required_dim or 2048,
                "sample_rate": int(eff_cfg.get("sample_rate") or 24000),
            }
        sc_dim = int(sc_cfg.get("enc_dim") or 0)
        if required_dim <= 0 or sc_dim == required_dim:
            return {
                "source": "sidecar",
                "shard_paths": [str(sidecar_weights)],
                "speaker_encoder_config": sc_cfg,
            }

    parent = model_dir.parent
    try:
        siblings = sorted(parent.iterdir(), key=lambda p: p.name.lower()) if parent.is_dir() else []
    except OSError:
        siblings = []
    try:
        resolved_self = model_dir.resolve()
    except OSError:
        resolved_self = model_dir

    for sib in siblings:
        if not sib.is_dir():
            continue
        try:
            if sib.resolve() == resolved_self:
                continue
        except OSError:
            if sib == model_dir:
                continue
        sib_cfg = _read_json(sib / "config.json")
        if not _is_qwen3_tts_config(sib_cfg):
            continue
        if str(sib_cfg.get("tts_model_type") or "").lower() != "base":
            continue
        donor = _donor_speaker_encoder_shards(sib, sib_cfg, required_enc_dim=required_dim)
        if donor is not None:
            shards, spk_cfg = donor
            return {
                "source": "sibling_base",
                "shard_paths": shards,
                "speaker_encoder_config": spk_cfg,
            }

    return None


def _inspect_prosody_pack_dir(
    pack_dir: Path,
    *,
    required_hidden_size: int,
    num_hidden_layers: int,
) -> Optional[tuple[str, dict[str, Any], list[str]]]:
    """Validate a ``prosody_axes/`` directory via safetensors header inspection (no MLX)."""
    weights_path = pack_dir / "model.safetensors"
    if not weights_path.is_file():
        return None
    header = _read_safetensors_header(weights_path)
    if header is None:
        return None
    required_keys = ("unit_vectors", "layer_scales", "layer_median_norms", "layer_indices")
    if not all(isinstance(header.get(k), dict) for k in required_keys):
        return None

    uv_shape = header["unit_vectors"].get("shape")
    ls_shape = header["layer_scales"].get("shape")
    mn_shape = header["layer_median_norms"].get("shape")
    li_shape = header["layer_indices"].get("shape")
    if (
        not isinstance(uv_shape, list)
        or len(uv_shape) != 3
        or not isinstance(ls_shape, list)
        or len(ls_shape) != 2
        or not isinstance(mn_shape, list)
        or len(mn_shape) != 1
        or not isinstance(li_shape, list)
        or len(li_shape) != 1
    ):
        return None

    k_axes, n_layers, dim = int(uv_shape[0]), int(uv_shape[1]), int(uv_shape[2])
    if k_axes <= 0 or n_layers <= 0 or dim <= 0:
        return None
    if required_hidden_size > 0 and dim != required_hidden_size:
        return None
    if num_hidden_layers > 0 and n_layers > num_hidden_layers:
        return None
    if (
        int(ls_shape[0]) != k_axes
        or int(ls_shape[1]) != n_layers
        or int(mn_shape[0]) != n_layers
        or int(li_shape[0]) != n_layers
    ):
        return None

    pack_cfg = _read_json(pack_dir / "config.json")
    raw_axes = pack_cfg.get("axes")
    axes: list[str] = []
    if isinstance(raw_axes, list):
        axes = [str(a).strip() for a in raw_axes if str(a).strip()]
    if not axes:
        st_meta = header.get("__metadata__")
        if isinstance(st_meta, dict) and isinstance(st_meta.get("axes"), str):
            axes = [a.strip() for a in st_meta["axes"].split(",") if a.strip()]
    if len(axes) != k_axes:
        return None
    if num_hidden_layers > 0 and isinstance(pack_cfg.get("steer_layers"), list):
        try:
            max_li = max(int(x) for x in pack_cfg["steer_layers"])
        except (TypeError, ValueError):
            return None
        if max_li >= num_hidden_layers:
            return None
    return str(weights_path), pack_cfg, axes


def resolve_qwen3_prosody_axes_source(
    model_dir: Path,
    cfg: Optional[dict] = None,
) -> Optional[dict[str, Any]]:
    """Resolve an ``L8..L20`` prosody steering pack for a Qwen3-TTS checkpoint (no MLX).

    Checks in deterministic order:
    1. ``sidecar``: ``<model_dir>/prosody_axes/model.safetensors`` (+ optional ``config.json``).
    2. ``sibling``: ``<sibling_qwen3_tts>/prosody_axes/model.safetensors`` matching
       ``talker_config.hidden_size`` and layer count.
    """
    eff_cfg = cfg if isinstance(cfg, dict) else _read_json(model_dir / "config.json")
    if not _is_qwen3_tts_config(eff_cfg):
        return None

    talker_cfg = eff_cfg.get("talker_config") if isinstance(eff_cfg.get("talker_config"), dict) else {}
    required_dim = int(talker_cfg.get("hidden_size") or 0)
    num_layers = int(talker_cfg.get("num_hidden_layers") or 0)

    local_pack = _inspect_prosody_pack_dir(
        model_dir / "prosody_axes",
        required_hidden_size=required_dim,
        num_hidden_layers=num_layers,
    )
    if local_pack is not None:
        wpath, pcfg, axes = local_pack
        return {
            "source": "sidecar",
            "weights_path": wpath,
            "config": pcfg,
            "axes": axes,
        }

    parent = model_dir.parent
    try:
        siblings = sorted(parent.iterdir(), key=lambda p: p.name.lower()) if parent.is_dir() else []
    except OSError:
        siblings = []
    try:
        resolved_self = model_dir.resolve()
    except OSError:
        resolved_self = model_dir

    for sib in siblings:
        if not sib.is_dir():
            continue
        try:
            if sib.resolve() == resolved_self:
                continue
        except OSError:
            continue
        sib_cfg = _read_json(sib / "config.json")
        if not _is_qwen3_tts_config(sib_cfg):
            continue
        sib_pack = _inspect_prosody_pack_dir(
            sib / "prosody_axes",
            required_hidden_size=required_dim,
            num_hidden_layers=num_layers,
        )
        if sib_pack is not None:
            wpath, pcfg, axes = sib_pack
            return {
                "source": "sibling",
                "weights_path": wpath,
                "config": pcfg,
                "axes": axes,
            }
    return None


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
            "supports_prosody": False,
            "voices": [],
            "prosody_axes": [],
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
            "supports_prosody": False,
            "voices": [],
            "prosody_axes": [],
            "limits": stt_limits(),
            "provenance": "model_files_and_architecture_contract",
        }

    if _is_qwen3_tts_config(cfg):
        tts_model_type = str(cfg.get("tts_model_type") or "base").lower()
        tts_model_size = str(cfg.get("tts_model_size") or "").lower()
        sample_rate = int(cfg.get("sample_rate") or 24000)
        builtin_speakers = _qwen3_builtin_speakers(cfg)
        file_voices = discover_named_voices(root)
        registered_voices = list(file_voices.keys())
        # Preserve deterministic voice list: built-in speakers first (so
        # voices[0] stays the checkpoint's default built-in speaker), followed
        # by server-side named voices.
        seen: set[str] = set()
        voices: list[str] = []
        for v in [*builtin_speakers, *registered_voices]:
            key = v.lower()
            if key not in seen:
                seen.add(key)
                voices.append(v)
        spk_donor = (
            resolve_qwen3_speaker_encoder_source(root, cfg)
            if tts_model_type == "custom_voice"
            else None
        )
        supports_ref_audio = tts_model_type == "base" or spk_donor is not None
        # Matches mlx_audio qwen3_tts: VoiceDesign and >=1.7B CustomVoice
        # honour `instruct`; Base and 0.6B checkpoints do not.
        supports_instruct = (
            tts_model_type == "voice_design"
            or (tts_model_type == "custom_voice" and tts_model_size != "0b6")
        )
        prosody_pack = (
            resolve_qwen3_prosody_axes_source(root, cfg)
            if tts_model_type in ("custom_voice", "voice_design")
            else None
        )
        supports_prosody = prosody_pack is not None
        out_info: dict[str, Any] = {
            "kind": "tts",
            "architecture": "qwen3_tts",
            "tts_model_type": tts_model_type,
            "sample_rate": sample_rate,
            "channels": 1,
            "supported_formats": ["pcm", "wav"],
            "supports_streaming_pcm": True,
            "supports_ref_audio": supports_ref_audio,
            "supports_instruct": supports_instruct,
            "supports_prosody": supports_prosody,
            "voices": voices,
            "builtin_voices": builtin_speakers,
            "registered_voices": registered_voices,
            "prosody_axes": list(prosody_pack["axes"]) if prosody_pack is not None else [],
            "limits": tts_limits(),
            "provenance": "model_files_and_architecture_contract",
        }
        if spk_donor is not None:
            out_info["speaker_encoder_source"] = spk_donor["source"]
        if prosody_pack is not None:
            out_info["prosody_source"] = prosody_pack["source"]
        return out_info

    return None


def apply_observed_audio_caps(
    info: dict[str, Any],
    observed: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Overlay observed worker runtime-binding capabilities onto static ``audio_info``."""
    if not isinstance(observed, dict) or info.get("kind") != "tts":
        return info
    updated = dict(info)
    if "supports_ref_audio" in observed:
        updated["supports_ref_audio"] = bool(observed["supports_ref_audio"])
    if "supports_prosody" in observed:
        supports_prosody = bool(observed["supports_prosody"])
        updated["supports_prosody"] = supports_prosody
        if not supports_prosody:
            updated["prosody_axes"] = []
        elif "prosody_axes" in observed:
            updated["prosody_axes"] = list(observed.get("prosody_axes") or [])
    elif "prosody_axes" in observed:
        updated["prosody_axes"] = list(observed.get("prosody_axes") or [])
    return updated


def effective_audio_info(
    provider: str,
    cfg: dict[str, Any],
    *,
    model_id: str = "",
    router: Any = None,
) -> Optional[dict[str, Any]]:
    """Static ``audio_info`` overlaid with live worker binding state when loaded."""
    info = audio_info(provider, cfg)
    if info is None or not model_id or router is None:
        return info
    audio_router = getattr(router, "audio_router", None)
    getter = getattr(audio_router, "get_observed_audio_caps", None)
    if not callable(getter):
        return info
    observed = getter(model_id)
    return apply_observed_audio_caps(info, observed)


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
        if info.get("supports_prosody"):
            caps.append("tts_prosody")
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
