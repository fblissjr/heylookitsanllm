#!/usr/bin/env python3
"""Manage standalone Qwen3-TTS CustomVoice assets:
  1. `--status`: inspect `engine.audio` capabilities, `speaker_encoder` donor/sidecar,
     `prosody_axes` pack, and `builtin_voices` vs `registered_voices` (zero MLX imports).
  2. `--extract-speaker-encoder`: slice only `speaker_encoder.*` tensors (~23 MB, bit-exact)
     from a donor Qwen3-TTS `Base` checkpoint into `<model_dir>/speaker_encoder/` so
     `CustomVoice` remains 100% self-contained even if `Base` is removed (zero MLX imports).
  3. `--sync-voices`: copy server-side `.wav`/`.txt` voices from a donor or sibling Qwen3-TTS
     `voices/` folder into `<model_dir>/voices/`, skipping built-in speaker collisions.
  4. `--build-prosody-pack`: reproducibly extract the speaker-orthogonalized mid-layer
     Talker prosody steering pack (`<model_dir>/prosody_axes/{model.safetensors,config.json}`)
     on Apple Silicon Metal.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import struct
import sys
import tomllib
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from heylook_llm.audio_models import (  # noqa: E402
    audio_capabilities,
    audio_info,
    qwen3_builtin_speakers,
    resolve_qwen3_prosody_axes_source,
    resolve_qwen3_speaker_encoder_source,
)

from heylook_llm.audio_runtime import (  # noqa: E402
    DEFAULT_PROSODY_DECODE_START_GAIN as DEFAULT_DECODE_STEP_START_GAIN,
    DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN as DEFAULT_FRAMES_PER_TEXT_TOKEN,
    DEFAULT_PROSODY_MAX_REL_NORM as DEFAULT_MAX_TOTAL_REL_NORM,
    DEFAULT_PROSODY_STACKED_INSTRUCT_MAX_REL_NORM as DEFAULT_STACKED_INSTRUCT_MAX_REL_NORM,
)

DEFAULT_SINGLE_AXIS_REL_NORM = 0.0235

DEFAULT_PROSODY_PROMPTS: dict[str, str] = {
    "warm": "Speak with a warm, affectionate, welcoming smile in your voice.",
    "whisper": "Speak in a hushed, breathy, intimate conspiratorial whisper.",
    "energetic": "Speak with bright, lively, enthusiastic high energy and excitement.",
    "urgent": "Speak with urgent, brisk, focused alert intensity.",
    "amused": "Speak with lighthearted, playful amusement and a bright, smiling tone.",
    "tender": "Speak in a gentle, soft, comforting, deeply empathetic tone.",
    "sigh": "Speak in a quiet, weary, tired, heavy-hearted low-energy tone.",
    "stern": "Speak in a firm, sharp, commanding, no-nonsense tone.",
}

DEFAULT_CALIB_TEXTS: tuple[str, ...] = (
    "Let me check the map before we walk any further tonight.",
    "I left the keys right beside the coffee cup on the table.",
    "Did you hear that sound coming from behind the wooden door?",
    "Everything is going to work out much better than we expected.",
    "Take one step back and tell me what you actually saw.",
)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def resolve_tts_model_dir(model_or_path: str, *, repo_root: Path = REPO) -> Path:
    """Resolve either an explicit directory path or a served model ID from heylook.toml."""
    candidate = Path(model_or_path).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    from heylook_llm.mlx_overlay import activate_all_overlays
    from heylook_llm.model_registry import discover, merge_discovered

    activate_all_overlays(log=False)
    cfg_name = "heylook.toml"
    cfg_file = repo_root / cfg_name
    if cfg_file.is_file():
        data = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        for entry in merge_discovered(data, discover(data)).get("models", []):
            if entry.get("id") == model_or_path:
                raw_mp = (entry.get("config") or {}).get("model_path")
                if raw_mp:
                    resolved = Path(str(raw_mp)).expanduser()
                    if resolved.is_dir():
                        return resolved.resolve()
    raise FileNotFoundError(
        f"Could not resolve TTS model directory {model_or_path!r} on disk or in {cfg_name}"
    )


def inspect_tts_pack_status(model_dir: Path) -> dict[str, Any]:
    """Return offline status summary for a Qwen3-TTS checkpoint directory (zero MLX)."""
    info = audio_info("mlx", {"model_path": str(model_dir)})
    if info is None or info.get("kind") != "tts":
        raise ValueError(f"{model_dir.name!r} is not a recognized Qwen3-TTS checkpoint")

    spk_sidecar = model_dir / "speaker_encoder" / "model.safetensors"
    prosody_sidecar = model_dir / "prosody_axes" / "model.safetensors"
    return {
        "model_name": model_dir.name,
        "tts_model_type": info.get("tts_model_type"),
        "capabilities": audio_capabilities(info),
        "supports_ref_audio": bool(info.get("supports_ref_audio")),
        "speaker_encoder_source": info.get("speaker_encoder_source"),
        "speaker_encoder_sidecar_bytes": spk_sidecar.stat().st_size if spk_sidecar.is_file() else 0,
        "supports_instruct": bool(info.get("supports_instruct")),
        "supports_prosody": bool(info.get("supports_prosody")),
        "prosody_source": info.get("prosody_source"),
        "prosody_axes": list(info.get("prosody_axes") or []),
        "prosody_sidecar_bytes": prosody_sidecar.stat().st_size if prosody_sidecar.is_file() else 0,
        "builtin_voices": list(info.get("builtin_voices") or []),
        "registered_voices": list(info.get("registered_voices") or []),
    }


def extract_speaker_encoder_sidecar(
    model_dir: Path,
    *,
    donor_dir: Optional[Path] = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Slice bit-exact ``speaker_encoder.*`` tensors into ``<model_dir>/speaker_encoder/`` (zero MLX)."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    required_dim = int((cfg.get("talker_config") or {}).get("hidden_size") or 0)

    sidecar_dir = model_dir / "speaker_encoder"
    sidecar_weights = sidecar_dir / "model.safetensors"
    sidecar_cfg_path = sidecar_dir / "config.json"

    if sidecar_weights.is_file() and not overwrite:
        return {
            "status": "already_present",
            "bytes": sidecar_weights.stat().st_size,
            "enc_dim": required_dim,
        }

    if donor_dir is not None:
        donor = resolve_qwen3_speaker_encoder_source(donor_dir)
    else:
        # Resolve ignoring any existing sidecar when overwrite=True by checking sibling/bundled.
        if sidecar_weights.is_file() and overwrite:
            # Find donor from sibling Base if available, else read existing sidecar.
            donor = None
            for sib in sorted(model_dir.parent.iterdir(), key=lambda p: p.name.lower()):
                if sib.is_dir() and sib.resolve() != model_dir.resolve():
                    sib_donor = resolve_qwen3_speaker_encoder_source(sib)
                    if sib_donor is not None and int(
                        (sib_donor.get("speaker_encoder_config") or {}).get("enc_dim") or 0
                    ) == required_dim:
                        donor = sib_donor
                        break
            if donor is None:
                donor = resolve_qwen3_speaker_encoder_source(model_dir)
        else:
            donor = resolve_qwen3_speaker_encoder_source(model_dir)

    if donor is None:
        raise ValueError(
            f"No dimension-matched speaker_encoder donor found for {model_dir.name!r} (enc_dim={required_dim})"
        )
    spk_cfg = dict(donor.get("speaker_encoder_config") or {})
    donor_dim = int(spk_cfg.get("enc_dim") or 0)
    if required_dim > 0 and donor_dim != required_dim:
        raise ValueError(
            f"Donor speaker_encoder enc_dim={donor_dim} does not match talker hidden_size={required_dim}"
        )

    out_header: dict[str, Any] = {
        "__metadata__": {
            "format": "heylook_qwen3_speaker_encoder_sidecar_v1",
            "donor_source": str(donor["source"]),
        }
    }
    out_payload = bytearray()
    tensor_count = 0

    for shard_path in donor["shard_paths"]:
        with open(shard_path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
            base_offset = 8 + header_len
            has_prefixed = any(k.startswith("speaker_encoder.") for k in header if k != "__metadata__")
            for key in sorted(header.keys()):
                if key == "__metadata__":
                    continue
                if has_prefixed and not key.startswith("speaker_encoder."):
                    continue
                norm_key = key if key.startswith("speaker_encoder.") else f"speaker_encoder.{key}"
                meta = header[key]
                start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                f.seek(base_offset + start)
                raw = f.read(end - start)
                if len(raw) != (end - start):
                    raise IOError(f"Truncated tensor slice {key!r} in donor shard")
                dst_start = len(out_payload)
                out_payload.extend(raw)
                out_header[norm_key] = {
                    "dtype": meta["dtype"],
                    "shape": meta["shape"],
                    "data_offsets": [dst_start, len(out_payload)],
                }
                tensor_count += 1

    if tensor_count == 0:
        raise ValueError("Donor contained zero speaker_encoder.* tensors")

    header_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(out_payload)
    _atomic_write_bytes(sidecar_weights, blob)
    _atomic_write_bytes(sidecar_cfg_path, (json.dumps(spk_cfg, indent=2) + "\n").encode("utf-8"))
    return {
        "status": "extracted",
        "tensors": tensor_count,
        "bytes": len(blob),
        "enc_dim": donor_dim,
        "donor_source": donor["source"],
    }


def sync_named_voices(
    model_dir: Path,
    *,
    donor_dir: Optional[Path] = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Copy named `.wav` (+ optional `.txt`) voices into ``<model_dir>/voices/``."""
    source_voices_dirs: list[Path] = []
    if donor_dir is not None:
        vdir = donor_dir / "voices" if (donor_dir / "voices").is_dir() else donor_dir
        if vdir.is_dir():
            source_voices_dirs.append(vdir)
    else:
        for sib in sorted(model_dir.parent.iterdir(), key=lambda p: p.name.lower()):
            if not sib.is_dir() or sib.resolve() == model_dir.resolve():
                continue
            sib_cfg_path = sib / "config.json"
            if not sib_cfg_path.is_file():
                continue
            try:
                sib_cfg = json.loads(sib_cfg_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if str(sib_cfg.get("model_type") or "").lower() == "qwen3_tts" and (sib / "voices").is_dir():
                source_voices_dirs.append(sib / "voices")

    builtin_ci = {s.lower() for s in qwen3_builtin_speakers(model_dir)}
    dst_voices = model_dir / "voices"
    dst_voices.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    skipped_existing: list[str] = []
    skipped_builtin: list[str] = []

    for src_dir in source_voices_dirs:
        for wav_file in sorted(src_dir.iterdir(), key=lambda p: p.name.lower()):
            if not wav_file.is_file() or wav_file.suffix.lower() != ".wav":
                continue
            stem = wav_file.stem.strip()
            if not stem:
                continue
            if stem.lower() in builtin_ci:
                skipped_builtin.append(stem)
                continue
            dst_wav = dst_voices / f"{stem}.wav"
            if dst_wav.is_file() and not overwrite:
                skipped_existing.append(stem)
                continue
            _atomic_write_bytes(dst_wav, wav_file.read_bytes())
            src_txt = wav_file.with_suffix(".txt")
            dst_txt = dst_voices / f"{stem}.txt"
            if src_txt.is_file():
                _atomic_write_bytes(dst_txt, src_txt.read_bytes())
            elif overwrite and dst_txt.is_file():
                try:
                    dst_txt.unlink()
                except OSError:
                    pass
            copied.append(stem)

    return {
        "copied": copied,
        "skipped_existing": skipped_existing,
        "skipped_builtin": skipped_builtin,
    }


def _default_steer_layers(num_hidden_layers: int) -> list[int]:
    if num_hidden_layers == 28:
        return list(range(8, 21))
    lo = max(2, round(num_hidden_layers * (8.0 / 28.0)))
    hi = min(num_hidden_layers - 3, max(lo + 1, round(num_hidden_layers * (20.0 / 28.0))))
    return list(range(lo, hi + 1))


def build_prosody_axes_pack(
    model_dir: Path,
    *,
    prompts: Optional[dict[str, str]] = None,
    steer_layers: Optional[list[int]] = None,
    single_axis_rel_norm: float = DEFAULT_SINGLE_AXIS_REL_NORM,
    max_total_rel_norm: float = DEFAULT_MAX_TOTAL_REL_NORM,
    stacked_instruct_max_rel_norm: float = DEFAULT_STACKED_INSTRUCT_MAX_REL_NORM,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Extract speaker-orthogonalized mid-layer prosody steering pack on Metal."""
    pack_dir = model_dir / "prosody_axes"
    weights_path = pack_dir / "model.safetensors"
    cfg_path = pack_dir / "config.json"
    if weights_path.is_file() and not overwrite:
        return {"status": "already_present", "bytes": weights_path.stat().st_size}

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tts_type = str(cfg.get("tts_model_type") or "").lower()
    tts_size = str(cfg.get("tts_model_size") or "").lower()
    if tts_type != "custom_voice" or tts_size == "0b6":
        raise ValueError(
            "Prosody axis extraction requires a >=1.7B CustomVoice checkpoint with built-in speakers and instruct support"
        )
    all_speakers = qwen3_builtin_speakers(model_dir)
    if len(all_speakers) < 2:
        raise ValueError(f"Expected >=2 built-in speakers in {model_dir.name!r}, found {all_speakers}")

    talker_cfg = cfg.get("talker_config") or {}
    num_hidden = int(talker_cfg.get("num_hidden_layers") or 28)
    hidden_dim = int(talker_cfg.get("hidden_size") or 2048)
    layers = list(steer_layers) if steer_layers else _default_steer_layers(num_hidden)
    eff_prompts = dict(prompts or DEFAULT_PROSODY_PROMPTS)

    from heylook_llm.mlx_overlay import activate_all_overlays

    activate_all_overlays(log=False)

    import mlx.core as mx
    import numpy as np
    from mlx_audio.tts.utils import load_model as load_tts_model

    cv_model = load_tts_model(str(model_dir))

    class _CaptureLayer:
        def __init__(self, inner: Any, li: int, store: dict[int, Any]) -> None:
            self._inner = inner
            self._li = li
            self._store = store

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __call__(self, x: Any, pos: Any, mask: Any = None, cache: Any = None) -> Any:
            out = self._inner(x, pos, mask, cache)
            self._store[self._li] = out
            return out

    @contextlib.contextmanager
    def _capture_hooks(store: dict[int, Any]):
        t_layers = cv_model.talker.model.layers
        orig = {li: t_layers[li] for li in layers}
        for li in layers:
            t_layers[li] = _CaptureLayer(orig[li], li, store)
        try:
            yield
        finally:
            for li, orig_l in orig.items():
                t_layers[li] = orig_l

    def _build_prefill(text: str, speaker: str, instruct: Optional[str]) -> tuple[Any, int]:
        tcfg = cv_model.config.talker_config
        chat_text = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        input_ids = mx.array(cv_model.tokenizer.encode(chat_text))[None, :]
        text_ids = input_ids[:, 3:-5]
        role_embed = cv_model.talker.text_projection(cv_model.talker.get_text_embeddings()(input_ids[:, :3]))

        special = mx.array([[
            cv_model.config.tts_bos_token_id,
            cv_model.config.tts_eos_token_id,
            cv_model.config.tts_pad_token_id,
        ]])
        tts_bos, tts_eos, tts_pad = mx.split(
            cv_model.talker.text_projection(cv_model.talker.get_text_embeddings()(special)), 3, axis=1
        )
        codec_pad = cv_model.talker.get_input_embeddings()(mx.array([[tcfg.codec_pad_id]]))
        codec_bos = cv_model.talker.get_input_embeddings()(mx.array([[tcfg.codec_bos_id]]))
        codec_suffix = mx.concatenate([codec_pad, codec_bos], axis=1)

        raw_spk = tcfg.spk_id[speaker.lower()]
        spk_id_int = int(raw_spk[0]) if isinstance(raw_spk, (list, tuple)) else int(raw_spk)
        spk_emb = cv_model.talker.get_input_embeddings()(mx.array([[spk_id_int]]))

        lang_id = (tcfg.codec_language_id or {}).get("english")
        if lang_id is None:
            pref = [tcfg.codec_nothink_id, tcfg.codec_think_bos_id, tcfg.codec_think_eos_id]
        else:
            pref = [tcfg.codec_think_id, tcfg.codec_think_bos_id, lang_id, tcfg.codec_think_eos_id]

        codec_embed = mx.concatenate(
            [cv_model.talker.get_input_embeddings()(mx.array([pref])), spk_emb.reshape(1, 1, -1), codec_suffix],
            axis=1,
        )
        pad_embeds = mx.broadcast_to(tts_pad, (1, codec_embed.shape[1] - 2, tts_pad.shape[-1]))
        combined = mx.concatenate([pad_embeds, tts_bos], axis=1) + codec_embed[:, :-1, :]

        text_emb = cv_model.talker.text_projection(cv_model.talker.get_text_embeddings()(text_ids))
        suffix = mx.concatenate(
            [mx.concatenate([text_emb, tts_eos], axis=1) + codec_pad, tts_pad + codec_bos],
            axis=1,
        )
        if instruct:
            inst_ids = mx.array(cv_model.tokenizer.encode(f"<|im_start|>user\n{instruct}<|im_end|>\n"))[None, :]
            inst_emb = cv_model.talker.text_projection(cv_model.talker.get_text_embeddings()(inst_ids))
            full = mx.concatenate([inst_emb, role_embed, combined, suffix], axis=1)
        else:
            full = mx.concatenate([role_embed, combined, suffix], axis=1)
        mx.eval(full)
        return full, int(suffix.shape[1])

    def _pool_suffix(arr: Any, n_suf: int) -> Any:
        suf = np.asarray(arr[0, -n_suf:, :].astype(mx.float32))
        if suf.shape[0] > 2:
            # Pool lexical tokens `[:-2]` (65%) + Frame-0 `codec_bos` `[-1]` (35%), excluding `tts_eos` `[-2]`.
            return 0.65 * np.mean(suf[:-2], axis=0) + 0.35 * suf[-1]
        return np.mean(suf, axis=0)

    calib_speakers = all_speakers[: min(6, len(all_speakers))]
    spk_means: dict[str, dict[int, list[Any]]] = {s: {li: [] for li in layers} for s in all_speakers}
    neutral_by_pair: dict[tuple[str, int], dict[int, Any]] = {}

    for spk in all_speakers:
        for ti, ctext in enumerate(DEFAULT_CALIB_TEXTS):
            emb, n_suf = _build_prefill(ctext, spk, None)
            cap: dict[int, Any] = {}
            with _capture_hooks(cap):
                logits, _ = cv_model.talker(emb, mask="causal")
                mx.eval(logits, *[cap[li] for li in layers])
            pdict: dict[int, Any] = {}
            for li in layers:
                pooled = _pool_suffix(cap[li], n_suf)
                spk_means[spk][li].append(pooled)
                pdict[li] = pooled
            if spk in calib_speakers:
                neutral_by_pair[(spk, ti)] = pdict

    n_layers = len(layers)
    layer_median_norms = np.zeros((n_layers,), dtype=np.float32)
    spk_subspaces: dict[int, Any] = {}
    pca_rank = max(1, min(6, len(all_speakers) - 1))
    for pos, li in enumerate(layers):
        all_n = np.stack([v for s in all_speakers for v in spk_means[s][li]], axis=0)
        layer_median_norms[pos] = float(np.median(np.linalg.norm(all_n, axis=-1)))
        centroids = np.stack([np.mean(spk_means[s][li], axis=0) for s in all_speakers], axis=0)
        centered = centroids - np.mean(centroids, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        spk_subspaces[li] = vt[:pca_rank].T.astype(np.float32)

    axes_names = list(eff_prompts.keys())
    k_axes = len(axes_names)
    unit_vectors = np.zeros((k_axes, n_layers, hidden_dim), dtype=np.float32)
    layer_scales = np.zeros((k_axes, n_layers), dtype=np.float32)

    for ax_idx, ax_name in enumerate(axes_names):
        deltas_by_l: dict[int, list[Any]] = {li: [] for li in layers}
        for spk in calib_speakers:
            for ti, ctext in enumerate(DEFAULT_CALIB_TEXTS):
                emb, n_suf = _build_prefill(ctext, spk, eff_prompts[ax_name])
                cap = {}
                with _capture_hooks(cap):
                    logits, _ = cv_model.talker(emb, mask="causal")
                    mx.eval(logits, *[cap[li] for li in layers])
                base_p = neutral_by_pair[(spk, ti)]
                for li in layers:
                    deltas_by_l[li].append(_pool_suffix(cap[li], n_suf) - base_p[li])

        raw_snr = np.zeros((n_layers,), dtype=np.float32)
        for pos, li in enumerate(layers):
            mean_d = np.mean(deltas_by_l[li], axis=0).astype(np.float32)
            u_spk = spk_subspaces[li]
            clean_d = mean_d - (u_spk @ (u_spk.T @ mean_d))
            d_norm = float(np.linalg.norm(clean_d))
            unit_vectors[ax_idx, pos] = clean_d / max(d_norm, 1e-8)
            raw_snr[pos] = d_norm / max(float(layer_median_norms[pos]), 1e-6)

        snr_prof = np.sqrt(np.maximum(raw_snr, 1e-6))
        snr_prof = snr_prof / float(np.mean(snr_prof))
        rel_prof = np.clip(float(single_axis_rel_norm) * snr_prof, 0.012, float(max_total_rel_norm))
        layer_scales[ax_idx] = rel_prof * layer_median_norms

    pack_dir.mkdir(parents=True, exist_ok=True)
    # mx.save_safetensors appends ".safetensors" unless the path already ends with it.
    tmp_st = pack_dir / f".model.tmp.{os.getpid()}.safetensors"
    try:
        mx.save_safetensors(
            str(tmp_st),
            {
                "unit_vectors": mx.array(unit_vectors).astype(mx.bfloat16),
                "layer_scales": mx.array(layer_scales, dtype=mx.float32),
                "layer_median_norms": mx.array(layer_median_norms, dtype=mx.float32),
                "layer_indices": mx.array(np.array(layers, dtype=np.int32)),
            },
            metadata={
                "format": "heylook_tts_prosody_axes_v1",
                "axes": ",".join(axes_names),
                "max_total_rel_norm": str(max_total_rel_norm),
            },
        )
        os.replace(tmp_st, weights_path)
    finally:
        if tmp_st.exists():
            tmp_st.unlink(missing_ok=True)

    cfg_payload = {
        "format": "heylook_tts_prosody_axes_v1",
        "axes": axes_names,
        "steer_layers": layers,
        "single_axis_rel_norm": float(single_axis_rel_norm),
        "max_total_rel_norm": float(max_total_rel_norm),
        "stacked_instruct_max_rel_norm": float(stacked_instruct_max_rel_norm),
        "decode_step_start_gain": DEFAULT_DECODE_STEP_START_GAIN,
        "frames_per_text_token": DEFAULT_FRAMES_PER_TEXT_TOKEN,
    }
    _atomic_write_bytes(cfg_path, (json.dumps(cfg_payload, indent=2) + "\n").encode("utf-8"))
    return {
        "status": "built",
        "axes": axes_names,
        "steer_layers": layers,
        "bytes": weights_path.stat().st_size,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect or package standalone speaker_encoder, voices, and prosody_axes sidecars for Qwen3-TTS."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Qwen3-TTS checkpoint directory path or served model ID (e.g. Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16).",
    )
    parser.add_argument(
        "--donor",
        default=None,
        help="Optional donor Qwen3-TTS Base directory path or model ID for --extract-speaker-encoder / --sync-voices.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print current sidecar, voice, and capability status (default when no write action is passed).",
    )
    parser.add_argument(
        "--extract-speaker-encoder",
        action="store_true",
        help="Slice bit-exact speaker_encoder.* tensors (~23 MB) into <model_dir>/speaker_encoder/.",
    )
    parser.add_argument(
        "--sync-voices",
        action="store_true",
        help="Copy .wav/.txt voices from --donor or sibling Qwen3-TTS voices/ into <model_dir>/voices/.",
    )
    parser.add_argument(
        "--build-prosody-pack",
        action="store_true",
        help="Extract speaker-orthogonalized L8..L20 prosody_axes/model.safetensors on Metal.",
    )
    parser.add_argument(
        "--axes-json",
        default=None,
        help="Optional JSON file mapping axis_name -> contrastive instruct prompt for --build-prosody-pack.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing sidecar files or named voices when extracting/syncing.",
    )
    args = parser.parse_args(argv)

    model_dir = resolve_tts_model_dir(args.model)
    donor_dir = resolve_tts_model_dir(args.donor) if args.donor else None

    result: dict[str, Any] = {}
    did_action = False

    if args.extract_speaker_encoder:
        did_action = True
        result["extract_speaker_encoder"] = extract_speaker_encoder_sidecar(
            model_dir, donor_dir=donor_dir, overwrite=args.overwrite
        )

    if args.sync_voices:
        did_action = True
        result["sync_voices"] = sync_named_voices(
            model_dir, donor_dir=donor_dir, overwrite=args.overwrite
        )

    if args.build_prosody_pack:
        did_action = True
        custom_prompts = None
        if args.axes_json:
            custom_prompts = json.loads(Path(args.axes_json).expanduser().read_text(encoding="utf-8"))
        result["build_prosody_pack"] = build_prosody_axes_pack(
            model_dir, prompts=custom_prompts, overwrite=True
        )

    if args.status or not did_action:
        result["status"] = inspect_tts_pack_status(model_dir)
    else:
        result["status"] = inspect_tts_pack_status(model_dir)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
