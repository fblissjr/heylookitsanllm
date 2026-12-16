"""Windowed audio embeddings on MLX: sliding 30s windows with optional stride.

Symmetric with ``video_windows.py``: slices decoded 16 kHz mono audio into
consecutive or overlapping windows (capped at ``MAX_AUDIO_WINDOW_SECONDS`` =
30.0 s and ``MAX_AUDIO_WINDOWS`` = 256), pads each window tail to a multiple
of ``AUDIO_SSCP_STRIDE_SAMPLES`` (640 samples = 40 ms) so the 4x SSCP
convolutional stride aligns cleanly, and embeds one window at a time.
"""
from __future__ import annotations

import logging
import math

import numpy as np

from heylook_llm.schema.embeddings import MAX_AUDIO_WINDOW_SECONDS, MAX_AUDIO_WINDOWS
from .video_windows import window_ranges

AUDIO_SSCP_STRIDE_SAMPLES = 640  # 40 ms at 16 kHz (160 hop * 4x SSCP conv stride)


def pad_audio_sscp(waveform: np.ndarray, *, max_samples: int) -> np.ndarray:
    """Zero-pad 16 kHz mono float32 tail to a multiple of 640 samples, capped at max_samples."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    arr = arr[:max_samples]
    n = int(arr.shape[0])
    if n <= 0:
        return arr
    rem = n % AUDIO_SSCP_STRIDE_SAMPLES
    if rem == 0:
        return arr
    pad_n = AUDIO_SSCP_STRIDE_SAMPLES - rem
    if n + pad_n > max_samples:
        return arr
    return np.pad(arr, (0, pad_n), mode="constant")


def _load_audio(file, sr: int) -> np.ndarray:
    """Decode audio file/array into 1D float32 mono samples at ``sr`` Hz."""
    if isinstance(file, np.ndarray):
        audio = file.astype(np.float32, copy=False)
        return audio.mean(axis=1) if audio.ndim > 1 else audio

    from pathlib import Path
    from mlx_audio.audio_io import read as read_audio
    from mlx_audio.utils import resample_audio

    src = str(file) if isinstance(file, Path) else file
    audio, sample_rate = read_audio(src, dtype="float32")
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise ValueError(f"Decoding {src} returned no samples")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != sr:
        audio = resample_audio(audio, sample_rate, sr)
    return np.asarray(audio, dtype=np.float32)


def embed_audio_windows(provider, prompt, part, check_cancel, too_long, forward):
    """Window vectors for one audio part. Returns (primary, windows, tokens)."""
    proc = provider.processor
    sr = int(getattr(getattr(proc, "feature_extractor", None), "sampling_rate", 16_000) or 16_000)
    waveform = _load_audio(part["path"], sr=sr)
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = waveform.reshape(-1)
    if waveform.size == 0 or not bool(np.isfinite(waveform).all()):
        raise ValueError("audio payload is empty or contains non-finite samples")

    duration = float(waveform.size) / float(sr)
    options = part["windows"]
    seconds = float(options.get("seconds") or MAX_AUDIO_WINDOW_SECONDS)
    raw_stride = options.get("stride")
    stride = float(raw_stride) if raw_stride is not None else None

    ranges = window_ranges(duration, seconds, stride)
    if len(ranges) > MAX_AUDIO_WINDOWS:
        raise ValueError(
            f"audio windows count ({len(ranges)}) exceeds max_windows ({MAX_AUDIO_WINDOWS}); "
            "increase windows.stride or windows.seconds"
        )

    messages = ([{"role": "system", "content": prompt}] if prompt else []) + [
        {"role": "user", "content": [{"type": "audio"}]}
    ]
    text = proc.apply_chat_template(messages, tokenize=False)
    max_window_samples = int(round(MAX_AUDIO_WINDOW_SECONDS * sr))

    windows, tokens = [], 0
    for lo, hi in ranges:
        check_cancel()
        s_idx = max(0, int(round(lo * sr)))
        e_idx = min(int(waveform.size), int(round(min(hi, lo + MAX_AUDIO_WINDOW_SECONDS) * sr)))
        if e_idx <= s_idx:
            continue
        clip = pad_audio_sscp(waveform[s_idx:e_idx], max_samples=max_window_samples)
        inputs = proc(text=[text], audio=[clip], sampling_rate=sr, return_tensors="mlx")
        length = int(inputs["input_ids"].shape[-1])
        if length > provider.context_length:
            raise too_long(length)
        windows.append({
            "start": round(float(lo), 3),
            "end": round(float(hi), 3),
            "frame_times": [],
            "embedding": forward(dict(inputs)),
        })
        tokens += length

    if not windows:
        raise ValueError("audio produced zero encodable windows")

    if len(windows) == 1 and duration <= MAX_AUDIO_WINDOW_SECONDS:
        primary = windows[0]["embedding"]
    elif duration <= MAX_AUDIO_WINDOW_SECONDS:
        check_cancel()
        whole_clip = pad_audio_sscp(waveform, max_samples=max_window_samples)
        whole_inputs = proc(text=[text], audio=[whole_clip], sampling_rate=sr, return_tensors="mlx")
        whole_length = int(whole_inputs["input_ids"].shape[-1])
        if whole_length > provider.context_length:
            raise too_long(whole_length)
        primary = forward(dict(whole_inputs))
        tokens += whole_length
    else:
        primary = mean_pool_window_vectors(windows)

    logging.debug(
        "audio_windows: duration=%.2fs windows=%d tokens=%d",
        duration, len(windows), tokens,
    )
    return primary, windows, tokens


def mean_pool_window_vectors(windows: list[dict]) -> list[float]:
    """L2-normalized mean of window embeddings (for clips > 30s where whole-clip exceeds cap)."""
    dims = len(windows[0]["embedding"])
    mean = [math.fsum(w["embedding"][d] for w in windows) / len(windows) for d in range(dims)]
    norm = math.sqrt(math.fsum(v * v for v in mean))
    if not math.isfinite(norm) or norm <= 0.0:
        raise RuntimeError("audio windows produced zero-norm mean embedding")
    return [v / norm for v in mean]
