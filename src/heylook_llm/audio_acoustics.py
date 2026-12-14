"""Stateless physical acoustic analysis for STT WAV uploads (/v1/audio/transcriptions).

Pure NumPy (zero SciPy / Librosa / MLX dependencies) so it executes in ~1-3 ms on
a worker thread in parallel with CoreAI ANE or MLX STT worker inference.

Reports objective physical measurements only (VISION.md Principle 1 & 2):
- ``rms_db`` / ``peak_db``: full-clip level in dBFS (floor ``-100.0``).
- ``voiced_s`` / ``voiced_ratio``: harmonic voiced speech duration and share of active speech frames.
- ``pause_ratio``: share of frames below the adaptive speech-activity floor (``1.0`` on silence).
- ``f0_median_hz`` / ``f0_iqr_st``: median fundamental pitch (Hz) and interquartile spread (semitones)
  across voiced frames, or ``None`` when fewer than 2 voiced frames exist (silence / pure whisper).
- ``hf_lf_db``: high-vs-low spectral balance ``10*log10(P[2..6 kHz] / P[0.1..1 kHz])`` across active
  frames, or ``None`` on silence / sub-4.2 kHz sample rates.
- ``words_per_sec``: transcript word count divided by active speech duration (``0.0`` when empty text).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from .audio_worker import decode_wav_bytes

_DB_FLOOR = -100.0
_SILENCE_PEAK_DB = -55.0
_ANALYSIS_MAX_SR = 16000
_FRAME_SEC = 0.032
_HOP_SEC = 0.010
_F0_MIN_HZ = 70.0
_F0_MAX_HZ = 450.0
_VOICED_ACF_THRESHOLD = 0.45


def _to_dbfs(amp: float) -> float:
    if amp <= 1e-5:
        return _DB_FLOOR
    return max(_DB_FLOOR, 20.0 * math.log10(amp))


def analyze_wav_acoustics(
    raw_wav: bytes,
    *,
    transcript_text: str = "",
    decoded: Optional[tuple[np.ndarray, int]] = None,
) -> Optional[dict[str, Any]]:
    """Compute raw stateless acoustic metrics from RIFF/WAVE bytes (or pre-decoded PCM)."""
    if decoded is not None:
        samples, sr = decoded
    else:
        try:
            samples, sr = decode_wav_bytes(raw_wav)
        except Exception:
            return None
    if samples.size == 0 or sr <= 0:
        return None

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    duration_s = float(x.size) / float(sr)
    if duration_s <= 0.0:
        return None

    # Remove DC offset before level, pitch, and spectral-tilt measurement.
    x = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    rms_db = round(_to_dbfs(rms), 2)
    peak_db = round(_to_dbfs(peak), 2)

    n_words = len(transcript_text.split()) if transcript_text else 0

    if peak_db <= _SILENCE_PEAK_DB:
        wps = round(float(n_words) / max(duration_s, 0.25), 2) if n_words > 0 else 0.0
        return {
            "rms_db": rms_db,
            "peak_db": peak_db,
            "voiced_s": 0.0,
            "voiced_ratio": 0.0,
            "pause_ratio": 1.0,
            "f0_median_hz": None,
            "f0_iqr_st": None,
            "hf_lf_db": None,
            "words_per_sec": wps,
        }

    # Decimate high-rate uploads (e.g. 48 kHz) toward ~16 kHz for fast, consistent framing.
    eff_sr = int(sr)
    if eff_sr > _ANALYSIS_MAX_SR * 2:
        factor = max(2, eff_sr // _ANALYSIS_MAX_SR)
        # Boxcar low-pass before integer decimation to suppress high-band aliasing.
        trim = (x.size // factor) * factor
        if trim >= factor * 8:
            x = x[:trim].reshape(-1, factor).mean(axis=1)
            eff_sr = eff_sr // factor

    frame_len = max(32, int(round(_FRAME_SEC * eff_sr)))
    hop_len = max(8, int(round(_HOP_SEC * eff_sr)))
    hop_s = float(hop_len) / float(eff_sr)

    if x.size < frame_len:
        x_padded = np.pad(x, (0, frame_len - x.size))
        frames = x_padded[None, :]
    else:
        frames = np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop_len]

    n_frames = int(frames.shape[0])
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-5))

    p10_db = float(np.percentile(frame_db, 10.0))
    p95_db = float(np.percentile(frame_db, 95.0))
    # Adaptive floor handles both close-talk clips and quiet room recordings.
    active_thresh_db = max(_SILENCE_PEAK_DB, min(p95_db - 22.0, p10_db + 8.0))
    active_mask = frame_db > active_thresh_db
    n_active = int(np.count_nonzero(active_mask))

    if n_active == 0:
        wps = round(float(n_words) / max(duration_s, 0.25), 2) if n_words > 0 else 0.0
        return {
            "rms_db": rms_db,
            "peak_db": peak_db,
            "voiced_s": 0.0,
            "voiced_ratio": 0.0,
            "pause_ratio": 1.0,
            "f0_median_hz": None,
            "f0_iqr_st": None,
            "hf_lf_db": None,
            "words_per_sec": wps,
        }

    pause_ratio = round(max(0.0, min(1.0, 1.0 - (float(n_active) / float(n_frames)))), 4)
    active_frames = frames[active_mask]

    # Single batched rFFT powers both spectral tilt (HF/LF) and Wiener-Khinchin pitch ACF.
    window = np.hanning(frame_len).astype(np.float32)
    win_frames = active_frames * window[None, :]
    n_fft = 1 << int(math.ceil(math.log2(max(64, 2 * frame_len))))
    spec = np.fft.rfft(win_frames, n=n_fft, axis=1)
    power = (spec.real * spec.real) + (spec.imag * spec.imag)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(eff_sr))

    # Spectral balance: HF [2..6 kHz] vs LF [0.1..1 kHz] (mean energy per Hz so band width cancels).
    nyquist = 0.5 * float(eff_sr)
    hf_lf_db: Optional[float] = None
    if nyquist > 2100.0:
        lf_bins = (freqs >= 100.0) & (freqs <= 1000.0)
        hf_hi = min(6000.0, nyquist)
        hf_bins = (freqs >= 2000.0) & (freqs <= hf_hi)
        if np.any(lf_bins) and np.any(hf_bins):
            lf_mean = float(np.mean(power[:, lf_bins]))
            hf_mean = float(np.mean(power[:, hf_bins]))
            if lf_mean > 1e-12:
                hf_lf_db = round(10.0 * math.log10(max(hf_mean, 1e-12) / lf_mean), 2)

    # Normalized autocorrelation F0 over [70 Hz, 450 Hz] with window-taper compensation.
    acf = np.fft.irfft(power, n=n_fft, axis=1)[:, :frame_len]
    win_fft = np.fft.rfft(window, n=n_fft)
    win_acf = np.fft.irfft((win_fft.real * win_fft.real) + (win_fft.imag * win_fft.imag), n=n_fft)[:frame_len]
    win_acf = np.maximum(win_acf / max(float(win_acf[0]), 1e-8), 0.15)

    lag_min = max(2, int(math.floor(float(eff_sr) / _F0_MAX_HZ)))
    lag_max = min(frame_len - 2, int(math.ceil(float(eff_sr) / _F0_MIN_HZ)))

    f0_values: list[float] = []
    if lag_max > lag_min + 2:
        r0 = np.maximum(acf[:, 0:1], 1e-10)
        norm_acf = np.clip((acf / r0) / win_acf[None, :], -1.0, 1.0)
        band = norm_acf[:, lag_min : lag_max + 1]
        # Local maxima mask across candidate lags
        mid = band[:, 1:-1]
        is_local_peak = (mid >= band[:, :-2]) & (mid > band[:, 2:])
        for row_idx in range(n_active):
            row_band = band[row_idx]
            row_peaks = np.nonzero(is_local_peak[row_idx])[0] + 1
            if row_peaks.size == 0:
                continue
            peak_vals = row_band[row_peaks]
            best_val = float(np.max(peak_vals))
            if best_val < _VOICED_ACF_THRESHOLD:
                continue
            # Prefer earliest strong harmonic lag (>= 0.85 * best_val) to avoid sub-octave halving.
            strong = row_peaks[
                (peak_vals >= max(_VOICED_ACF_THRESHOLD, 0.85 * best_val))
            ]
            rel_idx = int(strong[0])
            tau = lag_min + rel_idx
            # Parabolic interpolation around (tau - 1, tau, tau + 1)
            y_prev = float(norm_acf[row_idx, tau - 1])
            y_curr = float(norm_acf[row_idx, tau])
            y_next = float(norm_acf[row_idx, tau + 1])
            denom = y_prev - (2.0 * y_curr) + y_next
            delta = 0.5 * (y_prev - y_next) / denom if abs(denom) > 1e-8 else 0.0
            delta = max(-0.5, min(0.5, delta))
            refined_tau = float(tau) + delta
            if refined_tau > 0.0:
                f0 = float(eff_sr) / refined_tau
                if _F0_MIN_HZ <= f0 <= _F0_MAX_HZ:
                    f0_values.append(f0)

    n_voiced = len(f0_values)
    voiced_s = round(min(duration_s, float(n_voiced) * hop_s), 4)
    voiced_ratio = round(min(1.0, float(n_voiced) / float(max(1, n_active))), 4)

    f0_median_hz: Optional[float] = None
    f0_iqr_st: Optional[float] = None
    if n_voiced >= 2:
        f0_arr = np.asarray(f0_values, dtype=np.float64)
        med = float(np.median(f0_arr))
        f0_median_hz = round(med, 2)
        semitones = 12.0 * np.log2(np.maximum(f0_arr, 1e-6) / med)
        q25, q75 = np.percentile(semitones, [25.0, 75.0])
        f0_iqr_st = round(max(0.0, float(q75 - q25)), 3)

    active_s = min(duration_s, float(n_active) * hop_s)
    if n_words > 0:
        speaking_s = max(active_s, min(duration_s, 0.25), 0.1)
        words_per_sec = round(float(n_words) / speaking_s, 2)
    else:
        words_per_sec = 0.0

    return {
        "rms_db": rms_db,
        "peak_db": peak_db,
        "voiced_s": voiced_s,
        "voiced_ratio": voiced_ratio,
        "pause_ratio": pause_ratio,
        "f0_median_hz": f0_median_hz,
        "f0_iqr_st": f0_iqr_st,
        "hf_lf_db": hf_lf_db,
        "words_per_sec": words_per_sec,
    }


def finalize_acoustics_with_transcript(
    base_acoustics: Optional[dict[str, Any]],
    *,
    transcript_text: str,
    duration_s: float,
) -> Optional[dict[str, Any]]:
    """Attach ``words_per_sec`` after parallel STT transcription completes."""
    if base_acoustics is None:
        return None
    out = dict(base_acoustics)
    n_words = len(transcript_text.split()) if transcript_text else 0
    if n_words <= 0:
        out["words_per_sec"] = 0.0
        return out
    pause_ratio = float(out.get("pause_ratio") or 0.0)
    if pause_ratio >= 1.0:
        speaking_s = max(duration_s, 0.25)
    else:
        est_active_s = max(0.0, duration_s * (1.0 - pause_ratio))
        speaking_s = max(est_active_s, min(max(duration_s, 0.1), 0.25), 0.1)
    out["words_per_sec"] = round(float(n_words) / speaking_s, 2)
    return out
