"""Isolated child-process MLX audio worker (STT + streaming TTS) over a Unix socket.

Launched by ``AudioRouter`` as ``sys.executable -m heylook_llm.audio_worker <sock>``
in its own process group (``start_new_session=True``). Running ``mlx-audio`` in a
separate OS process gives it its own Metal command queues and allocator so
streaming TTS overlaps cleanly with streaming LLM generation in the parent
process, without contending on the parent's process-wide ``GenerationGate`` or
evicting the resident LLM from ``ModelRouter``.

Module top-level imports stay MLX-free so ``audio_router.py`` can share the
binary framing helpers without importing MLX.
"""
from __future__ import annotations

import asyncio
import gc
import hashlib
import io
import json
import logging
import os
import signal
import socket
import socketserver
import struct
import sys
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np

# Length-prefixed binary UDS framing: 1-byte type + 4-byte unsigned length.
FRAME_HEADER = struct.Struct("!BI")
FRAME_JSON = 1
FRAME_BYTES = 2
FRAME_DONE = 3
FRAME_ERROR = 4
MAX_FRAME_BYTES = 64 * 1024 * 1024
_MAX_EARLY_CANCELS = 256


# ---------------------------------------------------------------------------
# Sync socket framing (used inside the worker subprocess)
# ---------------------------------------------------------------------------

def send_frame_sync(
    sock: socket.socket, frame_type: int, payload: bytes, *, timeout_s: float = 30.0
) -> None:
    previous = sock.gettimeout()
    if previous is None or previous > timeout_s:
        sock.settimeout(timeout_s)
    try:
        sock.sendall(FRAME_HEADER.pack(frame_type, len(payload)) + payload)
    finally:
        try:
            sock.settimeout(previous)
        except OSError:
            pass


# A streamed PCM frame is sent in polled slices so a reader that stops reading
# cannot hold `_infer_lock` (every STT and TTS request) indefinitely: each poll
# checks the request's cancel flag, and a peer that accepts nothing for
# TTS_CLIENT_STALL_TIMEOUT_S is dropped as if it had disconnected.
TTS_SEND_POLL_S = 0.25
TTS_CLIENT_STALL_TIMEOUT_S = 30.0


def send_frame_cancellable(
    sock: socket.socket,
    frame_type: int,
    payload: bytes,
    cancel_ev: threading.Event,
    *,
    poll_s: float = TTS_SEND_POLL_S,
    stall_s: float = TTS_CLIENT_STALL_TIMEOUT_S,
) -> None:
    """Send one frame, giving up when the request is cancelled or the peer stalls.

    Raises ``ConnectionAbortedError`` (an ``OSError``) either way, possibly
    after part of the frame went out: the caller must treat the connection as
    finished and send nothing more on it.
    """
    data = memoryview(FRAME_HEADER.pack(frame_type, len(payload)) + payload)
    previous = sock.gettimeout()
    sock.settimeout(poll_s)
    try:
        sent = 0
        idle = 0.0
        while sent < len(data):
            if cancel_ev.is_set():
                raise ConnectionAbortedError("speech request cancelled mid-send")
            try:
                n = sock.send(data[sent:])
            except TimeoutError:
                idle += poll_s
                if idle >= stall_s:
                    raise ConnectionAbortedError(
                        f"speech client accepted no audio for {stall_s:.0f}s"
                    ) from None
                continue
            sent += n
            idle = 0.0
    finally:
        sock.settimeout(previous)


def send_json_sync(sock: socket.socket, frame_type: int, obj: dict[str, Any]) -> None:
    send_frame_sync(sock, frame_type, json.dumps(obj, separators=(",", ":")).encode("utf-8"))


def _recv_exact_sync(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(view[got:], n - got)
        if chunk == 0:
            raise EOFError("audio worker peer closed socket")
        got += chunk
    return bytes(buf)


def recv_frame_sync(sock: socket.socket) -> tuple[int, bytes]:
    hdr = _recv_exact_sync(sock, FRAME_HEADER.size)
    frame_type, length = FRAME_HEADER.unpack(hdr)
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"audio IPC frame exceeds limit ({length} > {MAX_FRAME_BYTES})")
    payload = _recv_exact_sync(sock, length) if length else b""
    return frame_type, payload


# ---------------------------------------------------------------------------
# Async stream framing (used by AudioRouter on the parent FastAPI event loop)
# ---------------------------------------------------------------------------

async def write_frame_async(
    writer: asyncio.StreamWriter, frame_type: int, payload: bytes
) -> None:
    writer.write(FRAME_HEADER.pack(frame_type, len(payload)))
    if payload:
        writer.write(payload)
    await writer.drain()


async def write_json_async(
    writer: asyncio.StreamWriter, frame_type: int, obj: dict[str, Any]
) -> None:
    await write_frame_async(
        writer, frame_type, json.dumps(obj, separators=(",", ":")).encode("utf-8")
    )


async def read_frame_async(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    hdr = await reader.readexactly(FRAME_HEADER.size)
    frame_type, length = FRAME_HEADER.unpack(hdr)
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"audio IPC frame exceeds limit ({length} > {MAX_FRAME_BYTES})")
    payload = await reader.readexactly(length) if length else b""
    return frame_type, payload


# ---------------------------------------------------------------------------
# Audio encoding / decoding helpers (pure numpy + scipy.io.wavfile/wave, no MLX)
# ---------------------------------------------------------------------------

def as_float32_audio_array(audio: Any) -> np.ndarray:
    """Convert a waveform (NumPy, MLX, etc.) to float32 ndarray, promoting bfloat16.

    NumPy cannot read MLX's ``bfloat16`` buffer interface directly (``mlx-audio#1322``).
    Checks ``sys.modules`` instead of importing ``mlx.core`` so non-MLX callers stay
    pure NumPy.
    """
    dtype = getattr(audio, "dtype", None)
    if dtype is not None and "bfloat16" in str(dtype):
        mx_mod = sys.modules.get("mlx.core")
        if mx_mod is not None and isinstance(audio, mx_mod.array):
            audio = audio.astype(mx_mod.float32)
        elif hasattr(audio, "astype"):
            try:
                audio = audio.astype(np.float32)
            except TypeError:
                pass
    return np.asarray(audio, dtype=np.float32)


def float_to_pcm16_bytes(audio: Any) -> bytes:
    """Convert a 1D/2D float waveform (mx.array or ndarray) to raw int16le mono PCM.

    Produces containerless signed 16-bit little-endian PCM bytes with zero
    RIFF/WAV headers.
    """
    arr = as_float32_audio_array(audio)
    if arr.ndim > 1:
        # Collapse multi-channel or batch dims to mono 1D.
        arr = arr.reshape(-1) if min(arr.shape) == 1 else arr.mean(axis=-1)
    if arr.size == 0:
        return b""
    np.clip(arr, -1.0, 1.0, out=arr)
    return (arr * 32767.0).astype("<i2", copy=False).tobytes()


def encode_wav_bytes(audio: Any, sample_rate: int) -> bytes:
    """Encode a mono float waveform to a single standard PCM16 WAV container."""
    pcm_bytes = float_to_pcm16_bytes(audio)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def decode_wav_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes into mono float32 samples in [-1, 1] and sample_rate."""
    if not raw:
        raise ValueError("Uploaded audio file is empty")
    scipy_exc: Optional[Exception] = None
    try:
        from scipy.io import wavfile

        sr, data = wavfile.read(io.BytesIO(raw))
        arr = np.asarray(data)
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32, copy=False)
        elif arr.dtype == np.uint8:
            arr = (arr.astype(np.float32) - 128.0) / 128.0
        elif arr.dtype == np.int16:
            arr = arr.astype(np.float32) / 32768.0
        elif arr.dtype == np.int32:
            # SciPy returns both 24-bit and 32-bit PCM scaled into int32 full range.
            arr = arr.astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample dtype: {arr.dtype}")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        return arr, int(sr)
    except Exception as exc:
        scipy_exc = exc

    # Fall back to stdlib wave when scipy is unavailable or cannot parse a simple PCM WAV.
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sampwidth == 1:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 2:
            arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sampwidth == 4:
            arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")
        if n_channels > 1:
            arr = arr.reshape(-1, n_channels).mean(axis=1)
        return arr, int(sr)
    except Exception:
        raise ValueError(f"Invalid or unsupported WAV audio: {scipy_exc}") from scipy_exc


def _worker_rss_mb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Worker engine (non-evicting resident STT + TTS pool inside the child process)
# ---------------------------------------------------------------------------

class AudioCapabilityUnavailableError(RuntimeError):
    """Server-side audio runtime capability failed to bind (maps to HTTP 503)."""


def _derive_tts_runtime_caps(model: Any) -> dict[str, Any]:
    """Derive truthful TTS capabilities from what actually bound on the live model."""
    tts_type = str(getattr(getattr(model, "config", None), "tts_model_type", "") or "").lower()
    custom_bound = callable(getattr(model, "_heylook_generate_custom_voice_cached", None))
    icl_bound = callable(getattr(model, "_heylook_generate_icl_cached", None))
    speaker_encoder_bound = getattr(model, "speaker_encoder", None) is not None
    supports_ref_audio = (tts_type == "base") or (custom_bound and speaker_encoder_bound)
    prosody_pack = getattr(model, "_heylook_prosody_pack", None)
    prosody_bound = custom_bound and isinstance(prosody_pack, dict)
    prosody_axes = list(prosody_pack.get("axes") or []) if prosody_bound else []
    return {
        "overlay_bound": custom_bound or icl_bound,
        "supports_ref_audio": supports_ref_audio,
        "supports_prosody": prosody_bound,
        "prosody_axes": prosody_axes,
    }


class AudioWorkerEngine:
    """Owns resident MLX audio models and executes STT/TTS requests."""

    def __init__(self) -> None:
        self._infer_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._models: dict[str, dict[str, Any]] = {}
        self._active_counts: dict[str, int] = {}
        self._cancel_events: dict[str, set[threading.Event]] = {}
        # Bounded ring of pre-cancelled request IDs (handles cancel arriving
        # just before the speech handler registers its event).
        self._early_cancels: dict[str, float] = {}
        # Single pinned immortal worker thread for all MLX/Metal & @mx.compile
        # work so ephemeral UDS handler threads never tear down Metal pthread TLS.
        self._mlx_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="audio-mlx-worker"
        )

    def _register_cancel(self, request_id: str) -> threading.Event:
        ev = threading.Event()
        if not request_id:
            return ev
        with self._state_lock:
            now = time.monotonic()
            # Prune stale early cancels (>60s old)
            stale = [k for k, ts in self._early_cancels.items() if now - ts > 60.0]
            for k in stale:
                self._early_cancels.pop(k, None)
            if request_id in self._early_cancels:
                ev.set()
                self._early_cancels.pop(request_id, None)
            self._cancel_events.setdefault(request_id, set()).add(ev)
        return ev

    def _unregister_cancel(self, request_id: str, ev: Optional[threading.Event] = None) -> None:
        if not request_id:
            return
        with self._state_lock:
            if ev is None:
                self._cancel_events.pop(request_id, None)
            else:
                bucket = self._cancel_events.get(request_id)
                if bucket is not None:
                    bucket.discard(ev)
                    if not bucket:
                        self._cancel_events.pop(request_id, None)

    def cancel_all(self) -> int:
        """Signal every active cancel event (used on worker shutdown)."""
        count = 0
        with self._state_lock:
            for bucket in list(self._cancel_events.values()):
                for ev in list(bucket):
                    ev.set()
                    count += 1
        return count

    def cancel_request(self, request_id: str) -> bool:
        """Out-of-band cancel: never waits for _infer_lock."""
        if not request_id:
            return False
        now = time.monotonic()
        with self._state_lock:
            bucket = self._cancel_events.get(request_id)
            if bucket:
                for ev in list(bucket):
                    ev.set()
                logging.debug("[AUDIO-WORKER] Cancel %s active=True count=%d", request_id, len(bucket))
                return True
            stale = [k for k, ts in self._early_cancels.items() if now - ts > 60.0]
            for k in stale:
                self._early_cancels.pop(k, None)
            if request_id not in self._early_cancels and len(self._early_cancels) >= _MAX_EARLY_CANCELS:
                excess = len(self._early_cancels) - _MAX_EARLY_CANCELS + 1
                oldest = sorted(self._early_cancels.items(), key=lambda kv: kv[1])[:excess]
                for k, _ in oldest:
                    self._early_cancels.pop(k, None)
            self._early_cancels[request_id] = now
            logging.debug("[AUDIO-WORKER] Cancel %s active=False (recorded early)", request_id)
            return False

    def invalidate_voice(self, model_id: Optional[str], ref_audio_path: str) -> int:
        """Drop cached voice/prefix tensors for ``ref_audio_path`` on one or all loaded models."""
        with self._infer_lock:
            with self._state_lock:
                if model_id:
                    entry = self._models.get(model_id)
                    targets = [(model_id, entry)] if entry is not None else []
                else:
                    targets = list(self._models.items())
            if not targets:
                return 0
            removed = 0
            for mid, entry in targets:
                model = entry.get("model")
                model_removed = 0
                for attr in ("_heylook_voice_cache", "_heylook_speaker_embed_cache", "_heylook_prefix_cache"):
                    cache = getattr(model, attr, None)
                    if cache is not None and hasattr(cache, "invalidate_path"):
                        model_removed += int(cache.invalidate_path(ref_audio_path))
                removed += model_removed
                logging.info(
                    "[AUDIO-WORKER] Invalidated voice cache for %s (%s): removed=%d",
                    mid, ref_audio_path, model_removed,
                )
            return removed

    def metrics(self) -> dict[str, Any]:
        with self._state_lock:
            models = {
                mid: {
                    "kind": info["kind"],
                    "sample_rate": info["sample_rate"],
                    "requests_active": self._active_counts.get(mid, 0),
                    "runtime_caps": info.get("runtime_caps"),
                }
                for mid, info in self._models.items()
            }
        return {
            "pid": os.getpid(),
            "rss_mb": _worker_rss_mb(),
            "models": models,
        }

    def _ensure_loaded_locked(self, model_id: str, model_path: str, kind: str) -> dict[str, Any]:
        existing = self._models.get(model_id)
        if existing is not None and existing["model_path"] == model_path:
            return existing

        logging.info("[AUDIO-WORKER] Loading %s model '%s' from %s", kind, model_id, model_path)
        t0 = time.perf_counter()
        from heylook_llm.audio_runtime import (
            bind_parakeet_runtime,
            bind_qwen3_tts_runtime,
            configure_audio_worker_mlx,
        )
        configure_audio_worker_mlx()
        is_parakeet = False
        use_bf16_audio = False
        if kind == "stt":
            from mlx_audio.stt import load as stt_load

            model = stt_load(model_path)
            pre = getattr(model, "preprocessor_config", None)
            sample_rate = int(
                getattr(pre, "sample_rate", None)
                or getattr(model, "sample_rate", 16000)
                or 16000
            )
            is_parakeet = (
                type(model).__name__ == "ParakeetTDT"
                or "parakeet" in type(model).__module__.lower()
            )
            if is_parakeet:
                try:
                    bind_info = bind_parakeet_runtime(model)
                    use_bf16_audio = bool(isinstance(bind_info, dict) and bind_info.get("bf16"))
                except Exception:
                    logging.warning("[AUDIO-WORKER] Parakeet runtime overlay failed; using stock", exc_info=True)
        elif kind == "tts":
            from mlx_audio.tts import load as tts_load

            model = tts_load(model_path)
            sample_rate = int(getattr(model, "sample_rate", 24000) or 24000)
            try:
                bind_qwen3_tts_runtime(model, model_path=model_path)
            except Exception:
                logging.warning("[AUDIO-WORKER] Qwen3-TTS runtime overlay failed; using stock", exc_info=True)
        else:
            raise ValueError(f"Unsupported audio kind: {kind}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logging.info(
            "[AUDIO-WORKER] Loaded '%s' (%s, %d Hz) in %.1f ms (rss=%s MB)",
            model_id, kind, sample_rate, elapsed_ms, _worker_rss_mb(),
        )
        entry = {
            "model": model,
            "model_path": model_path,
            "kind": kind,
            "sample_rate": sample_rate,
            "is_parakeet": is_parakeet,
            "use_bf16_audio": use_bf16_audio,
            "runtime_caps": _derive_tts_runtime_caps(model) if kind == "tts" else None,
        }
        with self._state_lock:
            self._models[model_id] = entry
        return entry

    def load_model(self, model_id: str, model_path: str, kind: str, *, warm: bool = False) -> dict[str, Any]:
        with self._infer_lock:
            entry = self._ensure_loaded_locked(model_id, model_path, kind)
            result: dict[str, Any] = {
                "status": "loaded",
                "model_id": model_id,
                "runtime_caps": entry.get("runtime_caps"),
            }
            if warm:
                t0 = time.perf_counter()
                try:
                    import mlx.core as mx
                    from heylook_llm.audio_runtime import suppress_per_call_clear_cache

                    model = entry["model"]
                    with suppress_per_call_clear_cache():
                        if kind == "stt":
                            import inspect

                            sr = entry["sample_rate"]
                            silence_dtype = mx.bfloat16 if entry.get("use_bf16_audio") else mx.float32
                            silence = mx.zeros((sr // 2,), dtype=silence_dtype)
                            warm_stt_kwargs: dict[str, Any] = {}
                            sig = inspect.signature(model.generate)
                            if "max_tokens" in sig.parameters:
                                warm_stt_kwargs["max_tokens"] = 16
                            model.generate(silence, **warm_stt_kwargs)
                        else:
                            cfg = getattr(model, "config", None)
                            tts_type = str(getattr(cfg, "tts_model_type", "") or "").lower()
                            tts_size = str(getattr(cfg, "tts_model_size", "") or "").lower()
                            warm_kwargs: dict[str, Any] = {
                                "text": "Hi.",
                                "stream": True,
                                "streaming_interval": 0.16,
                                "max_tokens": 24,
                            }
                            speakers = getattr(model, "supported_speakers", None) or []
                            if tts_type == "voice_design":
                                warm_kwargs["instruct"] = "A warm, clear natural voice."
                            elif speakers:
                                warm_kwargs["voice"] = speakers[0]
                                if tts_type == "custom_voice" and tts_size != "0b6":
                                    warm_kwargs["instruct"] = "Speak naturally."
                            custom_fast = getattr(model, "_heylook_generate_custom_voice_cached", None)
                            if callable(custom_fast) and tts_type in ("custom_voice", "voice_design"):
                                _, gen = custom_fast(
                                    text=warm_kwargs["text"],
                                    speaker=warm_kwargs.get("voice"),
                                    language="auto",
                                    instruct=warm_kwargs.get("instruct"),
                                    max_tokens=warm_kwargs["max_tokens"],
                                    stream=True,
                                    streaming_interval=0.16,
                                    first_chunk_frames=1,
                                )
                            else:
                                gen = model.generate(**warm_kwargs)
                            try:
                                # Consume up to 2 chunks so both eager chunk-1 (1-frame)
                                # and steady-state (2-frame) vocoder shapes JIT at load.
                                for idx, _ in enumerate(gen):
                                    if idx >= 1:
                                        break
                            finally:
                                if hasattr(gen, "close"):
                                    gen.close()
                            # Pre-compile speaker_encoder whenever present (both Base and
                            # grafted CustomVoice), and speech_tokenizer.encode on Base ICL.
                            sr = entry["sample_rate"]
                            spk_enc = getattr(model, "speaker_encoder", None)
                            if spk_enc is not None and callable(getattr(model, "extract_speaker_embedding", None)):
                                mx.eval(model.extract_speaker_embedding(mx.zeros((sr // 2,), dtype=mx.float32)))
                            if tts_type == "base" or (not speakers and spk_enc is not None):
                                st = getattr(model, "speech_tokenizer", None)
                                if st is not None and getattr(st, "has_encoder", False):
                                    mx.eval(st.encode(mx.zeros((1, 1, sr // 2), dtype=mx.float32)))
                    warm_ms = int((time.perf_counter() - t0) * 1000)
                    result["warmed"] = True
                    result["warm_ms"] = warm_ms
                    logging.info(
                        "[AUDIO-WORKER] Warmed '%s' (%s) in %d ms (rss=%s MB)",
                        model_id, kind, warm_ms, _worker_rss_mb(),
                    )
                except Exception as exc:
                    result["warmed"] = False
                    result["warm_error"] = str(exc)[:500]
                    logging.warning(
                        "[AUDIO-WORKER] Warmup failed for '%s' (%s): %s",
                        model_id, kind, exc,
                    )
            return result

    def unload_model(self, model_id: Optional[str] = None) -> list[str]:
        with self._infer_lock:
            with self._state_lock:
                if model_id is None:
                    removed = list(self._models.keys())
                    self._models.clear()
                elif model_id in self._models:
                    self._models.pop(model_id)
                    removed = [model_id]
                else:
                    removed = []
            if removed:
                gc.collect()
                try:
                    import mlx.core as mx

                    mx.clear_cache()
                except Exception:
                    pass
            return removed

    def _inc_active(self, model_id: str, delta: int) -> None:
        with self._state_lock:
            self._active_counts[model_id] = max(0, self._active_counts.get(model_id, 0) + delta)

    def transcribe(
        self,
        *,
        request_id: str,
        model_id: str,
        model_path: str,
        wav_bytes: bytes,
        language: Optional[str],
        cancel_ev: Optional[threading.Event] = None,
    ) -> dict[str, Any]:
        owned_cancel = cancel_ev is None
        if owned_cancel:
            cancel_ev = self._register_cancel(request_id)
        assert cancel_ev is not None
        try:
            t_decode0 = time.perf_counter()
            samples, sr = decode_wav_bytes(wav_bytes)
            decode_ms = (time.perf_counter() - t_decode0) * 1000.0
            if samples.size == 0 or sr <= 0:
                raise ValueError("Audio contains no samples")
            duration_s = float(samples.size) / float(sr)

            if cancel_ev.is_set():
                raise InterruptedError("STT request cancelled")

            self._inc_active(model_id, 1)
            resample_ms = 0.0
            try:
                t_lock0 = time.perf_counter()
                with self._infer_lock:
                    lock_wait_ms = (time.perf_counter() - t_lock0) * 1000.0
                    if cancel_ev.is_set():
                        raise InterruptedError("STT request cancelled")
                    entry = self._ensure_loaded_locked(model_id, model_path, "stt")
                    model = entry["model"]
                    target_sr = entry["sample_rate"]
                    if sr != target_sr:
                        t_rs0 = time.perf_counter()
                        from mlx_audio.stt.utils import resample_audio

                        samples = np.asarray(resample_audio(samples, sr, target_sr), dtype=np.float32)
                        resample_ms = (time.perf_counter() - t_rs0) * 1000.0

                    import mlx.core as mx
                    from heylook_llm.audio_runtime import suppress_per_call_clear_cache

                    t0 = time.perf_counter()
                    audio_dtype = mx.bfloat16 if entry.get("use_bf16_audio") else mx.float32
                    audio_mx = mx.array(samples, dtype=audio_dtype)
                    kwargs: dict[str, Any] = {}
                    # Forward language only if the underlying model accepts it.
                    if language:
                        import inspect

                        sig = inspect.signature(model.generate)
                        if "language" in sig.parameters:
                            kwargs["language"] = language
                    with suppress_per_call_clear_cache():
                        res = model.generate(audio_mx, **kwargs)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
            finally:
                self._inc_active(model_id, -1)

            text = str(getattr(res, "text", res) or "").strip()
            detected_lang = str(language or getattr(res, "language", None) or "en")
            rtf = (latency_ms / 1000.0) / duration_s if duration_s > 0 else 0.0
            rss_mb = _worker_rss_mb()
            logging.info(
                "[AUDIO-WORKER] STT %s model=%s dur=%.2fs decode=%.1fms lock=%.1fms "
                "resample=%.1fms infer=%.1fms rtf=%.3f rss=%sMB",
                request_id,
                model_id,
                duration_s,
                decode_ms,
                lock_wait_ms,
                resample_ms,
                latency_ms,
                rtf,
                rss_mb,
            )
            return {
                "text": text,
                "language": detected_lang,
                "duration_s": round(duration_s, 4),
                "performance": {
                    "latency_ms": round(latency_ms, 2),
                    "rtf": round(rtf, 4),
                    "model": model_id,
                },
                "timings": {
                    "decode_ms": round(decode_ms, 2),
                    "lock_wait_ms": round(lock_wait_ms, 2),
                    "resample_ms": round(resample_ms, 2),
                    "infer_ms": round(latency_ms, 2),
                },
                "memory_mb": rss_mb,
            }
        finally:
            if owned_cancel:
                self._unregister_cancel(request_id, cancel_ev)

    def synthesize_to_socket(
        self,
        sock: socket.socket,
        *,
        request_id: str,
        model_id: str,
        model_path: str,
        text: str,
        speaker: Optional[str],
        ref_audio_path: Optional[str],
        ref_audio_bytes: Optional[bytes],
        ref_audio_suffix: str,
        ref_text: Optional[str],
        instruct: Optional[str],
        prosody: Optional[dict[str, float]] = None,
        prosody_end: Optional[dict[str, float]] = None,
        response_format: str = "pcm",
        stream: bool = True,
        streaming_interval: float = 0.16,
        language: Optional[str] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        subtalker_temperature: Optional[float] = None,
        subtalker_top_k: Optional[int] = None,
        subtalker_top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        cancel_ev: Optional[threading.Event] = None,
    ) -> None:
        owned_cancel = cancel_ev is None
        if owned_cancel:
            cancel_ev = self._register_cancel(request_id)
        assert cancel_ev is not None
        try:
            if cancel_ev.is_set():
                send_json_sync(sock, FRAME_ERROR, {"status": 409, "detail": "Speech request cancelled"})
                return

            logging.debug(
                "[AUDIO-WORKER] TTS start %s model=%s stream=%s fmt=%s chars=%d speaker=%s "
                "ref=%s interval=%.2fs lang=%s instruct_chars=%d prosody=%s prosody_end=%s "
                "temp=%s top_k=%s top_p=%s sub_temp=%s sub_top_k=%s sub_top_p=%s rep=%s seed=%s",
                request_id,
                model_id,
                stream,
                response_format,
                len(text),
                speaker,
                "inline" if ref_audio_bytes is not None else ("file" if ref_audio_path else "none"),
                streaming_interval,
                language,
                len(instruct) if instruct else 0,
                prosody,
                prosody_end,
                temperature,
                top_k,
                top_p,
                subtalker_temperature,
                subtalker_top_k,
                subtalker_top_p,
                repetition_penalty,
                seed,
            )

            t_ref0 = time.perf_counter()
            ref_sha256: Optional[str] = None
            with tempfile.TemporaryDirectory(prefix="heylook-audio-ref-") as tmpdir:
                effective_ref_path = ref_audio_path
                if ref_audio_bytes is not None:
                    ref_sha256 = hashlib.sha256(ref_audio_bytes).hexdigest()
                    suffix = ref_audio_suffix if ref_audio_suffix.startswith(".") else ".wav"
                    ref_file = Path(tmpdir) / f"ref{suffix}"
                    ref_file.write_bytes(ref_audio_bytes)
                    effective_ref_path = str(ref_file)
                ref_prep_ms = (time.perf_counter() - t_ref0) * 1000.0

                self._inc_active(model_id, 1)
                try:
                    t_lock0 = time.perf_counter()
                    with self._infer_lock:
                        lock_wait_ms = (time.perf_counter() - t_lock0) * 1000.0
                        if cancel_ev.is_set():
                            send_json_sync(sock, FRAME_ERROR, {"status": 409, "detail": "Speech request cancelled"})
                            return
                        entry = self._ensure_loaded_locked(model_id, model_path, "tts")
                        model = entry["model"]
                        sample_rate = entry["sample_rate"]

                        from heylook_llm.audio_runtime import (
                            make_speaker_embed_key,
                            make_voice_cache_key,
                            scoped_mlx_seed,
                            suppress_per_call_clear_cache,
                        )

                        gen_kwargs: dict[str, Any] = {
                            "text": text,
                            "stream": stream,
                            "streaming_interval": float(streaming_interval),
                        }
                        if speaker is not None:
                            gen_kwargs["voice"] = speaker
                        if effective_ref_path is not None:
                            gen_kwargs["ref_audio"] = effective_ref_path
                        if ref_text is not None:
                            gen_kwargs["ref_text"] = ref_text
                        if instruct is not None:
                            gen_kwargs["instruct"] = instruct
                        if language is not None:
                            gen_kwargs["lang_code"] = language
                        if temperature is not None:
                            gen_kwargs["temperature"] = float(temperature)
                        if top_k is not None:
                            gen_kwargs["top_k"] = int(top_k)
                        if top_p is not None:
                            gen_kwargs["top_p"] = float(top_p)
                        if repetition_penalty is not None:
                            gen_kwargs["repetition_penalty"] = float(repetition_penalty)

                        # Use cached PreparedVoice + eager 1-frame chunk-1 path on Base
                        # ICL checkpoints, and consistent x-vector (A1a) + TalkerPrefixCache
                        # + compiled 15-step code predictor on CustomVoice / VoiceDesign
                        # (even when CustomVoice uses a cloned ref_audio with empty instruct).
                        voice_cache_state = "na"
                        tts_type = str(getattr(getattr(model, "config", None), "tts_model_type", "") or "").lower()
                        icl_fast = getattr(model, "_heylook_generate_icl_cached", None)
                        use_cached_icl = (
                            tts_type not in ("custom_voice", "voice_design")
                            and callable(icl_fast)
                            and effective_ref_path is not None
                            and ref_text is not None
                            and speaker is None
                            and instruct is None
                        )
                        custom_fast = getattr(model, "_heylook_generate_custom_voice_cached", None)
                        use_cached_custom = (
                            not use_cached_icl
                            and callable(custom_fast)
                            and tts_type in ("custom_voice", "voice_design")
                            and (
                                effective_ref_path is None
                                or getattr(model, "speaker_encoder", None) is not None
                            )
                        )
                        if effective_ref_path is not None and tts_type in ("custom_voice", "voice_design"):
                            if not callable(custom_fast):
                                raise AudioCapabilityUnavailableError(
                                    "Voice cloning on CustomVoice/VoiceDesign requires the Qwen3-TTS runtime overlay"
                                )
                            if getattr(model, "speaker_encoder", None) is None:
                                raise AudioCapabilityUnavailableError(
                                    "CustomVoice speaker_encoder is not bound; voice cloning is unavailable"
                                )
                        has_prosody = bool(prosody) or bool(prosody_end)
                        if has_prosody:
                            if not use_cached_custom:
                                raise AudioCapabilityUnavailableError(
                                    "Prosody steering requires the Qwen3-TTS runtime overlay; cannot fall back to stock generation"
                                )
                            if not isinstance(getattr(model, "_heylook_prosody_pack", None), dict):
                                raise AudioCapabilityUnavailableError(
                                    "Prosody steering pack failed to load on this model"
                                )

                        icl_cache_key = (
                            make_voice_cache_key(
                                ref_audio_path=ref_audio_path,
                                ref_audio_sha256=ref_sha256,
                                ref_text=ref_text,
                            )
                            if use_cached_icl
                            else None
                        )
                        use_icl_overlay = bool(use_cached_icl and icl_cache_key is not None)

                        def _open_gen():
                            nonlocal voice_cache_state
                            if use_icl_overlay:
                                hit, g = icl_fast(
                                    text=text,
                                    ref_audio_src=effective_ref_path,
                                    ref_text=ref_text,
                                    cache_key=icl_cache_key,
                                    language=language or "auto",
                                    temperature=temperature,
                                    top_k=top_k,
                                    top_p=top_p,
                                    subtalker_temperature=subtalker_temperature,
                                    subtalker_top_k=subtalker_top_k,
                                    subtalker_top_p=subtalker_top_p,
                                    repetition_penalty=repetition_penalty,
                                    seed=seed,
                                    stream=stream,
                                    streaming_interval=float(streaming_interval),
                                    first_chunk_frames=1,
                                )
                                voice_cache_state = "hit" if hit else "miss"
                                return g
                            if use_cached_custom:
                                custom_kwargs: dict[str, Any] = {
                                    "text": text,
                                    "speaker": speaker,
                                    "language": language or "auto",
                                    "instruct": instruct,
                                    "prosody": prosody,
                                    "prosody_end": prosody_end,
                                    "temperature": temperature,
                                    "top_k": top_k,
                                    "top_p": top_p,
                                    "subtalker_temperature": subtalker_temperature,
                                    "subtalker_top_k": subtalker_top_k,
                                    "subtalker_top_p": subtalker_top_p,
                                    "repetition_penalty": repetition_penalty,
                                    "seed": seed,
                                    "stream": stream,
                                    "streaming_interval": float(streaming_interval),
                                    "first_chunk_frames": 1,
                                }
                                if effective_ref_path is not None:
                                    custom_kwargs["ref_audio_src"] = effective_ref_path
                                    custom_kwargs["speaker_cache_key"] = make_speaker_embed_key(
                                        ref_audio_path=ref_audio_path,
                                        ref_audio_sha256=ref_sha256,
                                    )
                                hit, g = custom_fast(**custom_kwargs)
                                voice_cache_state = "prefix_hit" if hit else "prefix_miss"
                                return g
                            return model.generate(**gen_kwargs)

                        # Overlay paths use stateless per-request RequestRNG keys without
                        # touching global mx.random.state. Only the stock model.generate
                        # fallback needs a scoped global seed save/restore under _infer_lock.
                        fallback_seed = seed if not (use_icl_overlay or use_cached_custom) else None

                        t0 = time.perf_counter()
                        ttfa_ms: Optional[float] = None
                        total_samples = 0
                        chunk_count = 0
                        cancelled = False

                        with suppress_per_call_clear_cache(), scoped_mlx_seed(fallback_seed):
                            if stream and response_format == "pcm":
                                # Open generator first so voice/prefix cache state and any
                                # synchronous validation errors resolve before HTTP 200 headers flush.
                                gen = _open_gen()
                                try:
                                    send_json_sync(sock, FRAME_JSON, {
                                        "sample_rate": sample_rate,
                                        "channels": 1,
                                        "voice_cache": voice_cache_state,
                                        "memory_mb": _worker_rss_mb(),
                                        "runtime_caps": entry.get("runtime_caps"),
                                    })
                                    for res in gen:
                                        if cancel_ev.is_set():
                                            cancelled = True
                                            break
                                        audio = getattr(res, "audio", None)
                                        if audio is None:
                                            continue
                                        pcm_bytes = float_to_pcm16_bytes(audio)
                                        if not pcm_bytes:
                                            continue
                                        if ttfa_ms is None:
                                            ttfa_ms = (time.perf_counter() - t0) * 1000.0
                                            logging.debug(
                                                "[AUDIO-WORKER] TTS %s chunk#1 ttfa=%.1fms bytes=%d voice_cache=%s",
                                                request_id, ttfa_ms, len(pcm_bytes), voice_cache_state,
                                            )
                                        total_samples += len(pcm_bytes) // 2
                                        chunk_count += 1
                                        try:
                                            send_frame_cancellable(sock, FRAME_BYTES, pcm_bytes, cancel_ev)
                                        except OSError as exc:
                                            logging.info("[AUDIO-WORKER] TTS %s stream ended: %s", request_id, exc)
                                            cancelled = True
                                            break
                                        if cancel_ev.is_set():
                                            cancelled = True
                                            break
                                finally:
                                    try:
                                        gen.close()
                                    except Exception:
                                        pass

                                total_ms = (time.perf_counter() - t0) * 1000.0
                                audio_s = total_samples / float(sample_rate) if sample_rate > 0 else 0.0
                                rtf = (total_ms / 1000.0) / audio_s if audio_s > 0 else 0.0
                                rss_mb = _worker_rss_mb()
                                logging.info(
                                    "[AUDIO-WORKER] TTS %s model=%s stream=True ttfa=%.1fms total=%.1fms "
                                    "dur=%.2fs chunks=%d rtf=%.3f lock=%.1fms ref_prep=%.1fms "
                                    "voice_cache=%s cancelled=%s rss=%sMB",
                                    request_id,
                                    model_id,
                                    ttfa_ms or total_ms,
                                    total_ms,
                                    audio_s,
                                    chunk_count,
                                    rtf,
                                    lock_wait_ms,
                                    ref_prep_ms,
                                    voice_cache_state,
                                    cancelled,
                                    rss_mb,
                                )
                                if not cancelled:
                                    try:
                                        send_json_sync(sock, FRAME_DONE, {
                                            "sample_rate": sample_rate,
                                            "channels": 1,
                                            "ttfa_ms": round(ttfa_ms or total_ms, 2),
                                            "total_ms": round(total_ms, 2),
                                            "audio_duration_s": round(audio_s, 4),
                                            "rtf": round(rtf, 4),
                                            "chunks": chunk_count,
                                            "lock_wait_ms": round(lock_wait_ms, 2),
                                            "voice_cache": voice_cache_state,
                                            "cancelled": False,
                                            "memory_mb": rss_mb,
                                        })
                                    except (BrokenPipeError, ConnectionResetError, OSError):
                                        pass
                                return

                            # Non-streaming: collect all segments, then emit one payload.
                            parts: list[np.ndarray] = []
                            gen = _open_gen()
                            try:
                                for res in gen:
                                    if cancel_ev.is_set():
                                        cancelled = True
                                        break
                                    audio = getattr(res, "audio", None)
                                    if audio is None:
                                        continue
                                    arr = as_float32_audio_array(audio)
                                    if arr.ndim > 1:
                                        arr = arr.reshape(-1) if min(arr.shape) == 1 else arr.mean(axis=-1)
                                    if arr.size:
                                        parts.append(arr)
                            finally:
                                try:
                                    gen.close()
                                except Exception:
                                    pass

                        if cancelled:
                            send_json_sync(sock, FRAME_ERROR, {"status": 409, "detail": "Speech request cancelled"})
                            return

                        full_audio = np.concatenate(parts) if parts else np.zeros((0,), dtype=np.float32)
                        total_ms = (time.perf_counter() - t0) * 1000.0
                        audio_s = full_audio.size / float(sample_rate) if sample_rate > 0 else 0.0
                        rtf = (total_ms / 1000.0) / audio_s if audio_s > 0 else 0.0
                        rss_mb = _worker_rss_mb()
                        logging.info(
                            "[AUDIO-WORKER] TTS %s model=%s stream=False total=%.1fms dur=%.2fs "
                            "rtf=%.3f lock=%.1fms ref_prep=%.1fms voice_cache=%s rss=%sMB",
                            request_id,
                            model_id,
                            total_ms,
                            audio_s,
                            rtf,
                            lock_wait_ms,
                            ref_prep_ms,
                            voice_cache_state,
                            rss_mb,
                        )
                        out_bytes = (
                            encode_wav_bytes(full_audio, sample_rate)
                            if response_format == "wav"
                            else float_to_pcm16_bytes(full_audio)
                        )
                        send_json_sync(sock, FRAME_JSON, {
                            "sample_rate": sample_rate,
                            "channels": 1,
                            "voice_cache": voice_cache_state,
                            "runtime_caps": entry.get("runtime_caps"),
                        })
                        try:
                            send_frame_cancellable(sock, FRAME_BYTES, out_bytes, cancel_ev)
                        except OSError as exc:
                            # As on the streamed path: a cancelled request or a reader
                            # that stopped ends without DONE, so `_infer_lock` is never
                            # held on a router that stopped reading this socket.
                            logging.info("[AUDIO-WORKER] TTS %s send ended: %s", request_id, exc)
                            return
                        send_json_sync(sock, FRAME_DONE, {
                            "sample_rate": sample_rate,
                            "channels": 1,
                            "ttfa_ms": round(total_ms, 2),
                            "total_ms": round(total_ms, 2),
                            "audio_duration_s": round(audio_s, 4),
                            "rtf": round(rtf, 4),
                            "chunks": 1,
                            "lock_wait_ms": round(lock_wait_ms, 2),
                            "voice_cache": voice_cache_state,
                            "cancelled": False,
                            "memory_mb": rss_mb,
                        })
                finally:
                    self._inc_active(model_id, -1)
        except Exception as exc:
            logging.exception("[AUDIO-WORKER] Speech synthesis failed")
            if isinstance(exc, AudioCapabilityUnavailableError):
                status = 503
            elif isinstance(exc, ValueError):
                status = 422
            else:
                status = 500
            try:
                send_json_sync(sock, FRAME_ERROR, {"status": status, "detail": str(exc)})
            except OSError:
                pass
        finally:
            if owned_cancel:
                self._unregister_cancel(request_id, cancel_ev)


class _AudioUnixServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: str, engine: AudioWorkerEngine):
        self.engine = engine
        super().__init__(server_address, _AudioRequestHandler)


class _AudioRequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        sock: socket.socket = self.request
        engine: AudioWorkerEngine = self.server.engine  # type: ignore[attr-defined]
        try:
            ftype, payload = recv_frame_sync(sock)
            if ftype != FRAME_JSON:
                send_json_sync(sock, FRAME_ERROR, {"status": 400, "detail": "Expected JSON request header"})
                return
            req = json.loads(payload.decode("utf-8"))
            op = req.get("op")

            if op == "ping":
                send_json_sync(sock, FRAME_DONE, {"ok": True, "pid": os.getpid()})
                return

            if op == "metrics":
                send_json_sync(sock, FRAME_DONE, engine.metrics())
                return

            if op == "cancel":
                cancelled = engine.cancel_request(str(req.get("request_id") or ""))
                send_json_sync(sock, FRAME_DONE, {"cancelled": cancelled})
                return

            if op == "invalidate_voice":
                raw_mid = req.get("model_id")
                removed = engine._mlx_executor.submit(
                    engine.invalidate_voice,
                    str(raw_mid) if raw_mid else None,
                    str(req.get("ref_audio_path") or ""),
                ).result()
                send_json_sync(sock, FRAME_DONE, {"removed": removed})
                return

            if op == "load":
                res = engine._mlx_executor.submit(
                    engine.load_model,
                    model_id=str(req["model_id"]),
                    model_path=str(req["model_path"]),
                    kind=str(req["kind"]),
                    warm=bool(req.get("warm", False)),
                ).result()
                send_json_sync(sock, FRAME_DONE, res)
                return

            if op == "unload":
                unloaded = engine._mlx_executor.submit(
                    engine.unload_model, req.get("model_id")
                ).result()
                send_json_sync(sock, FRAME_DONE, {"unloaded": unloaded})
                return

            if op == "transcribe":
                btype, wav_bytes = recv_frame_sync(sock)
                if btype != FRAME_BYTES:
                    send_json_sync(sock, FRAME_ERROR, {"status": 400, "detail": "Expected audio bytes frame"})
                    return
                req_id = str(req.get("request_id") or "")
                cancel_ev = engine._register_cancel(req_id)
                try:
                    if cancel_ev.is_set():
                        raise InterruptedError(f"Transcribe request {req_id} cancelled before start")
                    res = engine._mlx_executor.submit(
                        engine.transcribe,
                        request_id=req_id,
                        model_id=str(req["model_id"]),
                        model_path=str(req["model_path"]),
                        wav_bytes=wav_bytes,
                        language=req.get("language"),
                        cancel_ev=cancel_ev,
                    ).result()
                finally:
                    engine._unregister_cancel(req_id, cancel_ev)
                send_json_sync(sock, FRAME_DONE, res)
                return

            if op == "speech":
                ref_bytes: Optional[bytes] = None
                if req.get("has_inline_ref_audio"):
                    btype, ref_bytes = recv_frame_sync(sock)
                    if btype != FRAME_BYTES:
                        send_json_sync(sock, FRAME_ERROR, {"status": 400, "detail": "Expected ref_audio bytes frame"})
                        return
                req_id = str(req.get("request_id") or "")
                cancel_ev = engine._register_cancel(req_id)
                try:
                    if cancel_ev.is_set():
                        raise InterruptedError(f"Speech request {req_id} cancelled before start")
                    engine._mlx_executor.submit(
                        engine.synthesize_to_socket,
                        sock,
                        request_id=req_id,
                        model_id=str(req["model_id"]),
                        model_path=str(req["model_path"]),
                        text=str(req["text"]),
                        speaker=req.get("speaker"),
                        ref_audio_path=req.get("ref_audio_path"),
                        ref_audio_bytes=ref_bytes,
                        ref_audio_suffix=str(req.get("ref_audio_suffix") or ".wav"),
                        ref_text=req.get("ref_text"),
                        instruct=req.get("instruct"),
                        prosody=req.get("prosody"),
                        prosody_end=req.get("prosody_end"),
                        response_format=str(req.get("response_format") or "pcm"),
                        stream=bool(req.get("stream", True)),
                        streaming_interval=float(req.get("streaming_interval", 0.16)),
                        language=req.get("language"),
                        temperature=req.get("temperature"),
                        top_k=req.get("top_k"),
                        top_p=req.get("top_p"),
                        subtalker_temperature=req.get("subtalker_temperature"),
                        subtalker_top_k=req.get("subtalker_top_k"),
                        subtalker_top_p=req.get("subtalker_top_p"),
                        repetition_penalty=req.get("repetition_penalty"),
                        seed=req.get("seed"),
                        cancel_ev=cancel_ev,
                    ).result()
                finally:
                    engine._unregister_cancel(req_id, cancel_ev)
                return

            send_json_sync(sock, FRAME_ERROR, {"status": 400, "detail": f"Unknown audio worker op: {op!r}"})
        except InterruptedError as exc:
            try:
                send_json_sync(sock, FRAME_ERROR, {"status": 409, "detail": str(exc)})
            except OSError:
                pass
        except ValueError as exc:
            try:
                send_json_sync(sock, FRAME_ERROR, {"status": 422, "detail": str(exc)})
            except OSError:
                pass
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            logging.exception("[AUDIO-WORKER] Unhandled worker error")
            try:
                send_json_sync(sock, FRAME_ERROR, {"status": 500, "detail": str(exc)})
            except OSError:
                pass


def _configure_worker_logging() -> None:
    """Configure console + optional file logging matching parent server.py flags."""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()

    console_level_name = os.environ.get("HEYLOOK_AUDIO_LOG_LEVEL", "INFO").upper()
    console_level = getattr(logging, console_level_name, logging.INFO)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root.addHandler(console_handler)

    file_level_name = (os.environ.get("HEYLOOK_AUDIO_FILE_LOG_LEVEL") or "").strip().upper()
    file_path = (os.environ.get("HEYLOOK_AUDIO_LOG_FILE") or "").strip()
    if file_level_name and file_path:
        try:
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(file_path, mode="a", encoding="utf-8")
            fh.setLevel(getattr(logging, file_level_name, logging.INFO))
            fh.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
            root.addHandler(fh)
        except OSError:
            logging.warning("[AUDIO-WORKER] Could not open log file %s", file_path, exc_info=True)


def main(argv: Optional[list[str]] = None) -> int:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _configure_worker_logging()
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("Usage: python -m heylook_llm.audio_worker <socket_path>", file=sys.stderr)
        return 2

    # Activate canonical local MLX overlays before any MLX import, matching server.py.
    try:
        from heylook_llm.mlx_overlay import activate_all_overlays

        activate_all_overlays()
    except RuntimeError as exc:
        logging.error("[AUDIO-WORKER] Explicit MLX overlay override failed: %s", exc)
        return 2
    except Exception as exc:
        logging.warning("[AUDIO-WORKER] Overlay activation skipped: %s", exc)

    sock_path = args[0]
    try:
        if os.path.exists(sock_path):
            os.unlink(sock_path)
    except OSError:
        pass

    engine = AudioWorkerEngine()
    server = _AudioUnixServer(sock_path, engine)
    try:
        os.chmod(sock_path, 0o600)
    except OSError:
        pass

    def _handle_sigterm(signum, frame):
        engine.cancel_all()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    # Parent-death pipe: AudioRouter spawns us with stdin=PIPE and keeps it open
    # for the worker's lifetime. If the parent dies for ANY reason -- including
    # SIGKILL -- the OS closes the pipe, os.read() returns b"" immediately, and
    # we shut down instead of surviving as a multi-GB orphan. Use raw os.read()
    # rather than sys.stdin.buffer.read() so the daemon thread never holds
    # CPython's BufferedReader C lock during interpreter finalization.
    if sys.stdin is not None and not sys.stdin.isatty():
        try:
            stdin_fd = sys.stdin.fileno()
        except (AttributeError, ValueError, OSError):
            stdin_fd = None

        if stdin_fd is not None:
            def _watch_parent_eof(fd: int = stdin_fd) -> None:
                try:
                    while os.read(fd, 1):
                        pass
                except OSError:
                    pass
                logging.info("[AUDIO-WORKER] Parent pipe closed (EOF); shutting down.")
                engine.cancel_all()
                server.shutdown()

            threading.Thread(target=_watch_parent_eof, daemon=True).start()

    logging.info("[AUDIO-WORKER] Ready on %s (pid=%d)", sock_path, os.getpid())
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        try:
            os.unlink(sock_path)
        except OSError:
            pass
        logging.info("[AUDIO-WORKER] Shut down cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
