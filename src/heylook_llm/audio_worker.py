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


# ---------------------------------------------------------------------------
# Sync socket framing (used inside the worker subprocess)
# ---------------------------------------------------------------------------

def send_frame_sync(sock: socket.socket, frame_type: int, payload: bytes) -> None:
    sock.sendall(FRAME_HEADER.pack(frame_type, len(payload)) + payload)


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
# Audio encoding / decoding helpers (pure numpy + soundfile/wave, no MLX)
# ---------------------------------------------------------------------------

def float_to_pcm16_bytes(audio: Any) -> bytes:
    """Convert a 1D/2D float waveform (mx.array or ndarray) to raw int16le mono PCM.

    Produces containerless signed 16-bit little-endian PCM bytes with zero
    RIFF/WAV headers.
    """
    arr = np.asarray(audio, dtype=np.float32)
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
    try:
        import soundfile as sf

        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        return arr, int(sr)
    except Exception as sf_exc:
        # Fall back to stdlib wave for simple PCM WAV files if soundfile fails.
        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
            if sampwidth != 2:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")
            arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            if n_channels > 1:
                arr = arr.reshape(-1, n_channels).mean(axis=1)
            return arr, int(sr)
        except Exception:
            raise ValueError(f"Invalid or unsupported WAV audio: {sf_exc}") from sf_exc


def _worker_rss_mb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Worker engine (non-evicting resident STT + TTS pool inside the child process)
# ---------------------------------------------------------------------------

class AudioWorkerEngine:
    """Owns resident MLX audio models and executes STT/TTS requests."""

    def __init__(self) -> None:
        self._infer_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._models: dict[str, dict[str, Any]] = {}
        self._active_counts: dict[str, int] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        # Bounded ring of pre-cancelled request IDs (handles cancel arriving
        # just before the speech handler registers its event).
        self._early_cancels: dict[str, float] = {}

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
            self._cancel_events[request_id] = ev
        return ev

    def _unregister_cancel(self, request_id: str) -> None:
        if not request_id:
            return
        with self._state_lock:
            self._cancel_events.pop(request_id, None)

    def cancel_request(self, request_id: str) -> bool:
        """Out-of-band cancel: never waits for _infer_lock."""
        if not request_id:
            return False
        with self._state_lock:
            ev = self._cancel_events.get(request_id)
            if ev is not None:
                ev.set()
                return True
            self._early_cancels[request_id] = time.monotonic()
            return False

    def metrics(self) -> dict[str, Any]:
        with self._state_lock:
            models = {
                mid: {
                    "kind": info["kind"],
                    "sample_rate": info["sample_rate"],
                    "requests_active": self._active_counts.get(mid, 0),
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
        if kind == "stt":
            from mlx_audio.stt import load as stt_load

            model = stt_load(model_path)
            pre = getattr(model, "preprocessor_config", None)
            sample_rate = int(getattr(pre, "sample_rate", 16000) or 16000)
        elif kind == "tts":
            from mlx_audio.tts import load as tts_load

            model = tts_load(model_path)
            sample_rate = int(getattr(model, "sample_rate", 24000) or 24000)
        else:
            raise ValueError(f"Unsupported audio kind: {kind}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logging.info("[AUDIO-WORKER] Loaded '%s' (%s, %d Hz) in %.1f ms", model_id, kind, sample_rate, elapsed_ms)
        entry = {
            "model": model,
            "model_path": model_path,
            "kind": kind,
            "sample_rate": sample_rate,
        }
        with self._state_lock:
            self._models[model_id] = entry
        return entry

    def load_model(self, model_id: str, model_path: str, kind: str, *, warm: bool = False) -> dict[str, Any]:
        with self._infer_lock:
            entry = self._ensure_loaded_locked(model_id, model_path, kind)
            result: dict[str, Any] = {"status": "loaded", "model_id": model_id}
            if warm:
                t0 = time.perf_counter()
                try:
                    import mlx.core as mx

                    if kind == "stt":
                        sr = entry["sample_rate"]
                        silence = mx.zeros((sr // 2,), dtype=mx.bfloat16)
                        entry["model"].generate(silence)
                    else:
                        warm_kwargs: dict[str, Any] = {
                            "text": "Hi.",
                            "stream": True,
                            "streaming_interval": 0.16,
                            "max_tokens": 24,
                        }
                        speakers = getattr(entry["model"], "supported_speakers", None) or []
                        if speakers:
                            warm_kwargs["voice"] = speakers[0]
                        gen = entry["model"].generate(**warm_kwargs)
                        try:
                            for _ in gen:
                                break
                        finally:
                            gen.close()
                    mx.clear_cache()
                    result["warmed"] = True
                    result["warm_ms"] = int((time.perf_counter() - t0) * 1000)
                except Exception as exc:
                    result["warmed"] = False
                    result["warm_error"] = str(exc)[:500]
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
    ) -> dict[str, Any]:
        cancel_ev = self._register_cancel(request_id)
        try:
            samples, sr = decode_wav_bytes(wav_bytes)
            if samples.size == 0 or sr <= 0:
                raise ValueError("Audio contains no samples")
            duration_s = float(samples.size) / float(sr)

            if cancel_ev.is_set():
                raise InterruptedError("STT request cancelled")

            self._inc_active(model_id, 1)
            try:
                with self._infer_lock:
                    if cancel_ev.is_set():
                        raise InterruptedError("STT request cancelled")
                    entry = self._ensure_loaded_locked(model_id, model_path, "stt")
                    model = entry["model"]
                    target_sr = entry["sample_rate"]
                    if sr != target_sr:
                        from mlx_audio.stt.utils import resample_audio

                        samples = np.asarray(resample_audio(samples, sr, target_sr), dtype=np.float32)

                    import mlx.core as mx

                    t0 = time.perf_counter()
                    audio_mx = mx.array(samples, dtype=mx.bfloat16)
                    kwargs: dict[str, Any] = {}
                    # Forward language only if the underlying model accepts it.
                    if language:
                        import inspect

                        sig = inspect.signature(model.generate)
                        if "language" in sig.parameters:
                            kwargs["language"] = language
                    res = model.generate(audio_mx, **kwargs)
                    mx.clear_cache()
                    latency_ms = (time.perf_counter() - t0) * 1000.0
            finally:
                self._inc_active(model_id, -1)

            text = str(getattr(res, "text", res) or "").strip()
            detected_lang = str(language or getattr(res, "language", None) or "en")
            rtf = (latency_ms / 1000.0) / duration_s if duration_s > 0 else 0.0
            return {
                "text": text,
                "language": detected_lang,
                "duration_s": round(duration_s, 4),
                "performance": {
                    "latency_ms": round(latency_ms, 2),
                    "rtf": round(rtf, 4),
                    "model": model_id,
                },
                "memory_mb": _worker_rss_mb(),
            }
        finally:
            self._unregister_cancel(request_id)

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
        response_format: str,
        stream: bool,
        streaming_interval: float,
    ) -> None:
        cancel_ev = self._register_cancel(request_id)
        try:
            if cancel_ev.is_set():
                send_json_sync(sock, FRAME_ERROR, {"status": 409, "detail": "Speech request cancelled"})
                return

            with tempfile.TemporaryDirectory(prefix="heylook-audio-ref-") as tmpdir:
                effective_ref_path = ref_audio_path
                if ref_audio_bytes is not None:
                    suffix = ref_audio_suffix if ref_audio_suffix.startswith(".") else ".wav"
                    ref_file = Path(tmpdir) / f"ref{suffix}"
                    ref_file.write_bytes(ref_audio_bytes)
                    effective_ref_path = str(ref_file)

                self._inc_active(model_id, 1)
                try:
                    with self._infer_lock:
                        if cancel_ev.is_set():
                            send_json_sync(sock, FRAME_ERROR, {"status": 409, "detail": "Speech request cancelled"})
                            return
                        entry = self._ensure_loaded_locked(model_id, model_path, "tts")
                        model = entry["model"]
                        sample_rate = entry["sample_rate"]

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

                        t0 = time.perf_counter()
                        ttfa_ms: Optional[float] = None
                        total_samples = 0
                        chunk_count = 0
                        cancelled = False

                        if stream and response_format == "pcm":
                            # Send stream header frame first so the parent can
                            # populate X-Audio-Sample-Rate / X-Audio-Channels.
                            send_json_sync(sock, FRAME_JSON, {
                                "sample_rate": sample_rate,
                                "channels": 1,
                            })
                            gen = model.generate(**gen_kwargs)
                            try:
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
                                    total_samples += len(pcm_bytes) // 2
                                    chunk_count += 1
                                    try:
                                        send_frame_sync(sock, FRAME_BYTES, pcm_bytes)
                                    except (BrokenPipeError, ConnectionResetError, OSError):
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
                                try:
                                    import mlx.core as mx

                                    mx.clear_cache()
                                except Exception:
                                    pass

                            total_ms = (time.perf_counter() - t0) * 1000.0
                            audio_s = total_samples / float(sample_rate) if sample_rate > 0 else 0.0
                            rtf = (total_ms / 1000.0) / audio_s if audio_s > 0 else 0.0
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
                                        "cancelled": False,
                                        "memory_mb": _worker_rss_mb(),
                                    })
                                except (BrokenPipeError, ConnectionResetError, OSError):
                                    pass
                            return

                        # Non-streaming: collect all segments, then emit one payload.
                        parts: list[np.ndarray] = []
                        gen = model.generate(**gen_kwargs)
                        try:
                            for res in gen:
                                if cancel_ev.is_set():
                                    cancelled = True
                                    break
                                audio = getattr(res, "audio", None)
                                if audio is None:
                                    continue
                                arr = np.asarray(audio, dtype=np.float32)
                                if arr.ndim > 1:
                                    arr = arr.reshape(-1) if min(arr.shape) == 1 else arr.mean(axis=-1)
                                if arr.size:
                                    parts.append(arr)
                        finally:
                            try:
                                gen.close()
                            except Exception:
                                pass
                            try:
                                import mlx.core as mx

                                mx.clear_cache()
                            except Exception:
                                pass

                        if cancelled:
                            send_json_sync(sock, FRAME_ERROR, {"status": 409, "detail": "Speech request cancelled"})
                            return

                        full_audio = np.concatenate(parts) if parts else np.zeros((0,), dtype=np.float32)
                        total_ms = (time.perf_counter() - t0) * 1000.0
                        audio_s = full_audio.size / float(sample_rate) if sample_rate > 0 else 0.0
                        rtf = (total_ms / 1000.0) / audio_s if audio_s > 0 else 0.0
                        out_bytes = (
                            encode_wav_bytes(full_audio, sample_rate)
                            if response_format == "wav"
                            else float_to_pcm16_bytes(full_audio)
                        )
                        send_json_sync(sock, FRAME_JSON, {
                            "sample_rate": sample_rate,
                            "channels": 1,
                        })
                        send_frame_sync(sock, FRAME_BYTES, out_bytes)
                        send_json_sync(sock, FRAME_DONE, {
                            "sample_rate": sample_rate,
                            "channels": 1,
                            "ttfa_ms": round(total_ms, 2),
                            "total_ms": round(total_ms, 2),
                            "audio_duration_s": round(audio_s, 4),
                            "rtf": round(rtf, 4),
                            "chunks": 1,
                            "cancelled": False,
                            "memory_mb": _worker_rss_mb(),
                        })
                finally:
                    self._inc_active(model_id, -1)
        except Exception as exc:
            logging.exception("[AUDIO-WORKER] Speech synthesis failed")
            status = 422 if isinstance(exc, ValueError) else 500
            try:
                send_json_sync(sock, FRAME_ERROR, {"status": status, "detail": str(exc)})
            except OSError:
                pass
        finally:
            self._unregister_cancel(request_id)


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

            if op == "load":
                res = engine.load_model(
                    model_id=str(req["model_id"]),
                    model_path=str(req["model_path"]),
                    kind=str(req["kind"]),
                    warm=bool(req.get("warm", False)),
                )
                send_json_sync(sock, FRAME_DONE, res)
                return

            if op == "unload":
                unloaded = engine.unload_model(req.get("model_id"))
                send_json_sync(sock, FRAME_DONE, {"unloaded": unloaded})
                return

            if op == "transcribe":
                btype, wav_bytes = recv_frame_sync(sock)
                if btype != FRAME_BYTES:
                    send_json_sync(sock, FRAME_ERROR, {"status": 400, "detail": "Expected audio bytes frame"})
                    return
                res = engine.transcribe(
                    request_id=str(req.get("request_id") or ""),
                    model_id=str(req["model_id"]),
                    model_path=str(req["model_path"]),
                    wav_bytes=wav_bytes,
                    language=req.get("language"),
                )
                send_json_sync(sock, FRAME_DONE, res)
                return

            if op == "speech":
                ref_bytes: Optional[bytes] = None
                if req.get("has_inline_ref_audio"):
                    btype, ref_bytes = recv_frame_sync(sock)
                    if btype != FRAME_BYTES:
                        send_json_sync(sock, FRAME_ERROR, {"status": 400, "detail": "Expected ref_audio bytes frame"})
                        return
                engine.synthesize_to_socket(
                    sock,
                    request_id=str(req.get("request_id") or ""),
                    model_id=str(req["model_id"]),
                    model_path=str(req["model_path"]),
                    text=str(req["text"]),
                    speaker=req.get("speaker"),
                    ref_audio_path=req.get("ref_audio_path"),
                    ref_audio_bytes=ref_bytes,
                    ref_audio_suffix=str(req.get("ref_audio_suffix") or ".wav"),
                    ref_text=req.get("ref_text"),
                    instruct=req.get("instruct"),
                    response_format=str(req.get("response_format") or "pcm"),
                    stream=bool(req.get("stream", True)),
                    streaming_interval=float(req.get("streaming_interval", 0.16)),
                )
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


def main(argv: Optional[list[str]] = None) -> int:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    logging.basicConfig(
        level=os.environ.get("HEYLOOK_AUDIO_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("Usage: python -m heylook_llm.audio_worker <socket_path>", file=sys.stderr)
        return 2

    # Activate canonical local MLX overlays before any MLX import, matching server.py.
    try:
        from heylook_llm.mlx_overlay import activate_all_overlays

        activate_all_overlays()
    except Exception:
        logging.debug("Audio worker overlay activation skipped", exc_info=True)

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
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    # Parent-death pipe: AudioRouter spawns us with stdin=PIPE and keeps it open
    # for the worker's lifetime. If the parent dies for ANY reason -- including
    # SIGKILL -- the OS closes the pipe, read() returns EOF immediately, and we
    # shut down instead of surviving as a multi-GB orphan.
    if sys.stdin is not None and not sys.stdin.isatty():
        def _watch_parent_eof() -> None:
            try:
                while sys.stdin.buffer.read(1):
                    pass
            except Exception:
                pass
            logging.info("[AUDIO-WORKER] Parent pipe closed (EOF); shutting down.")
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
