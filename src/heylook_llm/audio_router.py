"""Supervised non-evicting audio worker router for native MLX STT & streaming TTS.

Owns one dedicated child subprocess (``python -m heylook_llm.audio_worker``)
over a private ``0700`` Unix Domain Socket. Lives completely outside
``ModelRouter``'s single-resident-model LLM LRU cache and outside the LLM
``GenerationGate``, so streaming TTS runs concurrently with streaming
``/v1/messages`` and never evicts the resident LLM.

Mirrors ``LlamaServerProvider``'s process-group supervision:
- ``start_new_session=True`` so shutdown/reaping kills the whole child group.
- ``atexit`` backstop in case lifespan shutdown is bypassed.
- Explicit ``shutdown()`` called first in ``api.py`` lifespan teardown.
"""
from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, AsyncIterator, Optional

from heylook_llm.audio_models import (
    DEFAULT_TTS_STREAMING_INTERVAL_S,
    audio_runtime_available,
)
from heylook_llm.audio_worker import (
    FRAME_BYTES,
    FRAME_DONE,
    FRAME_ERROR,
    FRAME_JSON,
    read_frame_async,
    recv_frame_sync,
    send_json_sync,
    write_frame_async,
    write_json_async,
)

logger = logging.getLogger(__name__)

_ACTIVE_AUDIO_PROCS: set[subprocess.Popen] = set()
_ACTIVE_AUDIO_PROCS_LOCK = threading.Lock()


def _kill_orphan_audio_workers() -> None:
    """Reap any audio worker subprocess still registered at interpreter exit."""
    while True:
        with _ACTIVE_AUDIO_PROCS_LOCK:
            if not _ACTIVE_AUDIO_PROCS:
                return
            proc = _ACTIVE_AUDIO_PROCS.pop()
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            if proc.poll() is not None:
                continue
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5)
        except BaseException:
            try:
                if proc.poll() is None:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass


atexit.register(_kill_orphan_audio_workers)


class AudioWorkerError(RuntimeError):
    """Structured error returned by the isolated audio worker."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class AudioRouter:
    """Supervises the isolated MLX audio child worker and routes STT/TTS calls."""

    def __init__(
        self,
        *,
        ready_timeout_s: float = 30.0,
        log_config: Optional[dict[str, Optional[str]]] = None,
    ):
        self._ready_timeout_s = ready_timeout_s
        self._log_config = dict(log_config) if log_config else {}
        # `_lock` guards worker state and is taken on the event loop (status,
        # unload, cancel), so it is only ever held briefly. `_spawn_lock`
        # serializes starts and is held across the readiness wait; it is only
        # taken off the loop (`asyncio.to_thread`).
        self._lock = threading.Lock()
        self._spawn_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._socket_dir: Optional[str] = None
        self._socket_path: Optional[str] = None
        self._loaded_models: dict[str, dict[str, Any]] = {}

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def get_loaded_model_ids(self) -> set[str]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._loaded_models.clear()
                return set()
            return set(self._loaded_models.keys())

    def get_observed_audio_caps(self, model_id: str) -> Optional[dict[str, Any]]:
        """Return observed runtime binding capabilities for a loaded audio model, or None."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._loaded_models.clear()
                return None
            entry = self._loaded_models.get(model_id)
            if not isinstance(entry, dict):
                return None
            caps = entry.get("runtime_caps")
            return dict(caps) if isinstance(caps, dict) else None

    def _ensure_worker_started(self) -> str:
        """Start the child audio worker lazily if not running; return UDS path."""
        if not audio_runtime_available():
            raise AudioWorkerError(
                503,
                "Audio runtime requires mlx-audio>=0.6.9 on macOS. Install with: uv sync",
            )

        with self._spawn_lock:
            with self._lock:
                if self._proc is not None and self._proc.poll() is None and self._socket_path:
                    return self._socket_path

                # Clean up any dead worker state before spawning fresh. A live
                # process here never answered its readiness ping (a startup
                # that raised); stop it rather than leave it orphaned, outside
                # `_lock` so the event loop's status/cancel calls never wait on it.
                stale = self._detach_locked()
            self._stop_detached(*stale)
            with self._lock:
                sock_dir = tempfile.mkdtemp(prefix="heylook-audio-")
                try:
                    os.chmod(sock_dir, 0o700)
                    sock_path = os.path.join(sock_dir, "worker.sock")

                    from heylook_llm.auth import CHILD_ENV_STRIPPED_SECRETS

                    env = os.environ.copy()
                    for secret_key in CHILD_ENV_STRIPPED_SECRETS:
                        env.pop(secret_key, None)
                    env["TOKENIZERS_PARALLELISM"] = "false"
                    if "HEYLOOK_AUDIO_LOG_LEVEL" not in env:
                        console_lvl = self._log_config.get("console_level")
                        if not console_lvl:
                            console_lvl = logging.getLevelName(logging.getLogger().getEffectiveLevel())
                        env["HEYLOOK_AUDIO_LOG_LEVEL"] = str(console_lvl or "INFO").upper()
                    file_lvl = self._log_config.get("file_level")
                    file_path = self._log_config.get("file_path")
                    if file_lvl and file_path:
                        env["HEYLOOK_AUDIO_FILE_LOG_LEVEL"] = str(file_lvl).upper()
                        env["HEYLOOK_AUDIO_LOG_FILE"] = str(file_path)
                    else:
                        env.pop("HEYLOOK_AUDIO_FILE_LOG_LEVEL", None)
                        env.pop("HEYLOOK_AUDIO_LOG_FILE", None)
                    proc = subprocess.Popen(
                        [sys.executable, "-m", "heylook_llm.audio_worker", sock_path],
                        env=env,
                        start_new_session=True,
                        stdin=subprocess.PIPE,
                    )
                except BaseException:
                    shutil.rmtree(sock_dir, ignore_errors=True)
                    raise
                with _ACTIVE_AUDIO_PROCS_LOCK:
                    _ACTIVE_AUDIO_PROCS.add(proc)

                self._proc = proc
                self._socket_dir = sock_dir
                # Published only once the worker answers, so a reader never
                # connects to a worker that is still starting.
                self._socket_path = None

            # Wait for UDS readiness under `_spawn_lock` only, so concurrent
            # callers share the single spawn and the event loop never waits.
            deadline = time.monotonic() + self._ready_timeout_s
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    rc = proc.returncode
                    with self._lock:
                        if self._proc is proc:
                            self._cleanup_dead_locked()
                    raise AudioWorkerError(
                        503, f"Audio worker exited during startup (returncode={rc})"
                    )
                if os.path.exists(sock_path):
                    try:
                        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                            s.settimeout(2.0)
                            s.connect(sock_path)
                            send_json_sync(s, FRAME_JSON, {"op": "ping"})
                            ftype, _ = recv_frame_sync(s)
                            if ftype == FRAME_DONE:
                                with self._lock:
                                    if self._proc is not proc:
                                        raise AudioWorkerError(
                                            503, "Audio worker was stopped while it was starting"
                                        )
                                    self._socket_path = sock_path
                                logger.info(
                                    "[AUDIO] Supervised audio worker ready (pid=%d, sock=%s)",
                                    proc.pid, sock_path,
                                )
                                return sock_path
                    except OSError:
                        pass
                time.sleep(0.05)

            with self._lock:
                stale = self._detach_locked() if self._proc is proc else (None, None)
            self._stop_detached(*stale)
            raise AudioWorkerError(503, "Timed out waiting for audio worker subprocess to start")

    def _cleanup_socket_dir_locked(self) -> None:
        if self._socket_dir:
            shutil.rmtree(self._socket_dir, ignore_errors=True)
            self._socket_dir = None
            self._socket_path = None

    def _cleanup_dead_locked(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:
                pass
            with _ACTIVE_AUDIO_PROCS_LOCK:
                _ACTIVE_AUDIO_PROCS.discard(self._proc)
            self._proc = None
        self._loaded_models.clear()
        self._cleanup_socket_dir_locked()

    def _detach_locked(self) -> tuple[Optional[subprocess.Popen], Optional[str]]:
        """Unpublish the worker (under `_lock`) and hand it back for `_stop_detached`.

        Stopping waits for the process to exit; that wait never happens under
        `_lock`, which the event loop takes for status, unload and cancel.
        """
        proc, sock_dir = self._proc, self._socket_dir
        self._proc = None
        self._socket_dir = None
        self._socket_path = None
        self._loaded_models.clear()
        if proc is not None:
            with _ACTIVE_AUDIO_PROCS_LOCK:
                _ACTIVE_AUDIO_PROCS.discard(proc)
        return proc, sock_dir

    @staticmethod
    def _stop_detached(proc: Optional[subprocess.Popen], sock_dir: Optional[str]) -> None:
        """Signal and reap a detached worker, then remove its socket dir. Never under `_lock`."""
        try:
            if proc is not None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.close()
                except Exception:
                    pass
                try:
                    if proc.poll() is None:
                        pgid = os.getpgid(proc.pid)
                        os.killpg(pgid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            logger.warning("[AUDIO] Audio worker ignored SIGTERM; sending SIGKILL")
                            os.killpg(pgid, signal.SIGKILL)
                            proc.wait(timeout=2.0)
                        except BaseException:
                            try:
                                if proc.poll() is None:
                                    os.killpg(pgid, signal.SIGKILL)
                            except Exception:
                                pass
                except ProcessLookupError:
                    pass
                except Exception:
                    logger.debug("[AUDIO] Error stopping audio worker", exc_info=True)
        finally:
            if sock_dir:
                shutil.rmtree(sock_dir, ignore_errors=True)

    def shutdown(self) -> None:
        """Stop the supervised audio worker cleanly. Never raises."""
        with self._lock:
            stale = self._detach_locked()
        if stale[0] is not None:
            logger.info("[AUDIO] Shutting down isolated audio worker subprocess...")
        self._stop_detached(*stale)

    def cancel_request_sync(self, request_id: str) -> bool:
        """Send out-of-band cancel on a SEPARATE UDS connection immediately.

        Never waits for an active streaming socket or the worker's MLX lock.
        Safe to invoke from an ``AbortEvent`` callback on any thread.
        """
        if not request_id:
            return False
        with self._lock:
            sock_path = self._socket_path if (self._proc is not None and self._proc.poll() is None) else None
        if not sock_path or not os.path.exists(sock_path):
            return False
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(2.0)
                s.connect(sock_path)
                send_json_sync(s, FRAME_JSON, {"op": "cancel", "request_id": request_id})
                ftype, payload = recv_frame_sync(s)
                if ftype == FRAME_DONE and payload:
                    cancelled = bool(json.loads(payload.decode("utf-8")).get("cancelled"))
                    logger.debug("[AUDIO] cancel_request_sync(%s) -> %s", request_id, cancelled)
                    return cancelled
        except (OSError, UnicodeDecodeError, ValueError):
            return False
        return False

    async def invalidate_voice(
        self, *, ref_audio_path: str, model_id: Optional[str] = None
    ) -> bool:
        """Evict cached voice tensors in the live worker (one model or all loaded models)."""
        if not self.is_running:
            return False
        with self._lock:
            sock_path = self._socket_path
        if not sock_path or not os.path.exists(sock_path):
            return False
        try:
            reader, writer = await asyncio.open_unix_connection(sock_path)
        except OSError:
            return False
        try:
            await write_json_async(writer, FRAME_JSON, {
                "op": "invalidate_voice",
                "model_id": model_id,
                "ref_audio_path": ref_audio_path,
            })
            ftype, payload = await read_frame_async(reader)
            if ftype == FRAME_DONE and payload:
                removed = int(json.loads(payload.decode("utf-8")).get("removed", 0))
                logger.debug(
                    "[AUDIO] invalidate_voice(%s, %s) -> removed=%d",
                    model_id or "*", ref_audio_path, removed,
                )
                return removed > 0
            return False
        except (OSError, asyncio.IncompleteReadError, UnicodeDecodeError, ValueError):
            return False
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    def collect_metrics_sync(self) -> dict[str, dict[str, Any]]:
        """Query the live worker for per-model metrics (non-blocking if stopped)."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None or not self._socket_path:
                self._loaded_models.clear()
                return {}
            sock_path = self._socket_path
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(1.5)
                s.connect(sock_path)
                send_json_sync(s, FRAME_JSON, {"op": "metrics"})
                ftype, payload = recv_frame_sync(s)
                if ftype != FRAME_DONE:
                    return {}
                data = json.loads(payload.decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return {}

        rss_mb = data.get("rss_mb")
        models = data.get("models") or {}
        with self._lock:
            merged: dict[str, dict[str, Any]] = {}
            for mid, info in models.items():
                prev = self._loaded_models.get(mid) or {}
                item = dict(info) if isinstance(info, dict) else {}
                if "runtime_caps" not in item and "runtime_caps" in prev:
                    item["runtime_caps"] = prev["runtime_caps"]
                merged[mid] = item
            self._loaded_models = merged
        return {
            mid: {
                "memory_mb": rss_mb,
                "memory_source": "audio_worker_rss",
                "requests_active": int(info.get("requests_active", 0)),
                "requests_queued": 0,
            }
            for mid, info in models.items()
        }

    @staticmethod
    def _decode_json_frame(payload: bytes, context: str) -> dict[str, Any]:
        if not payload:
            return {}
        try:
            data = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise AudioWorkerError(
                502, f"Audio worker returned malformed JSON during {context}: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise AudioWorkerError(
                502, f"Audio worker returned non-object JSON during {context}"
            )
        return data

    async def load_model(
        self, *, model_id: str, model_path: str, kind: str, warm: bool = False
    ) -> dict[str, Any]:
        sock_path = await asyncio.to_thread(self._ensure_worker_started)
        try:
            reader, writer = await asyncio.open_unix_connection(sock_path)
        except OSError as exc:
            raise AudioWorkerError(502, f"Audio worker connection failed during load: {exc}") from exc
        try:
            await write_json_async(writer, FRAME_JSON, {
                "op": "load",
                "model_id": model_id,
                "model_path": model_path,
                "kind": kind,
                "warm": warm,
            })
            ftype, payload = await read_frame_async(reader)
            data = self._decode_json_frame(payload, "load")
            if ftype == FRAME_ERROR:
                raise AudioWorkerError(int(data.get("status", 500)), str(data.get("detail", "Load failed")))
            with self._lock:
                prev = self._loaded_models.get(model_id) or {}
                entry: dict[str, Any] = {"kind": kind}
                if isinstance(data.get("runtime_caps"), dict):
                    entry["runtime_caps"] = data["runtime_caps"]
                elif isinstance(prev.get("runtime_caps"), dict):
                    entry["runtime_caps"] = prev["runtime_caps"]
                self._loaded_models[model_id] = entry
            return data
        except (OSError, asyncio.IncompleteReadError) as exc:
            raise AudioWorkerError(502, f"Audio worker disconnected during load: {exc}") from exc
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def unload_model(self, model_id: Optional[str] = None) -> list[str]:
        if not self.is_running:
            return []
        with self._lock:
            sock_path = self._socket_path
        if not sock_path:
            return []
        try:
            reader, writer = await asyncio.open_unix_connection(sock_path)
        except OSError:
            return []
        try:
            await write_json_async(writer, FRAME_JSON, {"op": "unload", "model_id": model_id})
            ftype, payload = await read_frame_async(reader)
            data = self._decode_json_frame(payload, "unload")
            if ftype == FRAME_ERROR:
                raise AudioWorkerError(int(data.get("status", 500)), str(data.get("detail", "Unload failed")))
            unloaded = list(data.get("unloaded") or [])
            with self._lock:
                for mid in unloaded:
                    self._loaded_models.pop(mid, None)
            return unloaded
        except (OSError, asyncio.IncompleteReadError):
            return []
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def transcribe(
        self,
        *,
        request_id: str,
        model_id: str,
        model_path: str,
        wav_bytes: bytes,
        language: Optional[str] = None,
    ) -> dict[str, Any]:
        sock_path = await asyncio.to_thread(self._ensure_worker_started)
        try:
            reader, writer = await asyncio.open_unix_connection(sock_path)
        except OSError as exc:
            raise AudioWorkerError(502, f"Audio worker connection failed during transcription: {exc}") from exc
        try:
            await write_json_async(writer, FRAME_JSON, {
                "op": "transcribe",
                "request_id": request_id,
                "model_id": model_id,
                "model_path": model_path,
                "language": language,
            })
            await write_frame_async(writer, FRAME_BYTES, wav_bytes)
            ftype, payload = await read_frame_async(reader)
            data = self._decode_json_frame(payload, "transcription")
            if ftype == FRAME_ERROR:
                raise AudioWorkerError(int(data.get("status", 500)), str(data.get("detail", "Transcription failed")))
            with self._lock:
                self._loaded_models[model_id] = {"kind": "stt"}
            return data
        except (OSError, asyncio.IncompleteReadError) as exc:
            raise AudioWorkerError(502, f"Audio worker disconnected during transcription: {exc}") from exc
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def open_speech_stream(
        self,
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
        instruct: Optional[str] = None,
        prosody: Optional[dict[str, float]] = None,
        prosody_end: Optional[dict[str, float]] = None,
        response_format: str,
        stream: bool,
        streaming_interval: float = DEFAULT_TTS_STREAMING_INTERVAL_S,
        language: Optional[str] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        subtalker_temperature: Optional[float] = None,
        subtalker_top_k: Optional[int] = None,
        subtalker_top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> tuple[dict[str, Any], AsyncIterator[tuple[str, Any]]]:
        """Connect to the worker, read the initial audio header, and return
        ``(header_meta, event_stream)`` yielding ``("chunk", bytes)`` and
        finally ``("done", summary_dict)``.
        """
        sock_path = await asyncio.to_thread(self._ensure_worker_started)
        try:
            reader, writer = await asyncio.open_unix_connection(sock_path)
        except OSError as exc:
            raise AudioWorkerError(502, f"Audio worker connection failed opening speech stream: {exc}") from exc
        try:
            await write_json_async(writer, FRAME_JSON, {
                "op": "speech",
                "request_id": request_id,
                "model_id": model_id,
                "model_path": model_path,
                "text": text,
                "speaker": speaker,
                "ref_audio_path": ref_audio_path,
                "has_inline_ref_audio": ref_audio_bytes is not None,
                "ref_audio_suffix": ref_audio_suffix,
                "ref_text": ref_text,
                "instruct": instruct,
                "prosody": prosody,
                "prosody_end": prosody_end,
                "response_format": response_format,
                "stream": stream,
                "streaming_interval": streaming_interval,
                "language": language,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "subtalker_temperature": subtalker_temperature,
                "subtalker_top_k": subtalker_top_k,
                "subtalker_top_p": subtalker_top_p,
                "repetition_penalty": repetition_penalty,
                "seed": seed,
            })
            if ref_audio_bytes is not None:
                await write_frame_async(writer, FRAME_BYTES, ref_audio_bytes)

            ftype, payload = await read_frame_async(reader)
            data = self._decode_json_frame(payload, "speech open")
            if ftype == FRAME_ERROR:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
                raise AudioWorkerError(int(data.get("status", 500)), str(data.get("detail", "Speech failed")))
            if ftype != FRAME_JSON:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
                raise AudioWorkerError(500, "Audio worker did not return speech metadata header")
            with self._lock:
                prev = self._loaded_models.get(model_id) or {}
                entry: dict[str, Any] = {"kind": "tts"}
                if isinstance(data.get("runtime_caps"), dict):
                    entry["runtime_caps"] = data["runtime_caps"]
                elif isinstance(prev.get("runtime_caps"), dict):
                    entry["runtime_caps"] = prev["runtime_caps"]
                self._loaded_models[model_id] = entry
        except (OSError, asyncio.IncompleteReadError) as exc:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            raise AudioWorkerError(502, f"Audio worker disconnected opening speech stream: {exc}") from exc
        except BaseException:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            raise

        async def _events() -> AsyncIterator[tuple[str, Any]]:
            try:
                while True:
                    try:
                        ftype, payload = await read_frame_async(reader)
                    except asyncio.IncompleteReadError as exc:
                        # No DONE frame: the worker died, dropped a stalled
                        # client, or was cancelled. Never a normal end.
                        raise AudioWorkerError(502, "audio worker closed the speech stream before it finished") from exc
                    if ftype == FRAME_BYTES:
                        yield ("chunk", payload)
                    elif ftype == FRAME_DONE:
                        summary = self._decode_json_frame(payload, "speech done")
                        yield ("done", summary)
                        return
                    elif ftype == FRAME_ERROR:
                        err = self._decode_json_frame(payload, "speech error")
                        raise AudioWorkerError(
                            int(err.get("status", 500)),
                            str(err.get("detail", "Speech stream failed")),
                        )
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass

        return data, _events()
