"""Supervised non-evicting CoreAI ANE worker router for Apple Neural Engine STT and embeddings.

Supervises one dedicated ``heylook-coreai-worker`` subprocess (built from the
Swift CoreAI CLI) over loopback HTTP on an ephemeral ``127.0.0.1`` port. Lives
outside ``ModelRouter``'s single-resident-model LLM LRU cache and outside the
LLM ``GenerationGate``, so ANE speech transcription and multimodal embeddings
run concurrently with GPU LLM streaming with zero Metal contention and zero
LLM eviction.

Mirrors ``AudioRouter`` and ``LlamaServerProvider`` process-group supervision:
- ``start_new_session=True`` so shutdown/reaping kills the whole child group.
- ``stdin=subprocess.PIPE`` + ``HEYLOOK_EXIT_ON_STDIN_EOF=1`` so the child
  exits immediately if the parent dies unexpectedly.
- ``atexit`` backstop in case lifespan shutdown is bypassed.
- Explicit ``shutdown()`` called in ``api.py`` lifespan teardown.
"""
from __future__ import annotations

import asyncio
import atexit
import base64
from collections import OrderedDict
import http.client
import io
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
import urllib.parse
import wave
from pathlib import Path
from typing import Any, Optional

from heylook_llm.audio_router import AudioWorkerError
from heylook_llm.subprocess_lifecycle import close_socket_safely, terminate_process_group

logger = logging.getLogger(__name__)

DEFAULT_COREAI_WORKER_BIN = "~/.heylook/bin/heylook-coreai-worker"
COREAI_WORKER_BIN_ENV = "HEYLOOK_COREAI_WORKER_BIN"
COREAI_WORKER_MAX_LOADED_MODELS = 4
_MAX_CANCELLED_IDS = 256

_ACTIVE_COREAI_PROCS: set[subprocess.Popen] = set()
_ACTIVE_COREAI_PROCS_LOCK = threading.Lock()


def _kill_orphan_coreai_workers() -> None:
    """Reap any CoreAI worker subprocess still registered at interpreter exit."""
    while True:
        with _ACTIVE_COREAI_PROCS_LOCK:
            if not _ACTIVE_COREAI_PROCS:
                return
            proc = _ACTIVE_COREAI_PROCS.pop()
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


atexit.register(_kill_orphan_coreai_workers)


def coreai_worker_binary() -> Optional[Path]:
    """Return the executable path for ``heylook-coreai-worker``, or None."""
    raw = os.environ.get(COREAI_WORKER_BIN_ENV) or DEFAULT_COREAI_WORKER_BIN
    candidate = Path(raw).expanduser()
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    return None


def coreai_runtime_available() -> bool:
    """True on macOS when the CoreAI ANE worker binary is installed."""
    return sys.platform == "darwin" and coreai_worker_binary() is not None


def _wav_duration_seconds(wav_bytes: bytes) -> float:
    """Best-effort WAV duration in seconds using stdlib ``wave``."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            if rate > 0 and frames > 0:
                return float(frames) / float(rate)
    except Exception:
        pass
    return 0.0


def _make_silence_wav_16k(duration_s: float = 0.5) -> bytes:
    """Synthesize a short 16 kHz mono 16-bit PCM silence WAV for ANE warmup."""
    sample_rate = 16000
    n_samples = max(1, int(sample_rate * duration_s))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)
    return buf.getvalue()


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def collect_coreai_models_from_config(app_config: Any) -> dict[str, str]:
    """Derive ``{model_id: resolved_model_path}`` for all CoreAI ANE models in ``app_config``.

    Includes both CoreAI ANE STT bundles and standalone CoreML ANE embedding
    bundles so the worker's ``worker.toml`` knows every ANE model up front and
    loading a second ANE model never restarts the worker or evicts the first.
    """
    from heylook_llm.audio_models import audio_info, is_coreai_audio
    from heylook_llm.capabilities import config_dict
    from heylook_llm.embedding_models import embedding_info, is_coreai_embedding

    models = getattr(app_config, "models", None) or ()
    out: dict[str, str] = {}
    for mc in models:
        cfg = config_dict(mc.config)
        mpath = cfg.get("model_path")
        if not mpath:
            continue
        ainfo = audio_info(mc.provider, cfg)
        if is_coreai_audio(ainfo):
            out[mc.id] = str(Path(str(mpath)).expanduser().resolve())
            continue
        einfo = embedding_info(mc.provider, cfg)
        if is_coreai_embedding(einfo):
            out[mc.id] = str(Path(str(mpath)).expanduser().resolve())
    return out


def _write_worker_toml(work_dir: str, models: dict[str, str]) -> str:
    """Write a minimal isolated ``worker.toml`` for the CoreAI child process."""
    lines = [
        'host = "127.0.0.1"',
        f"max_loaded_models = {COREAI_WORKER_MAX_LOADED_MODELS}",
        "",
    ]
    for mid, mpath in sorted(models.items()):
        lines.extend([
            "[[models]]",
            f"id = {json.dumps(mid)}",
            'provider = "coreai"',
            f"model_path = {json.dumps(mpath)}",
            'compute_unit = "ane"',
            "",
        ])
    toml_path = os.path.join(work_dir, "worker.toml")
    with open(toml_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return toml_path


def _proc_rss_mb(pid: int) -> float:
    try:
        import psutil

        return round(psutil.Process(pid).memory_info().rss / (1024.0 * 1024.0), 1)
    except Exception:
        return 0.0


class CoreAIRouter:
    """Supervises the isolated CoreAI ANE child worker and routes STT and embedding calls."""

    def __init__(
        self,
        *,
        ready_timeout_s: float = 30.0,
        worker_bin: Optional[Path] = None,
    ):
        self._ready_timeout_s = ready_timeout_s
        self._worker_bin = worker_bin
        # `_lock` guards worker state and is taken on the event loop (status,
        # unload, cancel), so it is only ever held briefly. `_spawn_lock`
        # serializes start/restart and is held across the readiness wait; it is
        # only taken off the loop (`asyncio.to_thread`).
        self._lock = threading.Lock()
        self._spawn_lock = threading.RLock()
        self._inflight_lock = threading.Lock()
        self._inflight_cv = threading.Condition(self._inflight_lock)
        self._proc: Optional[subprocess.Popen] = None
        self._port: Optional[int] = None
        self._work_dir: Optional[str] = None
        self._registered_models: dict[str, str] = {}
        self._active_worker_models: dict[str, str] = {}
        self._loaded_models: dict[str, dict[str, Any]] = {}
        self._requests_active: dict[str, int] = {}
        self._active_conns: dict[str, set[http.client.HTTPConnection]] = {}
        self._cancelled_requests: OrderedDict[str, None] = OrderedDict()
        self._shutting_down: bool = False

    def sync_registered_models(self, models: dict[str, str]) -> None:
        """Pre-register known CoreAI ANE models without disturbing a running worker.

        All known CoreAI models are written into ``worker.toml`` on the next
        worker start so STT and ANE embeddings coexist in the same process
        without triggering a restart/eviction when the second model is first used.
        """
        resolved = {
            str(mid): str(Path(str(mpath)).expanduser().resolve())
            for mid, mpath in (models or {}).items()
            if mid and mpath
        }
        with self._lock:
            self._registered_models.update(resolved)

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

    def _build_worker_env(self, work_dir: str, toml_path: str) -> dict[str, str]:
        from heylook_llm.auth import CHILD_ENV_STRIPPED_SECRETS

        env = os.environ.copy()
        for secret_key in CHILD_ENV_STRIPPED_SECRETS:
            env.pop(secret_key, None)
        env["HEYLOOK_CONFIG"] = toml_path
        env["HEYLOOK_STORE_DB_PATH"] = os.path.join(work_dir, "heylook.sqlite")
        env["HEYLOOK_VECTOR_DB_PATH"] = os.path.join(work_dir, "heylook_vectors.sqlite")
        env["HEYLOOK_READONLY_MODEL_CONFIG"] = "1"
        env["HEYLOOK_EXIT_ON_STDIN_EOF"] = "1"
        return env

    def _ensure_worker_started(self, model_id: str, model_path: str) -> str:
        """Start (or reconfigure) the CoreAI worker lazily; return loopback base URL."""
        worker_bin = self._worker_bin if self._worker_bin is not None else coreai_worker_binary()
        if worker_bin is None:
            raise AudioWorkerError(
                503,
                f"CoreAI ANE worker binary not found at {DEFAULT_COREAI_WORKER_BIN} "
                f"(or {COREAI_WORKER_BIN_ENV}).",
            )

        resolved_path = str(Path(model_path).expanduser().resolve())
        with self._spawn_lock:
            if self._shutting_down:
                raise AudioWorkerError(503, "CoreAI router is shutting down")
            with self._lock:
                if (
                    self._proc is not None
                    and self._proc.poll() is None
                    and self._port is not None
                    and self._active_worker_models.get(model_id) == resolved_path
                ):
                    return f"http://127.0.0.1:{self._port}"
                self._registered_models[model_id] = resolved_path
                restarting = self._proc is not None and self._proc.poll() is None

            if restarting:
                # A restart kills every request on the worker. Wait for the
                # counted ones to finish; no new one can start meanwhile, since
                # `_start_counted` needs `_spawn_lock`.
                with self._inflight_cv:
                    drained = self._inflight_cv.wait_for(
                        lambda: not any(self._requests_active.values()),
                        timeout=self._ready_timeout_s,
                    )
                if not drained:
                    raise AudioWorkerError(
                        503,
                        f"CoreAI worker is busy; it restarts to add '{model_id}' once "
                        "in-flight requests finish. Retry shortly.",
                    )

            with self._lock:
                # The old worker is stopped outside `_lock` (see _detach_locked).
                stale = self._detach_locked()
            self._stop_detached(*stale)
            with self._lock:
                work_dir = tempfile.mkdtemp(prefix="heylook-coreai-")
                try:
                    os.chmod(work_dir, 0o700)
                    worker_models = dict(self._registered_models)
                    toml_path = _write_worker_toml(work_dir, worker_models)
                    stderr_path = os.path.join(work_dir, "worker.stderr.log")
                    port = _pick_free_port()
                    env = self._build_worker_env(work_dir, toml_path)

                    # File-backed stderr (never subprocess.PIPE): an undrained pipe
                    # would deadlock the worker once macOS's 64 KB buffer fills.
                    with open(stderr_path, "wb") as stderr_fh:
                        proc = subprocess.Popen(
                            [str(worker_bin), "serve", str(port)],
                            env=env,
                            cwd=work_dir,
                            start_new_session=True,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL,
                            stderr=stderr_fh,
                        )
                except BaseException:
                    shutil.rmtree(work_dir, ignore_errors=True)
                    raise
                with _ACTIVE_COREAI_PROCS_LOCK:
                    _ACTIVE_COREAI_PROCS.add(proc)

                self._proc = proc
                # `_port` is published only once the worker answers, so a
                # reader never connects to a worker that is still starting.
                self._port = None
                self._work_dir = work_dir
                self._active_worker_models = worker_models

            base_url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + self._ready_timeout_s
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    rc = proc.returncode
                    stderr_tail = ""
                    try:
                        raw_err = Path(stderr_path).read_bytes()
                        stderr_tail = raw_err.decode("utf-8", errors="replace")[-400:].strip()
                    except Exception:
                        pass
                    with self._lock:
                        if self._proc is proc:
                            self._cleanup_dead_locked()
                    detail = f"CoreAI worker exited during startup (returncode={rc})"
                    if stderr_tail:
                        detail = f"{detail}: {stderr_tail}"
                    raise AudioWorkerError(503, detail)
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
                    try:
                        conn.request("GET", "/v1/models", headers={"Accept": "application/json"})
                        resp = conn.getresponse()
                        resp.read()
                        if resp.status == 200:
                            with self._lock:
                                if self._proc is not proc:
                                    raise AudioWorkerError(
                                        503, "CoreAI worker was stopped while it was starting"
                                    )
                                self._port = port
                            logger.info(
                                "[COREAI] Supervised CoreAI ANE worker ready (pid=%d, port=%d)",
                                proc.pid, port,
                            )
                            return base_url
                    finally:
                        conn.close()
                except AudioWorkerError:
                    raise
                except Exception:
                    pass
                time.sleep(0.05)

            with self._lock:
                stale = self._detach_locked() if self._proc is proc else (None, None)
            self._stop_detached(*stale)
            raise AudioWorkerError(503, "Timed out waiting for CoreAI ANE worker subprocess to start")

    def _start_counted(
        self,
        model_id: str,
        model_path: str,
        request_id: str,
        abort_box: Optional[dict[str, bool]] = None,
    ) -> str:
        """Start the worker if needed and count one request against it, atomically.

        Counting under `_spawn_lock` closes the window between getting the URL
        and being counted, in which a restart for another model would kill the
        request without waiting for it. ``abort_box`` (guarded by
        ``_inflight_lock``) closes the ``CancelledError`` window around
        ``asyncio.to_thread(_start_counted, ...)`` so a cancelled coroutine can
        never leak ``_requests_active[model_id]``.
        """
        with self._spawn_lock:
            base_url = self._ensure_worker_started(model_id, model_path)
            with self._inflight_lock:
                if (
                    (abort_box is not None and abort_box.get("cancelled"))
                    or request_id in self._cancelled_requests
                ):
                    self._cancelled_requests.pop(request_id, None)
                    raise AudioWorkerError(499, f"CoreAI request {request_id} cancelled")
                self._requests_active[model_id] = self._requests_active.get(model_id, 0) + 1
                if abort_box is not None:
                    abort_box["counted"] = True
            return base_url

    def _release_counted(
        self, model_id: str, request_id: str, abort_box: dict[str, bool]
    ) -> None:
        """Mark ``abort_box`` cancelled and uncount if ``_start_counted`` counted it."""
        with self._inflight_cv:
            abort_box["cancelled"] = True
            if abort_box.get("counted"):
                abort_box["counted"] = False
                cur = self._requests_active.get(model_id, 1) - 1
                if cur <= 0:
                    self._requests_active.pop(model_id, None)
                else:
                    self._requests_active[model_id] = cur
            self._cancelled_requests.pop(request_id, None)
            self._inflight_cv.notify_all()

    def _uncount(self, model_id: str, request_id: str) -> None:
        with self._inflight_cv:
            cur = self._requests_active.get(model_id, 1) - 1
            if cur <= 0:
                self._requests_active.pop(model_id, None)
            else:
                self._requests_active[model_id] = cur
            self._cancelled_requests.pop(request_id, None)
            self._inflight_cv.notify_all()

    def _cleanup_work_dir_locked(self) -> None:
        if self._work_dir:
            shutil.rmtree(self._work_dir, ignore_errors=True)
            self._work_dir = None
            self._port = None

    def _cleanup_dead_locked(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:
                pass
            with _ACTIVE_COREAI_PROCS_LOCK:
                _ACTIVE_COREAI_PROCS.discard(self._proc)
            self._proc = None
        self._loaded_models.clear()
        self._active_worker_models.clear()
        self._cleanup_work_dir_locked()

    def _detach_locked(self) -> tuple[Optional[subprocess.Popen], Optional[str]]:
        """Unpublish the worker (under `_lock`) and hand it back for `_stop_detached`.

        Stopping waits for the process to exit; that wait never happens under
        `_lock`, which the event loop takes for status, unload and cancel.
        """
        proc, work_dir = self._proc, self._work_dir
        self._proc = None
        self._work_dir = None
        self._port = None
        self._loaded_models.clear()
        self._active_worker_models.clear()
        if proc is not None:
            with _ACTIVE_COREAI_PROCS_LOCK:
                _ACTIVE_COREAI_PROCS.discard(proc)
        return proc, work_dir

    @staticmethod
    def _stop_detached(proc: Optional[subprocess.Popen], work_dir: Optional[str]) -> None:
        """Signal and reap a detached worker, then remove its work dir. Never under `_lock`."""
        try:
            terminate_process_group(
                proc,
                label="[COREAI] CoreAI worker",
                sigterm_timeout=5.0,
                sigkill_timeout=2.0,
                close_stdin=True,
            )
        finally:
            if work_dir:
                shutil.rmtree(work_dir, ignore_errors=True)

    def shutdown(self) -> None:
        """Stop the supervised CoreAI ANE worker cleanly. Never raises."""
        with self._spawn_lock:
            self._shutting_down = True
            with self._lock:
                stale = self._detach_locked()
            if stale[0] is not None:
                logger.info("[COREAI] Shutting down isolated CoreAI ANE worker subprocess...")
            self._stop_detached(*stale)

    def _http_json(
        self,
        method: str,
        url: str,
        payload: Optional[dict[str, Any]] = None,
        *,
        timeout_s: float = 120.0,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        if request_id:
            headers["X-Request-ID"] = request_id

        conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
        if request_id:
            with self._inflight_lock:
                if request_id in self._cancelled_requests:
                    conn.close()
                    raise AudioWorkerError(499, f"CoreAI request {request_id} cancelled")
                self._active_conns.setdefault(request_id, set()).add(conn)

        try:
            # Connect eagerly so conn.sock is non-None before sending request bytes,
            # then re-check _cancelled_requests under _inflight_lock.
            conn.connect()
            if request_id:
                with self._inflight_lock:
                    if request_id in self._cancelled_requests:
                        close_socket_safely(conn)
                        raise AudioWorkerError(499, f"CoreAI request {request_id} cancelled")
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            status = int(resp.status)
            if status >= 400:
                detail = f"CoreAI worker HTTP {status}"
                err_raw = raw.decode("utf-8", errors="replace").strip()
                if err_raw:
                    try:
                        err_json = json.loads(err_raw)
                        if isinstance(err_json, dict):
                            detail = str(
                                err_json.get("detail")
                                or err_json.get("error")
                                or err_json.get("message")
                                or err_raw
                            )
                        else:
                            detail = err_raw
                    except ValueError:
                        detail = err_raw
                raise AudioWorkerError(status, detail[:500])
            if not raw:
                return {}
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise AudioWorkerError(502, f"CoreAI worker returned malformed JSON: {exc}") from exc
            return data if isinstance(data, dict) else {}
        except AudioWorkerError:
            raise
        except (http.client.HTTPException, OSError, TimeoutError) as exc:
            if request_id:
                with self._inflight_lock:
                    was_cancelled = request_id in self._cancelled_requests
                if was_cancelled:
                    raise AudioWorkerError(
                        499, f"CoreAI request {request_id} cancelled"
                    ) from exc
            raise AudioWorkerError(503, f"CoreAI worker request failed: {exc}") from exc
        finally:
            if request_id:
                with self._inflight_lock:
                    bucket = self._active_conns.get(request_id)
                    if bucket is not None:
                        bucket.discard(conn)
                        if not bucket:
                            self._active_conns.pop(request_id, None)
            try:
                conn.close()
            except Exception:
                pass

    def cancel_request_sync(self, request_id: str) -> bool:
        """Cancel an in-flight CoreAI request immediately.

        Safe to invoke from an ``AbortEvent`` callback on any thread. Shuts down
        active loopback sockets via ``close_socket_safely`` first (without
        mutating ``conn.sock = None`` from another thread) so blocked HTTP
        responses unwind immediately, then forwards ``DELETE /v1/requests/{id}``
        to the worker (best-effort).
        """
        if not request_id:
            return False
        with self._inflight_lock:
            self._cancelled_requests[request_id] = None
            self._cancelled_requests.move_to_end(request_id)
            while len(self._cancelled_requests) > _MAX_CANCELLED_IDS:
                self._cancelled_requests.popitem(last=False)
            conns = list(self._active_conns.pop(request_id, ()))

        cancelled = False
        for conn in conns:
            cancelled = True
            close_socket_safely(conn)

        with self._lock:
            port = self._port if (self._proc is not None and self._proc.poll() is None) else None
        if port is not None:
            try:
                cancel_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
                try:
                    encoded_id = urllib.parse.quote(request_id, safe="")
                    cancel_conn.request("DELETE", f"/v1/requests/{encoded_id}")
                    resp = cancel_conn.getresponse()
                    resp.read()
                    if resp.status == 200:
                        cancelled = True
                finally:
                    cancel_conn.close()
            except Exception:
                pass
        return cancelled

    def collect_metrics_sync(self) -> dict[str, dict[str, Any]]:
        """Return per-model metrics for currently loaded CoreAI ANE models."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._loaded_models.clear()
                return {}
            pid = self._proc.pid
            loaded = dict(self._loaded_models)
        rss_mb = _proc_rss_mb(pid)
        with self._inflight_lock:
            active = dict(self._requests_active)
        return {
            mid: {
                "memory_mb": rss_mb,
                "memory_source": "coreai_worker_rss",
                "requests_active": int(active.get(mid, 0)),
                "requests_queued": 0,
            }
            for mid in loaded
        }

    async def load_model(
        self,
        *,
        model_id: str,
        model_path: str,
        kind: str = "stt",
        warm: bool = False,
    ) -> dict[str, Any]:
        # Counted like a request (`_start_counted`), so a restart to add another
        # model waits for this load and its warm-up instead of killing them.
        load_id = f"load:{model_id}:{time.monotonic_ns()}"
        abort_box = {"cancelled": False, "counted": False}
        try:
            base_url = await asyncio.to_thread(
                self._start_counted, model_id, model_path, load_id, abort_box
            )
            return await self._load_on(base_url, model_id=model_id, kind=kind, warm=warm)
        finally:
            self._release_counted(model_id, load_id, abort_box)

    async def _load_on(
        self, base_url: str, *, model_id: str, kind: str, warm: bool
    ) -> dict[str, Any]:
        encoded_id = urllib.parse.quote(model_id, safe="")
        if kind == "embedding":
            warm_flag = "true" if warm else "false"
            resp = await asyncio.to_thread(
                self._http_json,
                "POST",
                f"{base_url}/v1/models/{encoded_id}/load?warm={warm_flag}",
                None,
                timeout_s=180.0,
            )
            result: dict[str, Any] = {"status": "loaded", "model_id": model_id}
            if warm:
                if "warmed" in resp:
                    result["warmed"] = bool(resp["warmed"])
                else:
                    result["warmed"] = True
                if resp.get("warm_ms") is not None:
                    result["warm_ms"] = int(resp["warm_ms"])
                if resp.get("warm_error"):
                    result["warm_error"] = str(resp["warm_error"])[:500]
            with self._lock:
                if self._proc is not None and self._proc.poll() is None:
                    self._loaded_models[model_id] = {"kind": "embedding", "compute": "ane"}
            return result

        await asyncio.to_thread(
            self._http_json,
            "POST",
            f"{base_url}/v1/models/{encoded_id}/load?warm=false",
            None,
            timeout_s=120.0,
        )
        result = {"status": "loaded", "model_id": model_id}
        if warm:
            t0 = time.perf_counter()
            try:
                silence_b64 = base64.b64encode(_make_silence_wav_16k(0.5)).decode("ascii")
                await asyncio.to_thread(
                    self._http_json,
                    "POST",
                    f"{base_url}/v1/audio/transcriptions",
                    {
                        "audio_base64": silence_b64,
                        "language_hint": "en",
                        "model": model_id,
                    },
                    timeout_s=120.0,
                )
                result["warmed"] = True
                result["warm_ms"] = int((time.perf_counter() - t0) * 1000)
            except Exception as exc:
                result["warmed"] = False
                result["warm_error"] = str(exc)[:500]
                logger.warning("[COREAI] Warmup failed for '%s': %s", model_id, exc)
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._loaded_models[model_id] = {"kind": kind, "compute": "ane"}
        return result

    async def embed(
        self,
        *,
        request_id: str,
        model_id: str,
        model_path: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Forward ``POST /v1/embeddings`` to the non-evicting CoreAI ANE worker."""
        abort_box = {"cancelled": False, "counted": False}
        try:
            base_url = await asyncio.to_thread(
                self._start_counted, model_id, model_path, request_id, abort_box
            )
            with self._lock:
                worker_proc = self._proc
            resp = await asyncio.to_thread(
                self._http_json,
                "POST",
                f"{base_url}/v1/embeddings",
                payload,
                timeout_s=300.0,
                request_id=request_id,
            )
            with self._lock:
                if self._proc is worker_proc and self._proc is not None and self._proc.poll() is None:
                    self._loaded_models[model_id] = {"kind": "embedding", "compute": "ane"}
        finally:
            self._release_counted(model_id, request_id, abort_box)

        return resp

    def _unload_sync(self, model_id: Optional[str]) -> list[str]:
        """Serialized, drain-aware unload (runs off the event loop)."""
        with self._spawn_lock:
            with self._lock:
                if not self._loaded_models:
                    return []
                if model_id is not None and model_id not in self._loaded_models:
                    return []
                stop_whole_worker = model_id is None or len(self._loaded_models) <= 1

            with self._inflight_cv:
                if stop_whole_worker:
                    drained = self._inflight_cv.wait_for(
                        lambda: not any(self._requests_active.values()),
                        timeout=self._ready_timeout_s,
                    )
                else:
                    drained = self._inflight_cv.wait_for(
                        lambda: self._requests_active.get(model_id, 0) <= 0,
                        timeout=self._ready_timeout_s,
                    )
            if not drained:
                raise AudioWorkerError(
                    503,
                    f"CoreAI worker is busy; retry unloading '{model_id or 'all'}' "
                    "once in-flight requests finish.",
                )

            base_url: Optional[str] = None
            should_unload_remote = False
            stale: tuple[Optional[subprocess.Popen], Optional[str]] = (None, None)
            unloaded: list[str] = []
            with self._lock:
                if not self._loaded_models:
                    return []
                if model_id is None:
                    unloaded = list(self._loaded_models.keys())
                    stale = self._detach_locked()
                elif model_id not in self._loaded_models:
                    return []
                elif len(self._loaded_models) <= 1:
                    unloaded = [model_id]
                    stale = self._detach_locked()
                else:
                    if self._proc is not None and self._proc.poll() is None and self._port is not None:
                        base_url = f"http://127.0.0.1:{self._port}"
                        should_unload_remote = True
                    self._loaded_models.pop(model_id, None)
            if unloaded:
                self._stop_detached(*stale)
                return unloaded
            if should_unload_remote and base_url is not None and model_id is not None:
                encoded_id = urllib.parse.quote(model_id, safe="")
                try:
                    self._http_json(
                        "POST",
                        f"{base_url}/v1/admin/models/{encoded_id}/unload",
                        None,
                        timeout_s=15.0,
                    )
                except Exception as exc:
                    logger.debug("[COREAI] Per-model unload for '%s' ignored: %s", model_id, exc)
            return [model_id] if model_id is not None else []

    async def unload_model(self, model_id: Optional[str] = None) -> list[str]:
        return await asyncio.to_thread(self._unload_sync, model_id)

    async def transcribe(
        self,
        *,
        request_id: str,
        model_id: str,
        model_path: str,
        wav_bytes: bytes,
        language: Optional[str] = None,
    ) -> dict[str, Any]:
        abort_box = {"cancelled": False, "counted": False}
        t0 = time.perf_counter()
        pid: Optional[int] = None
        try:
            base_url = await asyncio.to_thread(
                self._start_counted, model_id, model_path, request_id, abort_box
            )
            with self._lock:
                worker_proc = self._proc
            payload = {
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                "language_hint": language or "en",
                "model": model_id,
            }
            resp = await asyncio.to_thread(
                self._http_json,
                "POST",
                f"{base_url}/v1/audio/transcriptions",
                payload,
                timeout_s=120.0,
                request_id=request_id,
            )
            with self._lock:
                alive = self._proc is worker_proc and self._proc is not None and self._proc.poll() is None
                if alive:
                    self._loaded_models[model_id] = {"kind": "stt", "compute": "ane"}
                    pid = self._proc.pid
        finally:
            self._release_counted(model_id, request_id, abort_box)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        duration_s = float(resp.get("duration_seconds") or _wav_duration_seconds(wav_bytes))
        rtf = (latency_ms / 1000.0) / duration_s if duration_s > 0 else 0.0
        rss_mb = _proc_rss_mb(pid) if pid is not None else 0.0
        return {
            "text": str(resp.get("text") or ""),
            "language": language or "en",
            "duration_s": duration_s,
            "memory_mb": rss_mb,
            "performance": {
                "latency_ms": latency_ms,
                "rtf": rtf,
                "model": model_id,
            },
            "timings": {"infer_ms": latency_ms},
            "compute_placement": str(resp.get("compute_placement") or "ane"),
        }
