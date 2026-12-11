"""Unit and route tests for CoreAI ANE speech_recognizer discovery and routing."""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from heylook_llm.audio_api import audio_api_router
from heylook_llm.audio_models import audio_info, is_coreai_audio
from heylook_llm.audio_router import AudioWorkerError
from heylook_llm.auth import CHILD_ENV_STRIPPED_SECRETS
from heylook_llm.config import ModelConfig
from heylook_llm.coreai_router import CoreAIRouter, _make_silence_wav_16k, _wav_duration_seconds
from heylook_llm.model_importer import ModelImporter
from heylook_llm.model_ops_api import load_and_warm
from heylook_llm.providers import contract


def _make_fake_coreai_parakeet(root: Path) -> Path:
    bundle = root / "parakeet-tdt-0.6b-v3_float16_static"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "metadata.json").write_text(
        json.dumps({
            "metadata_version": "0.2",
            "kind": "speech_recognizer",
            "name": "parakeet-tdt-0.6b-v3_float16_static",
            "config": {
                "architecture": "parakeet_tdt",
            },
        }),
        encoding="utf-8",
    )
    (bundle / "parakeet_encoder.aimodel").mkdir()
    (bundle / "processor").mkdir()
    (bundle / "processor" / "config.json").write_text(
        json.dumps({"model_type": "parakeet"}),
        encoding="utf-8",
    )
    return bundle


def _make_fake_mlx_parakeet(root: Path) -> Path:
    bundle = root / "parakeet-tdt-0.6b-v3"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "config.json").write_text(
        json.dumps({
            "model_type": "parakeet_tdt",
            "preprocessor": {"sample_rate": 16000},
        }),
        encoding="utf-8",
    )
    return bundle


def _make_wav_bytes(duration_s: float = 0.25, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(sample_rate * duration_s))
    return buf.getvalue()


def test_audio_info_detects_coreai_speech_bundle(tmp_path: Path):
    bundle = _make_fake_coreai_parakeet(tmp_path)
    info = audio_info("mlx", {"model_path": str(bundle)})
    assert info is not None
    assert info["kind"] == "stt"
    assert info["architecture"] == "coreai_parakeet"
    assert info["compute"] == "ane"
    assert info["sample_rate"] == 16000
    assert is_coreai_audio(info) is True

    mlx_bundle = _make_fake_mlx_parakeet(tmp_path)
    mlx_info = audio_info("mlx", {"model_path": str(mlx_bundle)})
    assert mlx_info is not None
    assert mlx_info["architecture"] == "parakeet"
    assert is_coreai_audio(mlx_info) is False


def test_audio_info_ignores_metadata_without_aimodel(tmp_path: Path):
    d = tmp_path / "not-a-bundle"
    d.mkdir()
    (d / "metadata.json").write_text(
        json.dumps({"kind": "speech_recognizer", "architecture": "parakeet_tdt"}),
        encoding="utf-8",
    )
    assert audio_info("mlx", {"model_path": str(d)}) is None


def test_model_importer_discovers_coreai_bundle_without_descending(tmp_path: Path):
    bundle = _make_fake_coreai_parakeet(tmp_path)
    importer = ModelImporter()
    models = importer.scan_directory(str(tmp_path))
    ids = [m["id"] for m in models]
    assert ids == [bundle.name]
    assert models[0]["provider"] == "mlx"

    mc = ModelConfig(**models[0])
    assert mc.kind == "stt"
    desc = contract.describe(mc)
    assert desc.runtime.value == "coreai-ane"
    assert desc.audio is not None
    assert desc.audio["compute"] == "ane"
    assert desc.audio["architecture"] == "coreai_parakeet"


def test_model_importer_discovers_coreml_cohere_ane_bundle(tmp_path: Path):
    bundle = tmp_path / "cohere-transcribe-2.0-nano_q8_ane"
    bundle.mkdir(parents=True)
    (bundle / "metadata.json").write_text(
        json.dumps({
            "metadata_version": "0.2",
            "kind": "speech_recognizer",
            "name": "cohere-transcribe-2.0-nano_q8_ane",
            "config": {"architecture": "cohere_asr_v2"},
        }),
        encoding="utf-8",
    )
    (bundle / "cohere_encoder.mlmodelc").mkdir()
    (bundle / "cohere_decoder_cache_external_v3.mlmodelc").mkdir()
    (bundle / "vocab.json").write_text("{}", encoding="utf-8")

    info = audio_info("mlx", {"model_path": str(bundle)})
    assert info is not None
    assert info["kind"] == "stt"
    assert info["architecture"] == "coreai_cohere_asr_v2"
    assert info["compute"] == "ane"
    assert is_coreai_audio(info) is True

    importer = ModelImporter()
    models = importer.scan_directory(str(tmp_path))
    assert [m["id"] for m in models] == [bundle.name]
    mc = ModelConfig(**models[0])
    assert mc.kind == "stt"
    desc = contract.describe(mc)
    assert desc.runtime.value == "coreai-ane"
    assert desc.audio is not None
    assert desc.audio["architecture"] == "coreai_cohere_asr_v2"
    assert desc.audio["compute"] == "ane"


def test_coreai_router_missing_binary_raises_503(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HEYLOOK_COREAI_WORKER_BIN", str(tmp_path / "does-not-exist"))
    router = CoreAIRouter()
    with pytest.raises(AudioWorkerError) as exc_info:
        router._ensure_worker_started("parakeet", str(tmp_path))
    assert exc_info.value.status_code == 503


def test_coreai_router_env_strips_secrets_and_isolates_db(tmp_path: Path, monkeypatch):
    for key in CHILD_ENV_STRIPPED_SECRETS:
        monkeypatch.setenv(key, "super-secret-value")
    router = CoreAIRouter()
    toml_path = str(tmp_path / "worker.toml")
    env = router._build_worker_env(str(tmp_path), toml_path)

    for key in CHILD_ENV_STRIPPED_SECRETS:
        assert key not in env
    assert env["HEYLOOK_CONFIG"] == toml_path
    assert env["HEYLOOK_STORE_DB_PATH"] == os.path.join(str(tmp_path), "heylook.sqlite")
    assert env["HEYLOOK_VECTOR_DB_PATH"] == os.path.join(str(tmp_path), "heylook_vectors.sqlite")
    assert env["HEYLOOK_READONLY_MODEL_CONFIG"] == "1"
    assert env["HEYLOOK_EXIT_ON_STDIN_EOF"] == "1"


@pytest.mark.asyncio
async def test_coreai_router_json_bridge_and_load_warm(tmp_path: Path):
    received: list[dict] = []
    load_paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            if self.path.startswith("/v1/models/") and "/load" in self.path:
                load_paths.append(self.path)
                resp = json.dumps({"status": "loaded", "model_id": "parakeet-ane"}).encode("utf-8")
            else:
                body = json.loads(raw_body.decode("utf-8"))
                received.append(body)
                raw_wav = base64.b64decode(body["audio_base64"])
                resp = json.dumps({
                    "text": "hello neural engine",
                    "model": body["model"],
                    "backend": "coreai",
                    "compute_placement": "ane",
                    "duration_seconds": _wav_duration_seconds(raw_wav),
                }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        router = CoreAIRouter()
        router._ensure_worker_started = lambda mid, mpath: f"http://127.0.0.1:{port}"  # type: ignore[method-assign]

        # warm=False eagerly calls /v1/models/{id}/load?warm=false without silence transcription
        cold_res = await router.load_model(
            model_id="parakeet-ane",
            model_path=str(tmp_path),
            kind="stt",
            warm=False,
        )
        assert cold_res["status"] == "loaded"
        assert "warmed" not in cold_res
        assert load_paths == ["/v1/models/parakeet-ane/load?warm=false"]
        assert len(received) == 0

        load_res = await router.load_model(
            model_id="parakeet-ane",
            model_path=str(tmp_path),
            kind="stt",
            warm=True,
        )
        assert load_res["status"] == "loaded"
        assert load_res["warmed"] is True
        assert isinstance(load_res["warm_ms"], int)
        assert len(load_paths) == 2
        assert len(received) == 1
        assert received[0]["model"] == "parakeet-ane"

        wav = _make_wav_bytes(0.5)
        res = await router.transcribe(
            request_id="req-1",
            model_id="parakeet-ane",
            model_path=str(tmp_path),
            wav_bytes=wav,
            language="en",
        )
        assert res["text"] == "hello neural engine"
        assert res["compute_placement"] == "ane"
        assert res["duration_s"] == pytest.approx(0.5, abs=0.05)
        assert res["performance"]["model"] == "parakeet-ane"
        assert res["performance"]["latency_ms"] >= 0.0
        assert len(received) == 2
        assert base64.b64decode(received[1]["audio_base64"]) == wav
    finally:
        server.shutdown()
        server.server_close()


def test_transcription_route_dispatches_coreai_vs_mlx(tmp_path: Path):
    coreai_bundle = _make_fake_coreai_parakeet(tmp_path)
    mlx_bundle = _make_fake_mlx_parakeet(tmp_path)

    coreai_mc = ModelConfig(
        id=coreai_bundle.name,
        provider="mlx",
        config={"model_path": str(coreai_bundle)},
    )
    mlx_mc = ModelConfig(
        id=mlx_bundle.name,
        provider="mlx",
        config={"model_path": str(mlx_bundle)},
    )

    configs = {coreai_mc.id: coreai_mc, mlx_mc.id: mlx_mc}
    fake_app_config = SimpleNamespace(get_model_config=lambda mid: configs.get(mid))
    fake_router = SimpleNamespace(app_config=fake_app_config)

    fake_audio_router = MagicMock()
    fake_audio_router.transcribe = AsyncMock(return_value={
        "text": "from mlx",
        "language": "en",
        "duration_s": 0.25,
        "performance": {"latency_ms": 12.0, "rtf": 0.048, "model": mlx_mc.id},
    })
    fake_audio_router.cancel_request_sync = MagicMock(return_value=False)

    fake_coreai_router = MagicMock()
    fake_coreai_router.transcribe = AsyncMock(return_value={
        "text": "from ane",
        "language": "en",
        "duration_s": 0.25,
        "performance": {"latency_ms": 8.0, "rtf": 0.032, "model": coreai_mc.id},
    })
    fake_coreai_router.cancel_request_sync = MagicMock(return_value=False)

    app = FastAPI()
    app.include_router(audio_api_router)
    app.state.router_instance = fake_router
    app.state.audio_router = fake_audio_router
    app.state.coreai_router = fake_coreai_router

    client = TestClient(app)
    wav = _make_silence_wav_16k(0.25)

    r1 = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"model": coreai_mc.id},
    )
    assert r1.status_code == 200
    assert r1.json()["text"] == "from ane"
    fake_coreai_router.transcribe.assert_awaited_once()
    fake_audio_router.transcribe.assert_not_awaited()

    r2 = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"model": mlx_mc.id},
    )
    assert r2.status_code == 200
    assert r2.json()["text"] == "from mlx"
    fake_audio_router.transcribe.assert_awaited_once()


@pytest.mark.asyncio
async def test_load_and_warm_dispatches_coreai_to_coreai_router(tmp_path: Path):
    coreai_bundle = _make_fake_coreai_parakeet(tmp_path)
    coreai_mc = ModelConfig(
        id=coreai_bundle.name,
        provider="mlx",
        config={"model_path": str(coreai_bundle)},
    )
    fake_coreai_router = MagicMock()
    fake_coreai_router.load_model = AsyncMock(return_value={
        "status": "loaded",
        "model_id": coreai_mc.id,
        "warmed": True,
        "warm_ms": 42,
    })
    fake_audio_router = MagicMock()
    fake_audio_router.load_model = AsyncMock()

    fake_router = SimpleNamespace(
        app_config=SimpleNamespace(get_model_config=lambda mid: coreai_mc if mid == coreai_mc.id else None),
        audio_router=fake_audio_router,
        coreai_router=fake_coreai_router,
    )
    res = await load_and_warm(fake_router, coreai_mc.id, warm=True)
    assert res["status"] == "loaded"
    assert res["warmed"] is True
    fake_coreai_router.load_model.assert_awaited_once()
    fake_audio_router.load_model.assert_not_awaited()


def test_coreai_router_uses_file_backed_stderr_and_surfaces_startup_tail(tmp_path: Path, monkeypatch):
    import subprocess
    from heylook_llm import coreai_router as mod

    fake_bin = tmp_path / "fake-worker"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    captured_kwargs: dict = {}

    class DeadProc:
        pid = 999999
        returncode = 42
        stdin = None

        def poll(self):
            return 42

    def fake_popen(cmd, **kwargs):
        captured_kwargs.update(kwargs)
        stderr_fh = kwargs.get("stderr")
        assert stderr_fh is not None and stderr_fh != subprocess.PIPE
        stderr_fh.write(b"fatal: simulated coreai startup failure\n")
        stderr_fh.flush()
        return DeadProc()

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    router = CoreAIRouter(worker_bin=fake_bin, ready_timeout_s=1.0)
    with pytest.raises(AudioWorkerError) as exc_info:
        router._ensure_worker_started("parakeet-ane", str(tmp_path))
    assert exc_info.value.status_code == 503
    assert "simulated coreai startup failure" in exc_info.value.detail
    assert captured_kwargs["stderr"] != subprocess.PIPE


def test_capabilities_advertises_audio_transcriptions_for_coreai_only(monkeypatch):
    import heylook_llm.audio_models as audio_models_mod
    import heylook_llm.coreai_router as coreai_mod
    from heylook_llm.monitoring_api import monitoring_router

    monkeypatch.setattr(audio_models_mod, "audio_runtime_available", lambda: False)
    monkeypatch.setattr(coreai_mod, "coreai_runtime_available", lambda: True)

    app = FastAPI()
    app.include_router(monitoring_router)
    app.state.router_instance = SimpleNamespace(app_config=SimpleNamespace(models=[]))

    client = TestClient(app)
    resp = client.get("/v1/capabilities")
    assert resp.status_code == 200
    endpoints = resp.json()["endpoints"]
    assert "audio_transcriptions" in endpoints
    assert "audio_speech" not in endpoints


@pytest.mark.asyncio
async def test_coreai_router_per_model_unload_and_final_terminate():
    unloaded_paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_POST(self):
            unloaded_paths.append(self.path)
            resp = json.dumps({"status": "unloaded"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        router = CoreAIRouter()
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        router._proc = fake_proc
        router._port = port
        router._loaded_models = {
            "model-a": {"kind": "stt", "compute": "ane"},
            "model-b": {"kind": "stt", "compute": "ane"},
        }
        terminated = []
        router._stop_detached = lambda proc, work_dir: terminated.append(proc)  # type: ignore[method-assign]

        # Unloading model-a while model-b remains calls per-model unload and keeps worker alive
        res_a = await router.unload_model("model-a")
        assert res_a == ["model-a"]
        assert unloaded_paths == ["/v1/admin/models/model-a/unload"]
        assert terminated == []
        assert router.get_loaded_model_ids() == {"model-b"}

        # Unloading the last model terminates the worker cleanly
        res_b = await router.unload_model("model-b")
        assert res_b == ["model-b"]
        assert terminated == [fake_proc]
        assert router._proc is None
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_coreai_router_cancel_aborts_inflight_transcribe(tmp_path: Path):
    import asyncio
    from http.server import ThreadingHTTPServer

    started = threading.Event()
    release = threading.Event()
    delete_paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            started.set()
            release.wait(timeout=5.0)
            try:
                resp = json.dumps({"text": "too late"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            except OSError:
                pass

        def do_DELETE(self):
            delete_paths.append(self.path)
            resp = json.dumps({"cancelled": 1}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        router = CoreAIRouter()
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        router._proc = fake_proc
        router._port = port
        router._ensure_worker_started = lambda mid, mpath: f"http://127.0.0.1:{port}"  # type: ignore[method-assign]

        task = asyncio.create_task(
            router.transcribe(
                request_id="req-cancel-1",
                model_id="parakeet-ane",
                model_path=str(tmp_path),
                wav_bytes=_make_wav_bytes(0.25),
            )
        )
        assert await asyncio.to_thread(started.wait, 3.0)
        assert router.cancel_request_sync("req-cancel-1") is True
        with pytest.raises(AudioWorkerError) as exc_info:
            await asyncio.wait_for(task, timeout=3.0)
        assert exc_info.value.status_code == 499
        assert delete_paths == ["/v1/requests/req-cancel-1"]
    finally:
        release.set()
        server.shutdown()
        server.server_close()


def test_build_coreai_worker_status_cli(tmp_path: Path):
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "scripts" / "build_coreai_worker.py"
    missing_bin = tmp_path / "heylook-coreai-worker"

    out = subprocess.check_output(
        [sys.executable, str(script), "--status", "--output", str(missing_bin)],
        text=True,
    )
    data = json.loads(out)
    assert data["installed"] is False
    assert data["executable"] is False
    assert data["stamp"] is None


def test_orphan_reapers_escalate_on_keyboard_interrupt_and_close_stdin(monkeypatch):
    import signal
    from heylook_llm import audio_router as audio_mod
    from heylook_llm import coreai_router as coreai_mod

    for mod, procs_attr, reaper in (
        (audio_mod, "_ACTIVE_AUDIO_PROCS", audio_mod._kill_orphan_audio_workers),
        (coreai_mod, "_ACTIVE_COREAI_PROCS", coreai_mod._kill_orphan_coreai_workers),
    ):
        events: list[str] = []

        class FakeStdin:
            def close(self):
                events.append("stdin.close")

        class FakeProc:
            pid = 424242
            stdin = FakeStdin()

            def poll(self):
                return None

            def wait(self, timeout=None):
                events.append("wait")
                raise KeyboardInterrupt()

        monkeypatch.setattr(mod.os, "getpgid", lambda pid: pid)
        monkeypatch.setattr(mod.os, "killpg", lambda pgid, sig: events.append(f"killpg:{sig}"))
        getattr(mod, procs_attr).add(FakeProc())

        # Must NOT propagate KeyboardInterrupt out of atexit; must escalate to SIGKILL.
        reaper()
        assert events == [
            "stdin.close",
            f"killpg:{signal.SIGTERM}",
            "wait",
            f"killpg:{signal.SIGKILL}",
        ]


def test_audio_worker_uses_raw_os_read_not_buffered_stdin():
    repo_root = Path(__file__).resolve().parents[2]
    src = (repo_root / "src" / "heylook_llm" / "audio_worker.py").read_text(encoding="utf-8")
    code_lines = [line for line in src.splitlines() if not line.lstrip().startswith("#")]
    code = "\n".join(code_lines)
    assert "sys.stdin.buffer.read" not in code
    assert "os.read(fd, 1)" in code


def test_terminate_locked_escalates_and_cleans_tempdir_on_keyboard_interrupt(tmp_path: Path, monkeypatch):
    import signal
    from heylook_llm import audio_router as audio_mod
    from heylook_llm import coreai_router as coreai_mod

    for mod, cls, dir_attr in (
        (audio_mod, audio_mod.AudioRouter, "_socket_dir"),
        (coreai_mod, coreai_mod.CoreAIRouter, "_work_dir"),
    ):
        work_dir = tmp_path / f"dir-{cls.__name__}"
        work_dir.mkdir()
        (work_dir / "marker").write_text("x", encoding="utf-8")
        events: list[str] = []

        class FakeProc:
            pid = 515151
            stdin = None

            def poll(self):
                return None

            def wait(self, timeout=None):
                events.append("wait")
                raise KeyboardInterrupt()

        monkeypatch.setattr(mod.os, "getpgid", lambda pid: pid)
        monkeypatch.setattr(mod.os, "killpg", lambda pgid, sig: events.append(f"killpg:{sig}"))

        router = cls()
        router._proc = FakeProc()
        setattr(router, dir_attr, str(work_dir))

        router._stop_detached(*router._detach_locked())
        assert router._proc is None
        assert events == [
            f"killpg:{signal.SIGTERM}",
            "wait",
            f"killpg:{signal.SIGKILL}",
        ]
        assert not work_dir.exists()


@pytest.mark.parametrize("kind", ["audio", "coreai"])
def test_stopping_a_worker_leaves_the_state_lock_free(kind):
    """The wait for an old worker to exit happens outside `_lock`, which the
    event loop takes for status, unload and cancel."""
    from heylook_llm import audio_router as audio_mod
    from heylook_llm import coreai_router as coreai_mod

    router = audio_mod.AudioRouter() if kind == "audio" else coreai_mod.CoreAIRouter()
    exiting, release = threading.Event(), threading.Event()

    class SlowExit:
        pid = 0
        stdin = None

        def poll(self):
            return 0  # already exited: no signal is sent

    stop = router._stop_detached

    def slow_stop(proc, work_dir):
        exiting.set()
        release.wait(5)
        stop(proc, work_dir)

    router._proc = SlowExit()
    router._stop_detached = slow_stop  # type: ignore[method-assign]
    t = threading.Thread(target=router.shutdown)
    t.start()
    try:
        assert exiting.wait(5)
        assert router._lock.acquire(timeout=1), "shutdown held _lock while the worker exited"
        router._lock.release()
        assert router._proc is None
    finally:
        release.set()
        t.join(5)


@pytest.mark.asyncio
async def test_coreai_load_counts_as_in_flight():
    """A load is counted like a request, so a restart to add another model
    drains it instead of killing the worker under it."""
    router = CoreAIRouter()
    seen = []
    router._ensure_worker_started = lambda model_id, model_path: "http://127.0.0.1:1"  # type: ignore[method-assign]

    async def fake_load_on(base_url, *, model_id, kind, warm):
        seen.append(dict(router._requests_active))
        return {"status": "loaded", "model_id": model_id}

    router._load_on = fake_load_on  # type: ignore[method-assign]
    await router.load_model(model_id="m", model_path="/x", kind="stt")
    assert seen == [{"m": 1}]
    assert router._requests_active == {}


def test_coreai_router_bounds_cancelled_requests():
    from heylook_llm.coreai_router import _MAX_CANCELLED_IDS

    router = CoreAIRouter()
    for idx in range(_MAX_CANCELLED_IDS + 150):
        router.cancel_request_sync(f"late-req-{idx}")
    assert len(router._cancelled_requests) == _MAX_CANCELLED_IDS
    assert "late-req-0" not in router._cancelled_requests
    assert f"late-req-{_MAX_CANCELLED_IDS + 149}" in router._cancelled_requests


class _UnreadyProc:
    """A worker process that stays alive and never answers its readiness probe."""

    pid = 999999
    returncode = None
    stdin = None

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0


@pytest.mark.parametrize("kind", ["audio", "coreai"])
def test_worker_spawn_wait_leaves_the_state_lock_free(kind, tmp_path: Path, monkeypatch):
    """Status, unload and cancel take the routers' state lock on the event loop.

    The readiness wait (up to ``ready_timeout_s``) must hold only the spawn
    lock, or every SSE stream stalls while a worker starts. The socket path or
    port is not published until the worker answers.
    """
    from heylook_llm import audio_router as ar_mod
    from heylook_llm import coreai_router as cr_mod

    if kind == "audio":
        monkeypatch.setattr(ar_mod, "audio_runtime_available", lambda: True)
        monkeypatch.setattr(ar_mod.subprocess, "Popen", lambda *a, **kw: _UnreadyProc())
        router = ar_mod.AudioRouter(ready_timeout_s=0.6)
        start = router._ensure_worker_started
    else:
        fake_bin = tmp_path / "fake-worker"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        monkeypatch.setattr(cr_mod.subprocess, "Popen", lambda *a, **kw: _UnreadyProc())
        router = CoreAIRouter(worker_bin=fake_bin, ready_timeout_s=0.6)
        start = lambda: router._ensure_worker_started("m1", str(tmp_path))  # noqa: E731

    errors: list[BaseException] = []

    def _run():
        try:
            start()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=_run)
    t.start()
    try:
        for _ in range(100):
            if router._proc is not None:
                break
            threading.Event().wait(0.005)
        assert router._proc is not None and t.is_alive()
        got = router._lock.acquire(timeout=0.2)
        assert got, "readiness wait is holding the state lock"
        router._lock.release()
        assert router.get_loaded_model_ids() == set()
        assert router.cancel_request_sync("req-1") is False
    finally:
        t.join(timeout=5)
        router.shutdown()
    assert len(errors) == 1 and isinstance(errors[0], AudioWorkerError)
    assert errors[0].status_code == 503


def test_coreai_restart_for_a_new_model_waits_for_inflight_requests(tmp_path: Path, monkeypatch):
    """Adding a model restarts the CoreAI worker; it must not kill a request in flight.

    With a request counted, the restart waits (and answers 503 if it never
    drains) and the running worker is untouched; once the request finishes,
    the restart goes ahead.
    """
    from heylook_llm import coreai_router as cr_mod

    fake_bin = tmp_path / "fake-worker"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    spawned: list[_UnreadyProc] = []

    def _popen(*a, **kw):
        spawned.append(_UnreadyProc())
        return spawned[-1]

    class _ReadyConn:
        def __init__(self, *a, **kw):
            pass

        def request(self, *a, **kw):
            pass

        def getresponse(self):
            return SimpleNamespace(status=200, read=lambda: b"{}")

        def close(self):
            pass

    monkeypatch.setattr(cr_mod.subprocess, "Popen", _popen)
    monkeypatch.setattr(cr_mod.http.client, "HTTPConnection", _ReadyConn)

    m1 = tmp_path / "m1"
    m1.mkdir()
    router = CoreAIRouter(worker_bin=fake_bin, ready_timeout_s=0.2)
    router._ensure_worker_started("m1", str(m1))
    live = router._proc
    router._start_counted("m1", str(m1), "req-1")
    assert router._proc is live and len(spawned) == 1

    with pytest.raises(AudioWorkerError) as exc_info:
        router._ensure_worker_started("m2", str(tmp_path / "m2"))
    assert exc_info.value.status_code == 503 and "busy" in exc_info.value.detail
    assert router._proc is live and len(spawned) == 1

    router._ready_timeout_s = 5.0
    result: list[str] = []
    t = threading.Thread(target=lambda: result.append(router._ensure_worker_started("m2", str(tmp_path / "m2"))))
    t.start()
    try:
        t.join(timeout=0.2)
        assert t.is_alive() and router._proc is live and len(spawned) == 1
        router._uncount("m1", "req-1")
        t.join(timeout=5)
        assert not t.is_alive() and result and len(spawned) == 2 and router._proc is spawned[1]
    finally:
        router.shutdown()
