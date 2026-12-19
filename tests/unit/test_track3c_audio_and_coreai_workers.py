"""Track 3c regression tests: AudioWorkerEngine pinned MLX thread + multi-handle cancel,
CoreAIRouter synchronized cancel / _loaded_models ordering / locked shutdown, and AudioRouter shutdown."""
from __future__ import annotations

import os
import socket
import tempfile
import threading

import pytest

from heylook_llm.audio_router import AudioRouter, AudioWorkerError
from heylook_llm.audio_worker import (
    FRAME_DONE,
    FRAME_JSON,
    AudioWorkerEngine,
    _AudioUnixServer,
    recv_frame_sync,
    send_json_sync,
)
from heylook_llm.coreai_router import CoreAIRouter


def test_audio_worker_pins_mlx_ops_to_one_thread_and_cancels_concurrently():
    engine = AudioWorkerEngine()
    seen_threads: list[int] = []
    cancel_hit = threading.Event()
    in_transcribe = threading.Event()

    def _fake_load(**kwargs):
        seen_threads.append(threading.get_ident())
        return {"loaded": kwargs["model_id"]}

    def _fake_transcribe(**kwargs):
        seen_threads.append(threading.get_ident())
        ev = engine._register_cancel(kwargs["request_id"])
        in_transcribe.set()
        try:
            if ev.wait(timeout=2.0):
                cancel_hit.set()
            return {"text": "done"}
        finally:
            engine._unregister_cancel(kwargs["request_id"], ev)

    engine.load_model = _fake_load  # type: ignore[method-assign]
    engine.transcribe = _fake_transcribe  # type: ignore[method-assign]

    with tempfile.TemporaryDirectory(prefix="hl-aud-") as d:
        sock_path = os.path.join(d, "w.sock")
        srv = _AudioUnixServer(sock_path, engine)
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()
        try:
            # Call load twice across two separate UDS connections -> same pinned MLX thread!
            for mid in ("m1", "m2"):
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.connect(sock_path)
                    send_json_sync(s, FRAME_JSON, {"op": "load", "model_id": mid, "model_path": "/tmp", "kind": "stt"})
                    ftype, _ = recv_frame_sync(s)
                    assert ftype == FRAME_DONE

            # Start transcribe on one UDS connection, cancel concurrently on another
            def _run_tr():
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.connect(sock_path)
                    send_json_sync(s, FRAME_JSON, {
                        "op": "transcribe",
                        "request_id": "req-dup",
                        "model_id": "m1",
                        "model_path": "/tmp",
                    })
                    from heylook_llm.audio_worker import FRAME_BYTES, send_frame_sync
                    send_frame_sync(s, FRAME_BYTES, b"RIFF")
                    recv_frame_sync(s)

            t_tr = threading.Thread(target=_run_tr)
            t_tr.start()
            assert in_transcribe.wait(timeout=2.0)

            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.connect(sock_path)
                send_json_sync(s, FRAME_JSON, {"op": "cancel", "request_id": "req-dup"})
                ftype, _ = recv_frame_sync(s)
                assert ftype == FRAME_DONE

            t_tr.join(timeout=2.0)
            assert cancel_hit.is_set()
            assert len(seen_threads) == 3
            assert len(set(seen_threads)) == 1, f"Expected 1 pinned MLX thread, got {seen_threads}"
        finally:
            srv.shutdown()
            srv.server_close()
            engine._mlx_executor.shutdown(wait=False)


def test_audio_worker_duplicate_request_id_cancels_both_events():
    engine = AudioWorkerEngine()
    try:
        ev1 = engine._register_cancel("dup-id")
        ev2 = engine._register_cancel("dup-id")
        assert engine.cancel_request("dup-id") is True
        assert ev1.is_set() and ev2.is_set()
        engine._unregister_cancel("dup-id", ev1)
        assert "dup-id" in engine._cancel_events
        engine._unregister_cancel("dup-id", ev2)
        assert "dup-id" not in engine._cancel_events
    finally:
        engine._mlx_executor.shutdown(wait=False)


def test_coreai_cancel_during_blocked_http_raises_499_not_attribute_error():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    port = server.getsockname()[1]
    server.listen(2)

    accepted = threading.Event()
    stop_srv = threading.Event()

    def _serve():
        server.settimeout(3.0)
        try:
            conn, _ = server.accept()
            conn.settimeout(3.0)
            try:
                conn.recv(4096)
                accepted.set()
                stop_srv.wait(timeout=5.0)
            finally:
                conn.close()
        except OSError:
            pass
        finally:
            server.close()

    t_srv = threading.Thread(target=_serve, daemon=True)
    t_srv.start()

    router = CoreAIRouter()
    errors = []

    def _call():
        try:
            router._http_json(
                "POST",
                f"http://127.0.0.1:{port}/v1/embeddings",
                {"input": ["hi"]},
                timeout_s=10.0,
                request_id="req-coreai-cancel",
            )
        except Exception as exc:
            errors.append(exc)

    t_req = threading.Thread(target=_call)
    t_req.start()
    assert accepted.wait(timeout=2.0)

    assert router.cancel_request_sync("req-coreai-cancel") is True
    t_req.join(timeout=2.0)
    stop_srv.set()
    t_srv.join(timeout=2.0)

    assert len(errors) == 1
    assert isinstance(errors[0], AudioWorkerError)
    assert errors[0].status_code == 499


def test_coreai_cancel_unwinds_blocked_socket_before_delete_returns():
    from types import SimpleNamespace

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    port = server.getsockname()[1]
    server.listen(4)

    post_received = threading.Event()
    req_unwound = threading.Event()
    stop_srv = threading.Event()
    result: dict[str, bool] = {"unwound_before_delete_reply": False}

    def _serve():
        server.settimeout(3.0)
        conns = []
        try:
            for _ in range(2):
                conn, _ = server.accept()
                conn.settimeout(3.0)
                conns.append(conn)
                data = conn.recv(4096)
                if data.startswith(b"POST "):
                    post_received.set()
                elif data.startswith(b"DELETE "):
                    result["unwound_before_delete_reply"] = req_unwound.wait(timeout=0.5)
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
                    )
            stop_srv.wait(timeout=2.0)
        except OSError:
            pass
        finally:
            for conn in conns:
                try:
                    conn.close()
                except OSError:
                    pass
            server.close()

    t_srv = threading.Thread(target=_serve, daemon=True)
    t_srv.start()

    router = CoreAIRouter()
    router._port = port
    router._proc = SimpleNamespace(poll=lambda: None)
    errors = []

    def _call():
        try:
            router._http_json(
                "POST",
                f"http://127.0.0.1:{port}/v1/embeddings",
                {"input": ["hi"]},
                timeout_s=10.0,
                request_id="req-coreai-order",
            )
        except Exception as exc:
            errors.append(exc)
        finally:
            req_unwound.set()

    t_req = threading.Thread(target=_call)
    t_req.start()
    assert post_received.wait(timeout=2.0)

    assert router.cancel_request_sync("req-coreai-order") is True
    t_req.join(timeout=2.0)
    stop_srv.set()
    t_srv.join(timeout=2.0)

    assert result["unwound_before_delete_reply"] is True
    assert len(errors) == 1
    assert isinstance(errors[0], AudioWorkerError)
    assert errors[0].status_code == 499


def test_coreai_and_audio_routers_block_spawn_after_shutdown(tmp_path):
    coreai = CoreAIRouter(worker_bin=tmp_path / "fake-worker")
    coreai.shutdown()
    with pytest.raises(AudioWorkerError) as exc_info:
        coreai._ensure_worker_started("m1", str(tmp_path))
    assert exc_info.value.status_code == 503
    assert "shutting down" in exc_info.value.detail.lower()

    audio = AudioRouter()
    audio.shutdown()
    # Even if audio_runtime_available() is True, shutdown prevents respawn
    import heylook_llm.audio_router as ar_mod

    orig_avail = ar_mod.audio_runtime_available
    ar_mod.audio_runtime_available = lambda: True
    try:
        with pytest.raises(AudioWorkerError) as exc_info2:
            audio._ensure_worker_started()
        assert exc_info2.value.status_code == 503
        assert "shutting down" in exc_info2.value.detail.lower()
    finally:
        ar_mod.audio_runtime_available = orig_avail
