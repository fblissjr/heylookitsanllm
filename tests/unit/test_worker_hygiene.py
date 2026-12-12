# tests/unit/test_worker_hygiene.py
"""Unit tests for worker exception traceback stripping, unstarted stream GC, and stall monitor."""
from __future__ import annotations

import asyncio
import gc
import threading
import time
import weakref

import pytest

from heylook_llm.streaming_utils import (
    _stall_monitor,
    async_generator_with_abort,
    is_worker_stalled,
    run_on_pinned_worker,
    seconds_since_worker_step,
    strip_traceback,
)


@pytest.mark.unit
class TestTracebackStripping:
    def test_strip_traceback_releases_frame_locals(self):
        class _Sentinel:
            pass

        ref_holder = []

        def _fail_with_local():
            big_local = _Sentinel()
            ref_holder.append(weakref.ref(big_local))
            raise RuntimeError("simulated Metal OOM")

        caught = None
        try:
            _fail_with_local()
        except RuntimeError as exc:
            caught = strip_traceback(exc)

        gc.collect()
        assert caught is not None
        assert caught.__traceback__ is None
        assert ref_holder[0]() is None, "Traceback frame still pinned dead local object"

    def test_run_on_pinned_worker_strips_worker_frames(self):
        class _WorkerLocal:
            pass

        ref_holder = []

        def _worker_boom():
            local_buf = _WorkerLocal()
            ref_holder.append(weakref.ref(local_buf))
            raise RuntimeError("worker failed")

        async def _call():
            with pytest.raises(RuntimeError, match="worker failed"):
                await run_on_pinned_worker(_worker_boom)

        asyncio.run(_call())
        gc.collect()
        assert ref_holder[0]() is None


@pytest.mark.unit
class TestUnstartedAsyncGeneratorCleanup:
    def test_dropped_unstarted_async_gen_sets_abort_and_closes_sync_gen(self):
        abort_event = threading.Event()
        closed = {"flag": False}

        def _gen():
            try:
                yield "a"
                yield "b"
            finally:
                closed["flag"] = True

        # Partially step so finally block is active, then wrap without starting agen
        sync_gen = _gen()
        assert next(sync_gen) == "a"

        agen = async_generator_with_abort(sync_gen, None, abort_event)
        del agen
        gc.collect()

        # Finalizer submits close for suspended generators on a pooled worker
        deadline = time.monotonic() + 2.0
        while not closed["flag"] and time.monotonic() < deadline:
            time.sleep(0.01)

        assert abort_event.is_set()
        assert closed["flag"] is True


@pytest.mark.unit
class TestWorkerStallMonitor:
    def test_idle_is_never_stalled_and_active_past_threshold_is_stalled(self, monkeypatch):
        _stall_monitor.reset()
        assert seconds_since_worker_step() == 0.0
        assert is_worker_stalled(0.01) is False

        tok = _stall_monitor.begin()
        try:
            time.sleep(0.03)
            assert seconds_since_worker_step() >= 0.02
            assert is_worker_stalled(0.02) is True
            assert is_worker_stalled(10.0) is False
            monkeypatch.setenv("HEYLOOK_WORKER_STALL_SECONDS", "0")
            assert is_worker_stalled() is False
        finally:
            _stall_monitor.end(tok)

        assert seconds_since_worker_step() == 0.0
        assert is_worker_stalled(0.01) is False

    def test_health_endpoint_returns_503_stalled_only_when_worker_stalled(self, monkeypatch):
        from fastapi import FastAPI
        from starlette.testclient import TestClient

        from heylook_llm.monitoring_api import monitoring_router

        app = FastAPI()
        app.include_router(monitoring_router)
        client = TestClient(app)

        _stall_monitor.reset()
        monkeypatch.setenv("HEYLOOK_WORKER_STALL_SECONDS", "0.02")

        r_ok = client.get("/health")
        assert r_ok.status_code == 200
        assert r_ok.json() == {"status": "ok"}
        assert client.head("/health").status_code == 200

        tok = _stall_monitor.begin()
        try:
            time.sleep(0.03)
            r_stalled = client.get("/health")
            assert r_stalled.status_code == 503
            assert r_stalled.json() == {"status": "stalled"}
            assert client.head("/health").status_code == 503
        finally:
            _stall_monitor.end(tok)

        assert client.get("/health").status_code == 200
