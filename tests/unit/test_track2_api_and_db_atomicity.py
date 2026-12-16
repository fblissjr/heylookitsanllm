"""Track 2 regression tests: single-owner Run, validate-before-commit, shielded aclose,
atomic preset sync, snapshot guards, and DB block/preset-id validation."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from heylook_llm import conversation_generate_api as cga
from heylook_llm import db, preset_snapshots
from heylook_llm.config import GGUFModelConfig, MLXModelConfig, ModelConfig
from heylook_llm.messages_api import _stream_messages
from heylook_llm.perf_collector import get_perf_collector
from heylook_llm.preset_api import preset_router
from heylook_llm.providers.abort import AbortEvent
from heylook_llm.providers.base import GenerationChunk
from heylook_llm.providers.common.generation_gate import ModelBusyError
from heylook_llm.request_registry import get_request_registry, tracked_stream
from heylook_llm.schema.messages import MessageCreateRequest


# ---------------------------------------------------------------------------
# 1. Single-owner Run task & shutdown drain
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_pump_holds_active_claim_through_close_persistence_and_shutdown_drains():
    conv_id = "conv-single-owner"
    abort = AbortEvent()
    run = cga._Run(abort)
    cga._ACTIVE[conv_id] = run

    persist_started = asyncio.Event()
    allow_persist_finish = asyncio.Event()
    active_during_persist = []

    async def fake_stream():
        try:
            yield "event: message_start\ndata: {}\n\n"
            while not abort.is_set():
                await asyncio.sleep(0.01)
        finally:
            persist_started.set()
            active_during_persist.append(conv_id in cga._ACTIVE)
            await allow_persist_finish.wait()
            active_during_persist.append(conv_id in cga._ACTIVE)

    def release(_source: str):
        if cga._ACTIVE.get(conv_id) is run:
            cga._ACTIVE.pop(conv_id, None)

    run.task = asyncio.create_task(cga._pump(conv_id, run, fake_stream(), release=release))
    first = await run.queue.get()
    assert "message_start" in first

    # Trigger shutdown_active_runs in background; _ACTIVE must remain held
    # throughout close persistence until persistence completes.
    shutdown_task = asyncio.create_task(cga.shutdown_active_runs(timeout=2.0))
    await asyncio.wait_for(persist_started.wait(), timeout=2.0)
    assert conv_id in cga._ACTIVE
    allow_persist_finish.set()
    await asyncio.wait_for(shutdown_task, timeout=2.0)

    assert active_during_persist == [True, True]
    assert conv_id not in cga._ACTIVE
    assert await run.queue.get() is None


# ---------------------------------------------------------------------------
# 2. Validate & capacity-check BEFORE committing user_content (no 503 dupes)
# ---------------------------------------------------------------------------

def test_append_mode_does_not_persist_user_message_on_503_or_400(tmp_path):
    app = FastAPI()
    app.include_router(cga.generate_router)
    store = db.Store(str(tmp_path / "conv.db"))
    app.state.db = store

    mlx_cfg = ModelConfig(
        id="fast-mlx",
        provider="mlx",
        config=MLXModelConfig(model_path=str(tmp_path / "m")),
    )

    class _BusyProvider:
        def check_capacity(self):
            raise ModelBusyError("MODEL_BUSY: gate full")

    class _AppCfg:
        def get_model_config(self, mid: str):
            return mlx_cfg if mid == "fast-mlx" else None

    class _Router:
        app_config = _AppCfg()

        def get_provider(self, mid: str):
            return _BusyProvider()

    app.state.router_instance = _Router()

    conv_id = "conv-no-dupes"
    store._conn.execute(
        "INSERT INTO conversations (id, title, model_id, created_at, updated_at) "
        "VALUES (?, 'test', 'fast-mlx', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
        (conv_id,),
    )

    client = TestClient(app, raise_server_exceptions=False)
    try:
        # Simulate 3 frontend 503 auto-retries -> 0 user rows persisted
        for _ in range(3):
            r = client.post(
                f"/v1/conversations/{conv_id}/generate",
                json={"mode": "append", "user_content": "hello busy world"},
            )
            assert r.status_code == 503, r.text

        # Invalid sampler override (400) -> still 0 user rows persisted
        r_bad = client.post(
            f"/v1/conversations/{conv_id}/generate",
            json={
                "mode": "append",
                "user_content": "bad sampler",
                "overrides": {"temperature": -5.0},
            },
        )
        assert r_bad.status_code == 400, r_bad.text

        count = store._conn.execute(
            "SELECT COUNT(*) FROM messages WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()[0]
        assert count == 0
    finally:
        store._conn.close()
        store._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 3. Shielded _TrackedAsyncStream.aclose() & disconnect telemetry success=False
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_tracked_stream_shields_aclose_on_cancellation():
    closed = asyncio.Event()
    abort = AbortEvent()

    async def inner():
        try:
            yield "chunk-1"
            await asyncio.sleep(10)
        finally:
            await asyncio.sleep(0.02)
            closed.set()

    stream = tracked_stream(inner(), "req-shield-1", abort)
    assert "req-shield-1" in get_request_registry().live_ids()
    assert await stream.__anext__() == "chunk-1"

    task = asyncio.create_task(stream.__anext__())
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert closed.is_set()
    assert "req-shield-1" not in get_request_registry().live_ids()


@pytest.mark.asyncio
async def test_stream_messages_records_aborted_disconnect_as_unsuccessful(monkeypatch):
    abort = AbortEvent()
    abort.set()

    def empty_gen():
        if False:
            yield GenerationChunk(text="")

    req = MessageCreateRequest(
        model="abort-test-model",
        max_tokens=16,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    collector = get_perf_collector()
    recorded = []
    monkeypatch.setattr(collector, "record_request", recorded.append)

    events = [
        e
        async for e in _stream_messages(
            empty_gen(),
            req,
            "req-abort-1",
            perf_ctx={"request_start_time": 0.0, "provider_get_ms": 0.0, "had_images": False},
            abort_event=abort,
        )
    ]
    assert events
    assert len(recorded) == 1
    ev = recorded[0]
    assert ev.model == "abort-test-model"
    assert ev.success is False
    assert ev.tokens_per_second == 0.0


# ---------------------------------------------------------------------------
# 4. Atomic _run_preset_sync rollback & load_preset_snapshot guards
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_preset_sync_batch_rolls_back_atomically_on_conflict_and_concurrent_delete(tmp_path):
    store = db.Store(str(tmp_path / "presets.db"))
    try:
        # Bad item #2 (invalid base64) rolls back item #1
        with pytest.raises(ValueError, match="invalid base64"):
            await db.apply_preset_sync_batch(
                store,
                [
                    {"op": "create", "kwargs": {"name": "Preset One", "system_prompt": "p1"}},
                    {
                        "op": "create",
                        "kwargs": {
                            "name": "Preset Two",
                            "system_prompt": "p2",
                            "system_media": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": "!!!not-valid-b64!!!",
                                    },
                                }
                            ],
                        },
                    },
                ],
            )
        assert await db.list_presets(store) == []

        # Concurrent delete of update target rolls back earlier create in same batch
        with pytest.raises(LookupError, match="deleted concurrently"):
            await db.apply_preset_sync_batch(
                store,
                [
                    {"op": "create", "kwargs": {"name": "Preset Rollback", "system_prompt": "p1"}},
                    {"op": "update", "preset_id": "missing-id", "kwargs": {"system_prompt": "p2"}},
                ],
            )
        assert await db.list_presets(store) == []
    finally:
        await store.close()


def test_load_preset_snapshot_guards_non_mlx_keyerror_and_busy(tmp_path, monkeypatch):
    monkeypatch.setenv("HEYLOOK_PRESET_SNAPSHOT_DIR", str(tmp_path / "snaps"))
    app = FastAPI()
    app.include_router(preset_router)
    store = db.Store(str(tmp_path / "p.db"))
    app.state.db = store

    # Seed one preset + a fake snapshot header file so inspect_preset_snapshot passes
    pid = "preset-snap-1"
    store._conn.execute(
        "INSERT INTO presets (id, name, system_prompt, params, prompt_mode, created_at, updated_at) "
        "VALUES (?, 'P1', 'You are helpful.', '{}', 'replace', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
        (pid,),
    )
    prompt_hash = preset_snapshots.prompt_sha256("You are helpful.")
    monkeypatch.setattr(
        preset_snapshots,
        "inspect_preset_snapshot",
        lambda _p: {"prompt_sha256": prompt_hash},
    )

    gguf_cfg = ModelConfig(
        id="gguf-m",
        provider="gguf",
        config=GGUFModelConfig(model_path=str(tmp_path / "m.gguf")),
    )
    mlx_cfg = ModelConfig(
        id="mlx-m",
        provider="mlx",
        config=MLXModelConfig(model_path=str(tmp_path / "m")),
    )

    class _KeyErrProvider:
        def check_capacity(self):
            return None

        def import_prefix_snapshot(self, _p):
            raise KeyError("no prefix cache")

    class _BusyProvider:
        def check_capacity(self):
            raise ModelBusyError("MODEL_BUSY: busy")

    loaded = {"gguf-m": object(), "mlx-m": _KeyErrProvider()}
    app.state.router_instance = SimpleNamespace(
        app_config=SimpleNamespace(models=[gguf_cfg, mlx_cfg]),
        get_loaded_models=lambda: loaded,
    )

    client = TestClient(app, raise_server_exceptions=False)
    try:
        # Non-MLX -> 400 (not 500 AttributeError)
        r_gguf = client.post(f"/v1/presets/{pid}/snapshot/load", json={"model_id": "gguf-m"})
        assert r_gguf.status_code == 400, r_gguf.text

        # Unknown model -> 404
        r_missing = client.post(f"/v1/presets/{pid}/snapshot/load", json={"model_id": "nope"})
        assert r_missing.status_code == 404

        # KeyError -> 409 (not 500)
        r_key = client.post(f"/v1/presets/{pid}/snapshot/load", json={"model_id": "mlx-m"})
        assert r_key.status_code == 409, r_key.text

        # ModelBusyError -> 503
        loaded["mlx-m"] = _BusyProvider()
        r_busy = client.post(f"/v1/presets/{pid}/snapshot/load", json={"model_id": "mlx-m"})
        assert r_busy.status_code == 503, r_busy.text
    finally:
        store._conn.close()
        store._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 5. db.normalize_blocks & applied_preset_ids edge cases
# ---------------------------------------------------------------------------

def test_normalize_blocks_validates_audio_media_type_and_media_id():
    with pytest.raises(ValueError, match="Audio block requires"):
        db.normalize_blocks([{"type": "audio"}])

    with pytest.raises(ValueError, match="audio source 'media_type'"):
        db.normalize_blocks([{"type": "audio", "source": {"type": "url", "url": "https://x/a.wav", "media_type": 123}}])

    with pytest.raises(ValueError, match="image source 'media_id'"):
        db.normalize_blocks([{"type": "image", "source": {"type": "url", "url": "https://x/i.png", "media_id": 42}}])

    with pytest.raises(ValueError, match="video frame 'media_type'"):
        db.normalize_blocks([
            {
                "type": "video",
                "source": {
                    "type": "frames",
                    "frames": [{"data": "AAAA", "media_type": ["bad"]}],
                },
            }
        ])

    with pytest.raises(ValueError, match="video frame 'media_id'"):
        db.normalize_blocks([
            {
                "type": "video",
                "source": {
                    "type": "frames",
                    "frames": [{"url": "https://x/f.jpg", "media_id": 99}],
                },
            }
        ])


@pytest.mark.asyncio
async def test_applied_preset_ids_normalization_dedupe_and_mixed_update(tmp_path):
    store = db.Store(str(tmp_path / "conv_presets.db"))
    try:
        # Whitespace-only applied_preset_id normalizes to None / [] consistently
        c1 = await db.create_conversation(store, title="Blank", applied_preset_id="   ")
        assert c1["applied_preset_id"] is None
        assert c1["applied_preset_ids"] == []
        fetched = await db.get_conversation(store, c1["id"])
        assert fetched["applied_preset_id"] is None
        assert fetched["applied_preset_ids"] == []

        # Deduplication preserves order
        c2 = await db.create_conversation(
            store, title="Dedup", applied_preset_ids=["p1", "p2", "p1", " p2 "]
        )
        assert c2["applied_preset_ids"] == ["p1", "p2"]
        assert c2["applied_preset_id"] == "p1"

        # Mixed update: applied_preset_id='p2' with applied_preset_ids=None must NOT wipe p2
        updated = await db.update_conversation(
            store, c2["id"], applied_preset_id="p2", applied_preset_ids=None
        )
        assert updated["applied_preset_id"] == "p2"
        assert updated["applied_preset_ids"] == ["p2"]
    finally:
        await store.close()
