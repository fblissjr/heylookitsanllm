"""Targeted regression tests for Wave 1 Part 3 and verifier remediation fixes."""
from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError


@pytest.mark.unit
def test_router_evict_foreign_providers_reloops_capacity_check_and_clear_cache_busy(tmp_path: Path):
    from heylook_llm.config import AppConfig, GGUFModelConfig, ModelConfig
    from heylook_llm.providers.common.generation_gate import ModelBusyError
    from heylook_llm.router import ModelRouter

    empty_cfg = tmp_path / "heylook.toml"
    empty_cfg.write_text("", encoding="utf-8")
    cfg = AppConfig(
        models=[
            ModelConfig(id="g1", provider="gguf", config=GGUFModelConfig(model_path="/tmp/g1.gguf")),
        ],
        max_loaded_models=2,
    )
    router = ModelRouter(config_path=str(empty_cfg), log_level=30)
    router.app_config = cfg

    # Busy provider refuses router.clear_cache()
    busy_provider = SimpleNamespace(active_generations=1, unload=lambda: None,
                                    yield_background=lambda: False)
    router.providers["busy"] = busy_provider
    with pytest.raises(ModelBusyError):
        router.clear_cache()
    router.providers.clear()

    calls = {"evict": 0}

    def _fake_evict(incoming_kind: str) -> bool:
        calls["evict"] += 1
        return calls["evict"] == 1

    router._evict_foreign_providers = _fake_evict
    with patch("heylook_llm.providers.llama_server_provider.LlamaServerProvider.load_model", return_value=None):
        got = router.get_provider("g1")
    assert got is not None
    assert calls["evict"] == 2


@pytest.mark.unit
def test_gguf_describe_malformed_extra_args_not_configured(tmp_path: Path):
    from heylook_llm.config import GGUFModelConfig
    from heylook_llm.providers.gguf_describe import describe_static

    gguf_file = tmp_path / "m.gguf"
    gguf_file.write_bytes(b"")
    cfg = {
        "model_path": str(gguf_file),
        "extra_args": ["-ctxcp", "bad", "-cms", "nope", "--cache-reuse", "bad"],
    }
    desc = describe_static("m", cfg, GGUFModelConfig(**cfg), written=True, derived={})
    assert desc.settings["ctx_checkpoints"].provenance != "configured"
    assert desc.settings["checkpoint_min_step"].provenance != "configured"
    assert desc.settings["cache_reuse"].provenance != "configured"


@pytest.mark.unit
def test_embeddings_api_evicts_dead_gguf_provider_on_generation_failed():
    import threading
    from contextlib import nullcontext
    from heylook_llm.config import AppConfig, GGUFModelConfig, ModelConfig
    from heylook_llm.embeddings_api import embeddings_router

    class _DeadGGUFProvider:
        provider_name = "gguf"
        embedding = {"model_type": "gemma", "modalities": ["text"]}
        _base_url = None
        _proc = SimpleNamespace(poll=lambda: 1)

        def generation_active(self):
            return nullcontext()

        def embed(self, _req, abort_event=None):
            raise TimeoutError("llama-server timed out")

    app = FastAPI()
    app.include_router(embeddings_router)
    dead = _DeadGGUFProvider()
    mc = ModelConfig(id="emb-g", provider="gguf", config=GGUFModelConfig(model_path="/tmp/e.gguf"))
    fake_router = SimpleNamespace(
        app_config=AppConfig(models=[mc]),
        providers={"emb-g": dead},
        _last_used_ts={"emb-g": 1.0},
        cache_lock=threading.Lock(),
        get_provider=lambda _mid: dead,
    )
    app.state.router_instance = fake_router

    with patch(
        "heylook_llm.embeddings_api.embedding_info",
        return_value={"model_type": "gemma", "modalities": ["text"]},
    ):
        client = TestClient(app, raise_server_exceptions=False)
        res = client.post("/v1/embeddings", json={"model": "emb-g", "input": "hello"})
    assert res.status_code == 500
    assert "emb-g" not in fake_router.providers


@pytest.mark.unit
def test_mlx_provider_import_snapshot_after_unload_and_clear_cache_busy():
    pytest.importorskip("mlx.core")
    from heylook_llm.providers.mlx_provider import MLXProvider

    p = MLXProvider("m-test", {"model_path": "/tmp/fake"}, False)
    p._apc = SimpleNamespace()
    if hasattr(p, "model"):
        del p.model
    with pytest.raises(KeyError, match="not initialized"):
        p.import_prefix_snapshot("/tmp/snap.safetensors")

    from heylook_llm.providers.common.generation_gate import ModelBusyError

    with p.generation_active():
        with pytest.raises(ModelBusyError, match="while it is generating"):
            p.clear_cache()


@pytest.mark.unit
def test_capabilities_template_stamp_treats_heylook_override_as_symbolic(tmp_path: Path):
    from heylook_llm.capabilities import (
        _SYMBOLIC_TEMPLATE_SOURCES,
        template_supports_thinking,
    )

    assert "heylook_override" in _SYMBOLIC_TEMPLATE_SOURCES
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    override = tmp_path / "chat_template.heylook.jinja"
    override.write_text("{{ messages }}", encoding="utf-8")
    assert template_supports_thinking(str(tmp_path), "heylook_override") is False

    override.write_text("{% if enable_thinking %}<think></think>{% endif %}", encoding="utf-8")
    # Bump mtime to ensure stat tuple changes on coarse filesystems.
    st = override.stat()
    os.utime(override, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert template_supports_thinking(str(tmp_path), "heylook_override") is True


@pytest.mark.unit
def test_audio_block_and_tool_result_block_and_cache_warm_and_sampler_bounds():
    from heylook_llm.config import GGUFModelConfig, MLXModelConfig
    from heylook_llm.schema.content_blocks import AudioBlock, ImageBlock, TextBlock, ToolResultBlock
    from heylook_llm.schema.converters import to_chat_request
    from heylook_llm.schema.messages import CacheWarmRequest, Message, MessageCreateRequest

    # AudioBlock rejects blank data, allows optional media_type on base64.
    with pytest.raises(ValidationError):
        AudioBlock(source_type="base64", data="   ")
    audio_blk = AudioBlock(source_type="base64", data="UklGRg==")
    req_audio = MessageCreateRequest(model="m", messages=[Message(role="user", content=[audio_blk])])
    chat_audio = to_chat_request(req_audio)
    assert chat_audio.messages[0].content[0].input_audio.data == "UklGRg=="
    assert chat_audio.messages[0].content[0].input_audio.format is None

    # ToolResultBlock preserves ImageBlock and surfaces is_error=True.
    tr_img = ToolResultBlock(
        tool_use_id="call_1",
        content=[
            TextBlock(text="failed to render"),
            ImageBlock(source_type="base64", media_type="image/png", data="AAAA"),
        ],
        is_error=True,
    )
    tr_str = ToolResultBlock(tool_use_id="call_2", content="boom", is_error=True)
    req_tools = MessageCreateRequest(
        model="m",
        messages=[Message(role="user", content=[tr_img, tr_str])],
    )
    chat_tools = to_chat_request(req_tools)
    assert chat_tools.messages[0].role == "tool"
    assert isinstance(chat_tools.messages[0].content, list)
    assert chat_tools.messages[0].content[0].text == "[Error] failed to render"
    assert chat_tools.messages[0].content[1].type == "image_url"
    assert chat_tools.messages[1].content == "[Error] boom"

    # CacheWarmRequest rejects retired/misspelled fields.
    for bad in (
        {"model": "m", "enable_thinking": True},
        {"model": "m", "system_prompt": "hi"},
        {"model": "m", "chat_template_kwargs": {"enable_thinking": False}},
        {"model": "m", "steering": {"layer": 1}},
    ):
        with pytest.raises(ValidationError):
            CacheWarmRequest.model_validate(bad)

    # Model config sampler bounds.
    for cls in (MLXModelConfig, GGUFModelConfig):
        with pytest.raises(ValidationError):
            cls(model_path="/tmp/m", temperature=-0.1)
        with pytest.raises(ValidationError):
            cls(model_path="/tmp/m", top_p=1.5)
        with pytest.raises(ValidationError):
            cls(model_path="/tmp/m", max_tokens=0)
        with pytest.raises(ValidationError):
            cls(model_path="/tmp/m", repetition_penalty=0.0)
        with pytest.raises(ValidationError):
            cls(model_path="/tmp/m", presence_penalty=3.0)


@pytest.mark.unit
def test_preset_api_put_and_delete_by_external_key_use_canonical_id(tmp_path: Path):
    from heylook_llm import db
    from heylook_llm.preset_api import preset_router

    app = FastAPI()
    app.include_router(preset_router)

    async def _setup():
        return await db.get_connection(path=tmp_path / "test.db")

    conn = asyncio.run(_setup())
    app.state.db = conn
    try:
        client = TestClient(app)
        created = client.post(
            "/v1/presets",
            json={"name": "Alpha", "system_prompt": "v1", "external_key": "ext:alpha"},
        )
        assert created.status_code == 201, created.text
        canonical_id = created.json()["id"]

        deleted_snaps: list[str] = []
        with patch(
            "heylook_llm.preset_api.preset_snapshots.delete_preset_snapshots",
            side_effect=lambda pid: deleted_snaps.append(pid) or 0,
        ):
            upd = client.put("/v1/presets/ext:alpha", json={"system_prompt": "v2"})
            assert upd.status_code == 200, upd.text
            assert deleted_snaps == [canonical_id]

            rem = client.delete("/v1/presets/ext:alpha")
            assert rem.status_code == 200, rem.text
            assert rem.json()["id"] == canonical_id
            assert deleted_snaps == [canonical_id, canonical_id]

        assert client.get(f"/v1/presets/{canonical_id}").status_code == 404
    finally:
        asyncio.run(conn.close())


@pytest.mark.unit
def test_preset_sync_manifest_metadata_and_orphan_external_key(tmp_path: Path):
    from heylook_llm.preset_sync import find_orphan_presets, load_sync_entries

    prompt_md = tmp_path / "voice.md"
    prompt_md.write_text(
        "---\nname: Voice\nexternal_key: ext:voice\nprompt_mode: append\n"
        "composition:\n  - base\ntags:\n  - tone\n---\nSpeak softly.\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        'prefix = "Team: "\n\n[[presets]]\nname = "Voice"\npath = "voice.md"\n',
        encoding="utf-8",
    )

    entries = load_sync_entries([manifest])
    assert len(entries) == 1
    e = entries[0]
    assert e.external_key == "ext:voice"
    assert e.prompt_mode == "append"
    assert e.composition == ("base",)
    assert e.tags == ("tone",)

    remote = [
        {"id": "1", "name": "Team: Renamed Voice", "external_key": "ext:voice"},
        {"id": "2", "name": "Team: Truly Orphan", "external_key": None},
    ]
    orphans = find_orphan_presets(entries, remote, prefix="Team: ")
    assert [o["id"] for o in orphans] == ["2"]


@pytest.mark.unit
def test_audio_worker_early_cancels_bounded():
    from heylook_llm.audio_worker import AudioWorkerEngine, _MAX_EARLY_CANCELS

    st = AudioWorkerEngine()
    for i in range(_MAX_EARLY_CANCELS + 50):
        st.cancel_request(f"req-{i}")
    assert len(st._early_cancels) <= _MAX_EARLY_CANCELS


@pytest.mark.unit
def test_audio_and_coreai_router_popen_cleanup_json_guard_and_unload_drain(monkeypatch, tmp_path: Path):
    from heylook_llm.audio_router import AudioRouter, AudioWorkerError
    from heylook_llm.coreai_router import CoreAIRouter

    # AudioRouter cleans up sock_dir on Popen failure and guards malformed JSON.
    created_dirs: list[str] = []
    real_mkdtemp = __import__("tempfile").mkdtemp

    def _track_mkdtemp(*args, **kwargs):
        d = real_mkdtemp(*args, **kwargs)
        created_dirs.append(d)
        return d

    monkeypatch.setattr("heylook_llm.audio_router.tempfile.mkdtemp", _track_mkdtemp)
    monkeypatch.setattr("heylook_llm.audio_router.audio_runtime_available", lambda: True)
    monkeypatch.setattr(
        "heylook_llm.audio_router.subprocess.Popen",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("spawn failed")),
    )
    ar = AudioRouter(ready_timeout_s=0.1)
    with pytest.raises(OSError, match="spawn failed"):
        ar._ensure_worker_started()
    assert created_dirs and not Path(created_dirs[-1]).exists()

    with pytest.raises(AudioWorkerError) as ei:
        AudioRouter._decode_json_frame(b"not-json", "load")
    assert ei.value.status_code == 502

    # CoreAIRouter cleans up work_dir on Popen failure and drains/503s on busy unload.
    fake_bin = tmp_path / "coreai-worker"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.setattr("heylook_llm.coreai_router.tempfile.mkdtemp", _track_mkdtemp)
    monkeypatch.setattr(
        "heylook_llm.coreai_router.subprocess.Popen",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("coreai spawn failed")),
    )
    cr = CoreAIRouter(ready_timeout_s=0.05, worker_bin=fake_bin)
    with pytest.raises(OSError, match="coreai spawn failed"):
        cr._ensure_worker_started("m1", str(tmp_path))
    assert not Path(created_dirs[-1]).exists()

    # Busy in-flight request blocks unload and returns 503 on timeout.
    cr._loaded_models["m1"] = {"kind": "stt", "compute": "ane"}
    cr._requests_active["m1"] = 1
    with pytest.raises(AudioWorkerError) as cei:
        asyncio.run(cr.unload_model("m1"))
    assert cei.value.status_code == 503


@pytest.mark.unit
def test_tracked_stream_on_close_and_audio_delete_slash_model_routing():
    from heylook_llm.audio_api import audio_api_router
    from heylook_llm.providers.abort import AbortEvent
    from heylook_llm.request_registry import get_request_registry, tracked_stream

    closed = {"events": False}

    async def _fake_events_close():
        closed["events"] = True

    async def _never_iterated():
        yield b"chunk"

    abort = AbortEvent()
    ts = tracked_stream(_never_iterated(), "tts-abandon-1", abort, on_close=_fake_events_close)
    assert "tts-abandon-1" in get_request_registry().live_ids()
    asyncio.run(ts.aclose())
    assert closed["events"] is True
    assert "tts-abandon-1" not in get_request_registry().live_ids()

    # Route matching for DELETE /v1/audio/voices/{name} and /v1/audio/voices/{model:path}/{name}
    app = FastAPI()
    app.include_router(audio_api_router)
    seen: list[tuple[str | None, str]] = []

    async def _fake_delete(_req, *, name: str, model: str | None = None):
        seen.append((model, name))
        from fastapi import Response
        return Response(content=json.dumps({"deleted": True, "model": model, "name": name}), media_type="application/json")

    with patch("heylook_llm.audio_api._delete_managed_voice", side_effect=_fake_delete):
        client = TestClient(app)
        assert client.delete("/v1/audio/voices/alice").status_code == 200
        assert client.delete("/v1/audio/voices/mlx-community/Qwen3-TTS/alice").status_code == 200
    assert seen == [(None, "alice"), ("mlx-community/Qwen3-TTS", "alice")]


@pytest.mark.unit
def test_chat_template_mkstemp_and_multifunction_ane_vision_and_anatomy_304(tmp_path: Path):
    from heylook_llm.applets.anatomy_api import anatomy_router, strip_run_tokens
    from heylook_llm.chat_template_files import write_override
    from heylook_llm.embedding_models import _ane_vision_token_buckets

    # chat_template_files atomic write leaves no .tmp.<pid>
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    written, _ = write_override(
        str(model_dir),
        "{{ messages[0].content }}",
        provider="mlx",
        config={"model_path": str(model_dir)},
    )
    assert written.is_file()
    assert not list(model_dir.glob("*.tmp*"))

    # Multi-Function ANE vision metadata.json
    ane_dir = tmp_path / "ane_bundle"
    vision_dir = ane_dir / "EmbeddingGemma2VisionANE.mlmodelc"
    vision_dir.mkdir(parents=True)
    (vision_dir / "coremldata.bin").write_bytes(b"")
    (vision_dir / "metadata.json").write_text(
        json.dumps([
            {
                "functions": [
                    {"name": "v280", "inputSchema": [{"name": "pixels", "shape": "[1, 3, 672, 960]"}]},
                ]
            }
        ]),
        encoding="utf-8",
    )
    assert _ane_vision_token_buckets(ane_dir) == [280]

    # Anatomy strip_run_tokens + include_tokens=false 304 ETag
    run = {
        "format": "heylook_anatomy_v1",
        "run_id": "r1",
        "model_id": "m1",
        "prompts": [
            {
                "id": "p1",
                "label": "P1",
                "tokens": [{"idx": i, "text": f"t{i}" * 20} for i in range(60)],
            }
        ],
    }
    lean = strip_run_tokens(run)
    assert "tokens" not in lean["prompts"][0]
    assert lean["prompts"][0]["token_count"] == 60
    assert len(run["prompts"][0]["tokens"]) == 60

    anat_dir = tmp_path / "anatomy"
    anat_dir.mkdir()
    (anat_dir / "r1.json").write_text(json.dumps(run), encoding="utf-8")
    assert (anat_dir / "r1.json").stat().st_size >= 1024

    app = FastAPI()
    app.include_router(anatomy_router)
    with patch.dict(os.environ, {"HEYLOOK_ANATOMY_DIR": str(anat_dir)}):
        client = TestClient(app)
        r_first = client.get(
            "/api/applets/anatomy/runs/r1?include_tokens=false",
            headers={"Accept-Encoding": "gzip"},
        )
        assert r_first.status_code == 200
        etag = r_first.headers["etag"]
        r_second = client.get(
            "/api/applets/anatomy/runs/r1?include_tokens=false",
            headers={"Accept-Encoding": "gzip", "If-None-Match": etag},
        )
        assert r_second.status_code == 304


@pytest.mark.unit
def test_ram_fit_shard_isolation_and_telemetry_and_monitoring_and_conv_db(tmp_path: Path):
    from heylook_llm import db
    from heylook_llm.conversation_api import conversation_router
    from heylook_llm.conversation_generate_api import _media_ids_for_wire, _wire_content
    from heylook_llm.monitoring_api import get_metrics_collector, monitoring_router
    from heylook_llm.ram_fit import size_config_gb
    from heylook_llm.telemetry_api import telemetry_router

    # ram_fit counts only primary's own shard set, not unrelated *-of-*.gguf in same dir.
    (tmp_path / "alpha-00001-of-00002.gguf").write_bytes(b"a" * 1024)
    (tmp_path / "alpha-00002-of-00002.gguf").write_bytes(b"a" * 1024)
    (tmp_path / "beta-00001-of-00003.gguf").write_bytes(b"b" * 1024)
    (tmp_path / "beta-00002-of-00003.gguf").write_bytes(b"b" * 1024)
    (tmp_path / "beta-00003-of-00003.gguf").write_bytes(b"b" * 1024)
    _, notes = size_config_gb({"model_path": str(tmp_path / "alpha-00001-of-00002.gguf")})
    assert any("2-shard set" in n for n in notes)

    # telemetry_api rejects non-string level and truncates nested values.
    tel_app = FastAPI()
    tel_app.include_router(telemetry_router)
    tel_client = TestClient(tel_app)
    bad = tel_client.post("/v1/telemetry/events", json={"events": [{"type": "err", "level": {"bad": 1}}]})
    assert bad.status_code == 422
    recorded: list[dict] = []
    with patch("heylook_llm.telemetry_api.observability.record_event", side_effect=lambda *a, **kw: recorded.append(kw["fields"])):
        ok = tel_client.post(
            "/v1/telemetry/events",
            json={"events": [{"type": "err", "nested": {"big": "x" * 5000, "arr": list(range(100))}}]},
        )
        assert ok.status_code == 200
        assert len(recorded[0]["nested"]["big"]) == 2000
        assert len(recorded[0]["nested"]["arr"]) == 32

    # monitoring_api switches metrics collector on new router and accepts empty POST /v1/cache/clear.
    r1 = SimpleNamespace(get_loaded_models=lambda: {})
    r2 = SimpleNamespace(get_loaded_models=lambda: {})
    c1 = get_metrics_collector(r1)
    c2 = get_metrics_collector(r2)
    assert c1 is not c2 and c2.router is r2

    mon_app = FastAPI()
    mon_app.include_router(monitoring_router)
    mon_app.state.router_instance = r2
    mon_client = TestClient(mon_app)
    res_clear = mon_client.post("/v1/cache/clear")
    assert res_clear.status_code == 200
    assert res_clear.json() == {"deleted_count": 0}

    # conversation_api role validation, 404 on missing truncate, sanitized media_type, video frames[] externalization.
    async def _run_db_checks():
        conn = await db.get_connection(path=tmp_path / "conv.db")
        try:
            conv_app = FastAPI()
            conv_app.include_router(conversation_router)
            conv_app.state.db = conn
            cclient = TestClient(conv_app)

            conv = await db.create_conversation(conn, title="Video test")
            cid = conv["id"]
            assert cclient.post(f"/v1/conversations/{cid}/messages", json={"role": "bogus", "content": "hi"}).status_code == 422
            assert cclient.delete("/v1/conversations/does-not-exist/messages?after=0").status_code == 404

            raw_svg = base64.b64encode(b"<svg/>").decode()
            raw_jpg = base64.b64encode(b"\xff\xd8\xff\xe0").decode()
            msg = await db.append_message(
                conn,
                cid,
                role="user",
                content=[
                    {"type": "image", "source": {"type": "base64", "media_type": "image/svg+xml", "data": raw_svg}},
                    {
                        "type": "video",
                        "source": {
                            "type": "frames",
                            "fps": 2.0,
                            "frames": [{"media_type": "image/jpeg", "data": raw_jpg}],
                        },
                    },
                ],
            )
            img_block = msg["content_blocks"][0]
            assert img_block["source"]["media_type"] == "application/octet-stream"

            vid_block = msg["content_blocks"][1]
            frame0 = vid_block["source"]["frames"][0]
            assert "media_id" in frame0 and "data" not in frame0
            assert frame0["url"].startswith(f"/v1/conversations/{cid}/media/")

            # Clone rewrites video frame URLs to the new conversation ID.
            cloned = await db.clone_conversation(conn, cid)
            cloned_frame = cloned["messages"][0]["content_blocks"][1]["source"]["frames"][0]
            assert cloned_frame["url"].startswith(f"/v1/conversations/{cloned['id']}/media/")

            # Wire build prefetches and resolves externalized video frames back to data URIs.
            mids = _media_ids_for_wire([msg], ["vision", "video"])
            assert frame0["media_id"] in mids
            blobs = await db.get_media_blobs(conn, cid, mids)
            wire = _wire_content(msg["content_blocks"], ["vision", "video"], {"images": 0, "audio": 0}, blobs)
            vid_wire = [p for p in wire if p.get("type") == "input_video"][0]
            assert vid_wire["input_video"]["frames"][0] == f"data:image/jpeg;base64,{raw_jpg}"
        finally:
            await conn.close()

    asyncio.run(_run_db_checks())


@pytest.mark.unit
def test_pass1_tracked_stream_gc_telemetry_type_preset_slash_and_empty_clear(tmp_path: Path):
    import gc
    from heylook_llm import db
    from heylook_llm.preset_api import preset_router
    from heylook_llm.preset_sync import load_sync_entries, plan_preset_sync
    from heylook_llm.providers.abort import AbortEvent
    from heylook_llm.request_registry import tracked_stream
    from heylook_llm.telemetry_api import telemetry_router

    # 1. _TrackedAsyncStream.__del__ signals abort_event when GC'd unclosed
    async def _never_iterated():
        yield b"x"

    abort = AbortEvent()
    ts = tracked_stream(_never_iterated(), "gc-abort-1", abort)
    del ts
    gc.collect()
    assert abort.is_set()

    # 2. telemetry_api validates non-string event 'type' -> 422 and caps lengths to 128
    t_app = FastAPI()
    t_app.include_router(telemetry_router)
    t_client = TestClient(t_app)
    assert t_client.post("/v1/telemetry/events", json={"events": [{"type": 123}]}).status_code == 422
    long_key = "k" * 200
    long_type = "t" * 200
    captured: list[tuple[str, dict]] = []
    with patch(
        "heylook_llm.telemetry_api.observability.record_event",
        side_effect=lambda ev_type, **kw: captured.append((ev_type, kw["fields"])),
    ):
        resp = t_client.post(
            "/v1/telemetry/events",
            json={"events": [{"type": long_type, long_key: "v"}]},
        )
    assert resp.status_code == 200
    assert len(captured[0][0]) == 128
    assert all(len(k) <= 128 for k in captured[0][1])

    # 3. preset_sync preserves explicit empty tags: [] and composition: [] so sync can clear them
    md = tmp_path / "clear.md"
    md.write_text("---\nname: ClearMe\ntags: []\ncomposition: []\n---\nBody.\n", encoding="utf-8")
    entries = load_sync_entries([md])
    assert entries[0].tags == ()
    assert entries[0].composition == ()
    actions = plan_preset_sync(
        entries,
        [{
            "id": "p1",
            "name": "ClearMe",
            "system_prompt": "Body.",
            "params": {},
            "tags": ["old"],
            "composition": ["other"],
        }],
        overwrite=True,
    )
    assert actions[0].action == "update"
    assert actions[0].new_tags == ()
    assert actions[0].new_composition is None

    # 4. preset_api {preset_id:path} routes slash-containing external_key on PUT/DELETE/snapshot
    async def _run_preset_routes():
        conn = await db.get_connection(path=tmp_path / "presets.db")
        try:
            app = FastAPI()
            app.state.db = conn
            app.include_router(preset_router)
            client = TestClient(app)
            created = client.post(
                "/v1/presets",
                json={"name": "SlashPreset", "system_prompt": "Hi", "external_key": "ns/item"},
            )
            assert created.status_code == 201
            upd = client.put("/v1/presets/ns/item", json={"system_prompt": "Updated"})
            assert upd.status_code == 200
            assert upd.json()["system_prompt"] == "Updated"
            snap_del = client.delete("/v1/presets/ns/item/snapshot")
            assert snap_del.status_code == 200
            assert snap_del.json()["preset_id"] == created.json()["id"]
            deleted = client.delete("/v1/presets/ns/item")
            assert deleted.status_code == 200
            assert deleted.json()["id"] == created.json()["id"]
        finally:
            await conn.close()

    asyncio.run(_run_preset_routes())
