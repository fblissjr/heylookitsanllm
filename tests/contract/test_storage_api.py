"""Contract tests for /v1/admin/storage, /v1/admin/storage/prune, and startup disclosure."""
from __future__ import annotations

import asyncio
import json
import os
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from heylook_llm.audio_api import audio_api_router
from heylook_llm.audio_worker import encode_wav_bytes
from heylook_llm.auth import AccessGateMiddleware
from heylook_llm.config import AppConfig
from heylook_llm.db import Store, create_conversation, create_preset
from heylook_llm.host_check import HostCheckMiddleware
from heylook_llm.preset_snapshots import PREFIX_SNAPSHOT_FORMAT, prompt_sha256
from heylook_llm.storage_api import format_storage_startup_summary, storage_router
from heylook_llm.voice_store import VoiceRegistry


def _make_wav(duration_s: float = 0.25, sr: int = 24000) -> bytes:
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    return encode_wav_bytes(0.2 * np.sin(2.0 * np.pi * 440.0 * t), sr)


def _write_fake_snapshot(
    path: Path,
    *,
    preset_id: str,
    model_id: str,
    p_sha: str,
    valid: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not valid:
        path.write_bytes(b"corrupted-safetensors")
        return
    manifest = {
        "preset_id": preset_id,
        "model_id": model_id,
        "token_ids": [1, 2, 3],
        "layers": [{"idx": 0}],
        "prompt_sha256": p_sha,
    }
    header = {
        "__metadata__": {
            "format": PREFIX_SNAPSHOT_FORMAT,
            "manifest": json.dumps(manifest),
        },
        "dummy": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
    }
    h_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(h_bytes)) + h_bytes + b"\x00\x00\x00\x00")


@pytest.fixture
def storage_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HEYLOOK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HEYLOOK_VOICES_DIR", str(tmp_path / "voices"))
    monkeypatch.setenv("HEYLOOK_PRESET_SNAPSHOT_DIR", str(tmp_path / "prefix_snapshots"))
    monkeypatch.setenv("HEYLOOK_LOGS_DIR", str(tmp_path / "logs"))

    db_path = tmp_path / "conversations.db"
    store = Store(str(db_path))
    voice_registry = VoiceRegistry()

    tts_base = tmp_path / "Qwen3-TTS-Base"
    tts_base.mkdir()
    (tts_base / "config.json").write_text(json.dumps({
        "model_type": "qwen3_tts",
        "tts_model_type": "base",
        "sample_rate": 24000,
        "talker_config": {"spk_id": {}},
    }))

    llm_dir = tmp_path / "Qwen4-Test"
    llm_dir.mkdir()
    (llm_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))

    app_cfg = AppConfig(
        models=[
            {"id": "Qwen3-TTS-Base", "provider": "mlx", "config": {"model_path": str(tts_base)}},
            {"id": "Qwen4-Test", "provider": "mlx", "config": {"model_path": str(llm_dir)}},
        ],
        allowed_hosts=["testserver"],
    )
    fake_router = SimpleNamespace(
        app_config=app_cfg,
        voice_registry=voice_registry,
    )

    app = FastAPI()
    app.add_middleware(AccessGateMiddleware)
    app.add_middleware(HostCheckMiddleware)
    app.include_router(audio_api_router)
    app.include_router(storage_router)
    app.state.router_instance = fake_router
    app.state.db = store
    app.state.voice_registry = voice_registry

    try:
        with TestClient(app) as client:
            yield client, store, tmp_path
    finally:
        asyncio.run(store.close())


def test_storage_inventory_classification_and_prune(storage_env):
    client, store, tmp_path = storage_env
    wav = _make_wav()

    # Seed 1 conversation, 1 preset, 2 voices (across 2 owner_apps), 1 orphan voice WAV,
    # and 5 snapshots covering every classification state.
    asyncio.run(create_conversation(store, title="Test Conv"))
    preset = asyncio.run(create_preset(store, name="P1", system_prompt="Current system prompt."))
    good_sha = prompt_sha256("Current system prompt.")

    assert client.post(
        "/v1/audio/voices",
        files={"file": ("v1.wav", wav, "audio/wav")},
        data={"name": "voice_th", "owner_app": "talking-head"},
    ).status_code == 201
    assert client.post(
        "/v1/audio/voices",
        files={"file": ("v2.wav", _make_wav(0.35), "audio/wav")},
        data={"name": "voice_ui", "owner_app": "audio-playground"},
    ).status_code == 201

    orphan_wav = tmp_path / "voices" / "ff" / ("f" * 64 + ".wav")
    orphan_wav.parent.mkdir(parents=True, exist_ok=True)
    orphan_wav.write_bytes(b"RIFForphan")
    old_ts = time.time() - 120.0
    os.utime(orphan_wav, (old_ts, old_ts))

    snap_dir = tmp_path / "prefix_snapshots"
    _write_fake_snapshot(snap_dir / "fresh.safetensors", preset_id=preset["id"], model_id="Qwen4-Test", p_sha=good_sha)
    _write_fake_snapshot(snap_dir / "stale.safetensors", preset_id=preset["id"], model_id="Qwen4-Test", p_sha="0" * 64)
    _write_fake_snapshot(snap_dir / "orphan_preset.safetensors", preset_id="gone", model_id="Qwen4-Test", p_sha=good_sha)
    _write_fake_snapshot(snap_dir / "orphan_model.safetensors", preset_id=preset["id"], model_id="Deleted-Model", p_sha=good_sha)
    _write_fake_snapshot(snap_dir / "invalid.safetensors", preset_id="", model_id="", p_sha="", valid=False)

    # 1. GET /v1/admin/storage reports accurate counts, staleness, and ZERO absolute paths
    r_inv = client.get("/v1/admin/storage")
    assert r_inv.status_code == 200, r_inv.text
    inv = r_inv.json()
    assert str(tmp_path) not in json.dumps(inv)
    assert inv["database"]["filename"] == "conversations.db"
    assert inv["database"]["tables"]["conversations"] == 1
    assert inv["database"]["tables"]["presets"] == 1
    assert inv["database"]["tables"]["voices"] == 2

    assert inv["voices"]["count"] == 2
    assert inv["voices"]["disk_files"] == 3
    assert inv["voices"]["orphan_files"] == 1
    assert set(inv["voices"]["by_owner_app"].keys()) == {"audio-playground", "talking-head"}

    snaps_by_name = {s["filename"]: s["status"] for s in inv["prefix_snapshots"]["items"]}
    assert snaps_by_name == {
        "fresh.safetensors": "fresh",
        "stale.safetensors": "stale_prompt",
        "orphan_preset.safetensors": "orphan_preset",
        "orphan_model.safetensors": "orphan_model",
        "invalid.safetensors": "invalid",
    }
    assert inv["prefix_snapshots"]["fresh_count"] == 1
    assert inv["prefix_snapshots"]["stale_count"] == 4

    # 2. POST /v1/admin/storage/prune defaults to dry_run=True (deletes nothing)
    r_dry = client.post("/v1/admin/storage/prune")
    assert r_dry.status_code == 200, r_dry.text
    dry = r_dry.json()
    assert dry["dry_run"] is True
    assert dry["snapshots_pruned"] == 0
    assert dry["voice_files_pruned"] == 0
    assert len(dry["candidates"]) == 5
    assert dry["wal_checkpoint"] is None
    assert orphan_wav.is_file()
    assert (snap_dir / "stale.safetensors").is_file()

    # 3. POST /v1/admin/storage/prune with dry_run=False removes only stale/orphan items
    r_run = client.post("/v1/admin/storage/prune", json={"dry_run": False})
    assert r_run.status_code == 200, r_run.text
    ran = r_run.json()
    assert ran["dry_run"] is False
    assert ran["snapshots_pruned"] == 4
    assert ran["voice_files_pruned"] == 1
    assert ran["wal_checkpoint"]["busy"] == 0
    assert (snap_dir / "fresh.safetensors").is_file()
    assert not (snap_dir / "stale.safetensors").exists()
    assert not orphan_wav.exists()
    # Registered voices and presets remain intact
    assert client.get("/v1/audio/voices").json()["total"] == 2


def test_storage_routes_gate_and_startup_summary(storage_env, monkeypatch):
    client, store, tmp_path = storage_env

    # Startup summary discloses all 4 stores concisely
    line = format_storage_startup_summary(
        db_path=store.path,
        voices_root=tmp_path / "voices",
        snapshots_root=tmp_path / "prefix_snapshots",
        log_dir=tmp_path / "logs",
        observability_level="off",
        db_counts={"conversations": 2, "presets": 3, "voices": 1},
    )
    assert "db:" in line
    assert "(2 convs, 3 presets, 1 voices)" in line
    assert "voices:" in line
    assert "snapshots:" in line
    assert "logs: off" in line

    # Access gate + optional admin token both protect storage routes
    monkeypatch.setenv("HEYLOOK_API_KEY", "test-storage-key")
    assert client.get("/v1/admin/storage").status_code == 401
    assert client.post("/v1/admin/storage/prune").status_code == 401

    monkeypatch.setenv("HEYLOOK_ADMIN_TOKEN", "test-admin-tok")
    assert client.get(
        "/v1/admin/storage", headers={"x-api-key": "test-storage-key"}
    ).status_code == 401
    assert client.get(
        "/v1/admin/storage",
        headers={"x-api-key": "test-storage-key", "X-Heylook-Admin-Token": "test-admin-tok"},
    ).status_code == 200


def test_storage_prune_respects_grace_window_and_skips_active_temp_files(storage_env):
    client, _store, tmp_path = storage_env
    fresh_orphan = tmp_path / "voices" / "aa" / ("a" * 64 + ".wav")
    fresh_orphan.parent.mkdir(parents=True, exist_ok=True)
    fresh_orphan.write_bytes(b"RIFFfresh")

    active_tmp = tmp_path / "voices" / "aa" / ("." + "a" * 64 + ".wav.tmp123")
    active_tmp.write_bytes(b"in-flight-write")

    # Active fresh dotfiles are hidden from inventory orphans; fresh unreferenced WAVs are visible
    inv = client.get("/v1/admin/storage").json()
    assert inv["voices"]["orphan_files"] == 1

    # Default orphan_min_age_seconds=60 spares both fresh unreferenced WAV and active temp file
    r_default = client.post("/v1/admin/storage/prune", json={"dry_run": False})
    assert r_default.status_code == 200, r_default.text
    assert r_default.json()["voice_files_pruned"] == 0
    assert fresh_orphan.is_file()
    assert active_tmp.is_file()

    # Explicit orphan_min_age_seconds=0 forces immediate prune of unreferenced files
    r_force = client.post(
        "/v1/admin/storage/prune",
        json={"dry_run": False, "orphan_min_age_seconds": 0},
    )
    assert r_force.status_code == 200, r_force.text
    assert r_force.json()["voice_files_pruned"] == 2
    assert not fresh_orphan.exists()
    assert not active_tmp.exists()


def test_prompt_sha256_matches_db_normalization_and_anatomy_env(storage_env, monkeypatch):
    from heylook_llm.db import compute_prompt_sha256

    client, store, tmp_path = storage_env
    raw_prompt = "Line one.\r\nLine two.\r\n"
    assert prompt_sha256(raw_prompt) == compute_prompt_sha256(raw_prompt)

    preset = asyncio.run(create_preset(store, name="P_CRLF", system_prompt=raw_prompt))
    snap_dir = tmp_path / "prefix_snapshots"
    _write_fake_snapshot(
        snap_dir / "crlf_fresh.safetensors",
        preset_id=preset["id"],
        model_id="Qwen4-Test",
        p_sha=prompt_sha256(raw_prompt),
    )

    anatomy_dir = tmp_path / "custom_anatomy"
    anatomy_dir.mkdir()
    (anatomy_dir / "trace_1.json").write_text('{"id": "trace_1"}')
    monkeypatch.setenv("HEYLOOK_ANATOMY_DIR", str(anatomy_dir))

    inv = client.get("/v1/admin/storage").json()
    snaps = {s["filename"]: s["status"] for s in inv["prefix_snapshots"]["items"]}
    assert snaps["crlf_fresh.safetensors"] == "fresh"
    assert inv["research_artifacts"]["anatomy"]["files"] == 1
    assert inv["research_artifacts"]["anatomy"]["bytes"] == len('{"id": "trace_1"}')
