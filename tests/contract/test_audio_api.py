"""Contract tests for /v1/audio/transcriptions, /v1/audio/speech, discovery, and cancellation."""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from heylook_llm.admin_api import admin_router
from heylook_llm.audio_api import audio_api_router
from heylook_llm.audio_worker import encode_wav_bytes, float_to_pcm16_bytes
from heylook_llm.auth import AccessGateMiddleware
from heylook_llm.config import AppConfig
from heylook_llm.db import Store, clear_all_data, create_conversation
from heylook_llm.host_check import HostCheckMiddleware
from heylook_llm.model_ops_api import model_ops_router, models_router
from heylook_llm.monitoring_api import monitoring_router
from heylook_llm.request_registry import RequestIdEchoMiddleware
from heylook_llm.requests_api import requests_router
from heylook_llm.voice_store import VoiceRegistry, voice_wav_path


def _make_wav(duration_s: float = 0.25, sr: int = 16000) -> bytes:
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    return encode_wav_bytes(0.2 * np.sin(2.0 * np.pi * 440.0 * t), sr)


class _StubAudioRouter:
    """In-process stub implementing the AudioRouter async interface for contract tests."""

    def __init__(self):
        self.loaded: set[str] = set()
        self.cancelled_ids: list[str] = []
        self.invalidated_voices: list[tuple[str | None, str]] = []
        self.last_speech_kwargs: dict | None = None
        self.last_transcribe_kwargs: dict | None = None
        self.cancel_events: dict[str, threading.Event] = {}
        self.block_after_first_chunk = False
        self.first_chunk_emitted = threading.Event()
        self.release_stream = threading.Event()
        self.next_voice_cache: str = "na"
        self.observed_caps: dict[str, dict] = {}

    def get_loaded_model_ids(self) -> set[str]:
        return set(self.loaded)

    def get_observed_audio_caps(self, model_id: str):
        if model_id not in self.loaded:
            return None
        caps = self.observed_caps.get(model_id)
        return dict(caps) if isinstance(caps, dict) else None

    def cancel_request_sync(self, request_id: str) -> bool:
        self.cancelled_ids.append(request_id)
        ev = self.cancel_events.get(request_id)
        if ev is not None:
            ev.set()
        self.release_stream.set()
        return True

    async def invalidate_voice(self, *, ref_audio_path: str, model_id: str | None = None) -> bool:
        self.invalidated_voices.append((model_id, ref_audio_path))
        return True

    def collect_metrics_sync(self) -> dict:
        return {
            mid: {
                "memory_mb": 2400.0,
                "memory_source": "audio_worker_rss",
                "requests_active": 0,
                "requests_queued": 0,
            }
            for mid in self.loaded
        }

    async def load_model(self, *, model_id: str, model_path: str, kind: str, warm: bool = False):
        self.loaded.add(model_id)
        return {"status": "loaded", "model_id": model_id, "warmed": warm, "warm_ms": 12 if warm else 0}

    async def unload_model(self, model_id=None):
        if model_id is None:
            out = list(self.loaded)
            self.loaded.clear()
            return out
        if model_id in self.loaded:
            self.loaded.remove(model_id)
            return [model_id]
        return []

    async def transcribe(self, **kwargs):
        self.last_transcribe_kwargs = kwargs
        self.loaded.add(kwargs["model_id"])
        return {
            "text": "hello from parakeet",
            "language": kwargs.get("language") or "en",
            "duration_s": 0.25,
            "performance": {
                "latency_ms": 42.0,
                "rtf": 0.168,
                "model": kwargs["model_id"],
            },
            "memory_mb": 1250.0,
        }

    async def open_speech_stream(self, **kwargs):
        self.last_speech_kwargs = kwargs
        self.loaded.add(kwargs["model_id"])
        req_id = kwargs["request_id"]
        cancel_ev = threading.Event()
        self.cancel_events[req_id] = cancel_ev
        pcm_chunk = float_to_pcm16_bytes(np.zeros((2400,), dtype=np.float32))
        wav_bytes = encode_wav_bytes(np.zeros((2400,), dtype=np.float32), 24000)

        async def _gen():
            if kwargs["stream"]:
                yield ("chunk", pcm_chunk)
                self.first_chunk_emitted.set()
                if self.block_after_first_chunk:
                    await asyncio.to_thread(self.release_stream.wait, 3.0)
                if cancel_ev.is_set():
                    return
                yield ("chunk", pcm_chunk)
                yield ("done", {
                    "sample_rate": 24000,
                    "channels": 1,
                    "ttfa_ms": 35.0,
                    "total_ms": 95.0,
                    "audio_duration_s": 0.2,
                    "rtf": 0.475,
                    "chunks": 2,
                    "cancelled": False,
                    "memory_mb": 3400.0,
                })
            else:
                payload = wav_bytes if kwargs["response_format"] == "wav" else pcm_chunk
                yield ("chunk", payload)
                yield ("done", {
                    "sample_rate": 24000,
                    "channels": 1,
                    "ttfa_ms": 90.0,
                    "total_ms": 90.0,
                    "audio_duration_s": 0.1,
                    "rtf": 0.9,
                    "chunks": 1,
                    "cancelled": False,
                    "memory_mb": 3400.0,
                })

        voice_cache = self.next_voice_cache
        return {"sample_rate": 24000, "channels": 1, "voice_cache": voice_cache, "memory_mb": 3400.0}, _gen()


@pytest.fixture
def audio_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HEYLOOK_VOICES_DIR", str(tmp_path / "managed_voices"))
    store = Store(str(tmp_path / "test_audio.db"))
    voice_registry = VoiceRegistry()

    stt_dir = tmp_path / "parakeet-tdt-0.6b-v3"
    stt_dir.mkdir()
    (stt_dir / "config.json").write_text(json.dumps({
        "preprocessor": {"sample_rate": 16000},
        "encoder": {"d_model": 1024},
        "decoding": {"model_type": "tdt"},
    }))

    tts_base = tmp_path / "Qwen3-TTS-12Hz-1.7B-Base-bf16"
    tts_base.mkdir()
    (tts_base / "config.json").write_text(json.dumps({
        "model_type": "qwen3_tts",
        "tts_model_type": "base",
        "sample_rate": 24000,
        "talker_config": {"spk_id": {}},
    }))

    tts_cv = tmp_path / "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
    tts_cv.mkdir()
    (tts_cv / "config.json").write_text(json.dumps({
        "model_type": "qwen3_tts",
        "tts_model_type": "custom_voice",
        "sample_rate": 24000,
        "talker_config": {"spk_id": {"Vivian": [0], "Ryan": [1]}},
    }))

    llm_dir = tmp_path / "Qwen4-35B-A3B-MLX-8bit"
    llm_dir.mkdir()
    (llm_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))

    app_cfg = AppConfig(
        models=[
            {"id": "parakeet-tdt-0.6b-v3", "provider": "mlx", "config": {"model_path": str(stt_dir)}},
            {"id": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "provider": "mlx", "config": {"model_path": str(tts_base)}},
            {"id": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16", "provider": "mlx", "config": {"model_path": str(tts_cv)}},
            {"id": "Qwen4-35B-A3B-MLX-8bit", "provider": "mlx", "config": {"model_path": str(llm_dir)}},
        ],
        allowed_hosts=["testserver"],
    )

    stub_audio = _StubAudioRouter()
    llm_get_provider_calls = []

    def _get_provider(mid):
        llm_get_provider_calls.append(mid)
        raise AssertionError(f"LLM ModelRouter.get_provider must never be called for audio model {mid}")

    fake_llm_router = SimpleNamespace(
        app_config=app_cfg,
        providers=OrderedDict({"Qwen4-35B-A3B-MLX-8bit": object()}),
        audio_router=stub_audio,
        voice_registry=voice_registry,
        get_loaded_models=lambda: dict({"Qwen4-35B-A3B-MLX-8bit": object()}),
        list_available_models=lambda: [m.id for m in app_cfg.models],
        get_provider=_get_provider,
        get_model_status=lambda mid: {"loaded": mid == "Qwen4-35B-A3B-MLX-8bit"},
        reload_config=lambda: None,
        is_loading=lambda mid: False,
        unload_model=lambda mid: False,
    )

    app = FastAPI()
    app.add_middleware(AccessGateMiddleware)
    app.add_middleware(HostCheckMiddleware)
    app.add_middleware(RequestIdEchoMiddleware)
    app.include_router(audio_api_router)
    app.include_router(models_router)
    app.include_router(model_ops_router)
    app.include_router(admin_router)
    app.include_router(monitoring_router)
    app.include_router(requests_router)
    app.state.router_instance = fake_llm_router
    app.state.audio_router = stub_audio
    app.state.db = store
    app.state.voice_registry = voice_registry

    try:
        with TestClient(app) as client:
            yield client, stub_audio, fake_llm_router, llm_get_provider_calls
    finally:
        asyncio.run(store.close())


def test_discovery_models_and_capabilities(audio_env):
    client, _, _, _ = audio_env

    # /v1/models exposes STT and TTS with capabilities (never "chat") and engine.audio
    rows = {r["id"]: r for r in client.get("/v1/models").json()["data"]}
    stt = rows["parakeet-tdt-0.6b-v3"]
    assert stt["capabilities"] == ["stt"]
    assert "chat" not in stt["capabilities"]
    assert stt["engine"]["runtime"]["value"] == "mlx-audio"
    assert stt["engine"]["audio"]["kind"] == "stt"
    assert stt["engine"]["audio"]["sample_rate"] == 16000
    assert stt["engine"]["audio"]["supported_formats"] == ["wav"]

    tts = rows["Qwen3-TTS-12Hz-1.7B-Base-bf16"]
    assert tts["capabilities"] == ["tts", "tts_streaming", "voice_cloning"]
    assert "chat" not in tts["capabilities"]
    assert tts["engine"]["audio"]["kind"] == "tts"
    assert tts["engine"]["audio"]["sample_rate"] == 24000
    assert tts["engine"]["audio"]["channels"] == 1
    assert tts["engine"]["audio"]["supports_streaming_pcm"] is True
    assert tts["engine"]["audio"]["supports_ref_audio"] is True
    assert "limits" in tts["engine"]["audio"]

    # No absolute paths anywhere in /v1/models
    for row in rows.values():
        assert "/var/" not in json.dumps(row) and "/tmp/" not in json.dumps(row)

    # /v1/capabilities includes audio endpoints when runtime is available...
    with patch("heylook_llm.audio_models.audio_runtime_available", return_value=True):
        caps_on = client.get("/v1/capabilities").json()
        assert caps_on["endpoints"]["audio_transcriptions"]["endpoint"] == "/v1/audio/transcriptions"
        assert caps_on["endpoints"]["audio_speech"]["endpoint"] == "/v1/audio/speech"

    # ...and OMITS them completely when neither [audio] nor CoreAI ANE worker is installed
    with (
        patch("heylook_llm.audio_models.audio_runtime_available", return_value=False),
        patch("heylook_llm.coreai_router.coreai_runtime_available", return_value=False),
    ):
        caps_off = client.get("/v1/capabilities").json()
        assert "audio_transcriptions" not in caps_off["endpoints"]
        assert "audio_speech" not in caps_off["endpoints"]


def test_speech_streaming_pcm_headerless_and_default_voice(audio_env):
    client, stub_audio, fake_llm_router, llm_calls = audio_env

    res = client.post(
        "/v1/audio/speech",
        headers={"X-Request-ID": "th-tts-stream-1"},
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
            "input": "Hello world.",
            "voice": "default",
            "response_format": "pcm",
            "stream": True,
        },
    )
    assert res.status_code == 200, res.text
    assert res.headers["content-type"].startswith("audio/pcm")
    assert res.headers["x-audio-sample-rate"] == "24000"
    assert res.headers["x-audio-channels"] == "1"
    assert res.headers["x-audio-voice-cache"] == "na"
    assert res.headers["x-request-id"] == "th-tts-stream-1"
    assert not res.content.startswith(b"RIFF")
    assert b"RIFF" not in res.content
    assert len(res.content) == 2400 * 2 * 2
    assert llm_calls == []
    assert "Qwen4-35B-A3B-MLX-8bit" in fake_llm_router.providers

    # CustomVoice also accepts voice="default" + instruct -> resolves to first built-in speaker
    res_cv = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "input": "Hello from custom voice.",
            "voice": "default",
            "instruct": "Speak in a dry, deadpan tone.",
            "response_format": "wav",
            "stream": False,
        },
    )
    assert res_cv.status_code == 200, res_cv.text
    assert res_cv.headers["content-type"].startswith("audio/wav")
    assert res_cv.content.startswith(b"RIFF")
    assert stub_audio.last_speech_kwargs["speaker"] == "Ryan"
    assert stub_audio.last_speech_kwargs["instruct"] == "Speak in a dry, deadpan tone."


@pytest.mark.parametrize(
    "payload,expected_status",
    [
        # Extra unknown field -> 422
        ({"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "input": "hi", "unknown_extra": 0.5}, 422),
        # Local filesystem path string for ref_audio -> 422
        ({"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "input": "hi", "ref_audio": "/etc/passwd"}, 422),
        # file:// URL for ref_audio -> 422
        (
            {
                "model": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
                "input": "hi",
                "ref_audio": {"type": "url", "url": "file:///etc/passwd"},
            },
            422,
        ),
        # Streaming WAV unsupported -> 422
        ({"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "input": "hi", "response_format": "wav", "stream": True}, 422),
        # Unknown voice -> 422
        ({"model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16", "input": "hi", "voice": "ghost"}, 422),
        # ref_audio on CustomVoice model without voice cloning -> 422
        (
            {
                "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
                "input": "hi",
                "ref_audio": {"type": "base64", "media_type": "audio/wav", "data": "UklGRg=="},
            },
            422,
        ),
        # instruct on Base model (supports_instruct=False) -> 422
        (
            {
                "model": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
                "input": "hi",
                "instruct": "Speak warmly.",
            },
            422,
        ),
        # Blank instruct -> 422
        (
            {
                "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
                "input": "hi",
                "instruct": "   ",
            },
            422,
        ),
        # Unknown model -> 404
        ({"model": "does-not-exist", "input": "hi"}, 404),
        # STT model sent to /speech -> 400
        ({"model": "parakeet-tdt-0.6b-v3", "input": "hi"}, 400),
    ],
)
def test_speech_strict_validation(audio_env, payload, expected_status):
    client, _, _, _ = audio_env
    res = client.post("/v1/audio/speech", json=payload)
    assert res.status_code == expected_status, res.text


def test_transcriptions_wire_contract_and_validation(audio_env):
    client, _, _, llm_calls = audio_env
    wav = _make_wav()

    res = client.post(
        "/v1/audio/transcriptions",
        headers={"X-Request-ID": "th-stt-1"},
        files={"file": ("clip.wav", wav, "audio/wav")},
        data={"model": "parakeet-tdt-0.6b-v3", "language": "en"},
    )
    assert res.status_code == 200, res.text
    assert res.headers["x-request-id"] == "th-stt-1"
    body = res.json()
    assert body["text"] == "hello from parakeet"
    assert body["language"] == "en"
    assert body["duration_s"] == 0.25
    assert set(body["performance"]) == {"latency_ms", "rtf", "model"}
    assert body["performance"]["model"] == "parakeet-tdt-0.6b-v3"
    assert set(body["acoustics"]) == {
        "rms_db",
        "peak_db",
        "voiced_s",
        "voiced_ratio",
        "pause_ratio",
        "f0_median_hz",
        "f0_iqr_st",
        "hf_lf_db",
        "words_per_sec",
    }
    assert body["acoustics"]["f0_median_hz"] == pytest.approx(440.0, abs=8.0)
    assert body["acoustics"]["words_per_sec"] > 0.0
    assert llm_calls == []

    # Silent WAV returns null f0_median_hz / f0_iqr_st (never fabricated 0.0 Hz)
    silent_wav = encode_wav_bytes(np.zeros((4000,), dtype=np.float32), 16000)
    res_sil = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("silence.wav", silent_wav, "audio/wav")},
        data={"model": "parakeet-tdt-0.6b-v3"},
    )
    assert res_sil.status_code == 200, res_sil.text
    ac_sil = res_sil.json()["acoustics"]
    assert ac_sil["pause_ratio"] == 1.0
    assert ac_sil["voiced_ratio"] == 0.0
    assert ac_sil["f0_median_hz"] is None
    assert ac_sil["f0_iqr_st"] is None

    # Non-WAV bytes rejected with 422
    bad = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("bad.wav", b"not-a-wav", "audio/wav")},
        data={"model": "parakeet-tdt-0.6b-v3"},
    )
    assert bad.status_code == 422


def test_delete_request_cancels_in_flight_tts_stream(audio_env, caplog):
    import logging

    client, stub_audio, _, _ = audio_env
    stub_audio.block_after_first_chunk = True
    stub_audio.next_voice_cache = "prefix_hit"
    received = bytearray()

    def _run_stream():
        with client.stream(
            "POST",
            "/v1/audio/speech",
            headers={"X-Request-ID": "th-tts-bargein"},
            json={
                "model": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
                "input": "Long sentence to interrupt.",
                "voice": "default",
                "response_format": "pcm",
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            for chunk in resp.iter_bytes():
                received.extend(chunk)

    with caplog.at_level(logging.INFO, logger="heylook_llm.audio_api"):
        t = threading.Thread(target=_run_stream, daemon=True)
        t.start()
        assert stub_audio.first_chunk_emitted.wait(timeout=3.0)

        cancel_res = client.delete("/v1/requests/th-tts-bargein")
        assert cancel_res.status_code == 200, cancel_res.text
        assert cancel_res.json() == {"cancelled": 1, "request_id": "th-tts-bargein"}

        t.join(timeout=3.0)
    assert not t.is_alive()
    assert "th-tts-bargein" in stub_audio.cancelled_ids
    # Only the first chunk arrived before cancellation halted the stream
    assert len(received) == 2400 * 2
    tts_logs = [r.getMessage() for r in caplog.records if "th-tts-bargein" in r.getMessage()]
    assert tts_logs, "Expected [AUDIO] TTS log line on cancelled stream"
    assert "cancelled=True" in tts_logs[-1]
    assert "voice_cache=prefix_hit" in tts_logs[-1]
    assert "rss=3400MB" in tts_logs[-1]


def test_load_route_uses_audio_router_without_touching_llm_lru(audio_env):
    client, stub_audio, fake_llm_router, llm_calls = audio_env
    res = client.post("/v1/models/parakeet-tdt-0.6b-v3/load?warm=true")
    assert res.status_code == 200, res.text
    assert res.json()["status"] == "loaded"
    assert res.json()["warmed"] is True
    assert "parakeet-tdt-0.6b-v3" in stub_audio.loaded
    assert llm_calls == []
    assert "Qwen4-35B-A3B-MLX-8bit" in fake_llm_router.providers

    # Admin /status reports the loaded audio model accurately
    st = client.get("/v1/admin/models/parakeet-tdt-0.6b-v3/status")
    assert st.status_code == 200, st.text
    assert st.json()["loaded"] is True
    assert st.json()["memory_source"] == "audio_worker_rss"

    # Admin /reload unloads + reloads via audio_router without touching LLM LRU
    rl = client.post("/v1/admin/models/parakeet-tdt-0.6b-v3/reload?warm=true")
    assert rl.status_code == 200, rl.text
    assert rl.json()["status"] == "loaded"
    assert rl.json()["warmed"] is True
    assert llm_calls == []
    assert "Qwen4-35B-A3B-MLX-8bit" in fake_llm_router.providers


def test_audio_routes_inherit_access_gate(audio_env, monkeypatch):
    client, _, _, _ = audio_env
    monkeypatch.setenv("HEYLOOK_API_KEY", "secret-audio-key")
    assert client.post("/v1/audio/speech", json={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "input": "hi"}).status_code == 401
    assert client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", _make_wav(), "audio/wav")},
        data={"model": "parakeet-tdt-0.6b-v3"},
    ).status_code == 401
    assert client.get("/v1/audio/voices").status_code == 401
    assert client.post(
        "/v1/audio/voices",
        files={"file": ("v.wav", _make_wav(sr=24000), "audio/wav")},
        data={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "name": "dragon"},
    ).status_code == 401
    assert client.delete("/v1/audio/voices/Qwen3-TTS-12Hz-1.7B-Base-bf16/dragon").status_code == 401
    assert client.delete("/v1/audio/voices/dragon").status_code == 401


def test_named_voice_registry_lifecycle_and_validation(audio_env, tmp_path):
    client, stub_audio, fake_llm_router, _ = audio_env
    wav = _make_wav(duration_s=0.5, sr=24000)
    wav2 = _make_wav(duration_s=0.6, sr=24000)
    base_dir = Path(
        fake_llm_router.app_config.get_model_config("Qwen3-TTS-12Hz-1.7B-Base-bf16").config.model_path
    )

    # 1. Create new named voice on Base (supports_ref_audio=True) with owner_app + acoustics
    r1 = client.post(
        "/v1/audio/voices",
        files={"file": ("dragon.wav", wav, "audio/wav")},
        data={
            "model": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
            "name": "dragon_penny",
            "ref_text": "Hello from the dragon cave.",
            "owner_app": "talking-head",
        },
        headers={"X-Request-ID": "th-voice-1"},
    )
    assert r1.status_code == 201, r1.text
    assert r1.headers.get("x-request-id") == "th-voice-1"
    body1 = r1.json()
    assert body1["name"] == "dragon_penny"
    assert body1["sample_rate"] == 24000
    assert body1["has_ref_text"] is True
    assert body1["owner_app"] == "talking-head"
    assert len(body1["sha256"]) == 64
    assert body1["acoustics"] is not None
    assert "rms_db" in body1["acoustics"]
    assert "peak_db" in body1["acoustics"]
    assert "voiced_ratio" in body1["acoustics"]
    assert "pause_ratio" in body1["acoustics"]
    # Never writes into <model_dir>/voices/
    assert not (base_dir / "voices").exists()
    wav1_disk = voice_wav_path(body1["sha256"])
    assert wav1_disk.is_file()
    # Multi-model invalidation uses model_id=None
    assert any(m is None and p.endswith(f"{body1['sha256']}.wav") for m, p in stub_audio.invalidated_voices)

    # 2. Immediately discoverable in GET /v1/models and GET /v1/audio/voices (zero absolute paths)
    models = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
    assert "dragon_penny" in models["Qwen3-TTS-12Hz-1.7B-Base-bf16"]["engine"]["audio"]["voices"]
    assert "dragon_penny" in models["Qwen3-TTS-12Hz-1.7B-Base-bf16"]["engine"]["audio"]["registered_voices"]

    r_list = client.get("/v1/audio/voices")
    assert r_list.status_code == 200, r_list.text
    list_body = r_list.json()
    assert list_body["total"] == 1
    assert list_body["voices"][0]["name"] == "dragon_penny"
    assert list_body["voices"][0]["owner_app"] == "talking-head"
    assert str(tmp_path) not in json.dumps(list_body)
    assert client.get("/v1/audio/voices?owner_app=talking-head").json()["total"] == 1
    assert client.get("/v1/audio/voices?owner_app=other-app").json()["total"] == 0

    # 3. COLLATE NOCASE conflict on overwrite=false -> 409; overwrite=true with new WAV -> 200 & cleans old WAV
    r_conflict = client.post(
        "/v1/audio/voices",
        files={"file": ("dragon.wav", wav, "audio/wav")},
        data={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "name": "DRAGON_PENNY", "overwrite": "false"},
    )
    assert r_conflict.status_code == 409

    stub_audio.invalidated_voices.clear()
    r_over = client.post(
        "/v1/audio/voices",
        files={"file": ("dragon.wav", wav2, "audio/wav")},
        data={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "name": "dragon_penny", "overwrite": "true"},
    )
    assert r_over.status_code == 200
    body_over = r_over.json()
    assert body_over["has_ref_text"] is False
    assert body_over["sha256"] != body1["sha256"]
    assert not wav1_disk.exists()
    assert voice_wav_path(body_over["sha256"]).is_file()
    invalidated_paths = {p for _, p in stub_audio.invalidated_voices}
    assert any(p.endswith(f"{body1['sha256']}.wav") for p in invalidated_paths)
    assert any(p.endswith(f"{body_over['sha256']}.wav") for p in invalidated_paths)

    # 3b. Cross-model built-in speaker collision: "Ryan" belongs to CustomVoice, so Base rejects it too
    r_cross = client.post(
        "/v1/audio/voices",
        files={"file": ("ryan.wav", wav, "audio/wav")},
        data={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "name": "ryan"},
    )
    assert r_cross.status_code == 422
    assert "built-in speaker" in r_cross.json()["detail"]

    # 3c. Content-addressed ref-counting: two voices sharing the same WAV keep file until both deleted
    r_dup = client.post(
        "/v1/audio/voices",
        files={"file": ("twin.wav", wav2, "audio/wav")},
        data={"name": "dragon_twin", "owner_app": "user"},
    )
    assert r_dup.status_code == 201, r_dup.text
    assert r_dup.json()["sha256"] == body_over["sha256"]
    assert r_dup.json()["model"] is None

    # 3d. clear_all_data preserves registered voices while deleting conversations
    db = client.app.state.db
    asyncio.run(create_conversation(db, title="ephemeral chat"))
    cleared = asyncio.run(clear_all_data(db))
    assert cleared["conversations_deleted"] == 1
    assert client.get("/v1/audio/voices").json()["total"] == 2

    # 4. Rejects non-cloning CustomVoice, bad slugs, bad owner_app, and non-WAV bytes with 422
    assert client.post(
        "/v1/audio/voices",
        files={"file": ("x.wav", wav, "audio/wav")},
        data={"model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16", "name": "ok_name"},
    ).status_code == 422
    assert client.post(
        "/v1/audio/voices",
        files={"file": ("x.wav", wav, "audio/wav")},
        data={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "name": "../escape"},
    ).status_code == 422
    assert client.post(
        "/v1/audio/voices",
        files={"file": ("x.wav", wav, "audio/wav")},
        data={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "name": "ok_name", "owner_app": "../bad"},
    ).status_code == 422
    assert client.post(
        "/v1/audio/voices",
        files={"file": ("x.wav", b"not-a-wav", "audio/wav")},
        data={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "name": "ok_name"},
    ).status_code == 422

    # 5. Delete via compat /{model}/{name} keeps shared WAV while twin still exists
    d1 = client.delete("/v1/audio/voices/Qwen3-TTS-12Hz-1.7B-Base-bf16/dragon_penny")
    assert d1.status_code == 200, d1.text
    assert d1.json() == {"deleted": True, "model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "name": "dragon_penny"}
    assert client.delete("/v1/audio/voices/Qwen3-TTS-12Hz-1.7B-Base-bf16/dragon_penny").status_code == 404
    assert voice_wav_path(body_over["sha256"]).is_file()

    # 6. Delete twin via model-agnostic DELETE /v1/audio/voices/{name} unlinks WAV cleanly
    d2 = client.delete("/v1/audio/voices/dragon_twin")
    assert d2.status_code == 200, d2.text
    assert d2.json() == {"deleted": True, "model": None, "name": "dragon_twin"}
    assert not voice_wav_path(body_over["sha256"]).exists()
    assert client.delete("/v1/audio/voices/dragon_twin").status_code == 404


def test_speech_forwards_bounded_tuning_knobs_and_request_id(audio_env):
    client, stub_audio, _, _ = audio_env
    res = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "input": "Hello world.",
            "voice": "Vivian",
            "language": "english",
            "temperature": 0.7,
            "top_p": 0.9,
            "repetition_penalty": 1.2,
            "streaming_interval": 0.08,
        },
        headers={"X-Request-ID": "th-turn42-tts-c0"},
    )
    assert res.status_code == 200, res.text
    assert res.headers.get("x-request-id") == "th-turn42-tts-c0"
    assert res.headers.get("x-accel-buffering") == "no"
    assert res.headers.get("cache-control") == "no-store"
    assert stub_audio.last_speech_kwargs["request_id"] == "th-turn42-tts-c0"
    assert stub_audio.last_speech_kwargs["language"] == "english"
    assert stub_audio.last_speech_kwargs["temperature"] == pytest.approx(0.7)
    assert stub_audio.last_speech_kwargs["top_p"] == pytest.approx(0.9)
    assert stub_audio.last_speech_kwargs["repetition_penalty"] == pytest.approx(1.2)
    assert stub_audio.last_speech_kwargs["streaming_interval"] == pytest.approx(0.08)


def test_load_route_warm_vision_on_vlm_and_noop_on_audio(audio_env):
    client, _, fake_llm_router, _ = audio_env
    vision_requests = []

    class _FakeVLMProvider:
        is_vlm = True
        embedding = False
        is_diffusion = False

        def create_chat_completion(self, req):
            vision_requests.append(req)
            yield SimpleNamespace(text="ok", generation_tokens=1)

    fake_llm_router.get_provider = lambda mid: _FakeVLMProvider()

    r_vlm = client.post("/v1/models/Qwen4-35B-A3B-MLX-8bit/load?warm=true&warm_vision=true")
    assert r_vlm.status_code == 200, r_vlm.text
    data = r_vlm.json()
    assert data["warmed"] is True
    assert data["warmed_vision"] is True
    assert isinstance(data["warm_vision_ms"], int)
    assert len(vision_requests) == 2  # 1 text warm + 1 vision warm
    assert isinstance(vision_requests[1].messages[0].content, list)

    # Audio models accept warm_vision=true as a clean no-op
    r_aud = client.post("/v1/models/parakeet-tdt-0.6b-v3/load?warm=true&warm_vision=true")
    assert r_aud.status_code == 200, r_aud.text
    assert r_aud.json()["warmed"] is True


def test_voices_refuses_symlinks(audio_env, tmp_path):
    import hashlib

    client, _, _, _ = audio_env
    wav = _make_wav(duration_s=0.5, sr=24000)
    sha = hashlib.sha256(wav).hexdigest()
    target = voice_wav_path(sha)
    target.parent.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.wav"
    outside.write_bytes(wav)
    target.symlink_to(outside)

    r_post = client.post(
        "/v1/audio/voices",
        files={"file": ("sneaky.wav", wav, "audio/wav")},
        data={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "name": "sneaky", "overwrite": "true"},
    )
    assert r_post.status_code == 400
    assert "symlink" in r_post.json()["detail"].lower()
    assert outside.is_file()

    # Also verify symlink refusal on DELETE when an existing DB row's WAV was replaced with a symlink
    target.unlink()
    r_ok = client.post(
        "/v1/audio/voices",
        files={"file": ("sneaky.wav", wav, "audio/wav")},
        data={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "name": "sneaky", "overwrite": "true"},
    )
    assert r_ok.status_code == 201
    target.unlink()
    target.symlink_to(outside)
    r_del = client.delete("/v1/audio/voices/Qwen3-TTS-12Hz-1.7B-Base-bf16/sneaky")
    assert r_del.status_code == 400
    assert outside.is_file()


def test_voice_quotas_and_cross_owner_overwrite_warning(audio_env, monkeypatch, caplog):
    import logging

    client, _, _, _ = audio_env
    wav_a = _make_wav(duration_s=0.3, sr=24000)
    wav_b = _make_wav(duration_s=0.35, sr=24000)

    # 1. Voice count cap (HEYLOOK_MAX_VOICES) rejects new voices with 413, while allowing in-place overwrite
    monkeypatch.setenv("HEYLOOK_MAX_VOICES", "1")
    r1 = client.post(
        "/v1/audio/voices",
        files={"file": ("a.wav", wav_a, "audio/wav")},
        data={"name": "voice_one", "owner_app": "talking-head"},
    )
    assert r1.status_code == 201, r1.text

    r_cap = client.post(
        "/v1/audio/voices",
        files={"file": ("b.wav", wav_b, "audio/wav")},
        data={"name": "voice_two", "owner_app": "talking-head"},
    )
    assert r_cap.status_code == 413
    assert "limit reached" in r_cap.json()["detail"].lower()

    # Overwriting an existing voice across owner_app succeeds and logs a WARNING
    with caplog.at_level(logging.WARNING, logger="heylook_llm.audio_api"):
        r_over = client.post(
            "/v1/audio/voices",
            files={"file": ("a2.wav", wav_a, "audio/wav")},
            data={"name": "voice_one", "owner_app": "audio-playground", "overwrite": "true"},
        )
    assert r_over.status_code == 200, r_over.text
    assert any(
        "overwritten across owner_app" in rec.message
        and "talking-head" in rec.message
        and "audio-playground" in rec.message
        for rec in caplog.records
    )

    # 2. Unique byte cap (HEYLOOK_MAX_VOICES_BYTES) allows identical-content dedup, rejects net new bytes
    monkeypatch.setenv("HEYLOOK_MAX_VOICES", "10")
    monkeypatch.setenv("HEYLOOK_MAX_VOICES_BYTES", str(len(wav_a)))
    r_dedup = client.post(
        "/v1/audio/voices",
        files={"file": ("same.wav", wav_a, "audio/wav")},
        data={"name": "voice_alias", "owner_app": "talking-head"},
    )
    assert r_dedup.status_code == 201, r_dedup.text

    r_bytes = client.post(
        "/v1/audio/voices",
        files={"file": ("big.wav", wav_b, "audio/wav")},
        data={"name": "voice_big", "owner_app": "talking-head"},
    )
    assert r_bytes.status_code == 413
    assert "storage limit exceeded" in r_bytes.json()["detail"].lower()


def test_custom_voice_with_base_donor_supports_voice_registry_instruct_and_builtin_guard(audio_env):
    client, stub_audio, fake_llm_router, _ = audio_env
    base_dir = Path(
        fake_llm_router.app_config.get_model_config("Qwen3-TTS-12Hz-1.7B-Base-bf16").config.model_path
    )
    cv_dir = Path(
        fake_llm_router.app_config.get_model_config("Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16").config.model_path
    )

    # Wire matching 2048-dim speaker_encoder metadata on Base + CustomVoice so donor discovery activates.
    (base_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen3_tts",
        "tts_model_type": "base",
        "sample_rate": 24000,
        "speaker_encoder_config": {"enc_dim": 2048, "sample_rate": 24000},
        "talker_config": {"hidden_size": 2048, "spk_id": {}},
    }))
    (base_dir / "model.safetensors").write_bytes(b"stub")
    (base_dir / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"speaker_encoder.fc.weight": "model.safetensors"},
    }))
    (cv_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen3_tts",
        "tts_model_type": "custom_voice",
        "tts_model_size": "1b7",
        "sample_rate": 24000,
        "talker_config": {"hidden_size": 2048, "spk_id": {"Vivian": [0], "Ryan": [1]}},
    }))

    # 1. GET /v1/models now advertises BOTH voice_cloning and tts_instruct on CustomVoice!
    rows = {r["id"]: r for r in client.get("/v1/models").json()["data"]}
    cv_row = rows["Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"]
    assert cv_row["capabilities"] == ["tts", "tts_streaming", "voice_cloning", "tts_instruct"]
    assert cv_row["engine"]["audio"]["supports_ref_audio"] is True
    assert cv_row["engine"]["audio"]["supports_instruct"] is True
    assert cv_row["engine"]["audio"]["speaker_encoder_source"] == "sibling_base"

    wav = _make_wav(duration_s=0.4, sr=24000)

    # 2. Built-in speaker names cannot be overwritten or deleted (case-insensitive).
    for reserved in ("Ryan", "ryan", "VIVIAN"):
        r_bad = client.post(
            "/v1/audio/voices",
            files={"file": ("r.wav", wav, "audio/wav")},
            data={"model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16", "name": reserved},
        )
        assert r_bad.status_code == 422, r_bad.text
        assert "reserved by a built-in speaker" in r_bad.json()["detail"]

    r_del_builtin = client.delete("/v1/audio/voices/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16/ryan")
    assert r_del_builtin.status_code == 422
    assert "built-in speaker" in r_del_builtin.json()["detail"]

    # 3. Register custom voice on CustomVoice -> merges into engine.audio.voices without hijacking 'default'.
    r_reg = client.post(
        "/v1/audio/voices",
        files={"file": ("dirk.wav", wav, "audio/wav")},
        data={
            "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "name": "dirk_vd_e7c3db",
            "ref_text": "Ohhh hey there!",
        },
    )
    assert r_reg.status_code == 201, r_reg.text

    rows_after = {r["id"]: r for r in client.get("/v1/models").json()["data"]}
    cv_audio = rows_after["Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"]["engine"]["audio"]
    assert cv_audio["voices"] == [
        "Ryan",
        "Vivian",
        "dirk_vd_e7c3db",
    ]
    assert cv_audio["builtin_voices"] == ["Ryan", "Vivian"]
    assert cv_audio["registered_voices"] == ["dirk_vd_e7c3db"]

    # 4. Synthesize with cloned voice + instruct on CustomVoice -> forwards content-addressed ref_audio_path + instruct!
    expected_sha = r_reg.json()["sha256"]
    r_speak = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "input": "Wait, don't open that door yet.",
            "voice": "dirk_vd_e7c3db",
            "instruct": "Speak in a hushed conspiratorial whisper.",
            "response_format": "pcm",
            "stream": True,
        },
    )
    assert r_speak.status_code == 200, r_speak.text
    assert stub_audio.last_speech_kwargs["speaker"] is None
    assert stub_audio.last_speech_kwargs["ref_audio_path"].endswith(f"{expected_sha}.wav")
    assert stub_audio.last_speech_kwargs["instruct"] == "Speak in a hushed conspiratorial whisper."

    # 4b. The SAME voice works immediately on Base too (model-agnostic store, zero duplicate upload)!
    r_speak_base = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
            "input": "Same voice on Base.",
            "voice": "dirk_vd_e7c3db",
            "response_format": "pcm",
            "stream": True,
        },
    )
    assert r_speak_base.status_code == 200, r_speak_base.text
    assert stub_audio.last_speech_kwargs["ref_audio_path"].endswith(f"{expected_sha}.wav")
    assert stub_audio.last_speech_kwargs["ref_text"] == "Ohhh hey there!"

    # 5. Built-in default speaker still resolves cleanly alongside registered custom voices.
    r_def = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "input": "Built-in default check.",
            "voice": "default",
            "response_format": "pcm",
            "stream": True,
        },
    )
    assert r_def.status_code == 200, r_def.text
    assert stub_audio.last_speech_kwargs["speaker"] == "Ryan"
    assert stub_audio.last_speech_kwargs["ref_audio_path"] is None

    # 6. Delete custom voice succeeds cleanly.
    r_del = client.delete("/v1/audio/voices/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16/dirk_vd_e7c3db")
    assert r_del.status_code == 200, r_del.text


def test_speech_prosody_contract_and_validation(audio_env):
    client, stub_audio, fake_llm_router, _ = audio_env

    cv_dir = Path(
        fake_llm_router.app_config.get_model_config("Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16").config.model_path
    )
    pack_dir = cv_dir / "prosody_axes"
    pack_dir.mkdir(parents=True, exist_ok=True)

    axes = ["warm", "whisper", "urgent"]
    k, l_cnt, dim = len(axes), 2, 2048
    blobs = [
        ("unit_vectors", "BF16", [k, l_cnt, dim], np.zeros((k, l_cnt, dim), dtype=np.uint16).tobytes()),
        ("layer_scales", "F32", [k, l_cnt], np.ones((k, l_cnt), dtype=np.float32).tobytes()),
        ("layer_median_norms", "F32", [l_cnt], np.full((l_cnt,), 20.0, dtype=np.float32).tobytes()),
        ("layer_indices", "I32", [l_cnt], np.array([8, 16], dtype=np.int32).tobytes()),
    ]
    header: dict[str, object] = {"__metadata__": {"axes": ",".join(axes)}}
    payload = bytearray()
    for name, dt, shape, raw in blobs:
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [start, len(payload)]}
    h_bytes = json.dumps(header).encode("utf-8")
    (pack_dir / "model.safetensors").write_bytes(
        len(h_bytes).to_bytes(8, "little") + h_bytes + bytes(payload)
    )
    (pack_dir / "config.json").write_text(json.dumps({"axes": axes, "steer_layers": [8, 16]}))

    cv_cfg = json.loads((cv_dir / "config.json").read_text())
    cv_cfg["talker_config"]["hidden_size"] = 2048
    cv_cfg["talker_config"]["num_hidden_layers"] = 28
    (cv_dir / "config.json").write_text(json.dumps(cv_cfg))

    # 1. Discovery exposes tts_prosody, prosody_axes, prosody_source, and derived weight bounds.
    rows = {r["id"]: r for r in client.get("/v1/models").json()["data"]}
    cv_row = rows["Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"]
    assert "tts_prosody" in cv_row["capabilities"]
    assert cv_row["engine"]["audio"]["supports_prosody"] is True
    assert cv_row["engine"]["audio"]["prosody_axes"] == ["warm", "whisper", "urgent"]
    assert cv_row["engine"]["audio"]["prosody_source"] == "sidecar"
    assert cv_row["engine"]["audio"]["limits"]["prosody_weight_min"] == -2.0
    assert cv_row["engine"]["audio"]["limits"]["prosody_weight_max"] == 2.0

    # 2. Valid prosody normalizes case-insensitively, drops zero entries, and stamps X-Audio-Voice-Cache.
    stub_audio.next_voice_cache = "prefix_hit"
    r_ok = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "input": "Just stay close behind me, okay?",
            "voice": "Ryan",
            "prosody": {"Warm": 0.7, "whisper": 0.9, "urgent": 0.0},
            "response_format": "pcm",
            "stream": True,
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    assert r_ok.headers["x-audio-voice-cache"] == "prefix_hit"
    assert stub_audio.last_speech_kwargs["prosody"] == {"warm": 0.7, "whisper": 0.9}
    assert stub_audio.last_speech_kwargs["prosody_end"] is None

    # 2b. Intra-clause prosody_end trajectories: A->B, A->neutral ({}), neutral->B, and A==A collapse.
    r_traj = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "input": "Wait, keep your voice down right now.",
            "voice": "Ryan",
            "prosody": {"Urgent": 0.85},
            "prosody_end": {"Whisper": 0.95, "warm": 0.0},
            "response_format": "wav",
            "stream": False,
        },
    )
    assert r_traj.status_code == 200, r_traj.text
    assert r_traj.headers["x-audio-voice-cache"] == "prefix_hit"
    assert stub_audio.last_speech_kwargs["prosody"] == {"urgent": 0.85}
    assert stub_audio.last_speech_kwargs["prosody_end"] == {"whisper": 0.95}

    # Decay back to neutral: prosody_end={} or all-zero preserves explicit {} endpoint!
    r_decay = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "input": "Hey! Okay, never mind.",
            "voice": "Ryan",
            "prosody": {"urgent": 0.9},
            "prosody_end": {"urgent": 0.0},
        },
    )
    assert r_decay.status_code == 200, r_decay.text
    assert stub_audio.last_speech_kwargs["prosody"] == {"urgent": 0.9}
    assert stub_audio.last_speech_kwargs["prosody_end"] == {}

    # Ramp from neutral: prosody omitted, prosody_end non-empty -> prosody={}, prosody_end={...}
    r_ramp = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "input": "Everything seems fine, wait what is that...",
            "voice": "Ryan",
            "prosody_end": {"whisper": 0.9},
        },
    )
    assert r_ramp.status_code == 200, r_ramp.text
    assert stub_audio.last_speech_kwargs["prosody"] == {}
    assert stub_audio.last_speech_kwargs["prosody_end"] == {"whisper": 0.9}

    # Identical endpoints collapse cleanly to constant prosody (prosody_end=None).
    r_same = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "input": "Steady tone.",
            "voice": "Ryan",
            "prosody": {"warm": 0.6},
            "prosody_end": {"Warm": 0.6},
        },
    )
    assert r_same.status_code == 200, r_same.text
    assert stub_audio.last_speech_kwargs["prosody"] == {"warm": 0.6}
    assert stub_audio.last_speech_kwargs["prosody_end"] is None
    stub_audio.next_voice_cache = "na"

    # 3. Base model without prosody pack rejects prosody with 422.
    r_base = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
            "input": "Hello.",
            "prosody": {"warm": 0.5},
            "response_format": "pcm",
            "stream": True,
        },
    )
    assert r_base.status_code == 422
    assert "prosody" in r_base.json()["detail"].lower()

    # 4. Unknown axis, duplicate case-colliding axes, out-of-range weight, and bool weight all return 422.
    for bad_prosody in (
        {"unknown_axis": 0.5},
        {"Warm": 0.4, "warm": 0.6},
        {"warm": 2.5},
        {"warm": -2.5},
        {"warm": True},
    ):
        r_bad = client.post(
            "/v1/audio/speech",
            json={
                "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
                "input": "Hello.",
                "voice": "Ryan",
                "prosody": bad_prosody,
                "response_format": "pcm",
                "stream": True,
            },
        )
        assert r_bad.status_code == 422, (bad_prosody, r_bad.text)
        r_bad_end = client.post(
            "/v1/audio/speech",
            json={
                "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
                "input": "Hello.",
                "voice": "Ryan",
                "prosody_end": bad_prosody,
                "response_format": "pcm",
                "stream": True,
            },
        )
        assert r_bad_end.status_code == 422, (bad_prosody, r_bad_end.text)


def test_observed_audio_caps_override_sidecar_flags_when_loaded(audio_env):
    import struct

    client, stub_audio, fake_router, _ = audio_env
    cv_cfg = fake_router.app_config.get_model_config("Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16")
    cv_dir = Path(cv_cfg.config.model_path)

    # Create valid speaker_encoder and prosody_axes sidecars on disk so static
    # discovery advertises both voice_cloning and tts_prosody before load.
    spk_dir = cv_dir / "speaker_encoder"
    spk_dir.mkdir(exist_ok=True)
    spk_hdr = json.dumps({
        "speaker_encoder.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
    }).encode("utf-8")
    (spk_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(spk_hdr)) + spk_hdr + b"\x00\x00\x00\x00"
    )
    (spk_dir / "config.json").write_text(json.dumps({"enc_dim": 2048, "sample_rate": 24000}))

    pdir = cv_dir / "prosody_axes"
    pdir.mkdir(exist_ok=True)
    p_hdr = json.dumps({
        "unit_vectors": {"dtype": "F32", "shape": [2, 1, 2048], "data_offsets": [0, 0]},
        "layer_scales": {"dtype": "F32", "shape": [2, 1], "data_offsets": [0, 0]},
        "layer_median_norms": {"dtype": "F32", "shape": [1], "data_offsets": [0, 0]},
        "layer_indices": {"dtype": "I32", "shape": [1], "data_offsets": [0, 0]},
    }).encode("utf-8")
    (pdir / "model.safetensors").write_bytes(struct.pack("<Q", len(p_hdr)) + p_hdr)
    (pdir / "config.json").write_text(json.dumps({"axes": ["warm", "urgent"], "steer_layers": [8]}))

    # Unloaded: static sidecar discovery advertises both capabilities.
    rows = {r["id"]: r for r in client.get("/v1/models").json()["data"]}
    cv_unloaded = rows["Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"]
    assert "voice_cloning" in cv_unloaded["capabilities"]
    assert "tts_prosody" in cv_unloaded["capabilities"]
    assert cv_unloaded["engine"]["audio"]["supports_ref_audio"] is True
    assert cv_unloaded["engine"]["audio"]["supports_prosody"] is True
    assert cv_unloaded["engine"]["audio"]["prosody_axes"] == ["warm", "urgent"]

    # Loaded with failed graft & failed prosody bind: /v1/models reflects reality.
    stub_audio.loaded.add("Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16")
    stub_audio.observed_caps["Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"] = {
        "overlay_bound": True,
        "supports_ref_audio": False,
        "supports_prosody": False,
        "prosody_axes": [],
    }
    rows_loaded = {r["id"]: r for r in client.get("/v1/models").json()["data"]}
    cv_loaded = rows_loaded["Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"]
    assert "voice_cloning" not in cv_loaded["capabilities"]
    assert "tts_prosody" not in cv_loaded["capabilities"]
    assert cv_loaded["engine"]["audio"]["supports_ref_audio"] is False
    assert cv_loaded["engine"]["audio"]["supports_prosody"] is False
    assert cv_loaded["engine"]["audio"]["prosody_axes"] == []


def test_speech_seed_forwarded_and_validated(audio_env):
    from heylook_llm.config import SEED_MAX

    client, stub_audio, _, _ = audio_env

    r_default = client.post(
        "/v1/audio/speech",
        json={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "input": "Hello."},
    )
    assert r_default.status_code == 200, r_default.text
    assert stub_audio.last_speech_kwargs["seed"] is None

    r_seeded = client.post(
        "/v1/audio/speech",
        json={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "input": "Hello.", "seed": 42},
    )
    assert r_seeded.status_code == 200, r_seeded.text
    assert stub_audio.last_speech_kwargs["seed"] == 42

    r_max = client.post(
        "/v1/audio/speech",
        json={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "input": "Hello.", "seed": SEED_MAX},
    )
    assert r_max.status_code == 200, r_max.text
    assert stub_audio.last_speech_kwargs["seed"] == SEED_MAX

    for bad_seed in (-1, SEED_MAX + 1, True, False, 1.5, "42"):
        r_bad = client.post(
            "/v1/audio/speech",
            json={"model": "Qwen3-TTS-12Hz-1.7B-Base-bf16", "input": "Hello.", "seed": bad_seed},
        )
        assert r_bad.status_code == 422, (bad_seed, r_bad.text)


def test_speech_top_k_and_subtalker_knobs_forwarded_and_validated(audio_env):
    client, stub_audio, _, _ = audio_env

    r_ok = client.post(
        "/v1/audio/speech",
        json={
            "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "input": "Steady voice.",
            "temperature": 0.8,
            "top_k": 30,
            "top_p": 0.95,
            "subtalker_temperature": 0.0,
            "subtalker_top_k": 0,
            "subtalker_top_p": 0.9,
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    assert stub_audio.last_speech_kwargs["top_k"] == 30
    assert stub_audio.last_speech_kwargs["subtalker_temperature"] == 0.0
    assert stub_audio.last_speech_kwargs["subtalker_top_k"] == 0
    assert stub_audio.last_speech_kwargs["subtalker_top_p"] == pytest.approx(0.9)

    for bad_field in (
        {"top_k": -1},
        {"top_k": 2049},
        {"top_k": True},
        {"subtalker_temperature": -0.05},
        {"subtalker_temperature": 2.5},
        {"subtalker_top_k": -1},
        {"subtalker_top_k": False},
        {"subtalker_top_p": 0.01},
        {"subtalker_top_p": 1.2},
    ):
        r_bad = client.post(
            "/v1/audio/speech",
            json={"model": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16", "input": "Hi.", **bad_field},
        )
        assert r_bad.status_code == 422, (bad_field, r_bad.text)
