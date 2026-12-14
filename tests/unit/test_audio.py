"""Unit tests for audio model discovery, strict schemas, UDS IPC, and AudioEvent perf."""
from __future__ import annotations

import io
import json
import os
import socket
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from heylook_llm.audio_models import (
    apply_managed_voices,
    audio_capabilities,
    audio_info,
    resolve_tts_voice,
)
from heylook_llm.audio_worker import (
    FRAME_BYTES,
    FRAME_DONE,
    FRAME_ERROR,
    FRAME_JSON,
    AudioWorkerEngine,
    _AudioUnixServer,
    decode_wav_bytes,
    encode_wav_bytes,
    float_to_pcm16_bytes,
    recv_frame_sync,
    send_json_sync,
)
from heylook_llm.model_importer import ModelImporter
from heylook_llm.perf_collector import AudioEvent, PerfCollector
from heylook_llm.schema import audio as audio_schema


def _make_wav_bytes(duration_s: float = 0.2, sr: int = 16000) -> bytes:
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    wave_f32 = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    return encode_wav_bytes(wave_f32, sr)


def _write_parakeet_dir(path: Path, *, omit_model_type: bool = True) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    cfg = {
        "target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
        "preprocessor": {"sample_rate": 16000, "features": 128},
        "encoder": {"d_model": 1024},
        "decoding": {"model_type": "tdt", "durations": [0, 1, 2, 3, 4]},
    }
    if not omit_model_type:
        cfg["model_type"] = "parakeet"
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "model.safetensors").write_bytes(b"stub")
    return path


def _write_qwen3_tts_dir(
    path: Path,
    *,
    tts_model_type: str = "base",
    speakers: list[str] | None = None,
    voices: dict[str, str | None] | None = None,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3_tts",
        "tts_model_type": tts_model_type,
        "sample_rate": 24000,
        "talker_config": {
            "spk_id": {s: [i] for i, s in enumerate(speakers or [])},
        },
    }
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "model.safetensors").write_bytes(b"stub")
    # Nested speech_tokenizer subdir mimicking real Qwen3-TTS checkpoints:
    # ModelImporter must NOT discover this as a separate model.
    st_dir = path / "speech_tokenizer"
    st_dir.mkdir(exist_ok=True)
    (st_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_tts_tokenizer"}))
    (st_dir / "model.safetensors").write_bytes(b"stub")

    if voices:
        vdir = path / "voices"
        vdir.mkdir(exist_ok=True)
        wav = _make_wav_bytes(0.1, 24000)
        for name, txt in voices.items():
            (vdir / f"{name}.wav").write_bytes(wav)
            if txt is not None:
                (vdir / f"{name}.txt").write_text(txt)
    return path


class TestAudioModelsRecognition:
    def test_parakeet_detected_even_without_model_type(self, tmp_path):
        p = _write_parakeet_dir(tmp_path / "parakeet-tdt-0.6b-v3", omit_model_type=True)
        info = audio_info("mlx", {"model_path": str(p)})
        assert info is not None
        assert info["kind"] == "stt"
        assert info["sample_rate"] == 16000
        assert info["channels"] == 1
        assert info["supported_formats"] == ["wav"]
        assert info["supports_streaming_pcm"] is False
        assert info["supports_ref_audio"] is False
        assert info["limits"] == audio_schema.stt_limits()
        assert audio_capabilities(info) == ["stt"]

    def test_qwen3_tts_base_and_custom_voice_metadata(self, tmp_path):
        base = _write_qwen3_tts_dir(
            tmp_path / "Qwen3-TTS-12Hz-1.7B-Base-bf16",
            tts_model_type="base",
        )
        binfo = audio_info("mlx", {"model_path": str(base)})
        assert binfo is not None
        assert binfo["kind"] == "tts"
        assert binfo["sample_rate"] == 24000
        assert binfo["supports_streaming_pcm"] is True
        assert binfo["supports_ref_audio"] is True
        assert binfo["supports_instruct"] is False
        assert binfo["voices"] == []
        assert binfo["registered_voices"] == []
        assert binfo["limits"] == audio_schema.tts_limits()
        assert audio_capabilities(binfo) == ["tts", "tts_streaming", "voice_cloning"]

        # Overlay managed voices onto cloning-capable model without leaking paths
        managed = {
            "aria": {"ref_audio_path": str(tmp_path / "aria.wav"), "ref_text": "Warm voice."},
            "default": {"ref_audio_path": str(tmp_path / "default.wav"), "ref_text": "Hello there."},
        }
        overlaid = apply_managed_voices(binfo, managed)
        assert overlaid["voices"] == ["aria", "default"]
        assert overlaid["registered_voices"] == ["aria", "default"]
        assert str(tmp_path) not in json.dumps(overlaid)

        cv = _write_qwen3_tts_dir(
            tmp_path / "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            tts_model_type="custom_voice",
            speakers=["Vivian", "Ryan"],
        )
        cinfo = audio_info("mlx", {"model_path": str(cv)})
        assert cinfo is not None
        assert cinfo["supports_ref_audio"] is False
        assert cinfo["supports_instruct"] is True
        assert cinfo["voices"] == ["Ryan", "Vivian"]
        assert audio_capabilities(cinfo) == ["tts", "tts_streaming", "tts_instruct"]
        # Models with supports_ref_audio=False do not receive managed clone voices
        assert apply_managed_voices(cinfo, managed)["registered_voices"] == []

        # 0.6B CustomVoice does NOT support instruct (matches mlx-audio qwen3_tts)
        cv_small = _write_qwen3_tts_dir(
            tmp_path / "Qwen3-TTS-12Hz-0.6B-CustomVoice",
            tts_model_type="custom_voice",
            speakers=["Ryan"],
        )
        cfg_small = json.loads((cv_small / "config.json").read_text())
        cfg_small["tts_model_size"] = "0b6"
        (cv_small / "config.json").write_text(json.dumps(cfg_small))
        sinfo = audio_info("mlx", {"model_path": str(cv_small)})
        assert sinfo is not None and sinfo["supports_instruct"] is False
        assert "tts_instruct" not in audio_capabilities(sinfo)

    def test_resolve_tts_voice_handles_default_named_and_unknown(self, tmp_path):
        base_with_default = _write_qwen3_tts_dir(
            tmp_path / "tts-base-seeded",
            tts_model_type="base",
        )
        info = audio_info("mlx", {"model_path": str(base_with_default)})
        managed = {
            "default": {
                "ref_audio_path": str(tmp_path / "data" / "voices" / "aa" / "default.wav"),
                "ref_text": "Seed transcript.",
            }
        }
        for alias in (None, "", "default", "DEFAULT"):
            r = resolve_tts_voice(
                info, alias, has_ref_audio=False, managed_voices=managed
            )
            assert r["mode"] == "server_voice"
            assert r["ref_audio_path"].endswith("default.wav")
            assert r["ref_text"] == "Seed transcript."
            assert r["voice_name"] == "default"

        # Explicit ref_audio overrides voice="default" cleanly
        r_ref = resolve_tts_voice(
            info, "default", has_ref_audio=True, managed_voices=managed
        )
        assert r_ref["mode"] == "ref_audio"
        assert r_ref["ref_audio_path"] is None

        # Base without a managed "default" voice falls back to unconditioned None
        base_bare = _write_qwen3_tts_dir(tmp_path / "tts-base-bare", tts_model_type="base")
        bare_info = audio_info("mlx", {"model_path": str(base_bare)})
        r_bare = resolve_tts_voice(bare_info, "default", has_ref_audio=False)
        assert r_bare["mode"] == "unconditioned"
        assert r_bare["speaker"] is None

        # CustomVoice maps voice="default" -> first built-in speaker
        cv = _write_qwen3_tts_dir(
            tmp_path / "tts-cv", tts_model_type="custom_voice", speakers=["Vivian", "Ryan"]
        )
        cv_info = audio_info("mlx", {"model_path": str(cv)})
        r_cv = resolve_tts_voice(cv_info, "default", has_ref_audio=False)
        assert r_cv["mode"] == "builtin_speaker"
        assert r_cv["speaker"] == "Ryan"

        # Unknown voice raises ValueError
        with pytest.raises(ValueError, match="Unknown voice"):
            resolve_tts_voice(cv_info, "nonexistent", has_ref_audio=False)

    def test_model_importer_discovers_audio_and_skips_nested_speech_tokenizer(self, tmp_path):
        _write_parakeet_dir(tmp_path / "parakeet-tdt-0.6b-v3")
        _write_qwen3_tts_dir(tmp_path / "Qwen3-TTS-12Hz-1.7B-Base-bf16")
        entries = ModelImporter().scan_directory(str(tmp_path))
        ids = sorted(e["id"] for e in entries)
        assert ids == ["Qwen3-TTS-12Hz-1.7B-Base-bf16", "parakeet-tdt-0.6b-v3"]
        assert "speech_tokenizer" not in ids

    def test_audio_worker_invalidate_voice_clears_all_loaded_models_when_model_id_none(self):
        class _FakeCache:
            def __init__(self):
                self.paths: list[str] = []

            def invalidate_path(self, path: str) -> int:
                self.paths.append(path)
                return 1

        class _FakeModel:
            def __init__(self):
                self._heylook_voice_cache = _FakeCache()
                self._heylook_speaker_embed_cache = _FakeCache()
                self._heylook_prefix_cache = _FakeCache()

        engine = AudioWorkerEngine()
        m1, m2 = _FakeModel(), _FakeModel()
        engine._models["base"] = {"model": m1}
        engine._models["custom"] = {"model": m2}

        removed_all = engine.invalidate_voice(None, "/data/voices/ab/abcd.wav")
        assert removed_all == 6
        assert m1._heylook_voice_cache.paths == ["/data/voices/ab/abcd.wav"]
        assert m2._heylook_prefix_cache.paths == ["/data/voices/ab/abcd.wav"]

        removed_one = engine.invalidate_voice("custom", "/data/voices/cd/cdef.wav")
        assert removed_one == 3
        assert len(m1._heylook_voice_cache.paths) == 1
        assert m2._heylook_voice_cache.paths[-1] == "/data/voices/cd/cdef.wav"


class TestAudioSchemas:
    def test_speech_request_forbids_extra_fields_and_local_paths(self):
        with pytest.raises(ValueError):
            audio_schema.SpeechRequest(model="tts", input="hi", unknown_extra=0.5)  # type: ignore[call-arg]
        with pytest.raises(ValueError):
            audio_schema.SpeechRequest(model="tts", input="hi", ref_audio="/etc/passwd")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            audio_schema.SpeechRequest(
                model="tts",
                input="hi",
                ref_audio={"type": "url", "url": "file:///etc/passwd"},  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            audio_schema.SpeechRequest(model="tts", input="hi", response_format="wav", stream=True)
        with pytest.raises(ValueError):
            audio_schema.SpeechRequest(model="tts", input="hi", ref_text="orphan transcript")
        with pytest.raises(ValueError):
            audio_schema.SpeechRequest(model="tts", input="hi", instruct="   ")

    def test_speech_request_accepts_valid_shapes(self):
        req = audio_schema.SpeechRequest(
            model="tts",
            input="Hello world",
            voice="default",
            response_format="pcm",
            stream=True,
            ref_audio={"type": "base64", "media_type": "audio/wav", "data": "UklGRg=="},
            ref_text="Reference words",
        )
        assert req.ref_audio is not None and req.ref_audio.type == "base64"


class TestAudioWorkerFramingAndOutOfBandCancel:
    def test_pcm16_is_containerless_and_wav_round_trips(self):
        samples = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        pcm = float_to_pcm16_bytes(samples)
        assert not pcm.startswith(b"RIFF")
        assert len(pcm) == len(samples) * 2

        wav = encode_wav_bytes(samples, 24000)
        assert wav.startswith(b"RIFF")
        assert wav[8:12] == b"WAVE"
        decoded, sr = decode_wav_bytes(wav)
        assert sr == 24000
        assert len(decoded) == len(samples)

        # Stereo PCM16 WAV folds cleanly to mono float32.
        import io as _io
        import wave as _wave

        stereo_buf = _io.BytesIO()
        stereo_i16 = np.array([[16384, -16384], [16384, 16384]], dtype="<i2")
        with _wave.open(stereo_buf, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(stereo_i16.tobytes())
        stereo_dec, stereo_sr = decode_wav_bytes(stereo_buf.getvalue())
        assert stereo_sr == 16000
        assert stereo_dec.shape == (2,)
        assert np.allclose(stereo_dec, [0.0, 0.5], atol=1e-3)

        # 32-bit IEEE float WAV decodes via scipy.io.wavfile when available.
        try:
            from scipy.io import wavfile as _wavfile
        except ImportError:
            _wavfile = None
        if _wavfile is not None:
            f32_buf = _io.BytesIO()
            _wavfile.write(f32_buf, 22050, samples)
            f32_dec, f32_sr = decode_wav_bytes(f32_buf.getvalue())
            assert f32_sr == 22050
            assert np.allclose(f32_dec, samples, atol=1e-6)

        with pytest.raises(ValueError):
            decode_wav_bytes(b"not a wav file")

    def test_audio_runtime_available_does_not_require_soundfile(self, monkeypatch):
        import importlib.util as _iu
        import sys as _sys
        from heylook_llm import audio_models as _am

        monkeypatch.setattr(_sys, "platform", "darwin")
        monkeypatch.setattr(
            _iu,
            "find_spec",
            lambda name: object() if name == "mlx_audio" else None,
        )
        assert _am.audio_runtime_available() is True

        monkeypatch.setattr(_iu, "find_spec", lambda name: None)
        assert _am.audio_runtime_available() is False

    def test_out_of_band_cancel_over_separate_uds_connection_stops_stream(self):
        """Prove a separate UDS cancel connection aborts an active TTS stream immediately."""
        chunk_sent = threading.Event()
        release_second = threading.Event()

        class _FakeTTSModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                class _Res:
                    def __init__(self, arr):
                        self.audio = arr

                yield _Res(np.zeros((2400,), dtype=np.float32))
                chunk_sent.set()
                # Wait briefly so the separate UDS cancel connection can fire mid-stream.
                release_second.wait(timeout=2.0)
                yield _Res(np.ones((2400,), dtype=np.float32) * 0.2)
                yield _Res(np.ones((2400,), dtype=np.float32) * 0.3)

        engine = AudioWorkerEngine()
        engine._models["fake-tts"] = {
            "model": _FakeTTSModel(),
            "model_path": "/virtual/fake-tts",
            "kind": "tts",
            "sample_rate": 24000,
        }

        with tempfile.TemporaryDirectory(prefix="heylook-audio-test-") as td:
            sock_path = os.path.join(td, "w.sock")
            srv = _AudioUnixServer(sock_path, engine)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t.start()
            try:
                received_chunks = []

                def _stream_client():
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                        s.settimeout(5.0)
                        s.connect(sock_path)
                        send_json_sync(s, FRAME_JSON, {
                            "op": "speech",
                            "request_id": "th-tts-cancel-1",
                            "model_id": "fake-tts",
                            "model_path": "/virtual/fake-tts",
                            "text": "Hello world",
                            "response_format": "pcm",
                            "stream": True,
                            "streaming_interval": 0.16,
                        })
                        ftype, payload = recv_frame_sync(s)
                        assert ftype == FRAME_JSON
                        assert json.loads(payload)["sample_rate"] == 24000
                        while True:
                            try:
                                ft, pl = recv_frame_sync(s)
                            except EOFError:
                                break
                            if ft == FRAME_BYTES:
                                received_chunks.append(pl)
                            elif ft == FRAME_DONE:
                                break

                ct = threading.Thread(target=_stream_client, daemon=True)
                ct.start()

                assert chunk_sent.wait(timeout=3.0), "first chunk never arrived"
                # Send cancel on a SEPARATE UDS connection while stream is active!
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cs:
                    cs.settimeout(2.0)
                    cs.connect(sock_path)
                    send_json_sync(cs, FRAME_JSON, {"op": "cancel", "request_id": "th-tts-cancel-1"})
                    ft, pl = recv_frame_sync(cs)
                    assert ft == FRAME_DONE
                    assert json.loads(pl)["cancelled"] is True

                release_second.set()
                ct.join(timeout=3.0)
                assert not ct.is_alive()
                # Stream stopped before emitting all 3 chunks!
                assert len(received_chunks) == 1
                assert not received_chunks[0].startswith(b"RIFF")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_pcm_send_to_a_reader_that_stopped_reading_ends_on_cancel_or_stall(self):
        """A client that stops reading must not hold the worker's inference lock:
        the frame send gives up on the cancel flag or after the stall bound."""
        import inspect

        from heylook_llm import audio_worker
        from heylook_llm.audio_worker import FRAME_BYTES, send_frame_cancellable

        # Every audio payload goes through the bounded send, streamed or not.
        assert "send_frame_sync(sock, FRAME_BYTES" not in inspect.getsource(audio_worker)

        a, b = socket.socketpair()
        try:
            a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            big = b"\x00" * (4 * 1024 * 1024)  # far beyond what the socket buffers hold; b never reads
            cancel = threading.Event()

            t0 = time.monotonic()
            with pytest.raises(ConnectionAbortedError, match="accepted no audio"):
                send_frame_cancellable(a, FRAME_BYTES, big, cancel, poll_s=0.02, stall_s=0.1)
            assert time.monotonic() - t0 < 5

            threading.Timer(0.05, cancel.set).start()
            with pytest.raises(ConnectionAbortedError, match="cancelled"):
                send_frame_cancellable(a, FRAME_BYTES, big, cancel, poll_s=0.02, stall_s=60)
            assert a.gettimeout() is None  # the socket's own mode is restored
        finally:
            a.close()
            b.close()

    def test_audio_worker_exits_on_parent_stdin_eof(self):
        """Even if the parent dies via SIGKILL, closing stdin cleanly terminates the worker."""
        import subprocess
        import sys

        with tempfile.TemporaryDirectory(prefix="heylook-audio-eof-") as td:
            sock_path = os.path.join(td, "w.sock")
            proc = subprocess.Popen(
                [sys.executable, "-m", "heylook_llm.audio_worker", sock_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            try:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not os.path.exists(sock_path):
                    assert proc.poll() is None
                    time.sleep(0.05)
                assert os.path.exists(sock_path), "worker never created socket"
                # Simulate abrupt parent death: close stdin pipe without sending SIGTERM.
                assert proc.stdin is not None
                proc.stdin.close()
                rc = proc.wait(timeout=5.0)
                assert rc == 0
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)

    def test_load_model_warm_passes_builtin_speaker_for_custom_voice(self):
        """CustomVoice checkpoints require a speaker on warm=True."""
        seen_kwargs = {}

        class _CustomVoiceStub:
            sample_rate = 24000
            supported_speakers = ["aiden", "vivian"]

            def generate(self, **kwargs):
                seen_kwargs.update(kwargs)
                if not kwargs.get("voice"):
                    raise ValueError("CustomVoice model requires 'voice'")
                yield SimpleNamespace(audio=np.zeros((1600,), dtype=np.float32))

        from types import SimpleNamespace

        engine = AudioWorkerEngine()
        engine._models["cv"] = {
            "model": _CustomVoiceStub(),
            "model_path": "/virtual/cv",
            "kind": "tts",
            "sample_rate": 24000,
        }
        res = engine.load_model("cv", "/virtual/cv", "tts", warm=True)
        assert res["warmed"] is True
        assert seen_kwargs["voice"] == "aiden"


class TestPerfCollectorAudioEvents:
    def test_audio_events_reported_separately_from_llm_trends(self):
        c = PerfCollector()
        now = time.time()
        c.record_audio_event(AudioEvent(
            timestamp=now,
            kind="stt",
            model="parakeet-tdt-0.6b-v3",
            success=True,
            latency_ms=80.0,
            audio_duration_s=2.0,
            rtf=0.04,
            memory_mb=1200.0,
        ))
        c.record_audio_event(AudioEvent(
            timestamp=now,
            kind="tts",
            model="Qwen3-TTS-12Hz-1.7B-Base-bf16",
            success=True,
            latency_ms=420.0,
            ttfa_ms=110.0,
            audio_duration_s=1.5,
            rtf=0.28,
            memory_mb=3500.0,
            was_streaming=True,
        ))
        profile = c.build_profile("1h")
        assert profile["trends"] == []  # LLM trends untouched
        assert profile["audio"]["stt"]["requests"] == 1
        assert profile["audio"]["stt"]["avg_latency_ms"] == 80.0
        assert profile["audio"]["stt"]["avg_rtf"] == 0.04
        assert profile["audio"]["tts"]["requests"] == 1
        assert profile["audio"]["tts"]["avg_ttfa_ms"] == 110.0
        assert profile["audio"]["tts"]["peak_memory_mb"] == 3500.0


class TestWave1AudioAdditions:
    def test_validate_voice_name_accepts_slugs_and_rejects_traversal(self):
        from heylook_llm.audio_models import validate_voice_name

        assert validate_voice_name("dragon_penny-1.0") == "dragon_penny-1.0"
        for bad in ("", "   ", "../evil", "a/b", "bad name", ".leadingdot", "a" * 65):
            with pytest.raises(ValueError):
                validate_voice_name(bad)

    def test_speech_request_bounded_tuning_knobs(self):
        from pydantic import ValidationError
        from heylook_llm.config import SEED_MAX
        from heylook_llm.schema.audio import SpeechRequest

        req = SpeechRequest(
            model="Qwen3-TTS-12Hz-1.7B-Base-bf16",
            input="Hello.",
            language="english",
            temperature=0.8,
            top_k=30,
            top_p=0.95,
            subtalker_temperature=0.0,
            subtalker_top_k=0,
            subtalker_top_p=0.9,
            repetition_penalty=1.5,
            streaming_interval=0.08,
            seed=42,
        )
        assert req.language == "english"
        assert req.top_k == 30
        assert req.subtalker_temperature == 0.0
        assert req.subtalker_top_k == 0
        assert req.subtalker_top_p == pytest.approx(0.9)
        assert req.streaming_interval == pytest.approx(0.08)
        assert req.seed == 42

        assert SpeechRequest(model="m", input="hi").seed is None
        assert SpeechRequest(model="m", input="hi", seed=0).seed == 0
        assert SpeechRequest(model="m", input="hi", seed=SEED_MAX).seed == SEED_MAX

        for bad_kwargs in (
            {"language": "   "},
            {"temperature": 0.01},
            {"temperature": 2.5},
            {"top_k": -1},
            {"top_k": 2049},
            {"top_k": True},
            {"top_k": 1.5},
            {"top_p": 1.5},
            {"subtalker_temperature": -0.1},
            {"subtalker_temperature": 2.1},
            {"subtalker_top_k": -1},
            {"subtalker_top_k": 2049},
            {"subtalker_top_k": False},
            {"subtalker_top_p": 0.01},
            {"subtalker_top_p": 1.1},
            {"repetition_penalty": 0.5},
            {"streaming_interval": 0.02},
            {"streaming_interval": 3.0},
            {"seed": -1},
            {"seed": SEED_MAX + 1},
            {"seed": True},
            {"seed": False},
            {"seed": 1.5},
            {"seed": "42"},
        ):
            with pytest.raises(ValidationError):
                SpeechRequest(model="m", input="hi", **bad_kwargs)

    def test_prepared_voice_cache_and_runtime_guards(self, tmp_path):
        from heylook_llm.audio_runtime import (
            PreparedVoiceCache,
            bind_parakeet_runtime,
            bind_qwen3_tts_runtime,
            make_voice_cache_key,
        )

        wav_path = tmp_path / "hero.wav"
        wav_path.write_bytes(b"RIFF0000WAVE")
        k1 = make_voice_cache_key(ref_audio_path=str(wav_path), ref_audio_sha256=None, ref_text="hi")
        assert k1 is not None

        cache = PreparedVoiceCache(max_entries=2)
        assert cache.get(k1) is None
        cache.put(k1, {"speaker_embed": "v1"})
        assert cache.get(k1) == {"speaker_embed": "v1"}
        assert cache.hits == 1 and cache.misses == 1
        assert cache.invalidate_path(str(wav_path)) == 1
        assert len(cache) == 0

        # Signature guards stand down cleanly on unmatched objects
        assert bind_parakeet_runtime(object())["applied"] is False
        assert bind_qwen3_tts_runtime(object())["applied"] is False

    def test_qwen3_tts_bind_guard_covers_every_model_read(self):
        """The overlay must guard every name it reads off the model, and the installed
        mlx-audio Qwen3-TTS Model must define each guarded name: an upstream rename
        then stands the overlay down at bind instead of failing per request."""
        import ast
        import importlib.util
        import inspect
        from types import SimpleNamespace

        from heylook_llm import audio_runtime

        required = set(audio_runtime.QWEN3_TTS_REQUIRED_ATTRS)
        tree = ast.parse(inspect.getsource(audio_runtime.bind_qwen3_tts_runtime))
        reads = {
            n.attr
            for n in ast.walk(tree)
            if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id == "model"
            and isinstance(n.ctx, ast.Load)
            and not n.attr.startswith("_heylook")
        }
        assert {"talker", "_decode_chunk"} <= reads  # the walk found the overlay body
        unguarded = reads - required - {"speaker_encoder"}  # graft target, see the tuple
        assert not unguarded, f"overlay reads {sorted(unguarded)} without guarding them"

        # A Qwen3-TTS-shaped model missing one name stands down and says which.
        partial = SimpleNamespace(**{a: None for a in required - {"_sample_token"}})
        result = audio_runtime.bind_qwen3_tts_runtime(partial)
        assert result == {"applied": False, "reason": "missing_attrs", "missing": ["_sample_token"]}

        spec = importlib.util.find_spec("mlx_audio")
        if spec is None or not spec.submodule_search_locations:
            pytest.skip("mlx-audio not installed")
        pkg = Path(next(iter(spec.submodule_search_locations)))
        module = ast.parse((pkg / "tts/models/qwen3_tts/qwen3_tts.py").read_text())
        cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "Model")
        defined = {n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        defined |= {
            n.attr
            for n in ast.walk(cls)
            if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id == "self"
            and isinstance(n.ctx, ast.Store)
        }
        missing = required - defined
        assert not missing, f"installed mlx-audio Qwen3-TTS Model no longer defines {sorted(missing)}"

    def test_load_model_warm_supports_voice_design_and_custom_voice_instruct(self):
        from types import SimpleNamespace

        seen_vd = {}
        seen_cv = {}

        class _VDStub:
            sample_rate = 24000
            supported_speakers = []
            config = SimpleNamespace(tts_model_type="voice_design", tts_model_size="1b7")

            def generate(self, **kwargs):
                seen_vd.update(kwargs)
                if not kwargs.get("instruct"):
                    raise ValueError("VoiceDesign requires instruct")
                yield SimpleNamespace(audio=np.zeros((1600,), dtype=np.float32))

        class _CVStub:
            sample_rate = 24000
            supported_speakers = ["vivian"]
            config = SimpleNamespace(tts_model_type="custom_voice", tts_model_size="1b7")

            def generate(self, **kwargs):
                seen_cv.update(kwargs)
                yield SimpleNamespace(audio=np.zeros((1600,), dtype=np.float32))

        engine = AudioWorkerEngine()
        engine._models["vd"] = {"model": _VDStub(), "model_path": "/v/vd", "kind": "tts", "sample_rate": 24000}
        engine._models["cv"] = {"model": _CVStub(), "model_path": "/v/cv", "kind": "tts", "sample_rate": 24000}
        assert engine.load_model("vd", "/v/vd", "tts", warm=True)["warmed"] is True
        assert seen_vd.get("instruct")
        assert engine.load_model("cv", "/v/cv", "tts", warm=True)["warmed"] is True
        assert seen_cv.get("voice") == "vivian"
        assert seen_cv.get("instruct")

    def test_worker_logging_config_respects_file_opt_in(self, tmp_path, monkeypatch):
        import logging
        from heylook_llm.audio_worker import _configure_worker_logging

        root = logging.getLogger()
        orig_handlers = list(root.handlers)
        orig_level = root.level
        try:
            monkeypatch.setenv("HEYLOOK_AUDIO_LOG_LEVEL", "DEBUG")
            monkeypatch.delenv("HEYLOOK_AUDIO_LOG_FILE", raising=False)
            monkeypatch.delenv("HEYLOOK_AUDIO_FILE_LOG_LEVEL", raising=False)
            _configure_worker_logging()
            assert not any(isinstance(h, logging.FileHandler) for h in root.handlers)

            log_file = tmp_path / "worker.log"
            monkeypatch.setenv("HEYLOOK_AUDIO_LOG_FILE", str(log_file))
            monkeypatch.setenv("HEYLOOK_AUDIO_FILE_LOG_LEVEL", "DEBUG")
            _configure_worker_logging()
            assert any(isinstance(h, logging.FileHandler) for h in root.handlers)
            logging.debug("wave1-worker-file-check")
            for h in root.handlers:
                h.flush()
            assert "wave1-worker-file-check" in log_file.read_text(encoding="utf-8")
        finally:
            for h in list(root.handlers):
                if h not in orig_handlers:
                    h.close()
            root.handlers[:] = orig_handlers
            root.setLevel(orig_level)

    def test_audio_router_strips_server_auth_secrets_from_child_env(self, monkeypatch):
        from heylook_llm import audio_router as ar_mod

        captured_env = {}

        class _FakeProc:
            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

        def _fake_popen(argv, *, env=None, **kwargs):
            captured_env.update(env or {})
            return _FakeProc()

        monkeypatch.setenv("HEYLOOK_API_KEY", "hlk_super_secret_key")
        monkeypatch.setenv("HEYLOOK_ADMIN_TOKEN", "admin_super_secret_token")
        monkeypatch.setattr(ar_mod, "audio_runtime_available", lambda: True)
        monkeypatch.setattr(ar_mod.subprocess, "Popen", _fake_popen)

        router = ar_mod.AudioRouter(ready_timeout_s=0.05)
        try:
            router._ensure_worker_started()
        except ar_mod.AudioWorkerError:
            pass
        finally:
            router.shutdown()

        assert "HEYLOOK_API_KEY" not in captured_env
        assert "HEYLOOK_ADMIN_TOKEN" not in captured_env

    def test_llama_server_strips_server_auth_secrets_without_logging_them(self):
        import inspect
        from heylook_llm.providers import llama_server_provider as lsp

        src = inspect.getsource(lsp.LlamaServerProvider._load_once)
        assert "CHILD_ENV_STRIPPED_SECRETS" in src
        assert "HEYLOOK_API_KEY" not in lsp._ENV_STRIPPED_AT_SPAWN
        assert "HEYLOOK_ADMIN_TOKEN" not in lsp._ENV_STRIPPED_AT_SPAWN

    def test_model_importer_does_not_descend_into_mlx_audio_tokenizer(self, tmp_path):
        omni = tmp_path / "LiquidAI" / "LFM3-Omni-2B-MLX-8bit"
        omni.mkdir(parents=True)
        (omni / "config.json").write_text(json.dumps({"model_type": "lfm3_omni"}), encoding="utf-8")
        (omni / "model.safetensors").write_bytes(b"stub")
        tok = omni / "audio_tokenizer"
        tok.mkdir()
        (tok / "config.json").write_text(json.dumps({"model_type": "liquid_codec"}), encoding="utf-8")
        (tok / "model.safetensors").write_bytes(b"stub")

        entries = ModelImporter().scan_directory(str(tmp_path))
        ids = [e["id"] for e in entries]
        assert ids == ["LFM3-Omni-2B-MLX-8bit"]

    def test_nemotron_asr_recognized_as_stt_not_parakeet(self, tmp_path):
        nemo_dir = tmp_path / "audio" / "nemotron-3.5-asr-streaming-0.6b-bf16"
        nemo_dir.mkdir(parents=True)
        (nemo_dir / "config.json").write_text(
            json.dumps({
                "model_type": "nemotron_asr",
                "target": "nemo.collections.asr.models.rnnt_bpe_models_prompt.EncDecRNNTBPEModelWithPrompt",
                "preprocessor": {"sample_rate": 16000},
            }),
            encoding="utf-8",
        )
        (nemo_dir / "model.safetensors").write_bytes(b"stub")

        info = audio_info("mlx", {"model_path": str(nemo_dir)})
        assert info is not None
        assert info["kind"] == "stt"
        assert info["architecture"] == "nemotron_asr"
        assert info["sample_rate"] == 16000
        assert audio_capabilities(info) == ["stt"]

        entries = ModelImporter().scan_directory(str(tmp_path))
        assert [e["id"] for e in entries] == ["nemotron-3.5-asr-streaming-0.6b-bf16"]

    def test_cohere_asr_v2_recognized_as_stt_not_parakeet(self, tmp_path):
        cohere_dir = tmp_path / "audio" / "CohereLabs_cohere-transcribe-2.0-nano"
        cohere_dir.mkdir(parents=True)
        (cohere_dir / "config.json").write_text(
            json.dumps({
                "architectures": ["CohereAsrV2ForConditionalGeneration"],
                "model_type": "cohere_asr_v2",
                "encoder_config": {"model_type": "cohere_asr_v2_encoder", "hidden_size": 768},
                "decoder_config": {"model_type": "cohere_asr_v2_decoder", "hidden_size": 1024},
                "is_encoder_decoder": True,
            }),
            encoding="utf-8",
        )
        (cohere_dir / "processor_config.json").write_text(
            json.dumps({"feature_extractor": {"sampling_rate": 16000}}),
            encoding="utf-8",
        )
        (cohere_dir / "model.safetensors").write_bytes(b"stub")

        info = audio_info("mlx", {"model_path": str(cohere_dir)})
        assert info is not None
        assert info["kind"] == "stt"
        assert info["architecture"] == "cohere_asr_v2"
        assert info["sample_rate"] == 16000
        assert audio_capabilities(info) == ["stt"]

        entries = ModelImporter().scan_directory(str(tmp_path))
        assert [e["id"] for e in entries] == ["CohereLabs_cohere-transcribe-2.0-nano"]

    def test_audio_worker_skips_parakeet_overlay_for_cohere_asr_v2(self, monkeypatch):
        import types
        from heylook_llm import audio_runtime

        parakeet_overlay_calls = []
        monkeypatch.setattr(
            audio_runtime,
            "bind_parakeet_runtime",
            lambda model: parakeet_overlay_calls.append(model),
        )
        monkeypatch.setattr(audio_runtime, "configure_audio_worker_mlx", lambda: None)

        class _FakeCohereAsrV2:
            sample_rate = 16000

            def generate(self, audio, *, language="en", max_tokens=1024):
                return types.SimpleNamespace(text="ok", language=language)

        fake_mod = types.ModuleType("mlx_audio.stt")
        fake_mod.load = lambda path: _FakeCohereAsrV2()
        monkeypatch.setitem(__import__("sys").modules, "mlx_audio.stt", fake_mod)

        engine = AudioWorkerEngine()
        entry = engine._ensure_loaded_locked("cohere-nano", "/virtual/cohere-nano", "stt")
        assert entry["sample_rate"] == 16000
        assert entry["is_parakeet"] is False
        assert parakeet_overlay_calls == []


class TestQwen3TTSFastPath:
    def test_talker_prefix_cache_lru_and_key_normalization(self):
        from heylook_llm.audio_runtime import TalkerPrefixCache, make_talker_prefix_key

        k1 = make_talker_prefix_key(
            mode="Custom_Voice ",
            speaker=" Ryan ",
            language=" English ",
            instruct="  Warm chuckle.  ",
        )
        k2 = make_talker_prefix_key(
            mode="custom_voice",
            speaker="ryan",
            language="english",
            instruct="Warm chuckle.",
        )
        assert k1 == k2 == ("custom_voice", "ryan", "english", "Warm chuckle.")

        k_default = make_talker_prefix_key(mode="", speaker=None, language=None, instruct=None)
        assert k_default == ("custom_voice", "", "auto", "")

        k3 = make_talker_prefix_key(
            mode="voice_design", speaker=None, language="auto", instruct="Calm announcer."
        )

        cache = TalkerPrefixCache(max_entries=2)
        assert cache.get(k1) is None
        assert cache.misses == 1 and cache.hits == 0

        cache.put(k1, {"prefix_tokens": 33})
        cache.put(k_default, {"prefix_tokens": 9})
        assert len(cache) == 2

        # Touch k1 so k_default becomes LRU, then insert k3 to evict k_default.
        assert cache.get(k1) == {"prefix_tokens": 33}
        assert cache.hits == 1
        cache.put(k3, {"prefix_tokens": 20})
        assert len(cache) == 2
        assert cache.get(k_default) is None
        assert cache.get(k1) == {"prefix_tokens": 33}
        assert cache.get(k3) == {"prefix_tokens": 20}

        cache.clear()
        assert len(cache) == 0

    def test_talker_kv_snapshot_trims_to_offset_and_restores_fresh_cache(self, monkeypatch):
        import sys
        import types
        from heylook_llm.audio_runtime import restore_talker_kv_cache, snapshot_talker_kv_cache

        class _FakeMX:
            @staticmethod
            def array(x):
                return np.array(x, copy=True)

            @staticmethod
            def eval(*args):
                return None

        monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=_FakeMX))
        monkeypatch.setitem(sys.modules, "mlx.core", _FakeMX)

        class _FakeKVCache:
            def __init__(self, keys=None, values=None, offset=0):
                self.keys = keys
                self.values = values
                self.offset = offset

        # Simulate step=256 pre-allocated KV buffer where only offset=33 tokens are populated.
        k_full = np.arange(1 * 2 * 64 * 4, dtype=np.float32).reshape(1, 2, 64, 4)
        v_full = k_full * 2.0
        src_cache = [_FakeKVCache(k_full, v_full, offset=33), _FakeKVCache(None, None, offset=0)]

        snaps = snapshot_talker_kv_cache(src_cache)
        assert len(snaps) == 2
        assert snaps[0][0].shape == (1, 2, 33, 4)
        assert snaps[0][1].shape == (1, 2, 33, 4)
        assert snaps[0][2] == 33
        assert snaps[1] == (None, None, 0)

        # Mutating the original source buffer must not affect the snapshot.
        k_full[:] = -1.0
        assert float(snaps[0][0][0, 0, 0, 0]) == 0.0

        class _FakeTalker:
            def make_cache(self):
                return [_FakeKVCache(), _FakeKVCache()]

        restored = restore_talker_kv_cache(_FakeTalker(), snaps)
        assert len(restored) == 2
        assert restored[0].offset == 33
        assert restored[0].keys.shape == (1, 2, 33, 4)
        assert restored[1].keys is None and restored[1].offset == 0

    def test_worker_routes_custom_voice_and_voice_design_to_cached_fast_path(self):
        from types import SimpleNamespace

        calls: list[dict] = []
        fallback_called = False

        class _FastCustomVoiceStub:
            sample_rate = 24000
            supported_speakers = ["ryan"]
            config = SimpleNamespace(tts_model_type="custom_voice", tts_model_size="1b7")

            def __init__(self):
                self._seen: set[tuple] = set()

            def _heylook_generate_custom_voice_cached(self, **kwargs):
                calls.append(kwargs)
                key = (kwargs.get("speaker"), kwargs.get("language"), kwargs.get("instruct"))
                hit = key in self._seen
                self._seen.add(key)

                def _gen():
                    yield SimpleNamespace(audio=np.ones((1920,), dtype=np.float32) * 0.1)
                    yield SimpleNamespace(audio=np.ones((3840,), dtype=np.float32) * 0.1)

                return hit, _gen()

            def generate(self, **kwargs):
                nonlocal fallback_called
                fallback_called = True
                yield SimpleNamespace(audio=np.zeros((1920,), dtype=np.float32))

        stub = _FastCustomVoiceStub()
        engine = AudioWorkerEngine()
        engine._models["cv-fast"] = {
            "model": stub,
            "model_path": "/virtual/cv-fast",
            "kind": "tts",
            "sample_rate": 24000,
        }

        # Warmup should exercise _heylook_generate_custom_voice_cached with first_chunk_frames=1.
        warm_res = engine.load_model("cv-fast", "/virtual/cv-fast", "tts", warm=True)
        assert warm_res["warmed"] is True
        assert len(calls) == 1
        assert calls[0]["first_chunk_frames"] == 1
        assert calls[0]["speaker"] == "ryan"
        assert fallback_called is False

        # Streaming requests over UDS should report prefix_miss then prefix_hit.
        with tempfile.TemporaryDirectory(prefix="heylook-cv-fast-") as td:
            sock_path = os.path.join(td, "w.sock")
            srv = _AudioUnixServer(sock_path, engine)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t.start()
            try:
                    def _call(req_id: str, stream_flag: bool = True) -> tuple[list[bytes], dict, dict]:
                        pcm_chunks: list[bytes] = []
                        hdr_meta: dict = {}
                        done_meta: dict = {}
                        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                            s.settimeout(5.0)
                            s.connect(sock_path)
                            send_json_sync(s, FRAME_JSON, {
                                "op": "speech",
                                "request_id": req_id,
                                "model_id": "cv-fast",
                                "model_path": "/virtual/cv-fast",
                                "text": "Hello mood.",
                                "speaker": "ryan",
                                "language": "English",
                                "instruct": "Warm amused chuckle.",
                                "response_format": "pcm",
                                "stream": stream_flag,
                                "streaming_interval": 0.16,
                            })
                            ft, pl = recv_frame_sync(s)
                            assert ft == FRAME_JSON
                            hdr_meta = json.loads(pl)
                            assert hdr_meta["sample_rate"] == 24000
                            while True:
                                ft, pl = recv_frame_sync(s)
                                if ft == FRAME_BYTES:
                                    pcm_chunks.append(pl)
                                elif ft == FRAME_DONE:
                                    done_meta = json.loads(pl)
                                    break
                        return pcm_chunks, hdr_meta, done_meta

                    chunks1, hdr1, meta1 = _call("req-cv-1", stream_flag=True)
                    chunks2, hdr2, meta2 = _call("req-cv-2", stream_flag=True)
                    chunks3, hdr3, meta3 = _call("req-cv-3", stream_flag=False)
                    assert len(chunks1) == 2 and len(chunks2) == 2 and len(chunks3) == 1
                    assert hdr1["voice_cache"] == "prefix_miss"
                    assert meta1["voice_cache"] == "prefix_miss"
                    assert hdr2["voice_cache"] == "prefix_hit"
                    assert meta2["voice_cache"] == "prefix_hit"
                    assert hdr3["voice_cache"] == "prefix_hit"
                    assert meta3["voice_cache"] == "prefix_hit"
                    assert fallback_called is False
                    assert calls[-1]["first_chunk_frames"] == 1
                    assert calls[-1]["instruct"] == "Warm amused chuckle."

                    # Synchronous ValueError before first chunk emits FRAME_ERROR (422), not FRAME_JSON.
                    orig_fn = stub._heylook_generate_custom_voice_cached
                    stub._heylook_generate_custom_voice_cached = lambda **kw: (_ for _ in ()).throw(
                        ValueError("Unknown prosody axis 'bogus'")
                    )
                    try:
                        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                            s.settimeout(5.0)
                            s.connect(sock_path)
                            send_json_sync(s, FRAME_JSON, {
                                "op": "speech",
                                "request_id": "req-cv-err",
                                "model_id": "cv-fast",
                                "model_path": "/virtual/cv-fast",
                                "text": "Hello mood.",
                                "speaker": "ryan",
                                "response_format": "pcm",
                                "stream": True,
                            })
                            err_ft, err_pl = recv_frame_sync(s)
                            assert err_ft == FRAME_ERROR
                            err_obj = json.loads(err_pl)
                            assert err_obj["status"] == 422
                            assert "bogus" in err_obj["detail"]
                    finally:
                        stub._heylook_generate_custom_voice_cached = orig_fn
            finally:
                srv.shutdown()
                srv.server_close()

        # VoiceDesign also routes to _heylook_generate_custom_voice_cached with speaker=None.
        vd_calls: list[dict] = []

        class _FastVoiceDesignStub:
            sample_rate = 24000
            supported_speakers = []
            config = SimpleNamespace(tts_model_type="voice_design", tts_model_size="1b7")

            def _heylook_generate_custom_voice_cached(self, **kwargs):
                vd_calls.append(kwargs)

                def _gen():
                    yield SimpleNamespace(audio=np.ones((1920,), dtype=np.float32) * 0.1)

                return False, _gen()

            def generate(self, **kwargs):
                raise AssertionError("fallback generate should not be called")

        engine._models["vd-fast"] = {
            "model": _FastVoiceDesignStub(),
            "model_path": "/virtual/vd-fast",
            "kind": "tts",
            "sample_rate": 24000,
        }
        vd_warm = engine.load_model("vd-fast", "/virtual/vd-fast", "tts", warm=True)
        assert vd_warm["warmed"] is True
        assert len(vd_calls) == 1
        assert vd_calls[0]["speaker"] is None
        assert vd_calls[0]["instruct"]
        assert vd_calls[0]["first_chunk_frames"] == 1

    def test_custom_voice_donor_discovery_and_dim_guard(self, tmp_path):
        from heylook_llm.audio_models import resolve_qwen3_speaker_encoder_source

        audio_root = tmp_path / "audio"
        cv = _write_qwen3_tts_dir(
            audio_root / "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            tts_model_type="custom_voice",
            speakers=["Vivian", "Ryan"],
        )
        cv_cfg = json.loads((cv / "config.json").read_text())
        cv_cfg["talker_config"]["hidden_size"] = 2048
        (cv / "config.json").write_text(json.dumps(cv_cfg))

        # 1. No sibling Base and no sidecar -> supports_ref_audio is False.
        assert resolve_qwen3_speaker_encoder_source(cv) is None
        cinfo0 = audio_info("mlx", {"model_path": str(cv)})
        assert cinfo0 is not None and cinfo0["supports_ref_audio"] is False

        # 2. Mismatched 0.6B Base (enc_dim=1024 vs hidden_size=2048) is rejected.
        base_0b6 = _write_qwen3_tts_dir(
            audio_root / "Qwen3-TTS-12Hz-0.6B-Base-bf16",
            tts_model_type="base",
        )
        b0_cfg = json.loads((base_0b6 / "config.json").read_text())
        b0_cfg["speaker_encoder_config"] = {"enc_dim": 1024, "sample_rate": 24000}
        (base_0b6 / "config.json").write_text(json.dumps(b0_cfg))
        (base_0b6 / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"speaker_encoder.fc.weight": "model.safetensors"}})
        )
        assert resolve_qwen3_speaker_encoder_source(cv) is None

        # 3. Matching 1.7B Base (enc_dim=2048) unlocks voice_cloning + tts_instruct on CustomVoice.
        base_1b7 = _write_qwen3_tts_dir(
            audio_root / "Qwen3-TTS-12Hz-1.7B-Base-bf16",
            tts_model_type="base",
        )
        b1_cfg = json.loads((base_1b7 / "config.json").read_text())
        b1_cfg["speaker_encoder_config"] = {"enc_dim": 2048, "sample_rate": 24000}
        (base_1b7 / "config.json").write_text(json.dumps(b1_cfg))
        (base_1b7 / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"speaker_encoder.fc.weight": "model.safetensors"}})
        )

        donor = resolve_qwen3_speaker_encoder_source(cv)
        assert donor is not None
        assert donor["source"] == "sibling_base"
        cinfo1 = audio_info("mlx", {"model_path": str(cv)})
        assert cinfo1 is not None
        assert cinfo1["supports_ref_audio"] is True
        assert cinfo1["supports_instruct"] is True
        assert cinfo1["speaker_encoder_source"] == "sibling_base"
        assert str(tmp_path) not in json.dumps(cinfo1)
        assert audio_capabilities(cinfo1) == [
            "tts",
            "tts_streaming",
            "voice_cloning",
            "tts_instruct",
        ]

        # 4. Sidecar <cv>/speaker_encoder/model.safetensors takes precedence and stays hidden from ModelImporter.
        sc_dir = cv / "speaker_encoder"
        sc_dir.mkdir()
        sc_meta = json.dumps({
            "speaker_encoder.fc.weight": {"dtype": "BF16", "shape": [2, 1, 2], "data_offsets": [0, 8]}
        }).encode("utf-8")
        (sc_dir / "model.safetensors").write_bytes(
            len(sc_meta).to_bytes(8, "little") + sc_meta + (b"\x00" * 8)
        )
        (sc_dir / "config.json").write_text(json.dumps({"enc_dim": 2048, "sample_rate": 24000}))
        donor_sc = resolve_qwen3_speaker_encoder_source(cv)
        assert donor_sc is not None and donor_sc["source"] == "sidecar"
        imported_ids = sorted(e["id"] for e in ModelImporter().scan_directory(str(audio_root)))
        assert "speaker_encoder" not in imported_ids

    def test_custom_voice_clone_keeps_consistent_xvector_path_and_invalidates_all_caches(self, tmp_path):
        from types import SimpleNamespace
        from heylook_llm.audio_runtime import (
            PreparedVoiceCache,
            TalkerPrefixCache,
            make_speaker_embed_key,
        )

        ref_wav = tmp_path / "dirk.wav"
        ref_wav.write_bytes(_make_wav_bytes(0.1, 24000))

        custom_calls: list[dict] = []
        icl_called = False

        class _GraftedCustomVoiceStub:
            sample_rate = 24000
            supported_speakers = ["ryan"]
            speaker_encoder = object()
            config = SimpleNamespace(tts_model_type="custom_voice", tts_model_size="1b7")

            def __init__(self):
                self._heylook_voice_cache = PreparedVoiceCache(max_entries=8)
                self._heylook_speaker_embed_cache = PreparedVoiceCache(max_entries=8)
                self._heylook_prefix_cache = TalkerPrefixCache(max_entries=8)

            def _heylook_generate_icl_cached(self, **kwargs):
                nonlocal icl_called
                icl_called = True
                raise AssertionError("CustomVoice must not flip to ICL when instruct is None")

            def _heylook_generate_custom_voice_cached(self, **kwargs):
                custom_calls.append(kwargs)
                skey = kwargs.get("speaker_cache_key")
                assert skey is not None
                if self._heylook_speaker_embed_cache.get(skey) is None:
                    self._heylook_speaker_embed_cache.put(
                        skey, {"speaker_embed": "vec", "ref_audio_path": str(ref_wav.resolve())}
                    )
                pkey = ("custom_voice_clone", repr(skey), kwargs.get("language"), kwargs.get("instruct") or "")
                hit = self._heylook_prefix_cache.get(pkey) is not None
                if not hit:
                    self._heylook_prefix_cache.put(
                        pkey, {"kv_snaps": [], "ref_audio_path": str(ref_wav.resolve())}
                    )

                def _gen():
                    yield SimpleNamespace(audio=np.ones((1920,), dtype=np.float32) * 0.1)

                return hit, _gen()

        stub = _GraftedCustomVoiceStub()
        engine = AudioWorkerEngine()
        engine._models["cv-clone"] = {
            "model": stub,
            "model_path": "/virtual/cv-clone",
            "kind": "tts",
            "sample_rate": 24000,
        }

        with tempfile.TemporaryDirectory(prefix="heylook-cv-clone-") as td:
            sock_path = os.path.join(td, "w.sock")
            srv = _AudioUnixServer(sock_path, engine)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t.start()
            try:
                def _speak(req_id: str, instruct: str | None) -> dict:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                        s.settimeout(5.0)
                        s.connect(sock_path)
                        send_json_sync(s, FRAME_JSON, {
                            "op": "speech",
                            "request_id": req_id,
                            "model_id": "cv-clone",
                            "model_path": "/virtual/cv-clone",
                            "text": "Wait here.",
                            "speaker": None,
                            "ref_audio_path": str(ref_wav),
                            "ref_text": "Stored VoiceDesign transcript.",
                            "instruct": instruct,
                            "response_format": "pcm",
                            "stream": True,
                            "streaming_interval": 0.16,
                        })
                        assert recv_frame_sync(s)[0] == FRAME_JSON
                        while True:
                            ft, pl = recv_frame_sync(s)
                            if ft == FRAME_DONE:
                                return json.loads(pl)

                # Turn 1: [neutral] (instruct=None, ref_text present) -> MUST stay on x-vector custom_fast!
                m1 = _speak("c1", None)
                # Turn 1 clause 2: [neutral] -> prefix_hit!
                m2 = _speak("c2", None)
                # Turn 2: [whisper] (instruct set) -> x-vector custom_fast (prefix_miss for new mood)
                m3 = _speak("c3", "Speak in a hushed whisper.")
                assert icl_called is False
                assert len(custom_calls) == 3
                assert m1["voice_cache"] == "prefix_miss"
                assert m2["voice_cache"] == "prefix_hit"
                assert m3["voice_cache"] == "prefix_miss"
                assert len(stub._heylook_speaker_embed_cache) == 1
                assert len(stub._heylook_prefix_cache) == 2

                # Invalidate voice clears both SpeakerEmbedCache and TalkerPrefixCache entries for ref_wav!
                removed = engine.invalidate_voice("cv-clone", str(ref_wav))
                assert removed == 3
                assert len(stub._heylook_speaker_embed_cache) == 0
                assert len(stub._heylook_prefix_cache) == 0
                assert make_speaker_embed_key(ref_audio_path=str(ref_wav), ref_audio_sha256=None) is not None
            finally:
                srv.shutdown()
                srv.server_close()

    def test_prosody_pack_discovery_dim_guard_and_bf16_compile(self, tmp_path):
        from types import SimpleNamespace
        from heylook_llm.audio_models import resolve_qwen3_prosody_axes_source
        from heylook_llm.audio_runtime import (
            _ProsodySteerState,
            _compile_prosody_layer_deltas,
            _load_safetensors_prosody_pack,
            _talker_prosody_step,
        )

        def _write_pack(pack_dir: Path, *, axes: list[str], layers: list[int], dim: int) -> None:
            pack_dir.mkdir(parents=True, exist_ok=True)
            k, l_cnt = len(axes), len(layers)
            rng = np.random.default_rng(7)
            uv_f32 = rng.standard_normal((k, l_cnt, dim)).astype(np.float32)
            uv_f32 /= np.maximum(np.linalg.norm(uv_f32, axis=-1, keepdims=True), 1e-8)
            # Encode unit_vectors as IEEE-754 BF16 upper 16 bits to exercise BF16 loader!
            uv_bf16_u16 = (uv_f32.view(np.uint32) >> 16).astype(np.uint16)
            ls_f32 = np.full((k, l_cnt), 0.50, dtype=np.float32)
            mn_f32 = np.full((l_cnt,), 20.0, dtype=np.float32)
            li_i32 = np.array(layers, dtype=np.int32)

            blobs = [
                ("unit_vectors", "BF16", [k, l_cnt, dim], uv_bf16_u16.tobytes()),
                ("layer_scales", "F32", [k, l_cnt], ls_f32.tobytes()),
                ("layer_median_norms", "F32", [l_cnt], mn_f32.tobytes()),
                ("layer_indices", "I32", [l_cnt], li_i32.tobytes()),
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
            (pack_dir / "config.json").write_text(
                json.dumps({
                    "axes": axes,
                    "steer_layers": layers,
                    "max_total_rel_norm": 0.032,
                    "stacked_instruct_max_rel_norm": 0.018,
                })
            )

        audio_root = tmp_path / "audio"
        cv = _write_qwen3_tts_dir(
            audio_root / "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            tts_model_type="custom_voice",
            speakers=["Ryan", "Vivian"],
        )
        cv_cfg = json.loads((cv / "config.json").read_text())
        cv_cfg["talker_config"]["hidden_size"] = 2048
        cv_cfg["talker_config"]["num_hidden_layers"] = 28
        (cv / "config.json").write_text(json.dumps(cv_cfg))

        # 1. Mismatched dim (1024 vs 2048) is rejected cleanly.
        _write_pack(cv / "prosody_axes", axes=["warm", "whisper"], layers=[8, 14, 20], dim=1024)
        assert resolve_qwen3_prosody_axes_source(cv) is None

        # 2. Matching 2048-D pack enables supports_prosody + tts_prosody on CustomVoice and sibling VoiceDesign,
        #    remains False on Base, leaks zero absolute paths, and stays hidden from ModelImporter.
        _write_pack(cv / "prosody_axes", axes=["warm", "whisper"], layers=[8, 14, 20], dim=2048)
        resolved = resolve_qwen3_prosody_axes_source(cv)
        assert resolved is not None and resolved["source"] == "sidecar"
        assert resolved["axes"] == ["warm", "whisper"]

        cinfo = audio_info("mlx", {"model_path": str(cv)})
        assert cinfo is not None
        assert cinfo["supports_prosody"] is True
        assert cinfo["prosody_axes"] == ["warm", "whisper"]
        assert cinfo["prosody_source"] == "sidecar"
        assert str(tmp_path) not in json.dumps(cinfo)
        assert "tts_prosody" in audio_capabilities(cinfo)

        vd = _write_qwen3_tts_dir(
            audio_root / "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
            tts_model_type="voice_design",
        )
        vd_cfg = json.loads((vd / "config.json").read_text())
        vd_cfg["talker_config"] = {"hidden_size": 2048, "num_hidden_layers": 28}
        (vd / "config.json").write_text(json.dumps(vd_cfg))
        vd_info = audio_info("mlx", {"model_path": str(vd)})
        assert vd_info is not None and vd_info["supports_prosody"] is True
        assert vd_info["prosody_source"] == "sibling"

        base = _write_qwen3_tts_dir(
            audio_root / "Qwen3-TTS-12Hz-1.7B-Base-bf16",
            tts_model_type="base",
        )
        base_cfg = json.loads((base / "config.json").read_text())
        base_cfg["talker_config"] = {"hidden_size": 2048, "num_hidden_layers": 28}
        (base / "config.json").write_text(json.dumps(base_cfg))
        base_info = audio_info("mlx", {"model_path": str(base)})
        assert base_info is not None and base_info["supports_prosody"] is False

        imported_ids = sorted(e["id"] for e in ModelImporter().scan_directory(str(audio_root)))
        assert "prosody_axes" not in imported_ids

        # 3. Verify BF16 pack loader, smooth tanh L2 norm cap (standalone vs stacked), and unpatching on error.
        import mlx.core as mx

        pack = _load_safetensors_prosody_pack(
            resolved["weights_path"], resolved["config"], resolved["axes"], source="sidecar"
        )
        deltas_solo = _compile_prosody_layer_deltas(
            pack, {"warm": 2.0, "whisper": 2.0}, target_dtype=mx.float32, stacked_with_instruct=False
        )
        deltas_stacked = _compile_prosody_layer_deltas(
            pack, {"warm": 2.0, "whisper": 2.0}, target_dtype=mx.float32, stacked_with_instruct=True
        )
        assert set(deltas_solo.keys()) == {8, 14, 20}
        for li in (8, 14, 20):
            n_solo = float(np.linalg.norm(np.asarray(deltas_solo[li])))
            n_stk = float(np.linalg.norm(np.asarray(deltas_stacked[li])))
            assert n_solo <= 0.032 * 20.0 + 1e-4
            assert n_stk <= 0.018 * 20.0 + 1e-4
            assert n_stk < n_solo

        # Verify _talker_prosody_step restores original layer instances even when an exception occurs.
        class _DummyLayer:
            def __call__(self, x, pos, mask=None, cache=None):
                return x

        orig_layers = [_DummyLayer() for _ in range(22)]
        fake_talker_model = SimpleNamespace(layers=list(orig_layers))
        state = _ProsodySteerState(n_text_tokens=4)
        with pytest.raises(RuntimeError):
            with _talker_prosody_step(fake_talker_model, deltas_solo, state):
                assert fake_talker_model.layers[8] is not orig_layers[8]
                out_prefill = fake_talker_model.layers[8](mx.zeros((1, 5, 2048)), None)
                mx.eval(out_prefill)
                # Suffix prefill leaves tts_eos [-2] untouched (0.0x) while keeping lexical & codec_bos [-1] at 1.0x.
                n_lex = float(np.linalg.norm(np.asarray(out_prefill[0, 0])))
                n_eos = float(np.linalg.norm(np.asarray(out_prefill[0, -2])))
                n_bos = float(np.linalg.norm(np.asarray(out_prefill[0, -1])))
                assert n_lex > 0.0
                assert n_eos == pytest.approx(0.0, abs=1e-6)
                assert abs(n_bos - n_lex) < 1e-3
                raise RuntimeError("boom")
        assert fake_talker_model.layers == orig_layers

    def test_build_tts_prosody_pack_cli_sidecar_extraction_and_voice_sync(self, tmp_path):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "build_tts_prosody_pack",
            Path(__file__).resolve().parents[2] / "scripts" / "build_tts_prosody_pack.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        audio_root = tmp_path / "audio"
        cv = _write_qwen3_tts_dir(
            audio_root / "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            tts_model_type="custom_voice",
            speakers=["Ryan", "Vivian"],
        )
        cv_cfg = json.loads((cv / "config.json").read_text())
        cv_cfg["talker_config"]["hidden_size"] = 2048
        (cv / "config.json").write_text(json.dumps(cv_cfg))

        base = _write_qwen3_tts_dir(
            audio_root / "Qwen3-TTS-12Hz-1.7B-Base-bf16",
            tts_model_type="base",
        )
        base_cfg = json.loads((base / "config.json").read_text())
        base_cfg["speaker_encoder_config"] = {"enc_dim": 2048, "sample_rate": 24000}
        (base / "config.json").write_text(json.dumps(base_cfg))

        # Build a multi-tensor donor safetensors shard mixing talker.* and speaker_encoder.* slices.
        spk_bytes = b"\x11\x22\x33\x44\x55\x66\x77\x88"
        talker_bytes = b"\xaa" * 32
        donor_header = {
            "talker.model.norm.weight": {"dtype": "BF16", "shape": [16], "data_offsets": [0, 32]},
            "speaker_encoder.fc.weight": {"dtype": "BF16", "shape": [2, 1, 2], "data_offsets": [32, 40]},
        }
        dh_raw = json.dumps(donor_header).encode("utf-8")
        (base / "model.safetensors").write_bytes(
            len(dh_raw).to_bytes(8, "little") + dh_raw + talker_bytes + spk_bytes
        )

        # Populate donor voices (including one colliding with built-in "ryan").
        b_voices = base / "voices"
        b_voices.mkdir()
        (b_voices / "dirk_vd_1.wav").write_bytes(_make_wav_bytes(0.1, 24000))
        (b_voices / "dirk_vd_1.txt").write_text("Hello from Dirk.")
        (b_voices / "ryan.wav").write_bytes(_make_wav_bytes(0.1, 24000))

        # 1. Extract bit-exact speaker_encoder sidecar and verify Base can be deleted afterward!
        ext_res = mod.extract_speaker_encoder_sidecar(cv)
        assert ext_res["status"] == "extracted"
        assert ext_res["tensors"] == 1

        # Second call without overwrite is idempotent.
        ext_again = mod.extract_speaker_encoder_sidecar(cv, overwrite=False)
        assert ext_again["status"] == "already_present"

        # Remove donor Base completely -> CustomVoice remains self-contained via sidecar!
        import shutil

        shutil.rmtree(base)
        status = mod.inspect_tts_pack_status(cv)
        assert status["supports_ref_audio"] is True
        assert status["speaker_encoder_source"] == "sidecar"
        assert status["builtin_voices"] == ["Ryan", "Vivian"]
        # Managed voices live in data/voices/ + SQLite rather than <model_dir>/voices/
        assert status["registered_voices"] == []
        assert str(tmp_path) not in json.dumps(status)

        # Verify bit-exact slice content inside <cv>/speaker_encoder/model.safetensors.
        sc_raw = (cv / "speaker_encoder" / "model.safetensors").read_bytes()
        sc_hlen = int.from_bytes(sc_raw[:8], "little")
        sc_hdr = json.loads(sc_raw[8 : 8 + sc_hlen])
        assert "talker.model.norm.weight" not in sc_hdr
        s0, s1 = sc_hdr["speaker_encoder.fc.weight"]["data_offsets"]
        assert sc_raw[8 + sc_hlen + s0 : 8 + sc_hlen + s1] == spk_bytes

        # Builder constants stay derived from audio_runtime, amused avoids chuckle-loop wording,
        # and atomic mx.save_safetensors temp path ends with ".safetensors".
        import inspect
        from heylook_llm.audio_runtime import DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN

        assert mod.DEFAULT_FRAMES_PER_TEXT_TOKEN == pytest.approx(DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN)
        assert "chuckle" not in mod.DEFAULT_PROSODY_PROMPTS["amused"].lower()
        assert ".safetensors\"" in inspect.getsource(mod.build_prosody_axes_pack)

    def test_prosody_trajectory_interpolation_and_convex_l2_ball_bound(self, tmp_path):
        from types import SimpleNamespace
        import mlx.core as mx
        from heylook_llm.audio_runtime import (
            _ProsodySteerState,
            _compile_prosody_trajectory_deltas,
            _load_safetensors_prosody_pack,
            _talker_prosody_step,
        )

        axes = ["warm", "whisper", "stern"]
        layers = [8, 14]
        dim = 64
        k, l_cnt = len(axes), len(layers)
        # Construct orthogonal canonical unit vectors for exact geometric assertions.
        uv_f32 = np.zeros((k, l_cnt, dim), dtype=np.float32)
        for ai in range(k):
            uv_f32[ai, :, ai] = 1.0
        ls_f32 = np.full((k, l_cnt), 0.50, dtype=np.float32)
        mn_f32 = np.full((l_cnt,), 20.0, dtype=np.float32)
        li_i32 = np.array(layers, dtype=np.int32)

        pack_dir = tmp_path / "pack"
        pack_dir.mkdir()
        blobs = [
            ("unit_vectors", "F32", [k, l_cnt, dim], uv_f32.tobytes()),
            ("layer_scales", "F32", [k, l_cnt], ls_f32.tobytes()),
            ("layer_median_norms", "F32", [l_cnt], mn_f32.tobytes()),
            ("layer_indices", "I32", [l_cnt], li_i32.tobytes()),
        ]
        hdr: dict[str, object] = {"__metadata__": {"axes": ",".join(axes)}}
        payload = bytearray()
        for name, dt, shape, raw in blobs:
            s = len(payload)
            payload.extend(raw)
            hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [s, len(payload)]}
        hb = json.dumps(hdr).encode("utf-8")
        weights_path = pack_dir / "model.safetensors"
        weights_path.write_bytes(len(hb).to_bytes(8, "little") + hb + bytes(payload))
        pack_cfg = {"axes": axes, "steer_layers": layers, "max_total_rel_norm": 0.032}
        pack = _load_safetensors_prosody_pack(str(weights_path), pack_cfg, axes, source="sidecar")

        # 1. Warm -> Whisper trajectory: verify suffix prefill ramp + AR decode trajectory + L2 cap.
        start_d, end_d = _compile_prosody_trajectory_deltas(
            pack,
            {"warm": 1.8},
            {"whisper": 1.8},
            target_dtype=mx.float32,
            stacked_with_instruct=False,
        )
        assert end_d is not None
        assert set(start_d.keys()) == {8, 14} and set(end_d.keys()) == {8, 14}

        class _ZeroLayer:
            def __call__(self, x, pos, mask=None, cache=None):
                return x

        talker_model = SimpleNamespace(layers=[_ZeroLayer() for _ in range(16)])
        # n_text_tokens=3, frames_per_text_token=3.0 -> horizon=9.0 frames
        state = _ProsodySteerState(n_text_tokens=3, start_gain=0.90, frames_per_text_token=3.0)
        assert state.horizon == pytest.approx(9.0)

        s_vec = np.asarray(start_d[8])[0, 0]
        e_vec = np.asarray(end_d[8])[0, 0]
        cap = 0.032 * 20.0

        # Prefill: 5 lexical tokens + tts_eos + codec_bos = 7 positions.
        with _talker_prosody_step(talker_model, start_d, state, end_deltas=end_d):
            prefill_out = talker_model.layers[8](mx.zeros((1, 7, dim)), None)
            talker_model.layers[14](mx.zeros((1, 7, dim)), None)
            mx.eval(prefill_out)
        pf = np.asarray(prefill_out)[0]
        np.testing.assert_allclose(pf[0], s_vec, atol=1e-5)
        np.testing.assert_allclose(pf[2], 0.5 * s_vec + 0.5 * e_vec, atol=1e-5)
        np.testing.assert_allclose(pf[4], e_vec, atol=1e-5)
        np.testing.assert_allclose(pf[-2], np.zeros_like(e_vec), atol=1e-5)  # tts_eos untouched
        np.testing.assert_allclose(pf[-1], s_vec, atol=1e-5)  # codec_bos matches frame-0 onset
        assert state.decode_steps == 0

        # Constant prosody (end_deltas=None) also leaves tts_eos untouched.
        const_state = _ProsodySteerState(n_text_tokens=4)
        with _talker_prosody_step(talker_model, start_d, const_state):
            const_pf_out = talker_model.layers[8](mx.zeros((1, 7, dim)), None)
            mx.eval(const_pf_out)
        const_pf = np.asarray(const_pf_out)[0]
        np.testing.assert_allclose(const_pf[0], s_vec, atol=1e-5)
        np.testing.assert_allclose(const_pf[-2], np.zeros_like(s_vec), atol=1e-5)
        np.testing.assert_allclose(const_pf[-1], s_vec, atol=1e-5)

        # AR decode steps 0..12: alpha progresses 0 -> 1 across horizon=9 and stays inside L2 ball.
        ar_vectors = []
        for _ in range(13):
            with _talker_prosody_step(talker_model, start_d, state, end_deltas=end_d):
                step_out = talker_model.layers[8](mx.zeros((1, 1, dim)), None)
                talker_model.layers[14](mx.zeros((1, 1, dim)), None)
                mx.eval(step_out)
            vec = np.asarray(step_out)[0, 0]
            assert float(np.linalg.norm(vec)) <= cap + 1e-4
            ar_vectors.append(vec)

        np.testing.assert_allclose(ar_vectors[0], 0.90 * s_vec, atol=1e-5)
        # At step 9 (u = 1.0): alpha = 1.0, g = 0.90 / (1 + 1^3) = 0.45 -> pure whisper!
        np.testing.assert_allclose(ar_vectors[9], 0.45 * e_vec, atol=1e-5)
        assert ar_vectors[9][0] == pytest.approx(0.0, abs=1e-6)  # warm decayed to 0

        # 2. Neutral -> Whisper ({} -> {"whisper": 1.0}) and Stern -> Neutral ({"stern": 1.0} -> {})
        s_n2w, e_n2w = _compile_prosody_trajectory_deltas(
            pack, {}, {"whisper": 1.0}, target_dtype=mx.float32
        )
        assert e_n2w is not None
        assert float(np.linalg.norm(np.asarray(s_n2w[8]))) == pytest.approx(0.0)
        assert float(np.linalg.norm(np.asarray(e_n2w[8]))) > 0.0

        s_s2n, e_s2n = _compile_prosody_trajectory_deltas(
            pack, {"stern": 1.0}, {}, target_dtype=mx.float32
        )
        assert e_s2n is not None
        assert float(np.linalg.norm(np.asarray(s_s2n[8]))) > 0.0
        assert float(np.linalg.norm(np.asarray(e_s2n[8]))) == pytest.approx(0.0)

        # 3. Legacy pack frames_per_text_token (3.2) clamps to DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN (2.2),
        #    while explicit tighter values (1.8) pass through, and _prosody_safe_max_tokens bounds decode steps.
        from heylook_llm.audio_runtime import (
            DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN,
            _prosody_safe_max_tokens,
            _tts_safe_max_tokens,
        )

        legacy_pack = _load_safetensors_prosody_pack(
            str(weights_path), {**pack_cfg, "frames_per_text_token": 3.2}, axes, source="sidecar"
        )
        assert legacy_pack["frames_per_text_token"] == pytest.approx(DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN)
        tight_pack = _load_safetensors_prosody_pack(
            str(weights_path), {**pack_cfg, "frames_per_text_token": 1.8}, axes, source="sidecar"
        )
        assert tight_pack["frames_per_text_token"] == pytest.approx(1.8)

        assert _prosody_safe_max_tokens(2048, 1) == 48
        assert _prosody_safe_max_tokens(2048, 4) == 56
        assert _prosody_safe_max_tokens(2048, 20) == 152
        assert _prosody_safe_max_tokens(20, 20) == 20

        # Unsteered / instruct CustomVoice & VoiceDesign runs also get a roomier text-scaled ceiling
        # instead of falling back to upstream's 2048-frame (~163 s) cap.
        assert _tts_safe_max_tokens(2048, 4, prosody_active=True) == 56
        assert _tts_safe_max_tokens(2048, 1, prosody_active=False) == 64
        assert _tts_safe_max_tokens(2048, 4, prosody_active=False) == 80
        assert _tts_safe_max_tokens(2048, 20, prosody_active=False) == 208
        assert _tts_safe_max_tokens(50, 20, prosody_active=False) == 50


class TestTranscriptionAcoustics:
    def test_stateless_wav_acoustics_across_silence_voiced_whisper_sweep_and_pauses(self):
        from heylook_llm.audio_acoustics import (
            analyze_wav_acoustics,
            finalize_acoustics_with_transcript,
        )

        sr = 16000
        dur = 1.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

        # 1. Pure silence -> pause_ratio=1.0, voiced_ratio=0.0, null F0 & spectral tilt.
        silent_wav = encode_wav_bytes(np.zeros_like(t), sr)
        ac_sil = analyze_wav_acoustics(silent_wav, transcript_text="")
        assert ac_sil is not None
        assert ac_sil["rms_db"] == -100.0
        assert ac_sil["peak_db"] == -100.0
        assert ac_sil["voiced_s"] == 0.0
        assert ac_sil["voiced_ratio"] == 0.0
        assert ac_sil["pause_ratio"] == 1.0
        assert ac_sil["f0_median_hz"] is None
        assert ac_sil["f0_iqr_st"] is None
        assert ac_sil["hf_lf_db"] is None
        assert ac_sil["words_per_sec"] == 0.0

        # 2. Steady 180 Hz voiced harmonic signal -> accurate F0, tight IQR, negative hf_lf_db.
        f0_true = 180.0
        voiced_sig = (
            0.45 * np.sin(2.0 * np.pi * f0_true * t)
            + 0.22 * np.sin(2.0 * np.pi * 2.0 * f0_true * t)
            + 0.10 * np.sin(2.0 * np.pi * 3.0 * f0_true * t)
        ).astype(np.float32)
        ac_v = analyze_wav_acoustics(encode_wav_bytes(voiced_sig, sr), transcript_text="hello world today")
        assert ac_v is not None
        assert ac_v["pause_ratio"] < 0.05
        assert ac_v["voiced_ratio"] > 0.90
        assert ac_v["voiced_s"] > 0.85
        assert ac_v["f0_median_hz"] == pytest.approx(f0_true, abs=2.5)
        assert ac_v["f0_iqr_st"] is not None and ac_v["f0_iqr_st"] < 0.25
        assert ac_v["hf_lf_db"] is not None and ac_v["hf_lf_db"] < -15.0
        assert ac_v["words_per_sec"] == pytest.approx(3.0, rel=0.15)

        # 3. Unvoiced high-frequency breathy whisper (band-limited 2.8..5.8 kHz noise):
        #    active speech (low pause_ratio), zero voicing (f0=None), positive hf_lf_db!
        rng = np.random.default_rng(42)
        noise = rng.standard_normal(t.size)
        spec = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(t.size, d=1.0 / sr)
        spec[(freqs < 2800.0) | (freqs > 5800.0)] = 0.0
        whisper_sig = np.fft.irfft(spec, n=t.size).astype(np.float32)
        whisper_sig = 0.25 * (whisper_sig / max(float(np.max(np.abs(whisper_sig))), 1e-6))
        ac_w = analyze_wav_acoustics(encode_wav_bytes(whisper_sig, sr), transcript_text="keep quiet")
        assert ac_w is not None
        assert ac_w["pause_ratio"] < 0.15
        assert ac_w["voiced_ratio"] < 0.10
        assert ac_w["f0_median_hz"] is None
        assert ac_w["f0_iqr_st"] is None
        assert ac_w["hf_lf_db"] is not None and ac_w["hf_lf_db"] > 10.0

        # 4. Expressive pitch sweep (140 Hz -> 260 Hz) -> non-trivial semitone IQR (> 3 st).
        phase = 2.0 * np.pi * (140.0 * t + 0.5 * (260.0 - 140.0) * (t * t) / dur)
        sweep_sig = (0.4 * np.sin(phase) + 0.15 * np.sin(2.0 * phase)).astype(np.float32)
        ac_sw = analyze_wav_acoustics(encode_wav_bytes(sweep_sig, sr))
        assert ac_sw is not None
        assert ac_sw["f0_median_hz"] is not None and 175.0 <= ac_sw["f0_median_hz"] <= 225.0
        assert ac_sw["f0_iqr_st"] is not None and ac_sw["f0_iqr_st"] > 3.0

        # 5. Utterance with 50% middle pause + 48 kHz upload decimation + finalize helper.
        sr_hi = 48000
        t_hi = np.linspace(0.0, 1.2, int(sr_hi * 1.2), endpoint=False, dtype=np.float32)
        paused = (0.4 * np.sin(2.0 * np.pi * 200.0 * t_hi)).astype(np.float32)
        paused[(t_hi >= 0.3) & (t_hi < 0.9)] = 0.0
        ac_p = analyze_wav_acoustics(encode_wav_bytes(paused, sr_hi))
        fin_p = finalize_acoustics_with_transcript(ac_p, transcript_text="wait right here", duration_s=1.2)
        assert fin_p is not None
        assert 0.35 <= fin_p["pause_ratio"] <= 0.65
        assert fin_p["f0_median_hz"] == pytest.approx(200.0, abs=3.0)
        assert fin_p["words_per_sec"] > 3.0


class TestAudioCapabilityTruthfulness:
    def _run_speech(self, engine: AudioWorkerEngine, **kwargs) -> tuple[int, dict]:
        s_client, s_worker = socket.socketpair()
        try:
            err_box: list[BaseException] = []

            def _worker():
                try:
                    engine.synthesize_to_socket(s_worker, **kwargs)
                except BaseException as exc:  # pragma: no cover
                    err_box.append(exc)

            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            s_client.settimeout(5.0)
            ftype, payload = recv_frame_sync(s_client)
            t.join(timeout=5.0)
            assert not err_box, err_box
            return ftype, json.loads(payload.decode("utf-8")) if payload else {}
        finally:
            s_client.close()
            s_worker.close()

    def test_unbound_overlay_and_failed_graft_return_503_not_200_or_422(self):
        from types import SimpleNamespace
        from heylook_llm.audio_worker import _derive_tts_runtime_caps

        class _StockCustomVoice:
            config = SimpleNamespace(tts_model_type="custom_voice")
            speaker_encoder = None

            def generate(self, **kwargs):
                yield SimpleNamespace(audio=np.zeros((240,), dtype=np.float32))

        class _OverlayNoGraftCustomVoice(_StockCustomVoice):
            _heylook_prosody_pack = None

            def _heylook_generate_custom_voice_cached(self, **kwargs):
                return False, iter([SimpleNamespace(audio=np.zeros((240,), dtype=np.float32))])

        # 1. Stock fallback (overlay did not bind): prosody must fail 503, never 200 silent drop.
        stock = _StockCustomVoice()
        assert _derive_tts_runtime_caps(stock) == {
            "overlay_bound": False,
            "supports_ref_audio": False,
            "supports_prosody": False,
            "prosody_axes": [],
        }
        eng = AudioWorkerEngine()
        eng._models["cv-stock"] = {
            "model": stock,
            "model_path": "/fake/cv",
            "kind": "tts",
            "sample_rate": 24000,
            "is_parakeet": False,
            "runtime_caps": _derive_tts_runtime_caps(stock),
        }
        ftype, data = self._run_speech(
            eng,
            request_id="req-prosody-stock",
            model_id="cv-stock",
            model_path="/fake/cv",
            text="hello",
            speaker="Vivian",
            ref_audio_path=None,
            ref_audio_bytes=None,
            ref_audio_suffix=".wav",
            ref_text=None,
            instruct=None,
            prosody={"warm": 0.6},
            stream=True,
        )
        assert ftype == FRAME_ERROR
        assert data["status"] == 503

        # 2. Overlay bound, but speaker_encoder graft failed: ref_audio returns 503, not 422.
        no_graft = _OverlayNoGraftCustomVoice()
        assert _derive_tts_runtime_caps(no_graft) == {
            "overlay_bound": True,
            "supports_ref_audio": False,
            "supports_prosody": False,
            "prosody_axes": [],
        }
        eng._models["cv-nograft"] = {
            "model": no_graft,
            "model_path": "/fake/cv2",
            "kind": "tts",
            "sample_rate": 24000,
            "is_parakeet": False,
            "runtime_caps": _derive_tts_runtime_caps(no_graft),
        }
        ftype, data = self._run_speech(
            eng,
            request_id="req-clone-nograft",
            model_id="cv-nograft",
            model_path="/fake/cv2",
            text="hello",
            speaker=None,
            ref_audio_path=None,
            ref_audio_bytes=_make_wav_bytes(0.1, 24000),
            ref_audio_suffix=".wav",
            ref_text=None,
            instruct=None,
            stream=True,
        )
        assert ftype == FRAME_ERROR
        assert data["status"] == 503

        # 3. Overlay bound, but prosody pack failed to load: prosody returns 503, not 422.
        ftype, data = self._run_speech(
            eng,
            request_id="req-prosody-nopack",
            model_id="cv-nograft",
            model_path="/fake/cv2",
            text="hello",
            speaker="Vivian",
            ref_audio_path=None,
            ref_audio_bytes=None,
            ref_audio_suffix=".wav",
            ref_text=None,
            instruct=None,
            prosody={"warm": 0.6},
            stream=True,
        )
        assert ftype == FRAME_ERROR
        assert data["status"] == 503

    def test_worker_uds_forwards_seed_and_preserves_prefix_cache(self):
        from types import SimpleNamespace

        calls: list[dict] = []

        class _SeedCustomVoiceStub:
            sample_rate = 24000
            supported_speakers = ["ryan"]
            config = SimpleNamespace(tts_model_type="custom_voice", tts_model_size="1b7")

            def __init__(self):
                self._seen: set[tuple] = set()

            def _heylook_generate_custom_voice_cached(self, **kwargs):
                calls.append(kwargs)
                key = (kwargs.get("speaker"), kwargs.get("language"), kwargs.get("instruct"))
                hit = key in self._seen
                self._seen.add(key)

                def _gen():
                    yield SimpleNamespace(audio=np.ones((1920,), dtype=np.float32) * 0.1)

                return hit, _gen()

            def generate(self, **kwargs):
                raise AssertionError("fallback generate should not be called")

        engine = AudioWorkerEngine()
        engine._models["cv-seed"] = {
            "model": _SeedCustomVoiceStub(),
            "model_path": "/virtual/cv-seed",
            "kind": "tts",
            "sample_rate": 24000,
        }

        with tempfile.TemporaryDirectory(prefix="heylook-cv-seed-") as td:
            sock_path = os.path.join(td, "w.sock")
            srv = _AudioUnixServer(sock_path, engine)
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t.start()
            try:
                def _call(req_id: str, seed_val):
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                        s.settimeout(5.0)
                        s.connect(sock_path)
                        send_json_sync(s, FRAME_JSON, {
                            "op": "speech",
                            "request_id": req_id,
                            "model_id": "cv-seed",
                            "model_path": "/virtual/cv-seed",
                            "text": "Hello seed.",
                            "speaker": "ryan",
                            "language": "English",
                            "response_format": "pcm",
                            "stream": True,
                            "streaming_interval": 0.16,
                            "seed": seed_val,
                        })
                        ft, pl = recv_frame_sync(s)
                        assert ft == FRAME_JSON
                        hdr = json.loads(pl)
                        while True:
                            ft, pl = recv_frame_sync(s)
                            if ft == FRAME_DONE:
                                return hdr, json.loads(pl)

                hdr1, _ = _call("req-seed-1", 42)
                hdr2, _ = _call("req-seed-2", 99)
                hdr3, _ = _call("req-seed-3", None)
                assert hdr1["voice_cache"] == "prefix_miss"
                assert hdr2["voice_cache"] == "prefix_hit"
                assert hdr3["voice_cache"] == "prefix_hit"
                assert [c["seed"] for c in calls] == [42, 99, None]
            finally:
                srv.shutdown()
                srv.server_close()

    def test_compiled_code_predictor_and_scoped_seed_stateless_on_mlx(self):
        try:
            import mlx.core as mx
            import mlx.nn as nn
            if not mx.metal.is_available():
                pytest.skip("Metal GPU not available")
        except Exception:
            pytest.skip("MLX Metal runtime not available")

        from types import SimpleNamespace
        from heylook_llm.audio_runtime import _build_compiled_code_predictor, scoped_mlx_seed
        from heylook_llm.providers.common.fast_sampling import RequestRNG

        # 1. scoped_mlx_seed reproduces draws for the same seed and restores global RNG exactly.
        mx.random.seed(98765)
        expected_global = mx.random.uniform(shape=(4,)).tolist()

        mx.random.seed(98765)
        with scoped_mlx_seed(123):
            draw_a = mx.random.uniform(shape=(4,)).tolist()
        with scoped_mlx_seed(123):
            draw_b = mx.random.uniform(shape=(4,)).tolist()
        with scoped_mlx_seed(456):
            draw_c = mx.random.uniform(shape=(4,)).tolist()
        global_after = mx.random.uniform(shape=(4,)).tolist()

        assert draw_a == draw_b
        assert draw_a != draw_c
        assert global_after == expected_global

        # 2. _build_compiled_code_predictor with rng_key is deterministic, stochastic across
        #    distinct keys, and never perturbs mx.random.state.
        hidden = 16
        vocab = 32
        num_groups = 4
        head_dim = 8

        class _TinyAttn:
            num_heads = 2
            num_kv_heads = 2
            head_dim = 8
            scale = head_dim ** -0.5

            def __init__(self):
                self.q_proj = nn.Linear(hidden, hidden, bias=False)
                self.k_proj = nn.Linear(hidden, hidden, bias=False)
                self.v_proj = nn.Linear(hidden, hidden, bias=False)
                self.o_proj = nn.Linear(hidden, hidden, bias=False)
                self.q_norm = nn.RMSNorm(head_dim)
                self.k_norm = nn.RMSNorm(head_dim)

        class _TinyLayer:
            def __init__(self):
                self.input_layernorm = nn.RMSNorm(hidden)
                self.post_attention_layernorm = nn.RMSNorm(hidden)
                self.self_attn = _TinyAttn()
                self.mlp = nn.Linear(hidden, hidden, bias=False)

        class _TinyRotary:
            def __call__(self, x, pos):
                cos = mx.ones((1, pos.shape[1], head_dim), dtype=x.dtype)
                sin = mx.zeros((1, pos.shape[1], head_dim), dtype=x.dtype)
                return cos, sin

        talker_emb = nn.Embedding(vocab, hidden)
        cp = SimpleNamespace(
            model=SimpleNamespace(
                layers=[_TinyLayer()],
                rotary_emb=_TinyRotary(),
                norm=nn.RMSNorm(hidden),
            ),
            codec_embedding=[nn.Embedding(vocab, hidden) for _ in range(num_groups - 1)],
            lm_head=[nn.Linear(hidden, vocab, bias=False) for _ in range(num_groups - 1)],
            small_to_mtp_projection=None,
        )
        tiny_model = SimpleNamespace(
            talker=SimpleNamespace(
                code_predictor=cp,
                get_input_embeddings=lambda: talker_emb,
            ),
            config=SimpleNamespace(talker_config=SimpleNamespace(num_code_groups=num_groups)),
        )
        runner = _build_compiled_code_predictor(tiny_model)
        assert runner is not None

        code_hidden = mx.zeros((1, 1, hidden), dtype=mx.float32)
        next_tok = mx.array([[3]], dtype=mx.int32)

        mx.random.seed(24680)
        expected_after_cp = mx.random.uniform(shape=(4,)).tolist()

        mx.random.seed(24680)
        k_a1 = RequestRNG(77, domain="tts-code").next_key()
        k_a2 = RequestRNG(77, domain="tts-code").next_key()
        codes_a1, emb_a1 = runner(code_hidden, next_tok, temperature=1.0, top_k=0, top_p=1.0, rng_key=k_a1)
        codes_a2, emb_a2 = runner(code_hidden, next_tok, temperature=1.0, top_k=0, top_p=1.0, rng_key=k_a2)
        mx.eval(codes_a1, emb_a1, codes_a2, emb_a2)
        assert codes_a1.tolist() == codes_a2.tolist()
        assert mx.max(mx.abs(emb_a1 - emb_a2)).item() == 0.0

        # Distinct seeds must yield different draws (not stuck greedy) without touching global RNG.
        distinct_draws = {tuple(codes_a1[0].tolist())}
        for s in range(1, 12):
            ks = RequestRNG(s, domain="tts-code").next_key()
            cs, _ = runner(code_hidden, next_tok, temperature=1.0, top_k=0, top_p=1.0, rng_key=ks)
            mx.eval(cs)
            distinct_draws.add(tuple(cs[0].tolist()))
        assert len(distinct_draws) > 1
        assert mx.random.uniform(shape=(4,)).tolist() == expected_after_cp

    def test_bind_qwen3_tts_custom_voice_seed_reproducible_and_stateless_on_mlx(self):
        try:
            import mlx.core as mx
            import mlx.nn as nn
            if not mx.metal.is_available():
                pytest.skip("Metal GPU not available")
        except Exception:
            pytest.skip("MLX Metal runtime not available")

        from types import SimpleNamespace
        from heylook_llm.audio_runtime import bind_qwen3_tts_runtime

        hidden = 16
        vocab = 32
        num_groups = 4
        head_dim = 8
        eos_id = 30

        class _TinyCache:
            def __init__(self):
                self.keys = None
                self.values = None
                self.offset = 0

        class _TinyAttn:
            num_heads = 2
            num_kv_heads = 2
            head_dim = 8
            scale = head_dim ** -0.5

            def __init__(self):
                self.q_proj = nn.Linear(hidden, hidden, bias=False)
                self.k_proj = nn.Linear(hidden, hidden, bias=False)
                self.v_proj = nn.Linear(hidden, hidden, bias=False)
                self.o_proj = nn.Linear(hidden, hidden, bias=False)
                self.q_norm = nn.RMSNorm(head_dim)
                self.k_norm = nn.RMSNorm(head_dim)

        class _TinyLayer:
            def __init__(self):
                self.input_layernorm = nn.RMSNorm(hidden)
                self.post_attention_layernorm = nn.RMSNorm(hidden)
                self.self_attn = _TinyAttn()
                self.mlp = nn.Linear(hidden, hidden, bias=False)

        class _TinyRotary:
            def __call__(self, x, pos):
                return (
                    mx.ones((1, pos.shape[1], head_dim), dtype=x.dtype),
                    mx.zeros((1, pos.shape[1], head_dim), dtype=x.dtype),
                )

        class _TinyTalker:
            def __init__(self):
                self._codec_emb = nn.Embedding(vocab, hidden)
                self._text_emb = nn.Embedding(64, hidden)
                self.text_projection = lambda x: x
                self._step = 0
                self.model = SimpleNamespace(layers=[])
                self.code_predictor = SimpleNamespace(
                    model=SimpleNamespace(
                        layers=[_TinyLayer()],
                        rotary_emb=_TinyRotary(),
                        norm=nn.RMSNorm(hidden),
                    ),
                    codec_embedding=[nn.Embedding(vocab, hidden) for _ in range(num_groups - 1)],
                    lm_head=[nn.Linear(hidden, vocab, bias=False) for _ in range(num_groups - 1)],
                    small_to_mtp_projection=None,
                )

            def get_input_embeddings(self):
                return self._codec_emb

            def get_text_embeddings(self):
                return self._text_emb

            def make_cache(self):
                return [_TinyCache()]

            def __call__(self, embeds, mask=None, cache=None):
                b, s, _ = embeds.shape
                if cache is not None:
                    c = cache[0]
                    if c.keys is None:
                        c.keys = mx.zeros((1, 1, s, 4), dtype=mx.float32)
                        c.values = mx.zeros((1, 1, s, 4), dtype=mx.float32)
                    else:
                        c.keys = mx.concatenate([c.keys, mx.zeros((1, 1, s, 4), dtype=mx.float32)], axis=2)
                        c.values = mx.concatenate([c.values, mx.zeros((1, 1, s, 4), dtype=mx.float32)], axis=2)
                    c.offset += s
                    step_num = c.offset
                else:
                    step_num = 0
                # Flat logits over 0..29, force EOS once decode reaches 4 steps so every run finishes.
                logits = mx.zeros((b, s, vocab), dtype=mx.float32)
                if step_num >= 20:
                    logits = mx.full((b, s, vocab), -1e9, dtype=mx.float32)
                    logits = mx.put_along_axis(
                        logits, mx.array([[[eos_id]]], dtype=mx.int32), mx.array([[[10.0]]], dtype=mx.float32), axis=-1
                    )
                else:
                    logits = mx.put_along_axis(
                        logits, mx.array([[[eos_id]]], dtype=mx.int32), mx.array([[[-1e9]]], dtype=mx.float32), axis=-1
                    )
                return logits, embeds

        class _TinyDecoder:
            def reset_streaming_state(self):
                pass

            def streaming_step(self, codes_bqt):
                # Deterministic linear projection of codec codes into waveform samples.
                return codes_bqt.astype(mx.float32).reshape(1, 1, -1) / float(vocab)

        class _TinyQwen3TTS:
            sample_rate = 24000
            supported_speakers = ["ryan"]
            speaker_encoder = None

            def __init__(self):
                self.talker = _TinyTalker()
                self.speech_tokenizer = SimpleNamespace(decoder=_TinyDecoder())
                self.tokenizer = SimpleNamespace(
                    encode=lambda s: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
                )
                self.config = SimpleNamespace(
                    tts_model_type="custom_voice",
                    tts_model_size="1b7",
                    tts_bos_token_id=1,
                    tts_eos_token_id=2,
                    tts_pad_token_id=3,
                    talker_config=SimpleNamespace(
                        num_code_groups=num_groups,
                        vocab_size=vocab,
                        codec_eos_token_id=eos_id,
                        codec_pad_id=0,
                        codec_bos_id=1,
                        codec_nothink_id=2,
                        codec_think_id=3,
                        codec_think_bos_id=4,
                        codec_think_eos_id=5,
                        spk_id={"ryan": [6]},
                        codec_language_id={},
                        spk_is_dialect={},
                    ),
                )

            def _decode_chunk(self, codes_all):
                return codes_all.astype(mx.float32).reshape(-1) / float(vocab)

            def _generate_icl(self, *a, **kw):
                raise NotImplementedError

            def _prepare_icl_generation_inputs(self, *a, **kw):
                raise NotImplementedError

            def _resolve_generation_options(self, temperature, max_tokens, top_k, top_p, repetition_penalty):
                return {
                    "temperature": 1.0 if temperature is None else float(temperature),
                    "max_tokens": 16 if max_tokens is None else int(max_tokens),
                    "top_k": 0 if top_k is None else int(top_k),
                    "top_p": 1.0 if top_p is None else float(top_p),
                    "repetition_penalty": 1.0 if repetition_penalty is None else float(repetition_penalty),
                }

            def _sample_token(self, *a, **kw):
                raise NotImplementedError

            def extract_speaker_embedding(self, *a, **kw):
                raise NotImplementedError

            def generate(self, *a, **kw):
                raise NotImplementedError

        m = _TinyQwen3TTS()
        bind_info = bind_qwen3_tts_runtime(m)
        assert bind_info["applied"] is True
        assert bind_info["compiled_code_predictor"] is True

        def _collect(seed_val):
            hit, gen = m._heylook_generate_custom_voice_cached(
                text="Hello world.",
                speaker="ryan",
                language="auto",
                temperature=1.0,
                top_p=1.0,
                repetition_penalty=1.0,
                seed=seed_val,
                stream=False,
            )
            chunks = [np.asarray(res.audio, dtype=np.float32) for res in gen]
            return hit, np.concatenate(chunks)

        mx.random.seed(13579)
        expected_global = mx.random.uniform(shape=(4,)).tolist()

        mx.random.seed(13579)
        hit1, wav_a1 = _collect(42)
        hit2, wav_a2 = _collect(42)
        hit3, wav_b = _collect(99)
        global_after = mx.random.uniform(shape=(4,)).tolist()

        assert hit1 is False
        assert hit2 is True
        assert hit3 is True
        assert wav_a1.size > 0
        assert np.array_equal(wav_a1, wav_a2)
        assert not np.array_equal(wav_a1, wav_b)
        assert global_after == expected_global

        # Greedy code predictor (subtalker_temperature=0.0) stays deterministic even
        # when Talker runs stochastically, and respects top_k + subtalker_top_k/p.
        hit_g1, wav_g1 = m._heylook_generate_custom_voice_cached(
            text="Hello world.",
            speaker="ryan",
            language="auto",
            temperature=1.0,
            top_k=20,
            top_p=1.0,
            subtalker_temperature=0.0,
            subtalker_top_k=0,
            subtalker_top_p=1.0,
            repetition_penalty=1.0,
            seed=42,
            stream=False,
        )
        arr_g1 = np.concatenate([np.asarray(res.audio, dtype=np.float32) for res in wav_g1])
        hit_g2, wav_g2 = m._heylook_generate_custom_voice_cached(
            text="Hello world.",
            speaker="ryan",
            language="auto",
            temperature=1.0,
            top_k=20,
            top_p=1.0,
            subtalker_temperature=0.0,
            subtalker_top_k=0,
            subtalker_top_p=1.0,
            repetition_penalty=1.0,
            seed=42,
            stream=False,
        )
        arr_g2 = np.concatenate([np.asarray(res.audio, dtype=np.float32) for res in wav_g2])
        assert hit_g1 is True and hit_g2 is True
        assert np.array_equal(arr_g1, arr_g2)
        assert not np.array_equal(arr_g1, wav_a1)

    def test_resolve_subtalker_sampling_precedence(self):
        from heylook_llm.audio_runtime import _resolve_subtalker_sampling

        gen_cfg = {
            "subtalker_temperature": 0.85,
            "subtalker_top_k": 40,
            "subtalker_top_p": 0.92,
        }
        # 1. Neither Talker nor subtalker requested -> checkpoint subtalker_* wins
        assert _resolve_subtalker_sampling(
            gen_cfg,
            temperature=None,
            top_k=None,
            top_p=None,
            subtalker_temperature=None,
            subtalker_top_k=None,
            subtalker_top_p=None,
            eff_temp=0.9,
            eff_top_k=50,
            eff_top_p=1.0,
        ) == (0.85, 40, 0.92)

        # 2. Explicit Talker knob without subtalker override -> inherits Talker knob
        assert _resolve_subtalker_sampling(
            gen_cfg,
            temperature=0.6,
            top_k=25,
            top_p=0.8,
            subtalker_temperature=None,
            subtalker_top_k=None,
            subtalker_top_p=None,
            eff_temp=0.6,
            eff_top_k=25,
            eff_top_p=0.8,
        ) == (0.6, 25, 0.8)

        # 3. Explicit subtalker override (including 0.0 greedy / 0 top_k) always wins
        assert _resolve_subtalker_sampling(
            gen_cfg,
            temperature=0.9,
            top_k=50,
            top_p=1.0,
            subtalker_temperature=0.0,
            subtalker_top_k=0,
            subtalker_top_p=0.75,
            eff_temp=0.9,
            eff_top_k=50,
            eff_top_p=1.0,
        ) == (0.0, 0, 0.75)

        # 4. No checkpoint subtalker_* -> falls back to resolved Talker values
        assert _resolve_subtalker_sampling(
            None,
            temperature=None,
            top_k=None,
            top_p=None,
            subtalker_temperature=None,
            subtalker_top_k=None,
            subtalker_top_p=None,
            eff_temp=0.9,
            eff_top_k=50,
            eff_top_p=1.0,
        ) == (0.9, 50, 1.0)


class TestSpeakerEmbedConditioning:
    """Pure-NumPy pre-ECAPA-TDNN conditioning and multi-segment averaging."""

    def test_condition_trims_edge_silence_removes_dc_and_normalizes_rms(self):
        from heylook_llm.audio_runtime import _condition_speaker_embed_audio

        sr = 24000
        lead = np.zeros(int(1.2 * sr), dtype=np.float32)
        t = np.linspace(0.0, 2.0, int(2.0 * sr), endpoint=False, dtype=np.float32)
        # Quiet -34 dBFS speech with realistic mic DC bias across the clip
        speech = (0.02 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        trail = np.zeros(int(1.2 * sr), dtype=np.float32)
        raw = (np.concatenate([lead, speech, trail]) + 0.05).astype(np.float32)

        out = _condition_speaker_embed_audio(raw, sr)
        # Edge silence trimmed (4.4 s raw -> ~2.2 s with 100 ms pads)
        assert int(1.9 * sr) <= out.size <= int(2.4 * sr)
        # DC offset removed
        assert abs(float(np.mean(out))) < 0.01
        # Quiet speech boosted toward -18 dBFS (~0.125) without clipping
        rms = float(np.sqrt(np.mean(out * out)))
        assert 0.09 <= rms <= 0.14
        assert float(np.max(np.abs(out))) <= 0.891

    def test_condition_respects_peak_ceiling_and_leaves_silence_untouched(self):
        from heylook_llm.audio_runtime import _condition_speaker_embed_audio

        sr = 24000
        # Hot speech with peak 0.99 -> attenuated to stay <= 0.89
        t = np.linspace(0.0, 2.0, int(2.0 * sr), endpoint=False, dtype=np.float32)
        hot = (0.99 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
        out_hot = _condition_speaker_embed_audio(hot, sr)
        assert float(np.max(np.abs(out_hot))) <= 0.891
        assert 0.11 <= float(np.sqrt(np.mean(out_hot * out_hot))) <= 0.14

        # Pure near-silence must not be amplified into loud hiss
        quiet_noise = np.full(int(2.0 * sr), 1e-5, dtype=np.float32)
        out_quiet = _condition_speaker_embed_audio(quiet_noise, sr)
        assert float(np.max(np.abs(out_quiet))) < 1e-3

        # Short (<1.0 s) clip is normalized without collapsing length
        short_t = np.linspace(0.0, 0.5, int(0.5 * sr), endpoint=False, dtype=np.float32)
        short = (0.04 * np.sin(2.0 * np.pi * 240.0 * short_t)).astype(np.float32)
        out_short = _condition_speaker_embed_audio(short, sr)
        assert out_short.size == short.size
        assert 0.10 <= float(np.sqrt(np.mean(out_short * out_short))) <= 0.14

    def test_split_segments_single_pass_short_and_overlapping_long(self):
        from heylook_llm.audio_runtime import _split_speaker_embed_segments

        sr = 24000
        # <= 8 s -> single full-clip pass
        t6 = np.linspace(0.0, 6.0, int(6.0 * sr), endpoint=False, dtype=np.float32)
        clip6 = (0.15 * np.sin(2.0 * np.pi * 220.0 * t6)).astype(np.float32)
        segs6 = _split_speaker_embed_segments(clip6, sr)
        assert len(segs6) == 1
        assert segs6[0].size == clip6.size

        # 14 s continuous -> multiple overlapping 6 s segments
        t14 = np.linspace(0.0, 14.0, int(14.0 * sr), endpoint=False, dtype=np.float32)
        clip14 = (0.15 * np.sin(2.0 * np.pi * 220.0 * t14)).astype(np.float32)
        segs14 = _split_speaker_embed_segments(clip14, sr)
        assert 2 <= len(segs14) <= 6
        assert all(s.size == int(6.0 * sr) for s in segs14)

        # 40 s continuous -> capped at max_segments=6
        t40 = np.linspace(0.0, 40.0, int(40.0 * sr), endpoint=False, dtype=np.float32)
        clip40 = (0.15 * np.sin(2.0 * np.pi * 220.0 * t40)).astype(np.float32)
        segs40 = _split_speaker_embed_segments(clip40, sr)
        assert len(segs40) == 6

        # Clip with a long silent middle drops mostly-silent windows
        t4 = np.linspace(0.0, 4.0, int(4.0 * sr), endpoint=False, dtype=np.float32)
        voice = (0.15 * np.sin(2.0 * np.pi * 220.0 * t4)).astype(np.float32)
        silence = np.zeros(int(12.0 * sr), dtype=np.float32)
        sparse = np.concatenate([voice, silence, voice])
        segs_sparse = _split_speaker_embed_segments(sparse, sr)
        assert 1 <= len(segs_sparse) < 4

    def test_custom_voice_speaker_embed_conditions_and_averages_long_clip(self, monkeypatch):
        mx = pytest.importorskip("mlx.core")
        if not mx.metal.is_available():
            pytest.skip("Metal GPU required")
        import mlx.nn as nn
        from types import SimpleNamespace
        from heylook_llm.audio_runtime import bind_qwen3_tts_runtime

        sr = 24000
        seen_segments: list[np.ndarray] = []

        class _StubModel:
            sample_rate = sr
            supported_speakers = ["ryan"]
            speaker_encoder = object()

            def __init__(self):
                emb = nn.Embedding(16, 4)
                emb.weight = mx.full((16, 4), 2.0, dtype=mx.float32)  # row norm = 4.0
                self.talker = SimpleNamespace(
                    get_input_embeddings=lambda: emb,
                    get_text_embeddings=lambda: emb,
                    text_projection=lambda x: x,
                    make_cache=lambda: [],
                    model=SimpleNamespace(layers=[]),
                    code_predictor=None,
                )
                self.speech_tokenizer = SimpleNamespace(decoder=SimpleNamespace())
                self.tokenizer = SimpleNamespace(encode=lambda s: [1, 2, 3, 4])
                self.config = SimpleNamespace(
                    tts_model_type="custom_voice",
                    tts_model_size="1b7",
                    tts_bos_token_id=1,
                    tts_eos_token_id=2,
                    tts_pad_token_id=3,
                    talker_config=SimpleNamespace(
                        num_code_groups=16,
                        vocab_size=16,
                        codec_eos_token_id=15,
                        codec_pad_id=0,
                        codec_bos_id=1,
                        codec_nothink_id=2,
                        codec_think_id=3,
                        codec_think_bos_id=4,
                        codec_think_eos_id=5,
                        spk_id={"ryan": [6]},
                        codec_language_id={},
                        spk_is_dialect={},
                    ),
                )

            def _decode_chunk(self, *a, **kw):
                raise NotImplementedError

            def _generate_icl(self, *a, **kw):
                raise NotImplementedError

            def _prepare_icl_generation_inputs(self, *a, **kw):
                raise NotImplementedError

            def _resolve_generation_options(self, *a, **kw):
                return {}

            def _sample_token(self, *a, **kw):
                raise NotImplementedError

            def extract_speaker_embedding(self, audio_mx):
                arr = np.asarray(audio_mx, dtype=np.float32)
                seen_segments.append(arr)
                # Return distinct unit-ish vectors per segment so averaging is observable
                idx = len(seen_segments)
                vec = np.array([1.0, float(idx), 0.0, 0.0], dtype=np.float32)
                return mx.array(vec[None, :], dtype=mx.float32)

            def generate(self, *a, **kw):
                raise NotImplementedError

        # Patch mlx_audio.utils.load_audio so we pass numpy arrays directly
        import mlx_audio.utils as mlx_audio_utils

        monkeypatch.setattr(mlx_audio_utils, "load_audio", lambda src, sample_rate=sr: mx.array(src, dtype=mx.float32))

        m = _StubModel()
        info = bind_qwen3_tts_runtime(m)
        assert info["applied"] is True
        assert info["speaker_embed_cache"] is True
        assert info["target_speaker_norm"] == 4.0

        # Quiet 14 s clip with 1.5 s leading/trailing silence -> trimmed to ~14.2 s,
        # normalized toward -18 dBFS, and split into multiple 6 s segments.
        t14 = np.linspace(0.0, 14.0, int(14.0 * sr), endpoint=False, dtype=np.float32)
        padded_long = np.concatenate([
            np.zeros(int(1.5 * sr), dtype=np.float32),
            (0.02 * np.sin(2.0 * np.pi * 220.0 * t14)).astype(np.float32),
            np.zeros(int(1.5 * sr), dtype=np.float32),
        ])

        # Exercise _get_or_prepare_custom_voice_speaker_embed via the bound closure
        spk_fn = m._heylook_generate_custom_voice_cached.__closure__
        # Call the helper directly from the closure cell
        prep_fn = next(
            c.cell_contents
            for c in spk_fn
            if callable(c.cell_contents)
            and getattr(c.cell_contents, "__name__", "") == "_get_or_prepare_custom_voice_speaker_embed"
        )
        spk_emb, token, _meta, hit = prep_fn(
            ref_audio_src=padded_long,
            speaker_cache_key=("bytes", "long_test"),
        )
        assert hit is False
        assert token.startswith("clone:")
        assert len(seen_segments) >= 2
        # Every segment passed to ECAPA-TDNN was conditioned toward -18 dBFS
        for seg in seen_segments:
            rms = float(np.sqrt(np.mean(seg * seg)))
            assert 0.09 <= rms <= 0.14
        # Final embedding is rescaled onto the A1a speaker shell (norm = 4.0)
        final_norm = float(mx.linalg.norm(spk_emb.astype(mx.float32)).item())
        assert abs(final_norm - 4.0) < 1e-3

    def test_base_icl_conditions_speaker_embed_while_leaving_ref_codes_untouched(self, monkeypatch):
        mx = pytest.importorskip("mlx.core")
        if not mx.metal.is_available():
            pytest.skip("Metal GPU required")
        import mlx.nn as nn
        from types import SimpleNamespace
        from heylook_llm.audio_runtime import bind_qwen3_tts_runtime

        sr = 24000
        seen_spk_segments: list[np.ndarray] = []
        seen_encode_inputs: list[np.ndarray] = []

        class _StubBaseModel:
            sample_rate = sr
            supported_speakers = []
            speaker_encoder = object()

            def __init__(self):
                emb = nn.Embedding(16, 4)
                self.talker = SimpleNamespace(
                    get_input_embeddings=lambda: emb,
                    get_text_embeddings=lambda: emb,
                    text_projection=lambda x: x,
                    make_cache=lambda: [],
                    model=SimpleNamespace(layers=[]),
                    code_predictor=SimpleNamespace(
                        codec_embedding=[emb for _ in range(15)],
                        model=None,
                    ),
                )
                self.speech_tokenizer = SimpleNamespace(
                    encode=self._encode,
                    decoder=SimpleNamespace(reset_streaming_state=lambda: None),
                )
                self.tokenizer = SimpleNamespace(encode=lambda s: [1, 2, 3, 4, 5, 6, 7])
                self.config = SimpleNamespace(
                    tts_model_type="base",
                    tts_model_size="1b7",
                    tts_bos_token_id=1,
                    tts_eos_token_id=2,
                    tts_pad_token_id=3,
                    talker_config=SimpleNamespace(
                        num_code_groups=16,
                        vocab_size=16,
                        codec_eos_token_id=15,
                        codec_pad_id=0,
                        codec_bos_id=1,
                        codec_nothink_id=2,
                        codec_think_id=3,
                        codec_think_bos_id=4,
                        codec_think_eos_id=5,
                        spk_id={},
                        codec_language_id={},
                        spk_is_dialect={},
                    ),
                )

            def _encode(self, ref_in):
                seen_encode_inputs.append(np.asarray(ref_in, dtype=np.float32))
                return mx.zeros((1, 16, 4), dtype=mx.int32)

            def _decode_chunk(self, *a, **kw):
                raise NotImplementedError

            def _generate_icl(self, *a, **kw):
                raise NotImplementedError

            def _prepare_icl_generation_inputs(self, *a, **kw):
                raise NotImplementedError

            def _resolve_generation_options(self, *a, **kw):
                return {}

            def _sample_token(self, *a, **kw):
                raise NotImplementedError

            def extract_speaker_embedding(self, audio_mx):
                arr = np.asarray(audio_mx, dtype=np.float32)
                seen_spk_segments.append(arr)
                idx = len(seen_spk_segments)
                vec = np.array([3.0, float(idx), 0.0, 0.0], dtype=np.float32)
                return mx.array(vec[None, :], dtype=mx.float32)

            def generate(self, *a, **kw):
                raise NotImplementedError

        import mlx_audio.utils as mlx_audio_utils

        monkeypatch.setattr(mlx_audio_utils, "load_audio", lambda src, sample_rate=sr: mx.array(src, dtype=mx.float32))

        m = _StubBaseModel()
        info = bind_qwen3_tts_runtime(m)
        assert info["applied"] is True
        assert info["target_speaker_norm"] is None

        # Quiet 12 s clip with 1.5 s edge silence
        t12 = np.linspace(0.0, 12.0, int(12.0 * sr), endpoint=False, dtype=np.float32)
        raw_padded = np.concatenate([
            np.zeros(int(1.5 * sr), dtype=np.float32),
            (0.02 * np.sin(2.0 * np.pi * 220.0 * t12)).astype(np.float32),
            np.zeros(int(1.5 * sr), dtype=np.float32),
        ])

        prep_icl = next(
            c.cell_contents
            for c in m._heylook_generate_icl_cached.__closure__
            if callable(c.cell_contents)
            and getattr(c.cell_contents, "__name__", "") == "_get_or_prepare_icl_voice"
        )
        entry, hit = prep_icl(("bytes", "base_long"), raw_padded, "Hello world.", 0)
        assert hit is False
        # speech_tokenizer.encode received the EXACT untouched waveform
        assert len(seen_encode_inputs) == 1
        assert np.array_equal(seen_encode_inputs[0].reshape(-1), raw_padded)
        # ECAPA-TDNN received trimmed, RMS-normalized, multi-segment slices
        assert len(seen_spk_segments) >= 2
        for seg in seen_spk_segments:
            rms = float(np.sqrt(np.mean(seg * seg)))
            assert 0.09 <= rms <= 0.14
        # Natural ECAPA norm preserved (not collapsed to unit length) and raw waveform not pinned
        spk_norm = float(mx.linalg.norm(entry["speaker_embed"].astype(mx.float32)).item())
        assert spk_norm > 3.0
        assert "ref_audio" not in entry


class TestAudioCoreAIHardening:
    def test_coreai_start_counted_honors_early_cancel(self, monkeypatch):
        from heylook_llm.audio_router import AudioWorkerError
        from heylook_llm.coreai_router import CoreAIRouter

        router = CoreAIRouter()
        monkeypatch.setattr(router, "_ensure_worker_started", lambda mid, mpath: "http://127.0.0.1:1")
        router.cancel_request_sync("req-early-1")

        with pytest.raises(AudioWorkerError) as exc_info:
            router._start_counted("ane-model", "/tmp/ane", "req-early-1")
        assert exc_info.value.status_code == 499
        assert router._requests_active == {}
        assert "req-early-1" not in router._cancelled_requests

    def test_invalidate_voice_serializes_with_infer_lock(self):
        from types import SimpleNamespace
        from heylook_llm.audio_worker import AudioWorkerEngine

        engine = AudioWorkerEngine()
        observed_locked = []

        class _CheckingCache:
            def invalidate_path(self, _path):
                observed_locked.append(engine._infer_lock.locked())
                return 1

        fake_model = SimpleNamespace(_heylook_voice_cache=_CheckingCache())
        engine._models["tts-1"] = {"model": fake_model}
        removed = engine.invalidate_voice("tts-1", "/tmp/v.wav")
        assert removed == 1
        assert observed_locked == [True]

    def test_finalize_acoustics_silent_clip_matches_analyze_wav_acoustics(self):
        from heylook_llm.audio_acoustics import analyze_wav_acoustics, finalize_acoustics_with_transcript
        from heylook_llm.audio_worker import encode_wav_bytes

        silent_wav = encode_wav_bytes(np.zeros(16000 * 5, dtype=np.float32), 16000)
        direct = analyze_wav_acoustics(silent_wav, transcript_text="hello")
        base = analyze_wav_acoustics(silent_wav)
        finalized = finalize_acoustics_with_transcript(base, transcript_text="hello", duration_s=5.0)
        assert direct is not None and finalized is not None
        assert finalized["words_per_sec"] == direct["words_per_sec"] == 0.2
