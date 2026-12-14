"""Unit and route tests for non-evicting CoreAI ANE EmbeddingGemma 2 discovery and routing."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from heylook_llm.audio_router import AudioWorkerError
from heylook_llm.capabilities import derived_model_facts
from heylook_llm.config import ModelConfig
from heylook_llm.coreai_router import (
    COREAI_WORKER_MAX_LOADED_MODELS,
    CoreAIRouter,
    _write_worker_toml,
    collect_coreai_models_from_config,
)
from heylook_llm.embedding_models import (
    ANE_GEMMA2_CONTEXT,
    GEMMA2_CONTEXT,
    embedding_info,
    is_coreai_embedding,
    is_coreai_embedding_dir,
)
from heylook_llm.embeddings_api import embeddings_router
from heylook_llm.model_importer import ModelImporter
from heylook_llm.model_ops_api import load_and_warm, model_ops_router, models_router
from heylook_llm.providers import contract
from heylook_llm.ram_fit import size_config_gb
from heylook_llm.requests_api import requests_router


def _make_fake_ane_embedding_bundle(
    root: Path,
    name: str = "embeddinggemma-2-ane",
    *,
    with_vision: bool = True,
    with_audio: bool = True,
    with_safetensors: bool = False,
) -> Path:
    bundle = root / name
    coreml = bundle / "coreml"
    coreml.mkdir(parents=True, exist_ok=True)
    (bundle / "config.json").write_text(
        json.dumps({
            "model_type": "embedding_gemma2",
            "text_config": {"hidden_size": 512, "num_hidden_layers": 24},
            "vision_config": {"default_output_length": 280},
            "audio_config": {"hidden_size": 512},
        }),
        encoding="utf-8",
    )
    (bundle / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {"<bos>": 2, "<eos>": 1, "hi": 4}}}),
        encoding="utf-8",
    )
    (bundle / "config_sentence_transformers.json").write_text(
        json.dumps({
            "prompts": {
                "Retrieval-query": "task: search result | query: ",
                "Classification": "task: classification | query: ",
            }
        }),
        encoding="utf-8",
    )
    (bundle / "processor_config.json").write_text(
        json.dumps({
            "video_processor": {"fps": 1.0, "max_frames": 32, "max_soft_tokens": 140}
        }),
        encoding="utf-8",
    )
    (bundle / "1_Pooling").mkdir(exist_ok=True)
    (bundle / "1_Pooling" / "config.json").write_text(
        json.dumps({"word_embedding_dimension": 768, "pooling_mode_mean_tokens": True}),
        encoding="utf-8",
    )
    text_dir = coreml / "EmbeddingGemma2TextANE.mlmodelc"
    text_dir.mkdir(exist_ok=True)
    (text_dir / "coremldata.bin").write_bytes(b"\x01" * 1024)
    (coreml / "embed_tokens_fp16.bin").write_bytes(b"\x02" * 2048)

    if with_vision:
        vis_dir = coreml / "EmbeddingGemma2VisionANE.mlmodelc"
        vis_dir.mkdir(exist_ok=True)
        (vis_dir / "coremldata.bin").write_bytes(b"\x03" * 1024)
    if with_audio:
        aud_dir = coreml / "EmbeddingGemma2AudioANE.mlmodelc"
        aud_dir.mkdir(exist_ok=True)
        (aud_dir / "coremldata.bin").write_bytes(b"\x04" * 1024)
    if with_safetensors:
        (bundle / "model.safetensors").write_bytes(b"\x00" * 4096)
    return bundle


def _make_fake_coreai_stt(root: Path, name: str = "cohere-transcribe-2.0-nano_q8_ane") -> Path:
    bundle = root / name
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "metadata.json").write_text(
        json.dumps({
            "metadata_version": "0.2",
            "kind": "speech_recognizer",
            "name": name,
            "config": {"architecture": "cohere_asr_v2"},
        }),
        encoding="utf-8",
    )
    enc = bundle / "cohere_encoder.mlmodelc"
    enc.mkdir()
    (enc / "coremldata.bin").write_bytes(b"\x01" * 512)
    return bundle


def test_embedding_info_distinguishes_standalone_ane_vs_mlx_checkpoint(tmp_path: Path):
    ane_dir = _make_fake_ane_embedding_bundle(tmp_path, "embeddinggemma-2-ane")
    mlx_dir = _make_fake_ane_embedding_bundle(
        tmp_path, "embeddinggemma-2-MLX-BF16", with_safetensors=True
    )

    assert is_coreai_embedding_dir(ane_dir) is True
    assert is_coreai_embedding_dir(mlx_dir) is False

    # 10-shape VisionANE metadata (including 16:9 / 9:16 buckets) maps cleanly to [140, 280]
    (ane_dir / "coreml" / "EmbeddingGemma2VisionANE.mlmodelc" / "metadata.json").write_text(
        json.dumps([{
            "inputSchema": [{
                "name": "pixels",
                "enumeratedShapes": json.dumps([
                    [1, 3, 384, 720], [1, 3, 480, 672], [1, 3, 528, 528], [1, 3, 672, 480], [1, 3, 720, 384],
                    [1, 3, 576, 1056], [1, 3, 672, 960], [1, 3, 768, 768], [1, 3, 960, 672], [1, 3, 1056, 576],
                ]),
            }]
        }]),
        encoding="utf-8",
    )

    ane_info = embedding_info("mlx", {"model_path": str(ane_dir)})
    assert ane_info is not None
    assert is_coreai_embedding(ane_info) is True
    assert ane_info["compute"] == "ane"
    assert ane_info["max_input_tokens"] == ANE_GEMMA2_CONTEXT
    assert ane_info["modalities"] == ["text", "image", "video", "audio"]
    assert ane_info["video_windows"]["max_seconds"] == 6.0
    assert ane_info["video_windows"]["supports_stride"] is True
    assert ane_info["video_windows"]["max_windows"] == 256
    assert "Retrieval-query" in ane_info["prompts"]
    assert "Classification" in ane_info["prompts"]

    # MLX dir carrying coreml/ sidecars alongside model.safetensors stays MLX GPU.
    mlx_info = embedding_info("mlx", {"model_path": str(mlx_dir)})
    assert mlx_info is not None
    assert is_coreai_embedding(mlx_info) is False
    assert "compute" not in mlx_info
    assert mlx_info["max_input_tokens"] == GEMMA2_CONTEXT
    assert mlx_info["video_windows"]["max_seconds"] == 32.0
    assert mlx_info["video_windows"]["supports_stride"] is True
    assert mlx_info["video_windows"]["max_windows"] == 256

    # Fixed-shape [1, 512, 513] metadata.json derives max_input_tokens=512 and 3.0s windows.
    (ane_dir / "coreml" / "EmbeddingGemma2TextANE.mlmodelc" / "metadata.json").write_text(
        json.dumps([{"inputSchema": [{"name": "packed_input", "shape": "[1, 512, 513]"}]}]),
        encoding="utf-8",
    )
    ane_512 = embedding_info("mlx", {"model_path": str(ane_dir)})
    assert ane_512 is not None
    assert ane_512["max_input_tokens"] == 512
    assert ane_512["video_windows"]["max_seconds"] == 3.0


def test_embedding_info_gates_ane_modalities_by_compiled_towers(tmp_path: Path):
    text_only = _make_fake_ane_embedding_bundle(
        tmp_path, "emb-text-only", with_vision=False, with_audio=False
    )
    info = embedding_info("mlx", {"model_path": str(text_only)})
    assert info is not None
    assert is_coreai_embedding(info) is True
    assert info["modalities"] == ["text"]
    assert info["video_windows"] is None

    text_vision = _make_fake_ane_embedding_bundle(
        tmp_path, "emb-text-vision", with_vision=True, with_audio=False
    )
    info_tv = embedding_info("mlx", {"model_path": str(text_vision)})
    assert info_tv is not None
    assert info_tv["modalities"] == ["text", "image", "video"]
    assert info_tv["video_windows"] is not None


def test_model_importer_discovers_ane_and_mlx_siblings_without_descending(tmp_path: Path):
    ane_dir = _make_fake_ane_embedding_bundle(tmp_path, "embeddinggemma-2-ane")
    mlx_dir = _make_fake_ane_embedding_bundle(
        tmp_path, "embeddinggemma-2-MLX-BF16", with_safetensors=True
    )
    importer = ModelImporter()
    models = importer.scan_directory(str(tmp_path))
    by_id = {m["id"]: m for m in models}
    assert set(by_id) == {ane_dir.name, mlx_dir.name}

    ane_mc = ModelConfig(**by_id[ane_dir.name])
    assert ane_mc.kind == "embedding"
    ane_facts = derived_model_facts(ane_mc)
    assert ane_facts.capabilities == ["embedding", "text", "image", "video", "audio"]
    assert ane_facts.engine.runtime.value == "coreai-ane"
    assert ane_facts.engine.embedding is not None
    assert ane_facts.engine.embedding["compute"] == "ane"
    assert ane_facts.engine.context.length.value == ANE_GEMMA2_CONTEXT
    assert ane_facts.engine.context.running.provenance == "not_applicable"

    mlx_mc = ModelConfig(**by_id[mlx_dir.name])
    mlx_desc = contract.describe(mlx_mc)
    assert mlx_desc.runtime.value == "mlx-vlm"
    assert mlx_desc.context.length.value == GEMMA2_CONTEXT


def test_ram_fit_sizes_standalone_ane_bundle_and_skips_mlpackage(tmp_path: Path):
    ane_dir = _make_fake_ane_embedding_bundle(tmp_path, "embeddinggemma-2-ane")
    # Raw .mlpackage sibling should not be double-counted alongside .mlmodelc.
    pkg = ane_dir / "coreml" / "EmbeddingGemma2TextANE.mlpackage"
    pkg.mkdir()
    (pkg / "big.bin").write_bytes(b"\x09" * (5 * 1024 * 1024))

    gb, notes = size_config_gb({"model_path": str(ane_dir)})
    assert not notes
    # 1024 + 2048 + 1024 + 1024 = 5120 bytes (not 5 MiB+)
    assert 0 < gb < 0.001


def test_worker_toml_and_collect_coreai_models_support_stt_and_embedding_coresidency(tmp_path: Path):
    stt_dir = _make_fake_coreai_stt(tmp_path)
    ane_dir = _make_fake_ane_embedding_bundle(tmp_path, "embeddinggemma-2-ane")
    mlx_dir = _make_fake_ane_embedding_bundle(
        tmp_path, "embeddinggemma-2-MLX-BF16", with_safetensors=True
    )

    app_cfg = SimpleNamespace(
        models=[
            ModelConfig(id=stt_dir.name, provider="mlx", config={"model_path": str(stt_dir)}),
            ModelConfig(id=ane_dir.name, provider="mlx", config={"model_path": str(ane_dir)}),
            ModelConfig(id=mlx_dir.name, provider="mlx", config={"model_path": str(mlx_dir)}),
        ]
    )
    collected = collect_coreai_models_from_config(app_cfg)
    assert set(collected) == {stt_dir.name, ane_dir.name}
    assert mlx_dir.name not in collected

    toml_path = Path(_write_worker_toml(str(tmp_path), collected))
    text = toml_path.read_text(encoding="utf-8")
    assert f"max_loaded_models = {COREAI_WORKER_MAX_LOADED_MODELS}" in text
    assert COREAI_WORKER_MAX_LOADED_MODELS >= 4
    assert stt_dir.name in text
    assert ane_dir.name in text


@pytest.mark.asyncio
async def test_coreai_router_embed_load_and_cancel_against_fake_worker(tmp_path: Path):
    received: dict = {"paths": [], "cancelled_ids": [], "headers": {}}
    slow_gate = threading.Event()

    class FakeWorkerHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else None
            received["paths"].append(self.path)
            if self.path.startswith("/v1/models/") and "/load" in self.path:
                payload = {"status": "loaded", "model_id": "embeddinggemma-2-ane", "warmed": True, "warm_ms": 42}
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if self.path == "/v1/embeddings":
                req_id = self.headers.get("X-Request-ID") or ""
                received["headers"]["X-Request-ID"] = req_id
                if req_id == "emb-slow-cancel":
                    slow_gate.wait(timeout=3.0)
                    return
                resp = {
                    "object": "list",
                    "model": body["model"],
                    "dimensions": body.get("dimensions") or 768,
                    "data": [{"index": 0, "embedding": [0.5, 0.5], "prompt_name": None}],
                    "input_tokens": 5,
                    "request_id": req_id,
                    "elapsed_ms": 12.5,
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_response(404)
            self.end_headers()

        def do_DELETE(self):
            received["cancelled_ids"].append(self.path)
            slow_gate.set()
            raw = json.dumps({"status": "cancelled"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeWorkerHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        ane_dir = _make_fake_ane_embedding_bundle(tmp_path, "embeddinggemma-2-ane")
        stt_dir = _make_fake_coreai_stt(tmp_path)
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.pid = 12345

        coreai = CoreAIRouter(worker_bin=Path("/bin/true"))
        coreai.sync_registered_models({
            ane_dir.name: str(ane_dir),
            stt_dir.name: str(stt_dir),
        })
        # Pretend worker already started with both pre-registered models -> zero restarts.
        with coreai._lock:
            coreai._proc = fake_proc
            coreai._port = port
            coreai._active_worker_models = dict(coreai._registered_models)

        load_res = await coreai.load_model(
            model_id=ane_dir.name, model_path=str(ane_dir), kind="embedding", warm=True
        )
        assert load_res["status"] == "loaded"
        assert load_res["warmed"] is True
        assert load_res["warm_ms"] == 42
        assert ane_dir.name in coreai.get_loaded_model_ids()
        assert "/v1/models/embeddinggemma-2-ane/load?warm=true" in received["paths"]

        emb_res = await coreai.embed(
            request_id="emb-ok-1",
            model_id=ane_dir.name,
            model_path=str(ane_dir),
            payload={"model": ane_dir.name, "input": [{"content": [{"type": "text", "text": "hello"}]}]},
        )
        assert emb_res["model"] == ane_dir.name
        assert emb_res["data"][0]["embedding"] == [0.5, 0.5]
        assert received["headers"]["X-Request-ID"] == "emb-ok-1"

        # Verify cancel_request_sync forwards DELETE /v1/requests/{id} and raises 499.
        def _trigger_cancel():
            time.sleep(0.05)
            coreai.cancel_request_sync("emb-slow-cancel")

        cancel_thread = threading.Thread(target=_trigger_cancel, daemon=True)
        cancel_thread.start()
        with pytest.raises(AudioWorkerError) as exc_info:
            await coreai.embed(
                request_id="emb-slow-cancel",
                model_id=ane_dir.name,
                model_path=str(ane_dir),
                payload={"model": ane_dir.name, "input": [{"content": [{"type": "text", "text": "slow"}]}]},
            )
        cancel_thread.join(timeout=2.0)
        assert exc_info.value.status_code == 499
        assert "/v1/requests/emb-slow-cancel" in received["cancelled_ids"]
    finally:
        slow_gate.set()
        server.shutdown()
        server.server_close()


def test_embeddings_route_and_load_never_touch_llm_lru_or_get_provider(tmp_path: Path):
    ane_dir = _make_fake_ane_embedding_bundle(tmp_path, "embeddinggemma-2-ane")
    mc = ModelConfig(id=ane_dir.name, provider="mlx", config={"model_path": str(ane_dir)})

    mock_coreai = MagicMock()
    mock_coreai.load_model = AsyncMock(
        return_value={"status": "loaded", "model_id": ane_dir.name, "warmed": True, "warm_ms": 88}
    )
    mock_coreai.embed = AsyncMock(
        return_value={
            "object": "list",
            "model": ane_dir.name,
            "dimensions": 256,
            "data": [{"index": 0, "embedding": [0.1] * 256, "prompt_name": "Classification"}],
            "input_tokens": 9,
            "request_id": "emb-test",
            "elapsed_ms": 14.0,
        }
    )
    mock_coreai.cancel_request_sync = MagicMock(return_value=True)
    mock_coreai.get_loaded_model_ids = MagicMock(return_value={ane_dir.name})

    router = MagicMock()
    router.app_config.get_model_config.side_effect = lambda mid: mc if mid == ane_dir.name else None
    router.list_available_models.return_value = [ane_dir.name]
    router.get_loaded_models.return_value = {}
    router.get_provider.side_effect = AssertionError("ANE embeddings must never touch ModelRouter.get_provider()")
    router.coreai_router = mock_coreai

    app = FastAPI()
    app.state.router_instance = router
    app.state.coreai_router = mock_coreai
    app.include_router(embeddings_router)
    app.include_router(models_router)
    app.include_router(model_ops_router)
    app.include_router(requests_router)

    client = TestClient(app)

    # 1. GET /v1/models advertises coreai-ane + engine.embedding.compute == "ane"
    models_resp = client.get("/v1/models")
    assert models_resp.status_code == 200
    row = models_resp.json()["data"][0]
    assert row["id"] == ane_dir.name
    assert row["engine"]["runtime"]["value"] == "coreai-ane"
    assert row["engine"]["embedding"]["compute"] == "ane"
    assert row["engine"]["embedding"]["max_input_tokens"] == 1024

    # 2. POST /v1/models/{id}/load?warm=true routes to CoreAIRouter, never get_provider
    load_resp = client.post(f"/v1/models/{ane_dir.name}/load?warm=true")
    assert load_resp.status_code == 200
    assert load_resp.json()["warmed"] is True
    mock_coreai.load_model.assert_awaited_once()
    assert mock_coreai.load_model.await_args.kwargs["kind"] == "embedding"
    assert mock_coreai.load_model.await_args.kwargs["warm"] is True
    router.get_provider.assert_not_called()

    # 3. POST /v1/embeddings routes to CoreAIRouter, never get_provider
    emb_resp = client.post(
        "/v1/embeddings",
        headers={"X-Request-ID": "emb-ane-1"},
        json={
            "model": ane_dir.name,
            "dimensions": 256,
            "input": [{"content": [{"type": "text", "text": "smiling face"}], "prompt_name": "Classification"}],
        },
    )
    assert emb_resp.status_code == 200
    assert emb_resp.headers["X-Request-ID"] == "emb-ane-1"
    body = emb_resp.json()
    assert body["model"] == ane_dir.name
    assert body["dimensions"] == 256
    assert len(body["data"][0]["embedding"]) == 256
    assert body["request_id"] == "emb-ane-1"
    mock_coreai.embed.assert_awaited_once()
    router.get_provider.assert_not_called()

    # 4. Cancelled worker call (499) maps to HTTP 409 on /v1/embeddings
    mock_coreai.embed = AsyncMock(side_effect=AudioWorkerError(499, "CoreAI request emb-c1 cancelled"))
    cancel_resp = client.post(
        "/v1/embeddings",
        headers={"X-Request-ID": "emb-c1"},
        json={"model": ane_dir.name, "input": "hello"},
    )
    assert cancel_resp.status_code == 409
    assert "cancelled" in cancel_resp.json()["detail"].lower()

    # 5. Non-finite (NaN/Inf), zero-norm, or wrong-width worker vectors are rejected with HTTP 500
    for bad_label, bad_payload in (
        (
            "nan",
            {
                "model": ane_dir.name,
                "dimensions": 256,
                "data": [{"index": 0, "embedding": [float("nan")] + [0.1] * 255}],
            },
        ),
        (
            "inf",
            {
                "model": ane_dir.name,
                "dimensions": 256,
                "data": [{"index": 0, "embedding": [float("inf")] + [0.1] * 255}],
            },
        ),
        (
            "zero",
            {
                "model": ane_dir.name,
                "dimensions": 256,
                "data": [{"index": 0, "embedding": [0.0] * 256}],
            },
        ),
        (
            "bad_window",
            {
                "model": ane_dir.name,
                "dimensions": 256,
                "data": [
                    {
                        "index": 0,
                        "embedding": [0.1] * 256,
                        "windows": [
                            {
                                "start": 0.0,
                                "end": 4.0,
                                "frame_times": [0.0, 1.0],
                                "embedding": [0.0] * 256,
                            }
                        ],
                    }
                ],
            },
        ),
    ):
        mock_coreai.embed = AsyncMock(return_value=bad_payload)
        bad_resp = client.post(
            "/v1/embeddings",
            json={"model": ane_dir.name, "dimensions": 256, "input": "hello"},
        )
        assert bad_resp.status_code == 500, f"expected 500 for {bad_label}, got {bad_resp.status_code}"
        assert "invalid embedding" in bad_resp.json()["detail"].lower()


def test_multifunction_ane_text_metadata_derives_2048_tokens_and_13s_windows(tmp_path: Path):
    import importlib.util

    ane_dir = _make_fake_ane_embedding_bundle(tmp_path)
    meta_path = ane_dir / "coreml" / "EmbeddingGemma2TextANE.mlmodelc" / "metadata.json"
    meta_path.write_text(
        json.dumps([
            {
                "storagePrecision": "Float16",
                "functions": [
                    {"name": f"seq_{b}", "inputSchema": [{"name": "packed_input", "shape": f"[1, {b}, 513]"}]}
                    for b in (128, 256, 512, 1024, 2048)
                ],
                "inputSchema": [{"name": "packed_input", "shape": "[1, 512, 513]"}],
            }
        ]),
        encoding="utf-8",
    )

    info = embedding_info("mlx", {"model_path": str(ane_dir)})
    assert info is not None
    assert info["compute"] == "ane"
    assert info["max_input_tokens"] == 2048
    assert info["video_windows"] == {
        "max_seconds": 13.0,
        "sampling": ["fps", "content"],
        "default_sampling": "fps",
        "supports_stride": True,
        "max_windows": 256,
    }

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "build_ane_embeddings.py"
    spec = importlib.util.spec_from_file_location("build_ane_embeddings", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    status = mod.inspect_compiled_status(ane_dir, ane_dir / "coreml")
    assert status["text_buckets"] == [128, 256, 512, 1024, 2048]
    assert status["max_input_tokens"] == 2048
    assert status["video_windows_max_seconds"] == 13.0
    assert status["towers"]["EmbeddingGemma2TextANE"]["functions"] == [
        "seq_128", "seq_256", "seq_512", "seq_1024", "seq_2048",
    ]


def test_tier2_vision_tokens_audio_windows_and_oom_503_on_ane(tmp_path: Path):
    from unittest.mock import patch

    ane_dir = _make_fake_ane_embedding_bundle(tmp_path, "embeddinggemma-2-ane")
    # Populate EmbeddingGemma2VisionANE metadata.json with the 6 real enumerated shapes (140 & 280 tokens).
    (ane_dir / "coreml" / "EmbeddingGemma2VisionANE.mlmodelc" / "metadata.json").write_text(
        json.dumps([
            {
                "inputSchema": [
                    {
                        "name": "image",
                        "shape": "[1, 3, 480, 672]",
                        "enumeratedShapes": (
                            "[1, 3, 480, 672], [1, 3, 672, 480], [1, 3, 528, 528], "
                            "[1, 3, 672, 960], [1, 3, 960, 672], [1, 3, 768, 768]"
                        ),
                    }
                ]
            }
        ]),
        encoding="utf-8",
    )
    mlx_dir = _make_fake_ane_embedding_bundle(
        tmp_path, "embeddinggemma-2-MLX-BF16", with_safetensors=True
    )
    no_audio_dir = _make_fake_ane_embedding_bundle(
        tmp_path, "embeddinggemma-2-ane-no-audio", with_audio=False
    )

    # 10-shape VisionANE metadata (including 16:9 / 9:16 buckets) maps cleanly to [140, 280]
    (ane_dir / "coreml" / "EmbeddingGemma2VisionANE.mlmodelc" / "metadata.json").write_text(
        json.dumps([{
            "inputSchema": [{
                "name": "pixels",
                "enumeratedShapes": json.dumps([
                    [1, 3, 384, 720], [1, 3, 480, 672], [1, 3, 528, 528], [1, 3, 672, 480], [1, 3, 720, 384],
                    [1, 3, 576, 1056], [1, 3, 672, 960], [1, 3, 768, 768], [1, 3, 960, 672], [1, 3, 1056, 576],
                ]),
            }]
        }]),
        encoding="utf-8",
    )

    ane_info = embedding_info("mlx", {"model_path": str(ane_dir)})
    mlx_info = embedding_info("mlx", {"model_path": str(mlx_dir)})
    no_audio_info = embedding_info("mlx", {"model_path": str(no_audio_dir)})
    assert ane_info is not None and mlx_info is not None and no_audio_info is not None

    assert ane_info["vision_tokens"] == [140, 280]
    assert mlx_info["vision_tokens"] == [70, 140, 280, 560, 1120]
    assert ane_info["audio_windows"] == {"max_seconds": 30.0, "supports_stride": True, "max_windows": 256}
    assert mlx_info["audio_windows"] == {"max_seconds": 30.0, "supports_stride": True, "max_windows": 256}
    assert no_audio_info["audio_windows"] is None

    mc = ModelConfig(id=ane_dir.name, provider="mlx", config={"model_path": str(ane_dir)})
    mock_coreai = MagicMock()
    mock_coreai.embed = AsyncMock(
        return_value={
            "object": "list",
            "model": ane_dir.name,
            "dimensions": 768,
            "data": [{"index": 0, "embedding": [0.1] * 768, "prompt_name": None}],
            "input_tokens": 12,
        }
    )
    mock_coreai.cancel_request_sync = MagicMock(return_value=True)
    router = MagicMock()
    router.app_config.get_model_config.side_effect = lambda mid: mc if mid == ane_dir.name else None
    router.coreai_router = mock_coreai

    app = FastAPI()
    app.state.router_instance = router
    app.state.coreai_router = mock_coreai
    app.include_router(embeddings_router)
    client = TestClient(app)

    # Unsupported vision_tokens on ANE -> 400 before calling worker.
    r400 = client.post("/v1/embeddings", json={"model": ane_dir.name, "vision_tokens": 560, "input": "hi"})
    assert r400.status_code == 400
    assert "vision_tokens" in r400.json()["detail"]
    mock_coreai.embed.assert_not_awaited()

    # Invalid types for vision_tokens -> 422.
    assert client.post("/v1/embeddings", json={"model": ane_dir.name, "vision_tokens": True, "input": "hi"}).status_code == 422
    assert client.post("/v1/embeddings", json={"model": ane_dir.name, "vision_tokens": 0, "input": "hi"}).status_code == 422

    # Valid vision_tokens=280 forwarded to worker payload.
    r200 = client.post("/v1/embeddings", json={"model": ane_dir.name, "vision_tokens": 280, "input": "hi"})
    assert r200.status_code == 200
    assert mock_coreai.embed.await_args.kwargs["payload"]["vision_tokens"] == 280

    # Audio windows validation: sampling forbidden (422), seconds > 30 (400), paired with text (422), valid (200).
    aud = {"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "eA=="}}
    assert client.post("/v1/embeddings", json={
        "model": ane_dir.name, "input": [{"content": [{**aud, "windows": {"seconds": 10.0, "sampling": "fps"}}]}]
    }).status_code == 422
    assert client.post("/v1/embeddings", json={
        "model": ane_dir.name, "input": [{"content": [{**aud, "windows": {"seconds": 35.0}}]}]
    }).status_code == 400
    assert client.post("/v1/embeddings", json={
        "model": ane_dir.name, "input": [{"content": [{"type": "text", "text": "a"}, {**aud, "windows": {"seconds": 10.0}}]}]
    }).status_code == 422
    r_aud = client.post("/v1/embeddings", json={
        "model": ane_dir.name, "input": [{"content": [{**aud, "windows": {"seconds": 10.0, "stride": 5.0}}]}]
    })
    assert r_aud.status_code == 200
    assert mock_coreai.embed.await_args.kwargs["payload"]["input"][0]["content"][0]["windows"] == {
        "seconds": 10.0, "stride": 5.0,
    }

    # Interleaved multimodal items ([image, audio], [image, text]+prompt_name, [image, audio, text])
    # preserve exact block order, prompt_name, and vision_tokens across the CoreAI ANE wire.
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "eA=="}}
    r_inter = client.post("/v1/embeddings", json={
        "model": ane_dir.name,
        "vision_tokens": 140,
        "input": [{
            "prompt_name": "Retrieval-query",
            "content": [img, aud, {"type": "text", "text": "teasing smile"}],
        }],
    })
    assert r_inter.status_code == 200
    sent_payload = mock_coreai.embed.await_args.kwargs["payload"]
    assert sent_payload["vision_tokens"] == 140
    assert sent_payload["input"][0]["prompt_name"] == "Retrieval-query"
    assert [b["type"] for b in sent_payload["input"][0]["content"]] == ["image", "audio", "text"]

    # Transient OOM from ANE worker -> returns retryable 503 with Retry-After
    # without touching Python's MLX allocator from the asyncio event loop.
    mock_coreai.embed = AsyncMock(
        side_effect=AudioWorkerError(500, "kMTLCommandBufferErrorOutOfMemory while running ANE")
    )
    with patch("heylook_llm.providers.common.embedding.clear_mlx_cache_best_effort") as mock_clear:
        r503 = client.post("/v1/embeddings", json={"model": ane_dir.name, "input": "hi"})
    assert r503.status_code == 503
    assert r503.headers.get("Retry-After") == "2"
    mock_clear.assert_not_called()
