"""Unit tests for unload-safe static image planning (Wave B4)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from heylook_llm import image_plan
from heylook_llm.providers.base import InvalidGenerationRequest


def test_plan_unloaded_mlx_vlm_with_and_without_budget():
    fake_vision = {
        "patch_align_px": SimpleNamespace(value=32),
        "min_pixels": SimpleNamespace(value=32 * 32 * 4),
        "max_pixels": SimpleNamespace(value=32 * 32 * 1024),
        "max_soft_tokens": SimpleNamespace(value=None),
    }
    cfg = {"provider": "mlx", "model_path": "/fake/vlm", "vision": True}

    with patch("heylook_llm.providers.mlx_describe._vision", return_value=fake_vision):
        res = image_plan.plan_unloaded("qwen-vlm", cfg, [[1024, 1024]])
        assert res["engine"] == "mlx"
        assert res["estimated"] is True
        assert "unloaded" in res["source"]
        assert "max_tokens" not in res
        assert res["images"] == [{"size": [1024, 1024], "tokens": 1024, "target": [1024, 1024]}]

        res_budget = image_plan.plan_unloaded(
            "qwen-vlm", cfg, [[1024, 1024], [1280, 960]], max_tokens=256
        )
        assert res_budget["max_tokens"] == 256
        for row in res_budget["images"]:
            assert row["recommended_tokens"] <= 256
            assert row["recommended"][0] % 32 == 0
            assert row["recommended"][1] % 32 == 0


def test_plan_unloaded_gguf_vlm_reads_mmproj_geometry():
    fake_gguf_geom = {
        "patch_align_px": 28,
        "min_pixels": 28 * 28 * 4,
        "max_pixels": 28 * 28 * 768,
    }
    cfg = {"provider": "gguf", "model_path": "/fake/m.gguf", "mmproj_path": "/fake/mmproj.gguf"}

    with patch("heylook_llm.gguf_metadata.vision_geometry", return_value=fake_gguf_geom):
        res = image_plan.plan_unloaded("gguf-vlm", cfg, [[560, 560]], max_tokens=100)
        assert res["engine"] == "llama.cpp"
        assert res["estimated"] is True
        assert res["images"][0]["tokens"] == 400
        assert res["images"][0]["target"] == [560, 560]
        assert res["images"][0]["recommended_tokens"] <= 100


def test_plan_unloaded_refuses_text_only_and_missing_geometry():
    with pytest.raises(InvalidGenerationRequest, match="served as text"):
        image_plan.plan_unloaded("text-mlx", {"provider": "mlx", "vision": False}, [[448, 448]])

    with pytest.raises(InvalidGenerationRequest, match="served as text"):
        image_plan.plan_unloaded("text-mlx-mods", {"provider": "mlx", "modalities": ["text"]}, [[448, 448]])

    with pytest.raises(InvalidGenerationRequest, match="served as text"):
        image_plan.plan_unloaded("text-gguf", {"provider": "gguf"}, [[448, 448]])

    with patch("heylook_llm.providers.mlx_describe._vision", return_value=None):
        with pytest.raises(image_plan.UnloadedPlanUnavailable, match="never loads"):
            image_plan.plan_unloaded("unknown-mlx", {"provider": "mlx", "model_path": "/missing"}, [[448, 448]])
        with pytest.raises(image_plan.UnloadedPlanUnavailable, match="never loads"):
            image_plan.plan_unloaded("vlm-no-geom", {"provider": "mlx", "model_path": "/fake/vlm", "vision": True}, [[448, 448]])


def test_image_plan_route_serves_unloaded_vlm_and_returns_409_without_geometry():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from heylook_llm.model_ops_api import model_ops_router

    vlm_mc = SimpleNamespace(
        provider="mlx",
        config={"model_path": "/fake/vlm", "vision": True},
    )
    text_mc = SimpleNamespace(
        provider="mlx",
        config={"model_path": "/fake/text", "vision": False},
    )
    stub_mc = SimpleNamespace(
        provider="mlx",
        config={"model_path": "/missing"},
    )
    router = SimpleNamespace(
        get_loaded_models=lambda: {},
        app_config=SimpleNamespace(
            get_model_config=lambda mid: {
                "qwen-vlm": vlm_mc,
                "text-only": text_mc,
                "no-geom": stub_mc,
            }.get(mid)
        ),
    )
    app = FastAPI()
    app.state.router_instance = router
    app.include_router(model_ops_router)
    client = TestClient(app)

    fake_vision = {
        "patch_align_px": SimpleNamespace(value=32),
        "min_pixels": SimpleNamespace(value=32 * 32 * 4),
        "max_pixels": SimpleNamespace(value=32 * 32 * 1024),
        "max_soft_tokens": SimpleNamespace(value=None),
    }
    with patch("heylook_llm.providers.mlx_describe._vision", return_value=fake_vision):
        r = client.post("/v1/models/qwen-vlm/image-plan", json={"sizes": [[640, 640]], "max_tokens": 256})
        assert r.status_code == 200
        body = r.json()
        assert body["model_id"] == "qwen-vlm"
        assert body["engine"] == "mlx"
        assert body["estimated"] is True
        assert body["images"][0]["recommended_tokens"] <= 256

    r400 = client.post("/v1/models/text-only/image-plan", json={"sizes": [[448, 448]]})
    assert r400.status_code == 400
    assert "served as text" in r400.text

    with patch("heylook_llm.providers.mlx_describe._vision", return_value=None):
        r409 = client.post("/v1/models/no-geom/image-plan", json={"sizes": [[448, 448]]})
        assert r409.status_code == 409
        assert "never loads" in r409.text
