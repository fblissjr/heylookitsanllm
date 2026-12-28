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
    cfg = {"provider": "mlx", "model_path": "/fake/vlm", "modalities": ["text", "vision"]}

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
        image_plan.plan_unloaded("text-mlx", {"provider": "mlx", "modalities": ["text"]}, [[448, 448]])

    with pytest.raises(InvalidGenerationRequest, match="served as text"):
        image_plan.plan_unloaded("text-mlx-mods", {"provider": "mlx", "modalities": ["text"]}, [[448, 448]])

    with pytest.raises(InvalidGenerationRequest, match="served as text"):
        image_plan.plan_unloaded("text-gguf", {"provider": "gguf"}, [[448, 448]])

    with patch("heylook_llm.providers.mlx_describe._vision", return_value=None):
        with pytest.raises(image_plan.UnloadedPlanUnavailable, match="never loads"):
            image_plan.plan_unloaded("unknown-mlx", {"provider": "mlx", "model_path": "/missing"}, [[448, 448]])
        with pytest.raises(image_plan.UnloadedPlanUnavailable, match="never loads"):
            image_plan.plan_unloaded("vlm-no-geom", {"provider": "mlx", "model_path": "/fake/vlm", "modalities": ["text", "vision"]}, [[448, 448]])


def test_image_plan_route_serves_unloaded_vlm_and_returns_409_without_geometry():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from heylook_llm.model_ops_api import model_ops_router

    vlm_mc = SimpleNamespace(
        provider="mlx",
        config={"model_path": "/fake/vlm", "modalities": ["text", "vision"]},
    )
    text_mc = SimpleNamespace(
        provider="mlx",
        config={"model_path": "/fake/text", "modalities": ["text"]},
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


def test_supported_soft_tokens_lifts_image_plan_ceiling_above_default():
    from heylook_llm.providers.common.vision_resize import solve_aligned_size_for_budget

    tiers = [70, 140, 280, 560, 1120]
    # 48px patch grid -> 1120 soft tokens = 1120 * 48 * 48 px.
    w, h = solve_aligned_size_for_budget(
        2048,
        2048,
        max_tokens=1120,
        patch_align_px=48,
        max_soft_tokens=280,
        supported_soft_tokens=tiers,
    )
    assert w % 48 == 0 and h % 48 == 0
    assert 280 < (w // 48) * (h // 48) <= 1120

    # Non-tier max_tokens=600 snaps down to 560 (largest supported tier <= 600).
    w560, h560 = solve_aligned_size_for_budget(
        2048,
        2048,
        max_tokens=600,
        patch_align_px=48,
        max_soft_tokens=280,
        supported_soft_tokens=tiers,
    )
    assert 280 < (w560 // 48) * (h560 // 48) <= 560

    fake_vision = {
        "patch_align_px": SimpleNamespace(value=48),
        "min_pixels": SimpleNamespace(value=None),
        "max_pixels": SimpleNamespace(value=None),
        "max_soft_tokens": SimpleNamespace(value=280),
        "supported_soft_tokens": SimpleNamespace(value=tiers),
    }
    cfg = {"provider": "mlx", "model_path": "/fake/gemma4", "modalities": ["text", "vision"]}
    with patch("heylook_llm.providers.mlx_describe._vision", return_value=fake_vision):
        res_default = image_plan.plan_unloaded("gemma4-vlm", cfg, [[2048, 2048]])
        assert res_default["images"][0]["tokens"] <= 280
        res_hi = image_plan.plan_unloaded("gemma4-vlm", cfg, [[2048, 2048]], max_tokens=1120)
        assert 280 < res_hi["images"][0]["recommended_tokens"] <= 1120


def test_all_five_native_vlm_processors_zero_resample_on_aligned_input():
    from PIL import Image

    from heylook_llm.models.gemma4.processor import Gemma4ImageProcessor
    from heylook_llm.models.mistral5.processor import Mistral5ImageProcessor
    from heylook_llm.models.muse_glimmer.processor import MuseGlimmerImageProcessor
    from heylook_llm.models.qwen3_5.processor import Qwen3VLImageProcessor
    from heylook_llm.models.qwen4.processor import Qwen4Processor

    def _forbid_resize(*_args, **_kwargs):
        raise AssertionError("Image.resize must not be called on already-aligned inputs")

    with patch.object(Image.Image, "resize", side_effect=_forbid_resize):
        # 1. Gemma 4: patch_size=16, pooling=3 -> align 48; 768x768 is the exact
        # fixed point for max_soft_tokens=280 (16*16=256 <= 280 < 17*17=289).
        g_img = Image.new("RGB", (768, 768), (120, 120, 120))
        g_proc = Gemma4ImageProcessor(patch_size=16, pooling_kernel_size=3, max_soft_tokens=280)
        g_proc.preprocess([g_img])

        # 2. Qwen 3.5 & 3. Qwen 4 (Qwen4Processor inherits Qwen3VLProcessor / Qwen3VLImageProcessor).
        assert Qwen4Processor.__mro__[1].__name__ == "Qwen3VLProcessor"
        q_img = Image.new("RGB", (256, 256), (120, 120, 120))
        q35_proc = Qwen3VLImageProcessor(
            patch_size=16,
            merge_size=2,
            size={"shortest_edge": 32 * 32 * 4, "longest_edge": 32 * 32 * 1024},
        )
        q35_proc.preprocess([q_img])

        # 4. Muse-Glimmer: patch_size=14, merge_size=2 -> align 28; 280x280 = 100 tokens <= 256.
        m_img = Image.new("RGB", (280, 280), (120, 120, 120))
        muse_proc = MuseGlimmerImageProcessor(patch_size=14, merge_size=2, max_image_tokens=256)
        muse_proc._process_one(m_img)

        # 5. Mistral 5: patch_size=16, longest_edge=1540; 256x256 exact match (cv2 also forbidden).
        ms_img = Image.new("RGB", (256, 256), (120, 120, 120))
        ms_proc = Mistral5ImageProcessor(patch_size=16, size={"longest_edge": 1540})
        try:
            import cv2

            with patch.object(cv2, "resize", side_effect=_forbid_resize):
                ms_proc.preprocess([ms_img])
        except ImportError:
            ms_proc.preprocess([ms_img])


def test_mlx_describe_and_image_max_tokens_all_five_native_vlms(tmp_path):
    import json
    from PIL import Image

    from heylook_llm.config import MLXModelConfig
    from heylook_llm.models.gemma4.processor import Gemma4ImageProcessor
    from heylook_llm.models.mistral5.processor import Mistral5ImageProcessor
    from heylook_llm.models.muse_glimmer.processor import MuseGlimmerImageProcessor
    from heylook_llm.models.qwen3_5.processor import Qwen3VLImageProcessor
    from heylook_llm.providers import mlx_describe
    from heylook_llm.providers.common.vision_resize import image_budget_processor_kwargs

    assert "image_max_tokens" in MLXModelConfig.model_fields

    # Synthetic Gemma 4 checkpoint exposes supported_soft_tokens=[70, 140, 280, 560, 1120]
    # and snaps image_max_tokens cleanly (including unlocking 560/1120 above default 280).
    g_dir = tmp_path / "gemma4_mock"
    g_dir.mkdir()
    (g_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "vision_config": {"patch_size": 16, "pooling_kernel_size": 3},
            }
        ),
        encoding="utf-8",
    )
    (g_dir / "processor_config.json").write_text(
        json.dumps(
            {
                "image_processor": {
                    "patch_size": 16,
                    "pooling_kernel_size": 3,
                    "max_soft_tokens": 280,
                }
            }
        ),
        encoding="utf-8",
    )
    vis_default = mlx_describe._vision("g", {"model_path": str(g_dir), "modalities": ["text", "vision"]})
    assert vis_default["supported_soft_tokens"] == [70, 140, 280, 560, 1120]
    assert vis_default["max_soft_tokens"] == 280

    vis_hi = mlx_describe._vision(
        "g", {"model_path": str(g_dir), "modalities": ["text", "vision"], "image_max_tokens": 600}
    )
    assert vis_hi["max_soft_tokens"] == 560

    vis_1120 = mlx_describe._vision(
        "g", {"model_path": str(g_dir), "modalities": ["text", "vision"], "image_max_tokens": 1120}
    )
    assert vis_1120["max_soft_tokens"] == 1120

    # Truthful image_budget_processor_kwargs & real token-count effect across all families.
    g_ip = Gemma4ImageProcessor(patch_size=16, pooling_kernel_size=3, max_soft_tokens=280)
    assert image_budget_processor_kwargs(
        SimpleNamespace(image_processor=g_ip), 600
    ) == {"max_soft_tokens": 560}
    assert image_budget_processor_kwargs(
        SimpleNamespace(image_processor=g_ip), 140
    ) == {"max_soft_tokens": 140}
    big = Image.new("RGB", (1024, 1024), (100, 100, 100))
    _, tok_140 = g_ip.preprocess([big], max_soft_tokens=140)
    _, tok_560 = g_ip.preprocess([big], max_soft_tokens=560)
    assert tok_140[0] <= 140 and tok_560[0] > 280 and tok_560[0] <= 560

    q_ip = Qwen3VLImageProcessor(
        patch_size=16,
        merge_size=2,
        size={"shortest_edge": 32 * 32 * 4, "longest_edge": 32 * 32 * 1024},
    )
    q_kw = image_budget_processor_kwargs(SimpleNamespace(image_processor=q_ip), 100)
    assert q_kw == {"max_pixels": 100 * 32 * 32}
    q_out = q_ip.preprocess([big], **q_kw)
    _, gh, gw = [int(v) for v in q_out["image_grid_thw"][0]]
    assert (gh // 2) * (gw // 2) <= 100

    class _MaxTokProc:
        def __call__(self, images=None, text=None, max_image_tokens=None, **kwargs):
            return None

    m_ip = MuseGlimmerImageProcessor(patch_size=14, merge_size=2, max_image_tokens=256)
    m_kw = image_budget_processor_kwargs(_MaxTokProc(), 64)
    assert m_kw == {"max_image_tokens": 64}
    m_out = m_ip([big], **m_kw)
    _, mgh, mgw = [int(v) for v in m_out["image_grid_thw"][0]]
    assert (mgh // 2) * (mgw // 2) <= 64

    ms_ip = Mistral5ImageProcessor(patch_size=32, size={"longest_edge": 1540})
    ms_kw = image_budget_processor_kwargs(_MaxTokProc(), 64)
    assert ms_kw == {"max_image_tokens": 64}
    ms_out = ms_ip.preprocess([big], patch_size=32, **ms_kw)
    mh, mw = ms_out["image_sizes"][0]
    assert (mh // 32) * (mw // 32) <= 64




def test_a_picture_keeps_its_own_budget_beside_others():
    from types import SimpleNamespace as NS

    from PIL import Image

    from heylook_llm.image_plan import _static_grid_price
    from heylook_llm.models.gemma4.processor import Gemma4ImageProcessor
    from heylook_llm.providers.common.vision_feature_cache import per_image_content_keys
    from heylook_llm.providers.common.vision_resize import apply_image_budgets

    def photos(n):
        return [Image.new("RGB", (1206, 2622), (9, 9, 9)) for _ in range(n)]

    # Gemma 4 fills a step per picture, over the request's own (here 280).
    ip = Gemma4ImageProcessor(patch_size=16, pooling_kernel_size=3, max_soft_tokens=280)
    budgets = [None, 1120, 600, 140]
    images = apply_image_budgets(photos(4), budgets, NS(image_processor=ip))
    _, tokens = ip.preprocess([im.convert("RGB") for im in images], max_soft_tokens=280)
    geom = {"patch_align_px": 48, "max_soft_tokens": 280, "supported_soft_tokens": [70, 140, 280, 560, 1120]}
    assert tokens == [_static_grid_price(1206, 2622, geom, b)[0] for b in budgets]
    assert 1000 < tokens[1] <= 1120 and 500 < tokens[2] <= 560 and tokens[3] <= 140 < tokens[0] <= 280

    # Sent at the size its step gives (1920x1080 at 140), a picture is not stretched again.
    sized = apply_image_budgets([Image.new("RGB", (720, 384))], [140], NS(image_processor=ip))
    assert ip.preprocess(sized)[1] == [15 * 8] == [_static_grid_price(720, 384, geom, 140)[0]]

    # Same pixels, other budget: other features, so another key; no budget keeps its own.
    keys = per_image_content_keys(images)
    assert len(set(keys)) == 4 and keys[0] == per_image_content_keys(photos(1))[0]

    # A model that spends what the pixels cost gets a smaller picture, never a larger one.
    qwen = NS(image_processor=NS(patch_size=16, merge_size=2, min_pixels=65536))
    full, small, already = apply_image_budgets(photos(3), [None, 512, 16384], qwen)
    assert full.size == already.size == (1206, 2622)
    assert small.size[0] % 32 == small.size[1] % 32 == 0
    assert 400 < small.size[0] * small.size[1] // 1024 <= 512


def test_the_plan_prices_auto_at_the_models_configured_default(monkeypatch):
    from types import SimpleNamespace as NS

    import mlx.core as mx

    from heylook_llm import image_plan
    from heylook_llm.models.gemma4.processor import Gemma4ImageProcessor
    from heylook_llm.providers.common import vlm_inputs

    ip = Gemma4ImageProcessor(patch_size=16, pooling_kernel_size=3, max_soft_tokens=280)

    def prepare(processor, *, prompts, images=None, max_soft_tokens=280, **_):
        n = ip.preprocess(images, max_soft_tokens=max_soft_tokens)[1][0] if images else 0
        return {"input_ids": mx.zeros((1, 10 + n), dtype=mx.int32)}

    monkeypatch.setattr(vlm_inputs, "vlm_prepare_inputs", prepare)
    monkeypatch.setattr(vlm_inputs, "vlm_apply_chat_template", lambda *a, **k: "x")

    def auto_and_140(config):
        provider = NS(provider_name="mlx", model_id="g", is_vlm=True, config=config,
                      model=NS(config=NS(image_token_id=1)), processor=NS(image_processor=ip))
        rows = image_plan.plan(provider, [[1536, 2048]] * 2, budgets=[None, 140])["images"]
        return [r["tokens"] for r in rows]

    assert auto_and_140({}) == [ip.preprocess([image_plan._synthetic(1536, 2048)])[1][0], 130]
    assert auto_and_140({"image_max_tokens": 560}) == [540, 130]
    # Per-image 1120 still reaches the 1120 tier even when the model's Auto default is 560.
    provider_560 = NS(
        provider_name="mlx",
        model_id="g",
        is_vlm=True,
        config={"image_max_tokens": 560},
        model=NS(config=NS(image_token_id=1)),
        processor=NS(image_processor=ip),
    )
    rows_560 = image_plan.plan(provider_560, [[1536, 2048]] * 2, budgets=[None, 1120])["images"]
    assert rows_560[0]["tokens"] == 540
    assert 1000 < rows_560[1]["tokens"] <= 1120


def test_gemma4_image_plan_and_describe_preserve_1120_tier(tmp_path):
    import json

    from heylook_llm.providers import mlx_describe

    # 1. Exact-1120 grid aspect ratio (1920x1344 => 40x28 = 1120 soft tokens) with
    #    +2 framing tokens (= 1122) must NOT collapse 1120 down to 560 in _recommend_for_budget.
    geom = {
        "patch_align_px": 48,
        "min_pixels": None,
        "max_pixels": None,
        "max_soft_tokens": 560,
        "supported_soft_tokens": [70, 140, 280, 560, 1120],
    }

    def price_fn(pw, ph, *, soft_tokens=None):
        return (pw // 48) * (ph // 48) + 2, [pw, ph]

    rec = image_plan._recommend_for_budget(
        1920, 1344, max_tokens=1120, geom=geom, price_fn=price_fn, cache={}
    )
    assert rec == ([1920, 1344], 1122)

    # 2. Gemma 4 checkpoint omitting max_soft_tokens/default_output_length still
    #    advertises default max_soft_tokens=280 and full supported_soft_tokens up to 1120.
    g_dir = tmp_path / "gemma4_minimal"
    g_dir.mkdir()
    (g_dir / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "vision_config": {"patch_size": 16, "pooling_kernel_size": 3}}),
        encoding="utf-8",
    )
    vis = mlx_describe._vision("g", {"model_path": str(g_dir), "modalities": ["text", "vision"]})
    assert vis["max_soft_tokens"] == 280
    assert vis["supported_soft_tokens"] == [70, 140, 280, 560, 1120]

    # Setting image_max_tokens=560 updates Auto (max_soft_tokens) to 560 without
    # removing 1120 from supported_soft_tokens.
    vis_560 = mlx_describe._vision("g", {"model_path": str(g_dir), "modalities": ["text", "vision"], "image_max_tokens": 560})
    assert vis_560["max_soft_tokens"] == 560
    assert vis_560["supported_soft_tokens"] == [70, 140, 280, 560, 1120]
