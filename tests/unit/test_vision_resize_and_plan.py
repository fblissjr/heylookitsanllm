# tests/unit/test_vision_resize_and_plan.py
"""Tests for Phase 3 zero-resample fast path, budget-aware image-plan, and preset system_media I/O."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from heylook_llm import image_plan, preset_io
from heylook_llm.model_ops_api import model_ops_router
from heylook_llm.providers.common.vision_resize import (
    bind_zero_resample_fast_path,
    solve_aligned_size_for_budget,
)


def test_solve_aligned_size_for_budget_qwen4_and_gemma4():
    # 4:3 webcam under 256-token budget on Qwen4 (32px align, 65536 min_pixels)
    w, h = solve_aligned_size_for_budget(
        1280, 960, max_tokens=256, patch_align_px=32, min_pixels=65536
    )
    assert (w, h) == (576, 448)
    assert (w // 32) * (h // 32) <= 256

    # 16:9 HD under 256-token budget on Qwen4
    w16, h16 = solve_aligned_size_for_budget(
        1920, 1080, max_tokens=256, patch_align_px=32, min_pixels=65536
    )
    assert (w16, h16) == (672, 384)
    assert (w16 // 32) * (h16 // 32) <= 256

    # Gemma 4 (48px align, max_soft_tokens=280) clamps max_tokens=512 to <= 280
    wg, hg = solve_aligned_size_for_budget(
        1024, 1024, max_tokens=512, patch_align_px=48, max_soft_tokens=280
    )
    assert wg % 48 == 0 and hg % 48 == 0
    assert (wg // 48) * (hg // 48) <= 280

    # Already smaller than budget and above min_pixels: never upscales
    assert solve_aligned_size_for_budget(
        384, 288, max_tokens=512, patch_align_px=32, min_pixels=65536
    ) == (384, 288)

    # Below min_pixels: snaps up to at least min_pixels
    wu, hu = solve_aligned_size_for_budget(
        100, 100, max_tokens=128, patch_align_px=32, min_pixels=65536
    )
    assert wu * hu >= 65536
    assert wu % 32 == 0 and hu % 32 == 0

    # Requested budget below min_pixels still honors model min_pixels floor
    wf, hf = solve_aligned_size_for_budget(
        1280, 960, max_tokens=32, patch_align_px=32, min_pixels=65536
    )
    assert wf * hf >= 65536
    assert wf % 32 == 0 and hf % 32 == 0


def test_bind_zero_resample_fast_path_on_qwen2vl_pil():
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
        Qwen2VLImageProcessorPil,
    )

    ip = Qwen2VLImageProcessorPil(
        patch_size=16,
        merge_size=2,
        size={"shortest_edge": 65536, "longest_edge": 16777216},
    )
    proc = SimpleNamespace(image_processor=ip)
    assert bind_zero_resample_fast_path(proc) is True
    assert ip._heylook_zero_resample_bound is True

    # Already 32px-aligned inside [65536, 16777216]: zero-resample hit, same buffer
    aligned = np.full((3, 288, 384), 120, dtype=np.uint8)
    out_aligned = ip.resize(
        image=aligned,
        size=ip.size,
        resample=ip.resample,
        factor=32,
    )
    assert out_aligned is aligned
    assert ip._heylook_zero_resample_hits == 1

    # Unaligned dimensions: falls through to real resize (270/32=8.44 -> 256, 370/32=11.56 -> 384)
    unaligned = np.full((3, 270, 370), 120, dtype=np.uint8)
    out_resized = ip.resize(
        image=unaligned,
        size=ip.size,
        resample=ip.resample,
        factor=32,
    )
    assert out_resized.shape == (3, 256, 384)
    assert ip._heylook_zero_resample_hits == 1


def test_extract_mlx_target_supports_gemma4_position_ids():
    class FakeArray:
        def __init__(self, data):
            self._data = data

        def tolist(self):
            return self._data

    # 384x288 at patch_size=16 => max x=23, max y=17
    pos = FakeArray([[[0, 0], [23, 17], [-1, -1]]])
    assert image_plan._extract_mlx_target({"image_position_ids": pos}, 16) == [384, 288]


def test_image_plan_route_budget_recommended_and_delimiter_backoff():
    # Fake MLX provider whose processor charges (w//32)*(h//32) + 2 delimiter tokens
    ip = SimpleNamespace(patch_size=16, merge_size=2, min_pixels=65536, max_pixels=16777216)
    fake_provider = SimpleNamespace(
        model_id="qwen4-test",
        provider_name="mlx",
        is_vlm=True,
        config={},
        model=SimpleNamespace(config=SimpleNamespace(image_token_id=99)),
        processor=SimpleNamespace(image_processor=ip),
    )

    def fake_plan_mlx(provider, sizes, *, max_tokens=None):
        geom = image_plan._provider_vision_geometry(provider)
        assert geom["patch_align_px"] == 32
        cache = {}

        def price_one(pw, ph):
            gw = max(1, round(pw / 32)) * 32
            gh = max(1, round(ph / 32)) * 32
            if gw * gh < 65536:
                gw = gh = 256
            return (gw // 32) * (gh // 32) + 2, [gw, gh]

        rows = []
        for w, h in sizes:
            tok, target = price_one(w, h)
            row = {"size": [w, h], "tokens": tok, "target": target}
            if max_tokens is not None:
                rec = image_plan._recommend_for_budget(
                    w, h, max_tokens=max_tokens, geom=geom, price_fn=price_one, cache=cache
                )
                assert rec is not None
                row["recommended"], row["recommended_tokens"] = rec
            rows.append(row)
        res = {"engine": "mlx-vlm", "images": rows, "source": "stub"}
        if max_tokens is not None:
            res["max_tokens"] = max_tokens
        return res

    app = FastAPI()
    app.state.router_instance = SimpleNamespace(
        get_loaded_models=lambda: {"qwen4-test": fake_provider}
    )
    app.include_router(model_ops_router)
    client = TestClient(app)

    with patch.object(image_plan, "_plan_mlx", side_effect=fake_plan_mlx):
        # Without max_tokens: legacy shape preserved
        r1 = client.post("/v1/models/qwen4-test/image-plan", json={"sizes": [[1024, 1024]]})
        assert r1.status_code == 200
        d1 = r1.json()
        assert "max_tokens" not in d1
        assert "recommended" not in d1["images"][0]
        assert d1["images"][0]["tokens"] == 1026

        # With max_tokens=256 on 1024x1024: backs off from 512x512 (258t) so recommended_tokens <= 256
        r2 = client.post(
            "/v1/models/qwen4-test/image-plan",
            json={"sizes": [[1024, 1024], [1280, 960]], "max_tokens": 256},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["max_tokens"] == 256
        assert d2["images"][0]["recommended_tokens"] <= 256
        assert d2["images"][1]["recommended"] == [576, 448]
        assert d2["images"][1]["recommended_tokens"] == 254


def test_preset_io_system_media_roundtrip_and_sparse_diff():
    raw_bytes = b"\x89PNG\r\n\x1a\nfake"
    b64 = base64.b64encode(raw_bytes).decode()
    rec = preset_io.normalize_preset({
        "name": "Avatar",
        "system_prompt": "You are Babushka.",
        "params": {"temperature": 0.7},
        "system_media": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}
        ],
    })
    serialized = preset_io.serialize_preset_json(rec)
    parsed = preset_io.parse_preset_json(serialized)
    assert parsed.system_media is not None
    assert len(parsed.system_media) == 1
    assert parsed.system_media[0]["source"]["data"] == b64

    # Text-only preset omits system_media key from JSON
    plain = preset_io.normalize_preset({"name": "Plain", "system_prompt": "Hi", "params": {}})
    assert "system_media" not in preset_io.serialize_preset_json(plain)

    # Markdown import (system_media=None) does NOT mark media_changed against stored preset with media
    import hashlib
    sha = hashlib.sha256(raw_bytes).hexdigest()
    existing = {
        "name": "Avatar",
        "system_prompt": "You are Babushka.",
        "params": {"temperature": 0.7},
        "system_media": [
            {"type": "image", "source": {"type": "url", "url": f"/v1/presets/p1/system-media/{sha}", "media_id": sha}}
        ],
    }
    md_rec = preset_io.parse_preset_markdown("---\nname: Avatar\nparams:\n  temperature: 0.7\n---\n\nYou are Babushka.\n")
    plan_md = preset_io.plan_import([md_rec], [existing])
    assert plan_md.items[0].changed is False
    assert plan_md.items[0].media_changed is False

    # Same bytes via base64 vs stored media_id sha256 => unchanged
    plan_same = preset_io.plan_import([parsed], [existing])
    assert plan_same.items[0].changed is False

    # Different bytes => media_changed True
    other_b64 = base64.b64encode(b"different-bytes").decode()
    other_rec = preset_io.normalize_preset({
        "name": "Avatar",
        "system_prompt": "You are Babushka.",
        "params": {"temperature": 0.7},
        "system_media": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": other_b64}}
        ],
    })
    plan_diff = preset_io.plan_import([other_rec], [existing])
    assert plan_diff.items[0].changed is True
    assert plan_diff.items[0].media_changed is True
    assert "System media" in preset_io.format_item_diff(plan_diff.items[0])
