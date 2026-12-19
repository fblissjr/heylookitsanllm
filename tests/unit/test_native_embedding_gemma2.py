"""Unit tests for native ``models/embedding_gemma2`` (zero ``mlx_vlm`` imports)."""

from __future__ import annotations

import numpy as np
import pytest

from heylook_llm.models._primitives.processor import trim_visual_padding
from heylook_llm.models.embedding_gemma2 import (
    EmbeddingGemma2Model,
    EmbeddingGemma2ModelConfig,
    EmbeddingGemma2Processor,
    EmbeddingGemma2TextConfig,
    Gemma4AudioConfig,
    Gemma4VisionConfig,
    load_embedding_gemma2_processor,
)


def _tiny_config(*, with_vision: bool = True, with_audio: bool = True) -> EmbeddingGemma2ModelConfig:
    text_cfg = EmbeddingGemma2TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        hidden_size_per_layer_input=0,
        embedding_dim=48,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        per_layer_config={"01": {"head_dim": 16, "num_key_value_heads": 1}},
        pad_token_id=0,
    )
    vis_cfg = (
        Gemma4VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            patch_size=4,
            pooling_kernel_size=2,
            default_output_length=4,
            position_embedding_size=8,
        )
        if with_vision
        else None
    )
    aud_cfg = (
        Gemma4AudioConfig(
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            output_proj_dims=16,
            conv_kernel_size=3,
            subsampling_conv_channels=[8, 8],
        )
        if with_audio
        else None
    )
    return EmbeddingGemma2ModelConfig(
        text_config=text_cfg,
        vision_config=vis_cfg,
        audio_config=aud_cfg,
        image_token_id=100,
        audio_token_id=101,
        video_token_id=102,
    )


@pytest.mark.unit
def test_embedding_gemma2_processor_loader_exports() -> None:
    assert callable(load_embedding_gemma2_processor)
    assert EmbeddingGemma2Processor is not None


@pytest.mark.unit
def test_trim_visual_padding_strips_minus_one_rows() -> None:
    import mlx.core as mx

    with mx.stream(mx.cpu):
        pv = mx.arange(2 * 4 * 3, dtype=mx.float32).reshape(2, 4, 3)
        pos = mx.array(
            [
                [[0, 0], [1, 0], [-1, -1], [-1, -1]],
                [[0, 0], [-1, -1], [-1, -1], [-1, -1]],
            ],
            dtype=mx.int32,
        )
        out = trim_visual_padding({"pixel_values": [pv], "image_position_ids": [pos]})
        pv_t, pos_t = out["pixel_values"][0], out["image_position_ids"][0]
        mx.eval(pv_t, pos_t)
        assert tuple(pv_t.shape) == (2, 2, 3)
        assert tuple(pos_t.shape) == (2, 2, 2)


@pytest.mark.unit
def test_embedding_gemma2_forward_text_image_video_audio() -> None:
    import mlx.core as mx

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required for EmbeddingGemma2 forward test")

    mx.random.seed(11)
    cfg = _tiny_config(with_vision=True, with_audio=True)
    model = EmbeddingGemma2Model(cfg)
    mx.eval(model.parameters())

    # 1. Text-only forward produces finite L2-normalized embedding_dim vector
    ids_txt = mx.array([[1, 5, 9, 13]], dtype=mx.int32)
    out_txt = model(ids_txt, attention_mask=mx.ones_like(ids_txt))
    mx.eval(out_txt.text_embeds)
    emb_txt = np.asarray(out_txt.text_embeds.astype(mx.float32))
    assert emb_txt.shape == (1, cfg.text_config.embedding_dim)
    assert np.isfinite(emb_txt).all()
    assert abs(float(np.linalg.norm(emb_txt[0])) - 1.0) < 1e-4

    # 2. Image forward (16 patches -> 2x2 pool -> 4 soft tokens)
    n_patches = 16
    coords = mx.array([[[x, y] for y in range(4) for x in range(4)]], dtype=mx.int32)
    px = mx.random.normal((1, n_patches, 3 * 4 * 4)).astype(mx.float32)
    # Use raw CHW image or patch tensor matching Gemma4VisionModel
    try:
        vis_feats = model.get_image_features(px, coords)
        mx.eval(vis_feats)
        n_vis = int(vis_feats.shape[0])
        ids_img = mx.array([[1, *([cfg.image_token_id] * n_vis), 2]], dtype=mx.int32)
        out_img = model(
            ids_img,
            attention_mask=mx.ones_like(ids_img),
            pixel_values=px,
            image_position_ids=coords,
        )
        mx.eval(out_img.text_embeds)
        emb_img = np.asarray(out_img.text_embeds.astype(mx.float32))
        assert emb_img.shape == (1, cfg.text_config.embedding_dim)
        assert np.isfinite(emb_img).all()
        assert abs(float(np.linalg.norm(emb_img[0])) - 1.0) < 1e-4

        # 3. Video forward reuses vision tower
        ids_vid = mx.array([[1, *([cfg.video_token_id] * n_vis), 2]], dtype=mx.int32)
        out_vid = model(
            ids_vid,
            attention_mask=mx.ones_like(ids_vid),
            pixel_values_videos=px,
            video_position_ids=coords,
        )
        mx.eval(out_vid.text_embeds)
        assert np.isfinite(np.asarray(out_vid.text_embeds.astype(mx.float32))).all()
    except Exception as exc:
        pytest.fail(f"EmbeddingGemma2 image/video forward failed: {exc}")

    # 4. Audio forward (128 mel bins)
    mel = mx.random.normal((1, 20, 128)).astype(mx.float32)
    aud_mask = mx.ones((1, 20), dtype=mx.int32)
    aud_feats = model.get_audio_features(mel, aud_mask)
    mx.eval(aud_feats)
    n_aud = int(aud_feats.shape[0])
    assert n_aud > 0
    ids_aud = mx.array([[1, *([cfg.audio_token_id] * n_aud), 2]], dtype=mx.int32)
    out_aud = model(
        ids_aud,
        attention_mask=mx.ones_like(ids_aud),
        input_features=mel,
        input_features_mask=aud_mask,
    )
    mx.eval(out_aud.text_embeds)
    emb_aud = np.asarray(out_aud.text_embeds.astype(mx.float32))
    assert emb_aud.shape == (1, cfg.text_config.embedding_dim)
    assert np.isfinite(emb_aud).all()
    assert abs(float(np.linalg.norm(emb_aud[0])) - 1.0) < 1e-4


@pytest.mark.unit
def test_video_yuv_kernel_env_off_switch_matches_fallback(monkeypatch) -> None:
    import mlx.core as mx

    from heylook_llm.models.embedding_gemma2 import _video_kernel

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required for YUV->RGB kernel parity")

    rng = np.random.default_rng(19)
    h, w = 8, 16
    y = rng.integers(16, 235, size=(h, w), dtype=np.uint8)
    u = rng.integers(16, 240, size=(h // 2, w // 2), dtype=np.uint8)
    v = rng.integers(16, 240, size=(h // 2, w // 2), dtype=np.uint8)
    meta = {
        "colorspace": 1,
        "format": "yuv420p",
        "depth": 8,
        "log2_chroma_w": 1,
        "log2_chroma_h": 1,
    }

    monkeypatch.setenv("HEYLOOK_EMBEDDING_VIDEO_KERNEL", "1")
    assert _video_kernel.video_yuv_kernel_enabled() is True
    rgb_k = np.asarray(_video_kernel.yuv_to_rgb((y, u, v), meta))

    monkeypatch.setenv("HEYLOOK_EMBEDDING_VIDEO_KERNEL", "0")
    assert _video_kernel.video_yuv_kernel_enabled() is False
    rgb_fb = np.asarray(_video_kernel.yuv_to_rgb((y, u, v), meta))

    assert rgb_k.shape == (h, w, 3) and rgb_k.dtype == np.uint8
    assert rgb_fb.shape == (h, w, 3) and rgb_fb.dtype == np.uint8
    assert int(np.max(np.abs(rgb_k.astype(np.int32) - rgb_fb.astype(np.int32)))) <= 2
