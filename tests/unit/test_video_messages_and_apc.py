"""Unit tests for Phase 4 native video inputs on /v1/messages and /v1/cache/warm,
capability/contract derivation, SQLite persistence + Range serving,
prefix-scoped video APC, and mixed image+video VisionFeatureCache."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from heylook_llm.capabilities import infer_model_capabilities
from heylook_llm.config import (
    ChatMessage,
    ChatRequest,
    InputVideo,
    MLXModelConfig,
    VideoContentPart,
)
from heylook_llm.conversation_api import serve_media_blob_response
from heylook_llm.conversation_generate_api import _MEDIA_CAPS, _media_ids_for_wire, _wire_content
from heylook_llm.db import _externalize_media, normalize_blocks
from heylook_llm.providers.base import InvalidGenerationRequest
from heylook_llm.providers.common.batch_vision import BatchVisionProcessor
from heylook_llm.providers.common.loader_routing import serves_video_for_config
from heylook_llm.providers.common.video_input import prepare_video_inputs
from heylook_llm.providers.common.vlm_inputs import content_for_template, extract_video_parts
from heylook_llm.providers.mlx_describe import _vision as describe_mlx_vision
from heylook_llm.schema.content_blocks import VideoBlock
from heylook_llm.schema.converters import to_chat_request, warm_to_chat_request
from heylook_llm.schema.messages import CacheWarmRequest, MessageCreateRequest


def _make_jpeg_b64(color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> str:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_qwen4_dir(tmp_path: Path, *, with_video: bool = True) -> Path:
    model_dir = tmp_path / "qwen4-test"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "vision_config": {
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                },
                "text_config": {"hidden_size": 4096},
            }
        )
    )
    (model_dir / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "patch_size": 16,
                "merge_size": 2,
                "size": {"shortest_edge": 65536, "longest_edge": 16777216},
            }
        )
    )
    if with_video:
        (model_dir / "video_preprocessor_config.json").write_text(
            json.dumps(
                {
                    "patch_size": 16,
                    "merge_size": 2,
                    "temporal_patch_size": 2,
                    "fps": 2,
                }
            )
        )
    return model_dir


# ---------------------------------------------------------------------------
# 1. Schema & Converters
# ---------------------------------------------------------------------------


def test_video_block_frames_burst_converts_to_input_video():
    f1 = _make_jpeg_b64((255, 0, 0), (64, 64))
    f2 = _make_jpeg_b64((0, 255, 0), (64, 64))
    req = MessageCreateRequest.model_validate(
        {
            "model": "qwen4",
            "max_tokens": 32,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "source": {
                                "type": "frames",
                                "frames": [
                                    {"media_type": "image/jpeg", "data": f1},
                                    {"media_type": "image/jpeg", "data": f2},
                                ],
                                "fps": 2.0,
                            },
                        },
                        {"type": "text", "text": "What changed?"},
                    ],
                }
            ],
        }
    )
    chat_req = to_chat_request(req)
    parts = chat_req.messages[0].content
    assert isinstance(parts, list)
    assert len(parts) == 2
    assert parts[0].type == "input_video"
    assert parts[0].input_video.fps == 2.0
    assert len(parts[0].input_video.frames) == 2
    assert parts[0].input_video.frames[0].startswith("data:image/jpeg;base64,")
    assert parts[1].type == "text"

    # Also accepted on CacheWarmRequest with open_final_user_turn=True
    warm = CacheWarmRequest.model_validate(
        {
            "model": "qwen4",
            "open_final_user_turn": True,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "source": {
                                "type": "frames",
                                "frames": [
                                    {"media_type": "image/jpeg", "data": f1},
                                    {"media_type": "image/jpeg", "data": f2},
                                ],
                                "fps": 2.0,
                            },
                        }
                    ],
                }
            ],
        }
    )
    warm_chat = warm_to_chat_request(warm)
    assert warm_chat.warm_only is True
    assert warm_chat.open_final_user_turn is True
    assert warm_chat.messages[0].content[0].type == "input_video"


def test_video_block_base64_and_url_and_flat_variants():
    clip_b64 = base64.b64encode(b"\x00\x00\x00\x18ftypmp42").decode("ascii")
    b64_block = VideoBlock.model_validate(
        {
            "type": "video",
            "source": {"type": "base64", "media_type": "video/mp4", "data": clip_b64, "fps": 1.5},
        }
    )
    assert b64_block.source_type == "base64"
    assert b64_block.media_type == "video/mp4"
    assert b64_block.fps == 1.5

    url_block = VideoBlock.model_validate(
        {"type": "video", "source": {"type": "url", "url": "https://example.com/demo.mp4"}}
    )
    assert url_block.source_type == "url"
    assert url_block.url == "https://example.com/demo.mp4"


def test_video_block_rejects_invalid_payloads():
    f1 = _make_jpeg_b64((10, 20, 30))
    # Empty frames
    with pytest.raises(ValidationError):
        VideoBlock.model_validate({"type": "video", "source": {"type": "frames", "frames": []}})
    # >64 frames
    with pytest.raises(ValidationError):
        VideoBlock.model_validate(
            {
                "type": "video",
                "source": {
                    "type": "frames",
                    "frames": [{"media_type": "image/jpeg", "data": f1}] * 65,
                },
            }
        )
    # Non-image frame MIME
    with pytest.raises(ValidationError):
        VideoBlock.model_validate(
            {
                "type": "video",
                "source": {
                    "type": "frames",
                    "frames": [{"media_type": "text/plain", "data": f1}],
                },
            }
        )
    # Invalid fps
    with pytest.raises(ValidationError):
        VideoBlock.model_validate(
            {
                "type": "video",
                "source": {
                    "type": "frames",
                    "frames": [{"media_type": "image/jpeg", "data": f1}],
                    "fps": 0.0,
                },
            }
        )
    # Non-video MIME on base64 clip
    with pytest.raises(ValidationError):
        VideoBlock.model_validate(
            {
                "type": "video",
                "source": {"type": "base64", "media_type": "image/png", "data": f1},
            }
        )


# ---------------------------------------------------------------------------
# 2. Video Input Preparation
# ---------------------------------------------------------------------------


def test_prepare_video_inputs_frames_burst_and_mismatch_alignment():
    bvp = BatchVisionProcessor(max_workers=2)
    f1 = f"data:image/jpeg;base64,{_make_jpeg_b64((255, 0, 0), (64, 32))}"
    f2 = f"data:image/jpeg;base64,{_make_jpeg_b64((0, 0, 255), (96, 64))}"  # mismatched size
    vp1 = InputVideo(frames=[f1, f2], fps=2.0)
    vp2 = InputVideo(frames=[f1, f2], fps=4.0)

    with prepare_video_inputs([vp1, vp2], bvp) as prepped:
        assert len(prepped) == 2
        assert prepped[0].is_frames is True
        assert isinstance(prepped[0].value, np.ndarray)
        # Aligned to frame 0 size (width=64, height=32) -> (T=2, C=3, H=32, W=64)
        assert prepped[0].value.shape == (2, 3, 32, 64)
        assert prepped[0].value.dtype == np.uint8
        assert prepped[0].fps == 2.0
        assert prepped[1].fps == 4.0
        assert prepped[0].content_key != prepped[1].content_key


def test_prepare_video_inputs_base64_clip_cleanup_and_local_path_refusal():
    bvp = BatchVisionProcessor(max_workers=1)
    clip_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    vp = InputVideo(
        data=base64.b64encode(clip_bytes).decode("ascii"),
        media_type="video/mp4",
        fps=1.0,
    )
    saved_path: Path | None = None
    with prepare_video_inputs([vp], bvp) as prepped:
        assert len(prepped) == 1
        assert prepped[0].is_frames is False
        saved_path = Path(prepped[0].value)
        assert saved_path.exists()
        assert saved_path.suffix == ".mp4"
        assert saved_path.read_bytes() == clip_bytes
    assert saved_path is not None and not saved_path.exists()

    # Local file path must be rejected loudly
    with pytest.raises(InvalidGenerationRequest):
        with prepare_video_inputs([InputVideo(url="/etc/passwd")], bvp):
            pass


# ---------------------------------------------------------------------------
# 3. Capabilities, Vision Contract & Template Content Helpers
# ---------------------------------------------------------------------------


def test_serves_video_and_capabilities_and_vision_contract(tmp_path: Path):
    qwen_video_dir = _make_qwen4_dir(tmp_path / "with_vid", with_video=True)
    qwen_no_video_dir = _make_qwen4_dir(tmp_path / "no_vid", with_video=False)

    cfg_video = MLXModelConfig(model_path=str(qwen_video_dir), modalities=["text", "vision"])
    cfg_no_video = MLXModelConfig(model_path=str(qwen_no_video_dir), modalities=["text", "vision"])

    assert serves_video_for_config("mlx", {"model_path": str(qwen_video_dir), "modalities": ["text", "vision"]}) is True
    assert serves_video_for_config("mlx", {"model_path": str(qwen_no_video_dir), "modalities": ["text", "vision"]}) is False
    assert serves_video_for_config("gguf", {"model_path": str(qwen_video_dir), "modalities": ["text", "vision"]}) is False

    caps_video = infer_model_capabilities(
        SimpleNamespace(id="qwen4-yes", provider="mlx", config=cfg_video)
    )
    caps_no_video = infer_model_capabilities(
        SimpleNamespace(id="qwen4-no", provider="mlx", config=cfg_no_video)
    )
    assert "video" in caps_video
    assert "video" not in caps_no_video

    v_yes = describe_mlx_vision("qwen4-yes", cfg_video.model_dump(), cfg_video)
    assert v_yes is not None and v_yes["supports_video"] is True
    assert v_yes["patch_align_px"] == 32
    assert v_yes["temporal_patch_size"] == 2
    v_no = describe_mlx_vision("qwen4-no", cfg_no_video.model_dump(), cfg_no_video)
    assert v_no is not None and v_no["supports_video"] is False


def test_vlm_inputs_extract_video_parts_and_content_for_template():
    msg = ChatMessage(
        role="user",
        content=[
            VideoContentPart(type="input_video", input_video=InputVideo(frames=["data:image/jpeg;base64,AA=="], fps=2.0)),
            {"type": "text", "text": "Describe motion"},
        ],
    )
    parts = extract_video_parts([msg])
    assert len(parts) == 1
    assert parts[0].fps == 2.0
    tpl = content_for_template(msg.content)
    assert tpl == [{"type": "video"}, {"type": "text", "text": "Describe motion"}]


# ---------------------------------------------------------------------------
# 4. Provider Refusals (GGUF & MLX)
# ---------------------------------------------------------------------------


def test_mlx_provider_refuses_video_on_unsupported_model_and_non_user_role():
    from heylook_llm.providers.mlx_provider import _has_video_parts, _non_user_video_roles

    user_vid = ChatMessage(
        role="user",
        content=[VideoContentPart(type="input_video", input_video=InputVideo(frames=["data:image/jpeg;base64,AA=="]))],
    )
    sys_vid = ChatMessage(
        role="system",
        content=[VideoContentPart(type="input_video", input_video=InputVideo(frames=["data:image/jpeg;base64,AA=="]))],
    )
    assert _has_video_parts([user_vid]) is True
    assert _non_user_video_roles([user_vid]) == []
    assert _non_user_video_roles([sys_vid]) == ["system"]


def test_llama_server_provider_refuses_video():
    from heylook_llm.providers.llama_server_provider import LlamaServerProvider

    provider = LlamaServerProvider.__new__(LlamaServerProvider)
    provider.model_id = "test-gguf"
    provider.config = {}
    provider._vendor_sampling = {}
    provider.loaded_chat_template = None
    req = ChatRequest(
        model="test-gguf",
        messages=[
            ChatMessage(
                role="user",
                content=[
                    VideoContentPart(
                        type="input_video",
                        input_video=InputVideo(frames=["data:image/jpeg;base64,AA=="]),
                    )
                ],
            )
        ],
    )
    with pytest.raises(InvalidGenerationRequest, match="video blocks"):
        provider._build_payload(req)


# ---------------------------------------------------------------------------
# 5. SQLite Persistence, Conversation Generate & HTTP Range Serving
# ---------------------------------------------------------------------------


def test_db_normalize_and_externalize_video_and_range_serve():
    import sqlite3

    clip_raw = b"0123456789abcdef"
    clip_b64 = base64.b64encode(clip_raw).decode("ascii")
    blocks = normalize_blocks(
        [
            {"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": clip_b64, "fps": 2.0}},
            {"type": "text", "text": "watch"},
        ]
    )
    assert blocks[0]["type"] == "video"

    with pytest.raises(ValueError):
        normalize_blocks([{"type": "video", "source": {"type": "frames", "frames": []}}])
    with pytest.raises(ValueError):
        normalize_blocks([{"type": "video", "source": {"type": "url", "url": "https://a/b.mp4", "fps": -1}}])

    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE media_blobs (conversation_id TEXT, id TEXT, media_type TEXT, data BLOB, created_at TEXT, PRIMARY KEY (conversation_id, id))"
    )
    ext = _externalize_media(conn, "conv-1", blocks, "2026-12-09T00:00:00Z")
    src = ext[0]["source"]
    assert src["type"] == "url"
    assert src["media_id"]
    assert src["fps"] == 2.0
    assert src["url"] == f"/v1/conversations/conv-1/media/{src['media_id']}"

    row = conn.execute("SELECT media_type, data FROM media_blobs WHERE id = ?", (src["media_id"],)).fetchone()
    assert row == ("video/mp4", clip_raw)

    # Range serving (206 Partial Content & 416)
    resp_full = serve_media_blob_response(row)
    assert resp_full.status_code == 200
    assert resp_full.headers["accept-ranges"] == "bytes"
    assert resp_full.body == clip_raw

    resp_part = serve_media_blob_response(row, range_header="bytes=4-7")
    assert resp_part.status_code == 206
    assert resp_part.body == b"4567"
    assert resp_part.headers["content-range"] == "bytes 4-7/16"

    resp_bad = serve_media_blob_response(row, range_header="bytes=99-120")
    assert resp_bad.status_code == 416

    # Wire conversion: video capability present vs absent
    assert _MEDIA_CAPS["video"] == "video"
    ids = _media_ids_for_wire([{"content_blocks": ext}], ["vision", "video"])
    assert ids == [src["media_id"]]

    dropped_keep = {"images": 0, "audio": 0}
    wire = _wire_content(ext, ["vision", "video"], dropped_keep, {src["media_id"]: row})
    assert isinstance(wire, list)
    assert wire[0]["type"] == "input_video"
    assert wire[0]["input_video"]["fps"] == 2.0
    assert wire[0]["input_video"]["media_type"] == "video/mp4"
    assert dropped_keep == {"images": 0, "audio": 0}  # no "video": 0 noise

    dropped_miss = {"images": 0, "audio": 0}
    wire_dropped = _wire_content(ext, ["vision"], dropped_miss, {})
    assert wire_dropped == "watch"
    assert dropped_miss == {"images": 0, "audio": 0, "video": 1}


# ---------------------------------------------------------------------------
# 6. Prefix-Scoped Video APC & Mixed Image + Video VisionFeatureCache (MLX)
# ---------------------------------------------------------------------------


def _require_mlx_metal():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")
    return mx


def test_find_logical_video_spans_and_prefix_salt_mixed_image_video():
    mx = _require_mlx_metal()
    from heylook_llm.providers.common import vlm_engine

    IMG_PAD = 901
    VID_PAD = 905
    cfg = SimpleNamespace(image_token_id=IMG_PAD, video_token_id=VID_PAD)
    model = SimpleNamespace(config=cfg, language_model=SimpleNamespace(config=cfg))

    # Prompt layout:
    # [0..3 text][4..7 IMG 0 (4 tok)][8..10 text + ts0][11..14 VID 0 grp0 (4 tok)][15..16 ts1][17..20 VID 0 grp1 (4 tok)][21..24 text]
    tokens = (
        [1, 2, 3, 4]
        + [IMG_PAD] * 4
        + [5, 6, 7]
        + [VID_PAD] * 4
        + [8, 9]
        + [VID_PAD] * 4
        + [10, 11, 12, 13]
    )
    vid_grid = mx.array([[2, 4, 4]], dtype=mx.int32)  # grid_t=2, 2 temporal runs of 4 tokens
    img_grid = mx.array([[1, 4, 4]], dtype=mx.int32)

    spans = vlm_engine.find_logical_video_spans(tokens, {VID_PAD}, vid_grid)
    assert spans == ((11, 21),)  # starts at grp0 (11), ends after grp1 (21)

    raw_img_only = {
        "pixel_values": mx.zeros((16, 3)),
        "image_grid_thw": img_grid,
    }
    raw_mixed_a = {
        "pixel_values": mx.zeros((16, 3)),
        "image_grid_thw": img_grid,
        "pixel_values_videos": mx.zeros((32, 3)),
        "video_grid_thw": vid_grid,
    }
    raw_mixed_b = {
        "pixel_values": mx.zeros((16, 3)),
        "image_grid_thw": img_grid,
        "pixel_values_videos": mx.ones((32, 3)),
        "video_grid_thw": vid_grid,
    }

    salt_img_only = vlm_engine.build_prefix_media_salt(
        tokens[:11], raw_img_only, model, None, per_image_keys=["avatar_sha"]
    )
    salt_mixed_a = vlm_engine.build_prefix_media_salt(
        tokens, raw_mixed_a, model, None, per_image_keys=["avatar_sha"], per_video_keys=["vid_a"]
    )
    salt_mixed_b = vlm_engine.build_prefix_media_salt(
        tokens, raw_mixed_b, model, None, per_image_keys=["avatar_sha"], per_video_keys=["vid_b"]
    )

    assert salt_img_only is not None
    assert salt_mixed_a is not None
    assert salt_mixed_b is not None
    # Before Video 0 starts (prefix len = 10), mixed request matches avatar-only salt!
    assert salt_mixed_a.salt_for_len(10) == salt_img_only.salt_for_len(10)
    assert salt_mixed_a.salt_for_len(10) == salt_mixed_b.salt_for_len(10)
    # After Video 0 completes (prefix len = 22), vid_a and vid_b diverge!
    assert salt_mixed_a.salt_for_len(22) != salt_mixed_b.salt_for_len(22)
    assert salt_mixed_a.salt_for_len(22) != salt_mixed_a.salt_for_len(10)


def test_prepare_qwen_per_media_features_mixed_image_video_and_prefix_skip():
    mx = _require_mlx_metal()
    from heylook_llm.providers.common.vision_feature_cache import (
        VisionFeatureCache,
        prepare_per_image_vision_features,
    )

    vit_calls: list[list[list[int]]] = []
    hidden_dim = 4

    class _PatchProj:
        weight = mx.zeros((hidden_dim, 3), dtype=mx.float32)

    class _VisionTower:
        spatial_merge_size = 2
        patch_embed = SimpleNamespace(proj=_PatchProj())

        def __call__(self, pixel_values: mx.array, grid_thw: mx.array):
            grids = [[int(x) for x in r] for r in grid_thw.tolist()]
            vit_calls.append(grids)
            out_rows = []
            off = 0
            for t, h, w in grids:
                p = t * h * w
                toks = p // 4
                val = mx.mean(pixel_values[off : off + p]).reshape(1, 1)
                out_rows.append(mx.broadcast_to(val, (toks, hidden_dim)))
                off += p
            return mx.concatenate(out_rows, axis=0), []

    class _FakeQwenModel:
        def __init__(self):
            self.vision_tower = _VisionTower()
            self.config = SimpleNamespace(
                vision_config=SimpleNamespace(out_hidden_size=hidden_dim, spatial_merge_size=2)
            )

        def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
            _ = kwargs.get("cached_image_features")
            return None

    model = _FakeQwenModel()
    cache = VisionFeatureCache(max_entries=16)

    # Order in prompt: Image 0 at (4, 8), Video 0 (grid_t=2 -> 8 tokens) at (12, 22)
    pv_img = mx.full((16, 3), 0.25, dtype=mx.float32)  # 4 tokens -> value 0.25
    img_grid = mx.array([[1, 4, 4]], dtype=mx.int32)
    pv_vid_a = mx.full((32, 3), 0.75, dtype=mx.float32)  # 8 tokens -> value 0.75
    vid_grid = mx.array([[2, 4, 4]], dtype=mx.int32)

    raw_a = {
        "pixel_values": pv_img,
        "image_grid_thw": img_grid,
        "pixel_values_videos": pv_vid_a,
        "video_grid_thw": vid_grid,
    }

    # Turn 1 (cold): encodes Image 0 and Video A, interleaves [Image 0 (4), Video A (8)] = 12 rows
    feats_a, cached_a, total_a = prepare_per_image_vision_features(
        model,
        raw_a,
        vision_cache=cache,
        per_image_keys=["avatar"],
        per_video_keys=["vid_a"],
        cached_prefix_len=0,
        image_spans=[(4, 8)],
        video_spans=[(12, 22)],
    )
    assert feats_a is not None
    assert feats_a.shape == (12, hidden_dim)
    assert cached_a == 0 and total_a == 2
    assert vit_calls == [[[1, 4, 4]], [[2, 4, 4]]]  # 1 call per miss for batch-invariant ViT cache
    assert mx.allclose(feats_a[:4], mx.full((4, hidden_dim), 0.25))
    assert mx.allclose(feats_a[4:], mx.full((8, hidden_dim), 0.75))

    # Turn 2: prefix covers Image 0 (cached_prefix_len=10 >= 8), NEW Video B (value 0.5)
    vit_calls.clear()
    pv_vid_b = mx.full((32, 3), 0.5, dtype=mx.float32)
    raw_b = {
        "pixel_values": pv_img,
        "image_grid_thw": img_grid,
        "pixel_values_videos": pv_vid_b,
        "video_grid_thw": vid_grid,
    }
    # Clear avatar from VisionFeatureCache to prove prefix skip works even without cache entry!
    cache.clear()
    feats_b, cached_b, total_b = prepare_per_image_vision_features(
        model,
        raw_b,
        vision_cache=cache,
        per_image_keys=["avatar"],
        per_video_keys=["vid_b"],
        cached_prefix_len=10,
        image_spans=[(4, 8)],
        video_spans=[(12, 22)],
    )
    assert feats_b is not None
    assert feats_b.shape == (12, hidden_dim)
    assert cached_b == 1 and total_b == 2
    assert vit_calls == [[[2, 4, 4]]]  # ONLY Video B encoded; avatar skipped!
    assert mx.allclose(feats_b[4:], mx.full((8, hidden_dim), 0.5))

    # Turn 3: same Video B + avatar covered by prefix -> zero ViT calls!
    vit_calls.clear()
    feats_b2, cached_b2, total_b2 = prepare_per_image_vision_features(
        model,
        raw_b,
        vision_cache=cache,
        per_image_keys=["avatar"],
        per_video_keys=["vid_b"],
        cached_prefix_len=10,
        image_spans=[(4, 8)],
        video_spans=[(12, 22)],
    )
    assert feats_b2 is not None
    assert cached_b2 == 2 and total_b2 == 2
    assert vit_calls == []
