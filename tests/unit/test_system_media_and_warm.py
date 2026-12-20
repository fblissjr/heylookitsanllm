"""Unit & route tests for Phase 2:
- Runtime template_supports_system_media probe and derived engine.vision contract
- Native `system` content block lists on POST /v1/messages (and HTTP 400 refusal on unsupported templates)
- POST /v1/cache/warm (system-only warm, open_final_user_turn=true, cancellation via DELETE /v1/requests/{id})
- Additive SQLite `system_media` persistence across conversations, presets, clone, and sparse-PATCH PUT /v1/presets/{id}
"""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from heylook_llm import db
from heylook_llm.chat_template_files import template_supports_system_media
from heylook_llm.config import ChatMessage, MLXModelConfig
from heylook_llm.conversation_api import conversation_router
from heylook_llm.conversation_generate_api import (
    _build_chat_request,
    _system_media_ids_for_wire,
    _system_media_placement,
)
from heylook_llm.messages_api import messages_router
from heylook_llm.preset_api import preset_router
from heylook_llm.providers.base import CacheReport, GenerationChunk
from heylook_llm.providers.common.vlm_inputs import (
    leading_user_image_prefix_tokens,
    render_warm_prompt,
)
from heylook_llm.providers.mlx_describe import _vision as mlx_describe_vision
from heylook_llm.providers.mlx_provider import _non_user_image_roles
from heylook_llm.request_registry import get_request_registry
from heylook_llm.schema.converters import to_chat_request
from heylook_llm.schema.messages import MessageCreateRequest

_TINY_PNG_B64 = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
).decode("ascii")

_TINY_PNG_B64_ALT = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\x60\x60\x60"
    b"\x00\x00\x00\x04\x00\x01\xf6\x17\x38\x55\x00\x00\x00\x00IEND\xaeB`\x82"
).decode("ascii")


# ---------------------------------------------------------------------------
# Template probe + derived engine.vision geometry
# ---------------------------------------------------------------------------

_SYSTEM_MEDIA_TEMPLATE = """\
{%- for message in messages -%}
<|im_start|>{{ message.role }}
{%- if message.content is string -%}
{{ message.content }}
{%- else -%}
{%- for item in message.content -%}
{%- if item.type == 'image' -%}<|vision_start|><|image_pad|><|vision_end|>
{%- elif item.type == 'text' -%}{{ item.text }}
{%- endif -%}
{%- endfor -%}
{%- endif -%}<|im_end|>
{%- endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
{%- endif -%}"""

_USER_ONLY_MEDIA_RAISES_TEMPLATE = """\
{%- for message in messages -%}
{%- if message.role == 'system' -%}
<|im_start|>system
{%- if message.content is string -%}{{ message.content }}
{%- else -%}
{%- for item in message.content -%}
{%- if item.type == 'image' -%}{{ raise_exception('System message cannot contain images.') }}
{%- elif item.type == 'text' -%}{{ item.text }}
{%- endif -%}
{%- endfor -%}
{%- endif -%}<|im_end|>
{%- else -%}
<|im_start|>{{ message.role }}
{%- if message.content is string -%}{{ message.content }}
{%- else -%}
{%- for item in message.content -%}
{%- if item.type == 'image' -%}<|vision_start|><|image_pad|><|vision_end|>
{%- elif item.type == 'text' -%}{{ item.text }}
{%- endif -%}
{%- endfor -%}
{%- endif -%}<|im_end|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
{%- endif -%}"""

# Mimics Gemma 4's trap: system branch emits a separator space for unknown blocks
# instead of <|image|>, so naive `s_img != s_txt` would falsely report True.
_SPACE_SEPARATOR_TRAP_TEMPLATE = """\
{%- for message in messages -%}
<|turn>{{ message.role }}
{%- if message.content is string -%}{{ message.content }}
{%- elif message.role == 'system' -%}
{%- for item in message.content -%}{% if item.type == 'text' %}{{ item.text }}{% endif %} {% endfor -%}
{%- else -%}
{%- for item in message.content -%}{% if item.type == 'image' %}<|image|>{% elif item.type == 'text' %}{{ item.text }}{% endif %}{% endfor -%}
{%- endif -%}<turn|>
{%- endfor -%}
{%- if add_generation_prompt -%}<|turn>model
{%- endif -%}"""


@pytest.mark.unit
class TestSystemMediaProbeAndVisionContract:
    def test_template_supports_system_media_distinguishes_all_shapes(self):
        assert template_supports_system_media(_SYSTEM_MEDIA_TEMPLATE) is True
        assert template_supports_system_media(_USER_ONLY_MEDIA_RAISES_TEMPLATE) is False
        assert template_supports_system_media(_SPACE_SEPARATOR_TRAP_TEMPLATE) is False
        assert template_supports_system_media("") is False
        assert template_supports_system_media(None) is False

    def test_mlx_describe_derives_qwen_and_gemma_vision_geometry(self, tmp_path: Path):
        qwen_dir = tmp_path / "qwen4"
        qwen_dir.mkdir()
        (qwen_dir / "config.json").write_text(json.dumps({
            "model_type": "qwen3_5_moe",
            "vision_config": {
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 2304,
            },
        }))
        (qwen_dir / "preprocessor_config.json").write_text(json.dumps({
            "patch_size": 16,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "size": {"shortest_edge": 65536, "longest_edge": 16777216},
        }))
        (qwen_dir / "chat_template.jinja").write_text(_SYSTEM_MEDIA_TEMPLATE)
        (qwen_dir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))

        cfg = MLXModelConfig(model_path=str(qwen_dir), modalities=["text", "vision"]).model_dump()
        vision = mlx_describe_vision("qwen4", cfg)
        assert vision == {
            "supports_system_media": True,
            "supports_video": False,
            "patch_align_px": 32,
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "native_grid_px": 768,
            "temporal_patch_size": 2,
            "max_soft_tokens": None,
            "supported_soft_tokens": None,
        }

        gemma_dir = tmp_path / "gemma4"
        gemma_dir.mkdir()
        (gemma_dir / "config.json").write_text(json.dumps({
            "model_type": "gemma4",
            "vision_config": {
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "default_output_length": 280,
            },
        }))
        (gemma_dir / "processor_config.json").write_text(json.dumps({
            "image_processor": {
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "max_soft_tokens": 280,
                "size": {"height": 224, "width": 224},
            },
        }))
        (gemma_dir / "chat_template.jinja").write_text(_SPACE_SEPARATOR_TRAP_TEMPLATE)
        (gemma_dir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<turn|>"}))

        g_cfg = MLXModelConfig(model_path=str(gemma_dir), modalities=["text", "vision"]).model_dump()
        g_vision = mlx_describe_vision("gemma4", g_cfg)
        assert g_vision == {
            "supports_system_media": False,
            "supports_video": False,
            "patch_align_px": 48,
            "min_pixels": None,
            "max_pixels": None,
            "native_grid_px": None,
            "temporal_patch_size": None,
            "max_soft_tokens": 280,
            "supported_soft_tokens": [70, 140, 280, 560, 1120],
        }

        text_dir = tmp_path / "text_only"
        text_dir.mkdir()
        (text_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        t_cfg = MLXModelConfig(model_path=str(text_dir), modalities=["text"]).model_dump()
        assert mlx_describe_vision("text_only", t_cfg) is None


# ---------------------------------------------------------------------------
# Messages schema + converters + non-user image guard + warm prompt rendering
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestSystemMediaWireAndWarmRender:
    def test_system_block_list_preserves_interleaved_order(self):
        req = MessageCreateRequest.model_validate({
            "model": "qwen4",
            "system": [
                {"type": "text", "text": "Your portrait:"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _TINY_PNG_B64}},
                {"type": "text", "text": "Stay concise."},
            ],
            "messages": [{"role": "user", "content": "Hello"}],
        })
        chat_req = to_chat_request(req)
        assert chat_req.messages[0].role == "system"
        parts = chat_req.messages[0].content
        assert isinstance(parts, list)
        assert [p.type for p in parts] == ["text", "image_url", "text"]
        assert parts[0].text == "Your portrait:"
        assert parts[1].image_url.url.startswith("data:image/png;base64,")
        assert parts[2].text == "Stay concise."

    def test_text_only_system_block_list_flattens_to_string(self):
        req = MessageCreateRequest.model_validate({
            "model": "qwen4",
            "system": [{"type": "text", "text": "Be helpful."}],
            "messages": [{"role": "user", "content": "Hi"}],
        })
        chat_req = to_chat_request(req)
        assert chat_req.messages[0].content == "Be helpful."

    def test_non_user_image_roles_respects_allow_system(self):
        msgs = [
            ChatMessage(role="system", content=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]),
            ChatMessage(role="user", content="hi"),
        ]
        assert _non_user_image_roles(msgs, allow_system=False) == ["system"]
        assert _non_user_image_roles(msgs, allow_system=True) == []

        assistant_img = [
            ChatMessage(role="assistant", content=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]),
        ]
        assert _non_user_image_roles(assistant_img, allow_system=True) == ["assistant"]

    def test_render_warm_prompt_open_user_and_system_only(self):
        import jinja2

        tmpl = jinja2.Template(_SYSTEM_MEDIA_TEMPLATE)

        def render(msgs):
            return tmpl.render(messages=msgs, add_generation_prompt=True)

        # Case 1: open_final_user_turn=True leaves image-only user turn open before <|im_end|>
        warm_open = render_warm_prompt(
            [
                {"role": "system", "content": [{"type": "text", "text": "Bio:"}, {"type": "image"}]},
                {"role": "user", "content": [{"type": "image"}]},
            ],
            render,
            open_final_user_turn=True,
        )
        live_full = render([
            {"role": "system", "content": [{"type": "text", "text": "Bio:"}, {"type": "image"}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "[cues: waving]\nHi!"}]},
        ])
        assert warm_open.endswith("<|vision_end|>")
        assert live_full.startswith(warm_open)

        # Case 2: system-only warm (messages=[]) works even on templates requiring a user turn
        strict_tmpl = jinja2.Template(
            "{% if messages[-1].role != 'user' %}{{ 1 / 0 }}{% endif %}" + _SYSTEM_MEDIA_TEMPLATE
        )
        warm_sys = render_warm_prompt(
            [{"role": "system", "content": "Be brief."}],
            lambda m: strict_tmpl.render(messages=m, add_generation_prompt=True),
            open_final_user_turn=False,
        )
        live_turn1 = strict_tmpl.render(
            messages=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello"}],
            add_generation_prompt=True,
        )
        assert warm_sys == "<|im_start|>systemBe brief.<|im_end|><|im_start|>user"
        assert live_turn1.startswith(warm_sys)


# ---------------------------------------------------------------------------
# POST /v1/cache/warm route + cancellation + validation
# ---------------------------------------------------------------------------

def _make_warm_app(provider) -> FastAPI:
    app = FastAPI()
    app.include_router(messages_router)
    router = MagicMock()
    router.get_provider.return_value = provider
    router.app_config.get_model_config.return_value = None
    app.state.router_instance = router
    return app


@pytest.mark.unit
class TestCacheWarmRoute:
    def test_warm_system_only_and_open_final_user_turn(self):
        seen_requests = []

        class FakeProvider:
            model_id = "qwen4"

            def check_capacity(self):
                pass

            def create_chat_completion(self, chat_req, abort_event=None):
                seen_requests.append(chat_req)
                yield GenerationChunk(
                    text="",
                    token=None,
                    finish_reason="length",
                    prompt_tokens=180,
                    generation_tokens=0,
                    cache=CacheReport(
                        prompt_tokens=180,
                        cached_tokens=120,
                        outcome="reused",
                        vision_cached_images=1,
                        vision_total_images=2,
                    ),
                )

        client = TestClient(_make_warm_app(FakeProvider()))

        # System-only warm (messages=[])
        r1 = client.post(
            "/v1/cache/warm",
            headers={"X-Request-ID": "warm-sys-1"},
            json={
                "model": "qwen4",
                "system": [
                    {"type": "text", "text": "Avatar:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _TINY_PNG_B64}},
                ],
                "messages": [],
                "open_final_user_turn": False,
            },
        )
        assert r1.status_code == 200
        assert r1.headers["x-request-id"] == "warm-sys-1"
        body1 = r1.json()
        assert body1["status"] == "warmed"
        assert body1["prompt_tokens"] == 180
        assert body1["cached_tokens"] == 120
        assert body1["processed_tokens"] == 60
        assert body1["vision_cached_images"] == 1
        assert body1["vision_total_images"] == 2
        assert seen_requests[0].warm_only is True
        assert seen_requests[0].open_final_user_turn is False
        assert len(seen_requests[0].messages) == 1
        assert seen_requests[0].messages[0].role == "system"

        # Open trailing user turn (pending webcam image during STT)
        r2 = client.post(
            "/v1/cache/warm",
            json={
                "model": "qwen4",
                "system": "Be brief.",
                "messages": [
                    {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _TINY_PNG_B64}}]},
                ],
                "open_final_user_turn": True,
            },
        )
        assert r2.status_code == 200
        assert r2.json()["open_final_user_turn"] is True
        assert seen_requests[1].open_final_user_turn is True

    def test_warm_validation_and_cancellation(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingProvider:
            model_id = "qwen4"

            def check_capacity(self):
                pass

            def create_chat_completion(self, chat_req, abort_event=None):
                started.set()
                for _ in range(100):
                    if abort_event is not None and abort_event.is_set():
                        return
                    if release.is_set():
                        break
                    time.sleep(0.01)
                yield GenerationChunk(text="", finish_reason="length", prompt_tokens=10)

        client = TestClient(_make_warm_app(BlockingProvider()))

        # Empty system + empty messages -> 400
        assert client.post("/v1/cache/warm", json={"model": "qwen4", "messages": []}).status_code == 400
        # open_final_user_turn=True with messages=[] -> 400
        assert client.post(
            "/v1/cache/warm",
            json={"model": "qwen4", "system": "hi", "messages": [], "open_final_user_turn": True},
        ).status_code == 400
        # open_final_user_turn=True with trailing assistant -> 400
        assert client.post(
            "/v1/cache/warm",
            json={
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
                "open_final_user_turn": True,
            },
        ).status_code == 400

        # Cooperative cancellation via request_registry (same path DELETE /v1/requests/{id} calls)
        result = {}

        def _run():
            result["resp"] = client.post(
                "/v1/cache/warm",
                headers={"X-Request-ID": "warm-cancel-1"},
                json={"model": "qwen4", "system": "hi", "messages": []},
            )

        t = threading.Thread(target=_run)
        t.start()
        assert started.wait(timeout=3.0)
        assert get_request_registry().cancel("warm-cancel-1") == 1
        t.join(timeout=3.0)
        assert result["resp"].status_code == 200
        assert result["resp"].json()["status"] == "aborted"


# ---------------------------------------------------------------------------
# Additive SQLite system_media CRUD + cross-owner copy + sparse-PATCH presets
# ---------------------------------------------------------------------------

def _make_store_app(store: db.Store) -> FastAPI:
    app = FastAPI()
    app.state.db = store
    app.include_router(conversation_router)
    app.include_router(preset_router)
    return app


@pytest.mark.unit
@pytest.mark.asyncio
async def test_system_media_store_presets_sparse_patch_and_cross_owner_copy(tmp_path: Path):
    store = await db.get_connection(tmp_path / "test.db")
    try:
        app = _make_store_app(store)
        client = TestClient(app)

        img_block = {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": _TINY_PNG_B64},
        }

        # 1. Create preset with system_media
        pr = client.post("/v1/presets", json={
            "name": "AvatarPreset",
            "system_prompt": "You are an avatar.",
            "system_media": [img_block],
            "params": {"temperature": 0.7},
        })
        assert pr.status_code == 201
        preset = pr.json()
        assert len(preset["system_media"]) == 1
        preset_url = preset["system_media"][0]["source"]["url"]
        assert preset_url.startswith(f"/v1/presets/{preset['id']}/system-media/")

        # Serve endpoint returns PNG with nosniff + immutable headers
        blob_resp = client.get(preset_url)
        assert blob_resp.status_code == 200
        assert blob_resp.headers["x-content-type-options"] == "nosniff"
        assert blob_resp.content == base64.b64decode(_TINY_PNG_B64)

        # 2. Sparse-PATCH contract: PUT /v1/presets/{id} omitting system_media PRESERVES it
        pr_upd = client.put(f"/v1/presets/{preset['id']}", json={
            "name": "AvatarPreset",
            "system_prompt": "Updated prompt only.",
        })
        assert pr_upd.status_code == 200
        assert len(pr_upd.json()["system_media"]) == 1
        assert pr_upd.json()["system_media"][0]["source"]["url"] == preset_url

        # 3. Cross-owner copy: apply preset's system_media URL onto a conversation
        cr = client.post("/v1/conversations", json={
            "title": "Avatar Chat",
            "system_prompt": "Updated prompt only.",
            "system_media": pr_upd.json()["system_media"],
        })
        assert cr.status_code == 201
        conv = cr.json()
        assert len(conv["system_media"]) == 1
        conv_url = conv["system_media"][0]["source"]["url"]
        assert conv_url.startswith(f"/v1/conversations/{conv['id']}/system-media/")
        assert client.get(conv_url).content == base64.b64decode(_TINY_PNG_B64)

        # 4. Clearing preset system_media with [] works and leaves conversation copy intact
        pr_clr = client.put(f"/v1/presets/{preset['id']}", json={"system_media": []})
        assert pr_clr.status_code == 200
        assert pr_clr.json()["system_media"] == []
        assert client.get(preset_url).status_code == 404
        assert client.get(conv_url).status_code == 200

        # 5. Clone conversation copies system_media independently
        cloned = client.post(f"/v1/conversations/{conv['id']}/clone", json={}).json()
        assert len(cloned["system_media"]) == 1
        cloned_url = cloned["system_media"][0]["source"]["url"]
        assert cloned_url.startswith(f"/v1/conversations/{cloned['id']}/system-media/")
        assert client.get(cloned_url).content == base64.b64decode(_TINY_PNG_B64)

        # 6. conversation_generate_api capability gating + dropped_media disclosure
        conv_full = await db.get_conversation(store, conv["id"])
        assert conv_full is not None
        # Supporting model fetches and wires system image
        ids_sup = _system_media_ids_for_wire(conv_full, ["chat", "vision", "system_media"])
        assert len(ids_sup) == 1
        blobs = await db.get_system_media_blobs(store, "conversation", conv["id"], ids_sup)
        dropped_sup = {"images": 0, "audio": 0}
        req_sup = _build_chat_request(
            conv_full,
            [{"role": "user", "content_blocks": [{"type": "text", "text": "Hi"}]}],
            ["chat", "vision", "system_media"],
            "qwen4",
            {},
            continuing=False,
            dropped=dropped_sup,
            media={},
            system_media_blobs=blobs,
        )
        assert dropped_sup == {"images": 0, "audio": 0}
        assert req_sup.messages[0].role == "system"
        assert isinstance(req_sup.messages[0].content, list)
        assert [p.type for p in req_sup.messages[0].content] == ["text", "image_url"]

        # Vision-only model (without native system_media) hoists system images to the
        # start of the first user turn (keeping role="system" plain text, zero drops).
        ids_vis = _system_media_ids_for_wire(conv_full, ["chat", "vision"])
        assert ids_vis == ids_sup
        vis_rows = [
            {
                "role": "user",
                "content_blocks": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _TINY_PNG_B64_ALT}},
                    {"type": "text", "text": "Hi"},
                ],
            },
            {"role": "assistant", "content_blocks": [{"type": "text", "text": "Hello"}]},
            {"role": "user", "content_blocks": [{"type": "text", "text": "Follow up"}]},
        ]
        assert _system_media_placement(conv_full, vis_rows, ["chat", "vision"]) == "first_user"
        dropped_vis = {"images": 0, "audio": 0}
        req_vis = _build_chat_request(
            conv_full,
            vis_rows,
            ["chat", "vision"],
            "gemma4-vision",
            {},
            continuing=False,
            dropped=dropped_vis,
            media={},
            system_media_blobs=blobs,
        )
        assert dropped_vis == {"images": 0, "audio": 0}
        assert req_vis.messages[0].role == "system"
        assert req_vis.messages[0].content == "Updated prompt only."
        # First user turn receives [hoisted_system_image, user_image, "Hi"]
        assert req_vis.messages[1].role == "user"
        assert isinstance(req_vis.messages[1].content, list)
        assert [p.type for p in req_vis.messages[1].content] == ["image_url", "image_url", "text"]
        assert _TINY_PNG_B64 in req_vis.messages[1].content[0].image_url.url
        assert _TINY_PNG_B64_ALT in req_vis.messages[1].content[1].image_url.url
        # Later user turns are untouched
        assert req_vis.messages[3].role == "user"
        assert req_vis.messages[3].content == "Follow up"

        # Text-only model drops system image with disclosure and keeps system text
        assert _system_media_ids_for_wire(conv_full, ["chat"]) == []
        assert _system_media_placement(conv_full, [{"role": "user", "content_blocks": [{"type": "text", "text": "Hi"}]}], ["chat"]) == "dropped"
        dropped_no = {"images": 0, "audio": 0}
        req_no = _build_chat_request(
            conv_full,
            [{"role": "user", "content_blocks": [{"type": "text", "text": "Hi"}]}],
            ["chat"],
            "text-only",
            {},
            continuing=False,
            dropped=dropped_no,
            media={},
        )
        assert dropped_no == {"images": 1, "audio": 0}
        assert req_no.messages[0].role == "system"
        assert req_no.messages[0].content == "Updated prompt only."

        # Edge case: vision-only model with no user row yet drops cleanly instead of crashing
        dropped_nouser = {"images": 0, "audio": 0}
        assert _system_media_placement(conv_full, [{"role": "assistant", "content_blocks": [{"type": "text", "text": "hi"}]}], ["chat", "vision"]) == "dropped"
        _build_chat_request(
            conv_full,
            [{"role": "assistant", "content_blocks": [{"type": "text", "text": "hi"}]}],
            ["chat", "vision"],
            "gemma4-vision",
            {},
            continuing=False,
            dropped=dropped_nouser,
            media={},
            system_media_blobs=blobs,
        )
        assert dropped_nouser == {"images": 1, "audio": 0}
    finally:
        await store.close()


@pytest.mark.unit
def test_leading_user_image_prefix_tokens_cuts_right_after_hoisted_images():
    def render(msgs):
        out = []
        for m in msgs:
            role = m["role"]
            c = m["content"]
            if isinstance(c, list):
                body = "".join("<IMG>" if p["type"] == "image" else p["text"] for p in c)
            else:
                body = c
            out.append(f"<{role}>{body}</{role}>")
        return "".join(out)

    vocab = {"<system>": 1, "You": 2, "help": 3, "</system>": 4, "<user>": 5, "<IMG>": 6, "a": 7, "b": 8, "</user>": 9}

    def tokenize(text):
        # Tokenize by matching vocab keys left-to-right
        ids = []
        i = 0
        while i < len(text):
            for k, v in vocab.items():
                if text.startswith(k, i):
                    ids.append(v)
                    i += len(k)
                    break
            else:
                i += 1
        return ids

    prefix = leading_user_image_prefix_tokens("You help", 2, render, tokenize)
    # Must include full system message + <user> + both <IMG> tokens, stopping right before user text ("a"/"b")
    assert prefix == [1, 2, 3, 4, 5, 6, 6]
    # Works without a system prompt too
    prefix_nosys = leading_user_image_prefix_tokens(None, 1, render, tokenize)
    assert prefix_nosys == [5, 6]
    assert leading_user_image_prefix_tokens("You help", 0, render, tokenize) is None


@pytest.mark.unit
def test_multiturn_hoisted_first_user_image_stays_on_turn_one():
    """mlx_vlm.prompt_utils.apply_chat_template must preserve explicit Turn-1
    hoisted image blocks on Turn 1 across multi-turn conversations (never
    relocating them onto the latest user turn)."""
    from heylook_llm.models._primitives.processor import apply_chat_template

    messages = [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Turn 1"}]},
        {"role": "assistant", "content": "Reply 1"},
        {"role": "user", "content": "Turn 2"},
    ]
    formatted = apply_chat_template(
        processor=None,
        config={"model_type": "gemma4"},
        prompt=messages,
        num_images=1,
        return_messages=True,
    )
    assert len(formatted) == 4
    # Turn 1 user message keeps the image block
    turn1_content = formatted[1]["content"]
    assert isinstance(turn1_content, list)
    assert sum(1 for item in turn1_content if isinstance(item, dict) and item.get("type") == "image") == 1
    # Turn 2 user message has NO relocated image block
    turn2_content = formatted[3]["content"]
    if isinstance(turn2_content, list):
        assert not any(isinstance(item, dict) and item.get("type") == "image" for item in turn2_content)
    else:
        assert "<image>" not in str(turn2_content)
