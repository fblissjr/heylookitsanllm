"""Regression tests for post-Track-6 P0/P1/P2 review fixes (v2.0.491)."""

from __future__ import annotations

import asyncio
import base64
import io
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image


def _make_png_data_url(w: int, h: int) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (12, 34, 56)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ---------------------------------------------------------------------------
# P0 #1: x-api-key + Authorization: Basic cannot bypass API-key throttling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auth_x_api_key_plus_basic_auth_still_throttles(monkeypatch):
    from heylook_llm import auth

    monkeypatch.setenv("HEYLOOK_API_KEY", "super-secret-key-123")
    limiter = auth.get_api_key_rate_limiter()
    limiter.clear()

    async def ok_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = auth.AccessGateMiddleware(ok_app)

    async def _send_attempt(headers: list[tuple[bytes, bytes]]) -> int:
        status_box: list[int] = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            if msg["type"] == "http.response.start":
                status_box.append(int(msg["status"]))

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/v1/models",
            "headers": headers,
            "client": ("198.51.100.77", 54321),
        }
        await mw(scope, receive, send)
        return status_box[0]

    # Send repeated wrong x-api-key paired with Authorization: Basic x
    statuses = []
    for i in range(limiter._max_failures + 2):
        st = await _send_attempt(
            [
                (b"host", b"localhost"),
                (b"x-api-key", f"wrong-guess-{i}".encode("ascii")),
                (b"authorization", b"Basic dXNlcjpwYXNz"),
            ]
        )
        statuses.append(st)

    assert 429 in statuses, f"Expected 429 throttle, got {statuses}"
    limiter.clear()


def test_trusted_proxy_unwraps_ipv4_mapped_ipv6():
    from heylook_llm.auth import _is_trusted_proxy_peer

    scope_loopback = {"client": ("::ffff:127.0.0.1", 50000)}
    assert _is_trusted_proxy_peer(scope_loopback, allow_private_default=False) is True

    scope_lan = {"client": ("::ffff:192.168.1.50", 50000)}
    assert _is_trusted_proxy_peer(scope_lan, allow_private_default=True) is True
    assert _is_trusted_proxy_peer(scope_lan, allow_private_default=False) is False

    scope_public = {"client": ("::ffff:198.51.100.10", 50000)}
    assert _is_trusted_proxy_peer(scope_public, allow_private_default=True) is False


# ---------------------------------------------------------------------------
# P0 #2 & #3: CoreAIRouter _start_counted CancelledError leak prevention
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_coreai_router_start_counted_cancelled_does_not_leak_active_count():
    from heylook_llm.coreai_router import CoreAIRouter

    router = CoreAIRouter()
    entered = threading.Event()
    release_start = threading.Event()

    def _slow_ensure_worker(model_id: str, model_path: str) -> str:
        entered.set()
        release_start.wait(timeout=5.0)
        return "http://127.0.0.1:9999"

    router._ensure_worker_started = _slow_ensure_worker  # type: ignore[method-assign]

    task = asyncio.create_task(
        router.embed(
            request_id="req-cancel-race",
            model_id="coreai-emb",
            model_path="/tmp/fake.aimodel",
            payload={"input": ["hi"]},
        )
    )
    await asyncio.to_thread(entered.wait, 2.0)
    assert entered.is_set()

    # Cancel while _start_counted is still blocked inside _ensure_worker_started
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Now let the background worker thread finish _ensure_worker_started
    release_start.set()
    await asyncio.sleep(0.05)

    with router._inflight_lock:
        assert router._requests_active.get("coreai-emb", 0) == 0


# ---------------------------------------------------------------------------
# P1 #4: LlamaServerProvider._wire_message handles input_audio URLs / paths
# ---------------------------------------------------------------------------


def test_llama_server_wire_message_handles_input_audio_urls_and_rejects_paths(monkeypatch):
    from heylook_llm.config import ChatMessage
    from heylook_llm.providers.base import InvalidGenerationRequest
    from heylook_llm.providers.llama_server_provider import LlamaServerProvider

    monkeypatch.setattr(
        "heylook_llm.utils.resolve_remote_media_to_base64",
        lambda url, **kw: ("QUJD", "audio/wav", 3),
    )

    msg_http = ChatMessage(
        role="user",
        content=[{"type": "input_audio", "input_audio": {"url": "https://example.com/a.wav", "format": "wav"}}],
    )
    wired = LlamaServerProvider._wire_message(msg_http)
    assert wired["content"][0]["input_audio"]["data"] == "QUJD"
    assert "url" not in wired["content"][0]["input_audio"]

    msg_local = ChatMessage(
        role="user",
        content=[{"type": "input_audio", "input_audio": {"url": "/etc/passwd", "format": "wav"}}],
    )
    with pytest.raises(InvalidGenerationRequest):
        LlamaServerProvider._wire_message(msg_local)


# ---------------------------------------------------------------------------
# P1 #5: ModelImporter._apply_sidecar strips non-keyword chat_template_source
# ---------------------------------------------------------------------------


def test_model_importer_sidecar_strips_chat_template_source_path(tmp_path: Path):
    from heylook_llm.model_importer import ModelImporter

    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "model.heylook.toml").write_text(
        'chat_template_source = "/etc/passwd"\ntemperature = 0.7\n',
        encoding="utf-8",
    )
    importer = ModelImporter()
    entry = {
        "id": "m",
        "provider": "mlx",
        "config": {"model_path": str(model_dir)},
    }
    res = importer._apply_sidecar(entry, model_dir)
    assert res is not None
    assert "chat_template_source" not in res["config"]
    assert res["config"]["temperature"] == 0.7

    # Valid keyword is preserved
    (model_dir / "model.heylook.toml").write_text(
        'chat_template_source = "jinja"\n',
        encoding="utf-8",
    )
    res2 = importer._apply_sidecar(entry, model_dir)
    assert res2 is not None
    assert res2["config"]["chat_template_source"] == "jinja"


# ---------------------------------------------------------------------------
# P1 #6: PixelBudget rejects cumulative pixel bomb BEFORE .convert("RGB")
# ---------------------------------------------------------------------------


def test_pixel_budget_rejects_before_rgb_convert(monkeypatch):
    from heylook_llm.utils import PixelBudget, load_image

    url = _make_png_data_url(100, 100)  # 10,000 pixels each
    convert_calls = 0
    orig_convert = Image.Image.convert

    def _counting_convert(self, *args, **kwargs):
        nonlocal convert_calls
        convert_calls += 1
        return orig_convert(self, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "convert", _counting_convert)

    budget = PixelBudget(limit=15_000)
    im1 = load_image(url, pixel_budget=budget)
    assert im1.size == (100, 100)
    assert convert_calls == 1

    with pytest.raises(ValueError, match="Total decoded image pixels"):
        load_image(url, pixel_budget=budget)
    # Second image failed BEFORE .convert("RGB") allocated the pixel buffer
    assert convert_calls == 1


# ---------------------------------------------------------------------------
# P1 #9 & #10: PrefixCacheStore CoW sibling reserve accounting & rearm_compaction
# ---------------------------------------------------------------------------


def test_prefix_cache_cow_sibling_reserve_accounting_and_rearm_compaction():
    mx = pytest.importorskip("mlx.core")
    from mlx_vlm.models.cache import KVCache
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    def _kv(k, v, offset):
        c = KVCache()
        c.keys = k
        c.values = v
        c.offset = offset
        return c

    # Backing slab of length 1024 (> 16 + 256 so needs_compact triggers)
    k = mx.zeros((1, 1, 1024, 4), dtype=mx.float16)
    v = mx.zeros((1, 1, 1024, 4), dtype=mx.float16)
    kv_short = _kv(k, v, 16)
    kv_long = _kv(k, v, 512)

    store = PrefixCacheStore(memory_max_bytes=10 * 1024 * 1024, max_entries=4)
    assert store.store(list(range(1, 17)), [kv_short], extra_hash=1)
    assert store.store(list(range(1, 513)), [kv_long], extra_hash=1)

    # Disarm compaction on short entry, then explicitly re-arm via public method
    key_short = (1, tuple(range(1, 17)))
    entry_short = store._entries[key_short]
    entry_short.layers[0].needs_compact = False
    store.rearm_compaction(list(range(1, 17)), extra_hash=1)
    assert entry_short.layers[0].needs_compact is True


# ---------------------------------------------------------------------------
# P1 #13: conversation_generate_api._pump releases even on CancelledError in aclose
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pump_releases_claim_even_if_aclose_raises_cancelled():
    from heylook_llm.conversation_generate_api import _Run, _pump

    released: list[str] = []

    class _BadCloseAgen:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def aclose(self):
            raise asyncio.CancelledError("simulated cancel during aclose")

    run = _Run(MagicMock())
    with pytest.raises(asyncio.CancelledError):
        await _pump("conv-12345678", run, _BadCloseAgen(), release=lambda reason: released.append(reason))

    assert released == ["run finished"]
    assert run.queue.get_nowait() is None
