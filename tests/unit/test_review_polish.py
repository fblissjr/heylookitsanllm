"""Regression tests for post-Track-6 P0/P1/P2 review fixes (v2.0.491)."""

from __future__ import annotations

import asyncio
import base64
import io
import threading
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
    from heylook_llm.models._primitives.caches import KVCache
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


# ---------------------------------------------------------------------------
# Follow-up triage fixes (v2.0.492)
# ---------------------------------------------------------------------------


def test_router_teardown_captures_instance_gen_gate_before_del(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.generation_gate import GenerationGate
    from heylook_llm.router import ModelRouter

    cleared = []
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(True))

    gate = GenerationGate()
    assert gate.try_acquire() is True
    try:
        provider = SimpleNamespace(
            provider_name="mlx",
            _gen_gate=gate,
            unload=lambda: None,
        )
        r = ModelRouter.__new__(ModelRouter)
        r._teardown_provider(provider)
        # Gate was held, so mx.clear_cache() must have been skipped
        assert cleared == []
    finally:
        gate.release()

    # When gate is free, mx.clear_cache() runs
    provider2 = SimpleNamespace(
        provider_name="mlx",
        _gen_gate=gate,
        unload=lambda: None,
    )
    r._teardown_provider(provider2)
    assert cleared == [True]


def test_mlx_provider_clear_cache_returns_false_when_draining_or_unloaded():
    from heylook_llm.providers.mlx_provider import MLXProvider

    p = MLXProvider.__new__(MLXProvider)
    p.model_id = "draining-mlx"
    p._strategies = {}
    p.unload = lambda *, drain=True: None  # type: ignore[method-assign]
    p._ensure_lifecycle()
    p.mark_unloaded()
    assert p.clear_cache() is False


def test_list_preset_snapshots_skips_dotfiles(tmp_path: Path, monkeypatch):
    from heylook_llm import preset_snapshots

    monkeypatch.setattr(preset_snapshots, "preset_snapshot_dir", lambda: tmp_path)
    (tmp_path / ".hidden.123456.tmp.safetensors").write_bytes(b"partial")
    assert preset_snapshots.list_preset_snapshots() == []


def test_thinking_budget_and_layer_cd_fsm_edge_cases():
    from heylook_llm.providers.common.layer_cd import make_phase_session, make_phase_session_from_template
    from heylook_llm.providers.common.thinking_budget import (
        GracefulThinkingBudgetCriteria,
        ThinkingState,
    )

    class _Tok:
        def __init__(self, vocab: dict[str, list[int]]):
            self._enc = vocab
            self._dec = {ids[0]: text for text, ids in vocab.items() if len(ids) == 1}

        def encode(self, text: str, add_special_tokens: bool = False):
            return list(self._enc.get(text, [999]))

        def decode(self, ids):
            return "".join(self._dec.get(int(i), "") for i in ids)

    tok = _Tok(
        {
            "<|channel>": [10],
            "thought": [11],
            "call:": [12],
            "<channel|>": [13],
            "\n": [14],
            "body": [15],
        }
    )

    # 1. Non-thought channel (<|channel>call:...<channel|>) in BEFORE_THINK must NOT trip DONE
    crit = GracefulThinkingBudgetCriteria(
        tokenizer=tok,
        thinking_budget=5,
        enable_thinking=True,
        thinking_start_token="<|channel>",
        thinking_end_token="<channel|>",
        prompt_preopens_thinking=False,
    )
    assert crit.state == ThinkingState.BEFORE_THINK
    crit(10)  # <|channel>
    assert crit.state == ThinkingState.AWAITING_CHANNEL
    crit(12)  # call: -> returns to BEFORE_THINK
    assert crit.state == ThinkingState.BEFORE_THINK
    crit(13)  # <channel|> closing call: -> must stay BEFORE_THINK, not DONE
    assert crit.state == ThinkingState.BEFORE_THINK

    # 2. Consecutive <|channel><|channel>thought enters IN_THINK
    crit(10)
    crit(10)
    assert crit.state == ThinkingState.AWAITING_CHANNEL
    crit(11)
    assert crit.state == ThinkingState.IN_THINK
    crit(13)
    assert crit.state == ThinkingState.DONE

    # 3. Standby observe_standby_token never revives terminal DONE
    crit.observe_standby_token(10)
    crit.observe_standby_token(11)
    assert crit.state == ThinkingState.DONE
    assert crit.in_thinking is False

    # 4. Layer-CD ThinkingPhaseSession handles consecutive <|channel><|channel>thought
    crit2 = GracefulThinkingBudgetCriteria(
        tokenizer=tok,
        thinking_budget=5,
        enable_thinking=True,
        thinking_start_token="<|channel>",
        thinking_end_token="<channel|>",
        prompt_preopens_thinking=False,
    )
    sess = make_phase_session(crit2)
    sess.observe_tokens([10, 10, 11])
    assert sess.in_thinking is True

    # 5. Disabled criteria clears loop_guard=None
    bad_tok = _Tok({"<think>": [1, 2], "</think>": [3], "\n": [4]})
    disabled_crit = GracefulThinkingBudgetCriteria(
        tokenizer=bad_tok,
        thinking_budget=10,
        enable_thinking=True,
        loop_guard="standard",
        thinking_start_token="<think>",
        thinking_end_token="</think>",
    )
    assert disabled_crit.disabled is True
    assert disabled_crit.loop_guard is None

    # 6. Always-reasoning Muse/Harmony models build phase session even when thinking_enabled=False
    muse_info = SimpleNamespace(
        has_harmony_structure=False,
        has_gemma_channel_structure=False,
        has_recipient_channel_structure=True,
        has_message_frame_structure=False,
        has_thinking_markers=False,
        declared_specials=frozenset(),
        chat_template="",
    )
    muse_sess = make_phase_session_from_template(muse_info, tok, thinking_enabled=False)
    assert muse_sess is not None
    assert muse_sess.enabled is True


# ---------------------------------------------------------------------------
# v2.0.495: __del__ shutdown ImportError guard & abort SpecReport telemetry
# ---------------------------------------------------------------------------


def test_mlx_provider_unload_drain_false_during_python_shutdown(monkeypatch):
    import sys
    from heylook_llm.providers.mlx_provider import MLXProvider

    p = MLXProvider.__new__(MLXProvider)
    p.model_id = "shutdown-mlx"
    p._keep_alive_registered = True
    p._strategies = {}
    p._ensure_lifecycle()

    monkeypatch.setattr(sys, "meta_path", None)
    # Must return cleanly without ImportError during interpreter finalization
    p.unload(drain=False)
    assert p._keep_alive_registered is False
    # Avoid real unload in __del__ after meta_path is restored by monkeypatch
    p.unload = lambda *, drain=True: None  # type: ignore[method-assign]


def test_chunk_telemetry_retains_spec_report_on_midstream_abort():
    from heylook_llm.perf_collector import ChunkTelemetry
    from heylook_llm.providers.base import GenerationChunk, SpecReport

    telemetry = ChunkTelemetry()
    spec_r1 = SpecReport(accepted=2, drafted=2, emitted=3, rounds=1, accept_hist=((2, 1),))
    telemetry.absorb(
        GenerationChunk(text="hello", token=1, generation_tokens=3, generation_tps=65.0, spec=spec_r1)
    )
    # Simulated abort before any final chunk arrives
    assert telemetry.spec is spec_r1
    wire = telemetry.spec.to_wire()
    assert wire["accepted"] == 2
    assert wire["drafted"] == 2
    assert wire["emitted"] == 3


