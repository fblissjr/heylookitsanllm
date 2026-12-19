"""Unit tests for per-request cache_prompt: false cold-prefill bypass (v2.0.498)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.mark.unit
def test_message_create_request_cache_prompt_converts_to_chat_request() -> None:
    from heylook_llm.schema.converters import to_chat_request
    from heylook_llm.schema.messages import MessageCreateRequest

    req_default = MessageCreateRequest(
        model="test-model",
        max_tokens=8,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert req_default.cache_prompt is None
    assert to_chat_request(req_default).cache_prompt is None

    req_false = MessageCreateRequest(
        model="test-model",
        max_tokens=8,
        messages=[{"role": "user", "content": "hi"}],
        cache_prompt=False,
    )
    assert req_false.cache_prompt is False
    assert to_chat_request(req_false).cache_prompt is False

    req_true = MessageCreateRequest(
        model="test-model",
        max_tokens=8,
        messages=[{"role": "user", "content": "hi"}],
        cache_prompt=True,
    )
    assert to_chat_request(req_true).cache_prompt is True


@pytest.mark.unit
def test_b1_runner_cache_prompt_false_bypasses_without_mutating_prefix_store() -> None:
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.models._primitives.caches import KVCache

    from heylook_llm.providers.common import b1_runner
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    prefill_lengths: list[int] = []

    class _FakeLM:
        def make_cache(self):
            return [KVCache()]

        def __call__(self, input_ids, cache=None, **_kw):
            b, s = int(input_ids.shape[0]), int(input_ids.shape[1])
            prefill_lengths.append(s)
            if cache is not None:
                cache[0].update_and_fetch(
                    mx.zeros((b, 1, s, 4), dtype=mx.float32),
                    mx.zeros((b, 1, s, 4), dtype=mx.float32),
                )
            return SimpleNamespace(logits=mx.zeros((b, 1, 8), dtype=mx.float32))

    class _FakeEmbed:
        def __init__(self, shape):
            self.inputs_embeds = mx.zeros((*shape, 4), dtype=mx.float32)

        def to_dict(self):
            return {"inputs_embeds": self.inputs_embeds}

    model = SimpleNamespace(
        language_model=_FakeLM(),
        get_input_embeddings=lambda input_ids, *_a, **_kw: _FakeEmbed(input_ids.shape),
    )
    store = PrefixCacheStore(max_entries=4, memory_max_bytes=1 << 24)
    tokens = [1, 2, 3, 4, 5, 6]
    ids = mx.array([tokens], dtype=mx.int32)

    def _run(cache_prompt):
        prefill_lengths.clear()
        chunks = list(
            b1_runner.generate_b1(
                model=model,
                processor=None,
                apc_manager=store,
                input_ids=ids,
                raw_inputs={"input_ids": ids},
                sampler=lambda logits: mx.array([0], dtype=mx.int32),
                processors=[],
                stop_tokens={0},
                max_tokens=4,
                cache_prompt=cache_prompt,
                detokenizer=SimpleNamespace(
                    reset=lambda: None,
                    add_token=lambda _t: None,
                    finalize=lambda: None,
                    last_segment="",
                ),
            )
        )
        return chunks

    # 1. Warm the PrefixCacheStore normally
    first_chunks = _run(None)
    assert first_chunks[0].cache is not None
    assert first_chunks[0].cache.outcome == "miss"
    assert not store.is_empty()
    stats_before = store.stats_snapshot()

    # 2. cache_prompt=False runs full cold prefill, reports ineligible/cache_prompt_false,
    #    and leaves PrefixCacheStore untouched.
    bypass_chunks = _run(False)
    assert sum(prefill_lengths) == len(tokens)
    assert bypass_chunks[0].cache is not None
    assert bypass_chunks[0].cache.cached_tokens == 0
    assert bypass_chunks[0].cache.outcome == "ineligible"
    assert bypass_chunks[0].cache.cause == "cache_prompt_false"
    stats_after = store.stats_snapshot()
    assert stats_after["entries"] == stats_before["entries"]
    assert stats_after["hits"] == stats_before["hits"]

    # 3. Subsequent normal request still hits the preserved snapshot
    reuse_chunks = _run(None)
    assert reuse_chunks[0].cache is not None
    assert reuse_chunks[0].cache.outcome == "reused"
    assert reuse_chunks[0].cache.cached_tokens > 0


@pytest.mark.unit
def test_llama_server_provider_cache_prompt_payload_and_explained_report() -> None:
    from heylook_llm.config import ChatMessage, ChatRequest
    from heylook_llm.providers.base import CacheReport, GenerationChunk
    from heylook_llm.providers.llama_server_provider import LlamaServerProvider

    p = LlamaServerProvider("test-gguf", {"model_path": "/tmp/fake.gguf"}, verbose=False)
    p._cache_witness = MagicMock()

    req_default = ChatRequest(model="test-gguf", messages=[ChatMessage(role="user", content="hi")])
    payload_default, _ = p._build_payload_with_sampling(req_default)
    assert "cache_prompt" not in payload_default

    req_false = ChatRequest(
        model="test-gguf",
        messages=[ChatMessage(role="user", content="hi")],
        cache_prompt=False,
    )
    payload_false, _ = p._build_payload_with_sampling(req_false)
    assert payload_false["cache_prompt"] is False

    raw_chunk = GenerationChunk(
        text="ok",
        cache=CacheReport(prompt_tokens=10, cached_tokens=0, outcome="miss"),
    )
    out = list(p._explained([raw_chunk], payload_false))
    assert out[0].cache is not None
    assert out[0].cache.outcome == "ineligible"
    assert out[0].cache.cause == "cache_prompt_false"
    p._cache_witness.explain.assert_not_called()
    p._cache_witness.record.assert_not_called()
