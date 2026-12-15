"""Targeted regression tests for Wave 1 Part 2 provider, pipeline, cartridge, and capability fixes."""
from __future__ import annotations

import http.client
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.unit
def test_probe_worker_ceilings_uses_parse_peer_list_without_name_error(monkeypatch):
    pytest.importorskip("mlx.core")
    from heylook_llm.providers.common import mlx_pipeline as mp

    seen_addr: list[tuple[str, int]] = []

    def _fake_connect(addr, timeout=None):
        seen_addr.append(addr)
        raise OSError("refused")

    monkeypatch.setattr(mp.socket, "create_connection", _fake_connect)
    mp._WORKER_CEILING_CACHE.clear()
    res = mp.probe_worker_ceilings("10.0.0.1,10.0.0.2", worker_rank=1, control_port=32399)
    assert res is None
    assert seen_addr == [("10.0.0.2", 32399)]


@pytest.mark.unit
def test_install_rank0_step_coordinator_coordinates_second_instance_of_same_class(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common import mlx_pipeline as mp

    sent: list[list[int]] = []

    class _FakeGroup:
        def size(self):
            return 2

        def rank(self):
            return 0

    def _fake_send(arr, dst, group=None):
        sent.append([int(x) for x in arr.tolist()])
        return arr

    monkeypatch.setattr(mp.mx.distributed, "send", _fake_send)

    class _TwoLoadLM:
        def __call__(self, inputs, cache=None, **kwargs):
            return inputs

    lm1 = _TwoLoadLM()
    lm2 = _TwoLoadLM()
    group = _FakeGroup()
    mp.install_rank0_step_coordinator(lm1, group=group)
    mp.install_rank0_step_coordinator(lm2, group=group)

    lm1(mx.zeros((1, 3), dtype=mx.int32))
    lm2(mx.zeros((1, 4), dtype=mx.int32))
    assert len(sent) == 2
    assert sent[0][2] == 3
    assert sent[1][2] == 4


@pytest.mark.unit
def test_llama_server_extra_args_malformed_int_does_not_crash():
    from heylook_llm.providers.llama_server_provider import LlamaServerProvider

    cfg = {"extra_args": ["-cram", "--other", "-ctxcp", "bad", "-cms", "", "--cache-reuse", "nope"]}
    assert LlamaServerProvider.effective_cache_ram_mb(cfg, None) == LlamaServerProvider.LLAMA_DEFAULT_CACHE_RAM_MIB
    val, _, _ = LlamaServerProvider.ctx_checkpoints_decision(cfg)
    assert val == LlamaServerProvider.LLAMA_DEFAULT_CTX_CHECKPOINTS
    val_cms, _, _ = LlamaServerProvider.checkpoint_min_step_decision(cfg)
    assert val_cms == LlamaServerProvider.LLAMA_DEFAULT_CHECKPOINT_MIN_STEP
    val_reuse, _, _ = LlamaServerProvider.cache_reuse_decision(cfg)
    assert val_reuse == 0


@pytest.mark.unit
def test_llama_server_mid_stream_socket_error_translates_to_generation_failed(monkeypatch):
    from heylook_llm.config import ChatRequest
    from heylook_llm.providers.base import GenerationFailed
    from heylook_llm.providers.llama_server_provider import LlamaServerProvider

    p = LlamaServerProvider("test-gguf", {"model_path": "/tmp/fake.gguf"}, False)
    p._base_url = "http://127.0.0.1:1"
    p._proc = SimpleNamespace(poll=lambda: None)
    p._running_ctx = 4096

    class _FakeResp:
        def close(self):
            pass

    def _broken_stream(*_a, **_kw):
        yield SimpleNamespace(text="partial", prompt_tokens=5, generation_tokens=1, queue_wait_ms=0)
        raise http.client.IncompleteRead(b"part")

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: _FakeResp())
    monkeypatch.setattr(p, "_stream_chunks", _broken_stream)
    req = ChatRequest.model_validate({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})

    gen = p.create_chat_completion(req)
    first = next(gen)
    assert first.text == "partial"
    with pytest.raises(GenerationFailed, match="llama-server stream"):
        next(gen)


@pytest.mark.unit
def test_gguf_embeddings_dead_base_url_raises_generation_failed():
    from heylook_llm.providers.base import GenerationFailed
    from heylook_llm.providers.gguf_embeddings import embed

    dead_provider = SimpleNamespace(model_id="emb-gguf", _base_url=None)
    with pytest.raises(GenerationFailed, match="not running"):
        embed(dead_provider, [("hello", [])], abort=None)


@pytest.mark.unit
def test_base_provider_embed_resolves_items_before_acquiring_gen_gate(monkeypatch):
    from contextlib import contextmanager
    from heylook_llm.providers.base import BaseProvider

    order: list[str] = []

    class _FakeGate:
        def acquire(self, cancel_check=None):
            order.append("gate_acquire")

        def release(self):
            order.append("gate_release")

    class _DummyProvider(BaseProvider):
        provider_name = "gguf"

        def __init__(self):
            super().__init__("emb", {"model_path": "/tmp/x"}, False)
            self._gen_gate = _FakeGate()

        @property
        def embedding(self):
            return {"model_type": "gemma", "modalities": ["text"]}

        def load_model(self):
            pass

        def create_chat_completion(self, request, abort_event=None):
            yield from ()

    @contextmanager
    def _fake_resolved(_req, _emb, _abort):
        order.append("resolve_enter")
        try:
            yield [("hi", [])]
        finally:
            order.append("resolve_exit")

    monkeypatch.setattr("heylook_llm.providers.common.embedding.resolved_items", _fake_resolved)
    monkeypatch.setattr(
        "heylook_llm.providers.gguf_embeddings.embed",
        lambda _p, _items, _abort: ([[1.0, 0.0]], 1),
    )
    monkeypatch.setattr(
        "heylook_llm.providers.common.embedding.finish",
        lambda _req, _emb, vecs, toks: SimpleNamespace(data=vecs, input_tokens=toks),
    )

    p = _DummyProvider()
    req = SimpleNamespace(model="emb", input=["hi"], dimensions=None, vision_tokens=None)
    p.embed(req)
    assert order.index("resolve_enter") < order.index("gate_acquire")
    assert order.index("gate_release") < order.index("resolve_exit")


@pytest.mark.unit
def test_detach_for_cache_collects_arrays_from_cache_state():
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.prefix_cache import _collect_detach_arrays

    class _CacheObj:
        def __init__(self):
            self.state = [mx.zeros((1, 2)), mx.ones((1, 2))]

    collected: list[mx.array] = []
    _collect_detach_arrays([_CacheObj()], collected)
    assert len(collected) == 2


@pytest.mark.unit
def test_capabilities_template_probes_honor_chat_template_source(tmp_path: Path):
    from heylook_llm.capabilities import (
        template_supports_thinking,
        template_supports_thinking_budget,
        template_supports_tools,
    )

    # Model dir has plain template (no thinking, no tools).
    (tmp_path / "chat_template.jinja").write_text("{{ messages[0].content }}", encoding="utf-8")
    assert template_supports_thinking(str(tmp_path)) is False
    assert template_supports_tools(str(tmp_path)) is False

    # External override template enables thinking + <think>...</think> + tools.
    override = tmp_path / "custom_override.jinja"
    override.write_text(
        "{% if enable_thinking %}<think></think>{% endif %}{% if tools %}<tool_call></tool_call>{% endif %}",
        encoding="utf-8",
    )
    assert template_supports_thinking(str(tmp_path), str(override)) is True
    assert template_supports_thinking_budget(str(tmp_path), str(override)) is True
    assert template_supports_tools(str(tmp_path), str(override)) is True
