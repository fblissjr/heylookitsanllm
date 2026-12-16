"""Track 3a regression tests: BaseProvider lease/drain barrier, MLXProvider unload/warmup/export
gating, aborted prefill stream synchronization, and selective_safetensors_load_scope locking."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from heylook_llm.providers.abort import AbortEvent
from heylook_llm.providers.base import BaseProvider, GenerationFailed
from heylook_llm.providers.common.generation_gate import GenerationGate


class _DummyProvider(BaseProvider):
    provider_name = "mlx"

    def load_model(self):
        pass

    def create_chat_completion(self, request, abort_event=None):
        with self.acquire_lease(op="generation"):
            yield "ok"

    def get_metrics(self):
        return None

    def unload(self, *, drain: bool = True):
        if drain:
            self.begin_drain(timeout=2.0)
        else:
            self.begin_drain(timeout=0.0)
        self.mark_unloaded()


def test_base_provider_lease_blocks_drain_and_rejects_new_entries():
    p = _DummyProvider("m-lease", {}, verbose=False)
    assert p.lifecycle_state == "ready"

    lease_entered = threading.Event()
    release_lease = threading.Event()
    drain_done = threading.Event()
    drain_result = []

    def holder():
        with p.acquire_lease(op="generation"):
            lease_entered.set()
            release_lease.wait(timeout=2.0)

    t_hold = threading.Thread(target=holder)
    t_hold.start()
    assert lease_entered.wait(timeout=2.0)

    def drainer():
        drain_result.append(p.begin_drain(timeout=2.0))
        drain_done.set()

    t_drain = threading.Thread(target=drainer)
    t_drain.start()

    # Wait briefly until state transitions to draining
    deadline = time.monotonic() + 1.0
    while p.lifecycle_state != "draining" and time.monotonic() < deadline:
        time.sleep(0.005)
    assert p.lifecycle_state == "draining"
    assert not drain_done.is_set()

    # New callers attempting acquire_lease while draining must be rejected immediately
    with pytest.raises(GenerationFailed, match="is unloading"):
        with p.acquire_lease(op="render_prompt"):
            pass

    release_lease.set()
    t_hold.join(timeout=2.0)
    t_drain.join(timeout=2.0)
    assert drain_done.is_set()
    assert drain_result == [True]

    p.mark_unloaded()
    assert p.lifecycle_state == "unloaded"
    with pytest.raises(GenerationFailed, match="is unloading"):
        with p.acquire_lease(op="generation"):
            pass


def test_mlx_provider_warmup_acquires_gen_gate_and_respects_drain(monkeypatch):
    pytest.importorskip("mlx.core")
    from heylook_llm.providers.mlx_provider import MLXProvider
    from heylook_llm.providers.common import vlm_engine

    p = MLXProvider.__new__(MLXProvider)
    p.model_id = "mlx-warmup-test"
    p.config = {}
    p.verbose = False
    p._embedding = None
    p.is_diffusion = False
    p._stop_tokens = set()
    p.model = SimpleNamespace()
    p.processor = SimpleNamespace()
    p._strategies = {}
    p._apc = None
    p._draft = None
    p._gen_gate = GenerationGate()
    p._ensure_lifecycle()
    monkeypatch.setattr(p, "get_tokenizer", lambda: SimpleNamespace(encode=lambda _s: [1, 2, 3]))

    gen_started = threading.Event()
    monkeypatch.setattr(
        vlm_engine,
        "generate",
        lambda **_k: (gen_started.set(), iter(()))[1],
    )

    # Hold _gen_gate from another thread; warmup() must block until _gen_gate is released.
    p._gen_gate.acquire()
    t = threading.Thread(target=p.warmup)
    t.start()
    time.sleep(0.05)
    assert not gen_started.is_set(), "warmup() ran GPU generation while _gen_gate was held!"

    p._gen_gate.release()
    t.join(timeout=3.0)
    assert gen_started.is_set()

    # Once draining, warmup() skips quietly without running GPU generation
    gen_started.clear()
    p.begin_drain(timeout=0.0)
    p.warmup()
    assert not gen_started.is_set()


def test_b1_runner_aborted_chunked_prefill_synchronizes_stream_when_b1_cache_none(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common import b1_runner

    sync_calls = []
    orig_sync = mx.synchronize

    def _spy_sync(*args, **kwargs):
        sync_calls.append(args)
        return orig_sync(*args, **kwargs)

    monkeypatch.setattr(mx, "synchronize", _spy_sync)

    abort = AbortEvent()
    call_count = 0

    class _FakeCache:
        def __init__(self):
            self.offset = 0
            self.state = [mx.zeros((1, 1, 1, 1))]

    class _FakeLM:
        def make_cache(self):
            return [_FakeCache()]

        def __call__(self, input_ids, cache=None, **_kw):
            nonlocal call_count
            call_count += 1
            if cache:
                cache[0].offset += int(input_ids.shape[1])
            # Abort after first prefill chunk (after mx.async_eval will run)
            if call_count == 1:
                abort.set()
            return SimpleNamespace(logits=mx.zeros((1, 1, 8), dtype=mx.float32))

    class _FakeEmbed:
        def __init__(self, shape):
            self.inputs_embeds = mx.zeros((*shape, 4), dtype=mx.float32)

        def to_dict(self):
            return {"inputs_embeds": self.inputs_embeds}

    model = SimpleNamespace(
        language_model=_FakeLM(),
        get_input_embeddings=lambda input_ids, *_a, **_kw: _FakeEmbed(input_ids.shape),
    )
    ids = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)

    out = list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=None,
            input_ids=ids,
            raw_inputs={"input_ids": ids},
            sampler=lambda logits: mx.array([0], dtype=mx.int32),
            processors=[],
            stop_tokens=set(),
            max_tokens=4,
            prefill_step_size=2,
            abort_event=abort,
            detokenizer=SimpleNamespace(
                reset=lambda: None,
                add_token=lambda _t: None,
                finalize=lambda: None,
                last_segment="",
            ),
        )
    )
    assert out == []
    assert sync_calls, "Expected mx.synchronize(_generation_stream()) on aborted chunked prefill"


def test_selective_safetensors_load_scope_serializes_concurrent_callers(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common import mlx_pipeline

    assignment = mlx_pipeline.PipelineAssignment(
        rank=0,
        world_size=2,
        total_layers=4,
        start_layer=0,
        end_layer=2,
    )
    monkeypatch.setattr(mlx_pipeline, "filter_safetensors_for_rank", lambda *_a, **_k: [])

    entered_1 = threading.Event()
    release_1 = threading.Event()
    entered_2 = threading.Event()
    overlap = []

    def worker_1():
        with mlx_pipeline.selective_safetensors_load_scope(tmp_path, assignment):
            entered_1.set()
            release_1.wait(timeout=2.0)

    def worker_2():
        assert entered_1.wait(timeout=2.0)
        with mlx_pipeline.selective_safetensors_load_scope(tmp_path, assignment):
            if not release_1.is_set():
                overlap.append(True)
            entered_2.set()

    t1 = threading.Thread(target=worker_1)
    t2 = threading.Thread(target=worker_2)
    t1.start()
    t2.start()
    assert entered_1.wait(timeout=2.0)
    time.sleep(0.05)
    assert not entered_2.is_set(), "Second caller entered selective_safetensors_load_scope concurrently!"
    release_1.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert entered_2.is_set()
    assert overlap == []


def test_mlx_provider_snapshot_warm_import_lease_gated_and_unload_skips_clear_when_gate_busy(
    tmp_path, monkeypatch
):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.mlx_provider import MLXProvider

    p = MLXProvider.__new__(MLXProvider)
    p.model_id = "mlx-snap-lease-test"
    p.config = {}
    p.verbose = False
    p._embedding = None
    p.is_diffusion = False
    p._stop_tokens = set()
    p.model = SimpleNamespace()
    p.processor = SimpleNamespace()
    p._strategies = {}
    p._apc = SimpleNamespace()
    p._draft = None
    p._gen_gate = GenerationGate()
    p._ensure_lifecycle()

    p.begin_drain(timeout=0.0)
    with pytest.raises(GenerationFailed, match="is unloading"):
        p.warm_and_export_prefix_snapshot(tmp_path / "a.safetensors", system_prompt="hi")
    with pytest.raises(GenerationFailed, match="is unloading"):
        p.import_prefix_snapshot(tmp_path / "a.safetensors")

    # Reset to a fresh provider and verify unload(drain=True) skips mx.clear_cache()
    # when the global _gen_gate is held by another model.
    p2 = MLXProvider.__new__(MLXProvider)
    p2.model_id = "mlx-unload-gate-busy"
    p2.config = {}
    p2.verbose = False
    p2._strategies = {}
    p2._apc = None
    p2._draft = None
    p2._gen_gate = GenerationGate()
    p2._ensure_lifecycle()

    clear_calls = []
    monkeypatch.setattr(mx, "clear_cache", lambda: clear_calls.append(1))
    # Shorten drain timeout by stubbing begin_drain to return False immediately (simulating busy timeout)
    monkeypatch.setattr(p2, "begin_drain", lambda **_k: False)

    p2._gen_gate.acquire()
    try:
        p2.unload(drain=True)
    finally:
        p2._gen_gate.release()
    assert clear_calls == [], "unload(drain=True) must not call mx.clear_cache() while global _gen_gate is busy"
    assert p2.lifecycle_state == "unloaded"
