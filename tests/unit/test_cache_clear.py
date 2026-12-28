"""POST /v1/cache/clear on MLX empties everything a request could reuse:
both the CoW PrefixCacheStore AND the vision feature cache."""

import pytest


@pytest.mark.unit
def test_clearing_the_cache_empties_prefix_cache_and_vision_features():
    """Real MLX arrays + real PrefixCacheStore + real VisionFeatureCache:
    provider.clear_cache() must empty both stores."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal device required")
    from heylook_llm.models._primitives.caches import KVCache
    from heylook_llm.providers.common import vlm_engine
    from heylook_llm.providers.common.vision_feature_cache import VisionFeatureCache
    from heylook_llm.providers.mlx_provider import MLXProvider

    provider = MLXProvider("test-vlm", {"model_path": "/tmp/test-vlm", "modalities": ["text", "vision"]}, verbose=False)
    provider._apc = vlm_engine.make_prefix_cache_store()

    kv = KVCache()
    kv.update_and_fetch(mx.zeros((1, 2, 4, 8)), mx.zeros((1, 2, 4, 8)))
    mx.eval(kv.state)
    assert provider._apc.store([1, 2, 3, 4], [kv]) is True
    assert provider._apc.lookup_full([1, 2, 3, 4, 5]).matched_tokens == 4

    vision_cache = VisionFeatureCache(max_entries=4, max_bytes=1 << 20)
    vision_cache.put("k", mx.zeros((2, 2)))
    assert vision_cache.get("k") is not None

    class _DummyVision:
        _vision_cache = vision_cache

    provider._strategies = {"vision": _DummyVision()}

    assert provider.clear_cache() is True
    assert vision_cache.get("k") is None
    assert provider._apc.lookup_full([1, 2, 3, 4, 5]).matched_tokens == 0


@pytest.mark.unit
def test_clear_waits_out_a_brief_gate_hold_and_refuses_a_long_one():
    """A clear arriving while something briefly holds the generation gate (a
    Metal keep-alive pulse after a request) used to return False, which the
    route answered as 200 {"deleted_count": 0} with the cache intact
    (2026-12-21). It now waits briefly, and past the wait raises busy."""
    pytest.importorskip("mlx.core")
    import threading
    from contextlib import nullcontext
    from types import SimpleNamespace

    from heylook_llm.providers.common.generation_gate import GenerationGate, ModelBusyError
    from heylook_llm.providers.common.mlx_loader import clear_mlx_cache

    cleared = []
    gate = GenerationGate(max_waiting=8)
    provider = SimpleNamespace(
        model_id="m", active_generations=0, acquire_lease=lambda: nullcontext(),
        _gen_gate=gate, _apc=SimpleNamespace(clear=lambda: cleared.append(True)),
        _prefix_snapshot_report=None, _strategies={},
    )
    kw = {"gc_collect_fn": lambda: None, "clear_cache_fn": lambda: None}

    gate.acquire()  # a pulse holds the gate and ends partway through the wait
    threading.Timer(0.1, gate.release).start()
    assert clear_mlx_cache(provider, wait_s=2.0, **kw) is True
    assert cleared == [True] and gate.busy is False

    gate.acquire()  # held past the wait: busy, cache untouched
    provider._apc = SimpleNamespace(clear=lambda: cleared.append("again"))
    with pytest.raises(ModelBusyError, match="stayed busy"):
        clear_mlx_cache(provider, wait_s=0.2, **kw)
    assert cleared == [True] and gate.waiting == 0
    gate.release()
