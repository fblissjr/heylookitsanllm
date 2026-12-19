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

    provider = MLXProvider("test-vlm", {"model_path": "/tmp/test-vlm", "vision": True}, verbose=False)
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
