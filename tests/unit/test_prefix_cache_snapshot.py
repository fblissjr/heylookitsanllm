"""Unit tests for PrefixCacheStore persistent .safetensors snapshots."""

from __future__ import annotations

import pytest


def test_prefix_cache_snapshot_export_import_roundtrip(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx_vlm.models.cache import (
        ArraysCache,
        CacheList,
        KVCache,
        RotatingKVCache,
    )
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    # Build a hybrid cache mirroring Inkling 2 Mini (NoPE KVCache + RotatingKVCache + ShortConv ArraysCache in CacheList)
    kv = KVCache()
    kv.update_and_fetch(
        mx.ones((1, 2, 6, 4), dtype=mx.bfloat16) * 1.5,
        mx.ones((1, 2, 6, 4), dtype=mx.bfloat16) * -0.5,
    )
    rot = RotatingKVCache(max_size=4)
    rot.update_and_fetch(
        mx.arange(24, dtype=mx.float32).reshape(1, 1, 6, 4).astype(mx.bfloat16),
        mx.arange(24, dtype=mx.float32).reshape(1, 1, 6, 4).astype(mx.bfloat16) * 2.0,
    )
    arr = ArraysCache(size=2)
    arr[0] = mx.ones((1, 3, 4), dtype=mx.bfloat16) * 3.0
    arr[1] = None
    clist = CacheList(kv, arr)

    drafter_kv = KVCache()
    drafter_kv.update_and_fetch(
        mx.ones((1, 1, 6, 4), dtype=mx.bfloat16) * 7.0,
        mx.ones((1, 1, 6, 4), dtype=mx.bfloat16) * 8.0,
    )
    dh = mx.ones((1, 1, 8), dtype=mx.bfloat16) * 4.0

    src_store = PrefixCacheStore(max_entries=8)
    tokens = [10, 20, 30, 40, 50, 60]
    ok = src_store.store(
        tokens,
        [clist, rot],
        drafter_cache=[drafter_kv],
        drafter_last_hidden=dh,
    )
    assert ok is True

    snap_path = tmp_path / "inkling_prefix.safetensors"
    exp = src_store.export_snapshot(
        snap_path,
        model_id="Inkling-2-Mini",
        model_type="inkling2_loop",
        template_sha256="abcdef1234567890",
    )
    assert exp["filename"] == "inkling_prefix.safetensors"
    assert exp["tokens"] == 6
    assert exp["layers"] == 2
    assert exp["has_drafter"] is True
    assert exp["file_bytes"] > 0

    # Fail-closed validation on mismatched model_type / template / layer count
    dst_store = PrefixCacheStore(max_entries=8)
    with pytest.raises(ValueError, match="model_type mismatch"):
        dst_store.import_snapshot(snap_path, expected_model_type="qwen3")
    with pytest.raises(ValueError, match="template_sha256 mismatch"):
        dst_store.import_snapshot(snap_path, expected_template_sha256="0000000000000000")
    with pytest.raises(ValueError, match="layer count mismatch"):
        dst_store.import_snapshot(snap_path, expected_layer_count=99)

    # Matching import restores exact caches and serves an immediate prefix hit
    imp = dst_store.import_snapshot(
        snap_path,
        expected_model_type="inkling2_loop",
        expected_template_sha256="abcdef1234567890",
        expected_layer_count=2,
    )
    assert imp["stored"] is True
    assert imp["tokens"] == 6
    assert imp["has_drafter"] is True

    hit = dst_store.lookup_full(tokens + [70])
    assert hit.matched_tokens == 6
    assert hit.layers is not None and len(hit.layers) == 2
    restored_clist, restored_rot = hit.layers
    assert isinstance(restored_clist, CacheList)
    assert isinstance(restored_rot, RotatingKVCache)
    assert restored_clist.caches[0].offset == 6
    assert restored_rot.offset == 6
    assert restored_clist.caches[1][1] is None
    assert float(mx.max(mx.abs(restored_clist.caches[1][0] - arr[0])).item()) == 0.0
    assert hit.drafter_layers is not None and hit.drafter_layers[0].offset == 6
    assert hit.drafter_last_hidden is not None
    assert float(mx.max(mx.abs(hit.drafter_last_hidden - dh)).item()) == 0.0


def test_apc_exact_snapshot_with_attention_sink_roundtrip(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx_vlm import apc
    from mlx_vlm.models.cache import ArraysCache, AttentionSinkKVCache, CacheList
    from heylook_llm.providers.common.prefix_cache import (
        export_apc_exact_snapshot,
        import_apc_exact_snapshot,
    )

    # Mirror Inkling 2 Mini's cache layout: CacheList(AttentionSinkKVCache(None | window), ArraysCache(4))
    global_sink = AttentionSinkKVCache(max_size=None)
    global_sink.update_and_fetch(
        mx.ones((1, 2, 20, 4), dtype=mx.bfloat16) * 1.25,
        mx.ones((1, 2, 20, 4), dtype=mx.bfloat16) * -0.75,
    )
    arr0 = ArraysCache(size=4)
    arr0[0] = mx.ones((1, 3, 4), dtype=mx.bfloat16) * 2.0

    sliding_sink = AttentionSinkKVCache(max_size=8)
    sliding_sink.update_and_fetch(
        mx.arange(20 * 4, dtype=mx.float32).reshape(1, 1, 20, 4).astype(mx.bfloat16),
        mx.arange(20 * 4, dtype=mx.float32).reshape(1, 1, 20, 4).astype(mx.bfloat16) * 0.5,
    )
    arr1 = ArraysCache(size=4)
    arr1[2] = mx.ones((1, 3, 4), dtype=mx.bfloat16) * -3.0

    tokens = list(range(100, 120))  # 20 tokens (>= exact_cache_min_tokens=16)
    src_apc = apc.APCManager()
    assert src_apc.store_exact_cache(
        tokens,
        [CacheList(global_sink, arr0), CacheList(sliding_sink, arr1)],
    ) is True

    snap_path = tmp_path / "inkling_apc_exact.safetensors"
    exp = export_apc_exact_snapshot(
        src_apc,
        snap_path,
        model_id="Inkling-2-Mini",
        model_type="inkling2_loop",
        template_sha256="deadbeef12345678",
    )
    assert exp["backend"] == "apc_exact"
    assert exp["tokens"] == 20
    assert exp["layers"] == 2

    dst_apc = apc.APCManager()
    imp = import_apc_exact_snapshot(
        dst_apc,
        snap_path,
        expected_model_type="inkling2_loop",
        expected_template_sha256="deadbeef12345678",
        expected_layer_count=2,
    )
    assert imp["stored"] is True
    assert imp["backend"] == "apc_exact"
    assert imp["tokens"] == 20

    warm_cache, matched = dst_apc.lookup_exact_cache(tokens + [999])
    assert matched == 20
    assert warm_cache is not None and len(warm_cache) == 2
    g_restored = warm_cache[0].caches[0]
    s_restored = warm_cache[1].caches[0]
    assert isinstance(g_restored, AttentionSinkKVCache)
    assert isinstance(s_restored, AttentionSinkKVCache)
    assert g_restored.max_size is None and g_restored.offset == 20
    assert s_restored.max_size == 8 and s_restored.offset == 20
    assert s_restored.state[0].shape[2] == 8
    assert float(mx.max(mx.abs(warm_cache[0].caches[1][0] - arr0[0])).item()) == 0.0
    assert float(mx.max(mx.abs(warm_cache[1].caches[1][2] - arr1[2])).item()) == 0.0
