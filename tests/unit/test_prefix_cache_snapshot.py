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
