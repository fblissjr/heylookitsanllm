"""Unit tests for QSAKVCache support in Heylook's B=1 CoW PrefixCacheStore."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def _import_qsa():
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.models._primitives.caches import (
        ArraysCache,
        CacheList,
        KVCache,
        QSAKVCache,
        QuantizedKVCache,
    )

    class BatchQSAKVCache:
        def __init__(self, _left_padding):
            pass

    return mx, ArraysCache, CacheList, KVCache, QSAKVCache, BatchQSAKVCache, QuantizedKVCache


def _make_qsa_cache(
    mx,
    QSAKVCache,
    seq_len: int,
    *,
    num_kv_heads: int = 2,
    head_dim: int = 4,
    index_dim: int = 8,
    multimodal_3d: bool = False,
    with_blocks: bool = False,
    step_offset: int = 0,
):
    c = QSAKVCache()
    base = mx.arange(
        step_offset, step_offset + seq_len, dtype=mx.float32
    ).reshape(1, 1, seq_len, 1)
    k = mx.broadcast_to(base, (1, num_kv_heads, seq_len, head_dim)).astype(mx.bfloat16)
    v = (k * 2.0 + 1.0).astype(mx.bfloat16)
    c.update_and_fetch(k, v)

    ik = (
        mx.arange(step_offset, step_offset + seq_len, dtype=mx.float32)
        .reshape(1, seq_len, 1)
        .astype(mx.bfloat16)
    )
    ik = mx.broadcast_to(ik, (1, seq_len, index_dim))
    if multimodal_3d:
        p0 = mx.arange(step_offset, step_offset + seq_len, dtype=mx.int32).reshape(
            1, seq_len
        )
        ipos = mx.stack([p0, p0 + 100, p0 + 200], axis=0)
    else:
        ipos = mx.arange(step_offset, step_offset + seq_len, dtype=mx.int32).reshape(
            1, seq_len
        )
    c.update_indexer(ik, ipos)
    if with_blocks:
        n_blocks = max(1, seq_len // 4)
        blk_vals = (
            mx.arange(n_blocks, dtype=mx.float32)
            .reshape(1, 1, n_blocks, 1)
            .astype(mx.bfloat16)
        )
        c.index_block_keys = mx.broadcast_to(blk_vals, (1, 1, n_blocks, index_dim))
        c.index_block_ratio = 4
    return c


class _DummyDetok:
    def __init__(self):
        self.last_segment = ""

    def add_token(self, tok: int):
        self.last_segment = f"<{tok}>"

    def finalize(self):
        self.last_segment = ""


def _make_fake_apc():
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    return PrefixCacheStore(
        memory_max_bytes=64 * 1024 * 1024,
        max_entries=8,
        memory_reserve_bytes=0,
    )


@pytest.mark.unit
def test_qsa_cache_layout_supported():
    _, ArraysCache, CacheList, _, QSAKVCache, BatchQSAKVCache, QSAQuantizedKVCache = (
        _import_qsa()
    )
    from heylook_llm.providers.common.prefix_cache import (
        cache_has_recurrent,
        cache_layout_supported,
    )

    assert cache_layout_supported([QSAKVCache()]) is True
    hybrid = [ArraysCache(2), ArraysCache(4), QSAKVCache()]
    assert cache_layout_supported(hybrid) is True
    assert cache_has_recurrent(hybrid) is True
    assert cache_layout_supported([CacheList(QSAKVCache(), ArraysCache(2))]) is True

    # Exact-type gating must continue to reject quantized and batched QSA caches.
    assert cache_layout_supported([QSAQuantizedKVCache()]) is False
    assert cache_layout_supported([BatchQSAKVCache([0])]) is False


@pytest.mark.unit
def test_qsa_2d_text_store_lookup_trim_and_preserves_blocks():
    mx, _, _, _, QSAKVCache, _, _ = _import_qsa()
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    c = _make_qsa_cache(mx, QSAKVCache, 10, multimodal_3d=False, with_blocks=True)
    orig_k = mx.contiguous(c.keys[..., :10, :])
    orig_v = mx.contiguous(c.values[..., :10, :])
    orig_ik = mx.contiguous(c.index_keys)
    orig_ipos = mx.contiguous(c.index_position_ids)
    orig_blk = mx.contiguous(c.index_block_keys)

    store = PrefixCacheStore(max_entries=8)
    tokens = list(range(100, 110))
    assert store.store(tokens, [c]) is True

    # Exact match lookup preserves complete pooled index blocks (10 // 4 == 2)
    hit = store.lookup_full(tokens + [999])
    assert hit.matched_tokens == 10
    assert hit.layers is not None and len(hit.layers) == 1
    r = hit.layers[0]
    assert type(r) is QSAKVCache
    assert r.offset == 10
    assert r.index_block_keys is not None
    assert r.index_block_keys.shape == (1, 1, 2, 8)
    assert r.index_block_ratio == 4
    assert float(mx.max(mx.abs(r.index_block_keys - orig_blk)).item()) == 0.0
    assert float(mx.max(mx.abs(r.keys - orig_k)).item()) == 0.0
    assert float(mx.max(mx.abs(r.values - orig_v)).item()) == 0.0
    assert float(mx.max(mx.abs(r.index_keys - orig_ik)).item()) == 0.0
    assert r.index_position_ids.shape == (1, 10)
    assert r.index_position_ids.tolist() == orig_ipos.tolist()

    # Partial prefix trim lookup (first 6 tokens match -> 6 // 4 == 1 valid block)
    hit_part = store.lookup_full(tokens[:6] + [777, 888])
    assert hit_part.matched_tokens == 6
    rp = hit_part.layers[0]
    assert type(rp) is QSAKVCache
    assert rp.offset == 6
    assert rp.keys.shape[2] == 6
    assert rp.index_keys.shape == (1, 6, 8)
    assert rp.index_position_ids.shape == (1, 6)
    assert rp.index_block_keys is not None
    assert rp.index_block_keys.shape == (1, 1, 1, 8)
    assert rp.index_block_ratio == 4
    assert float(mx.max(mx.abs(rp.index_block_keys - orig_blk[:, :, :1, :])).item()) == 0.0
    assert float(mx.max(mx.abs(rp.index_keys - orig_ik[:, :6])).item()) == 0.0
    assert rp.index_position_ids.tolist() == orig_ipos[:, :6].tolist()

    # Partial prefix trim below one full block (3 < 4) clears index blocks cleanly
    hit_tiny = store.lookup_full(tokens[:3] + [777, 888])
    assert hit_tiny.matched_tokens == 3
    rtiny = hit_tiny.layers[0]
    assert rtiny.index_block_keys is None
    assert rtiny.index_block_ratio is None

    # Store with trim_tail=2
    store_trim = PrefixCacheStore(max_entries=8)
    assert store_trim.store(tokens, [c], trim_tail=2) is True
    hit_t = store_trim.lookup_full(tokens[:8] + [555])
    assert hit_t.matched_tokens == 8
    rt = hit_t.layers[0]
    assert rt.offset == 8
    assert rt.index_keys.shape == (1, 8, 8)
    assert rt.index_position_ids.shape == (1, 8)
    assert rt.index_block_keys is not None and rt.index_block_keys.shape == (1, 1, 2, 8)
    assert rt.index_block_ratio == 4
    assert rt.index_position_ids.tolist() == orig_ipos[:, :8].tolist()


@pytest.mark.unit
def test_qsa_3d_multimodal_position_ids_preserved():
    mx, _, _, _, QSAKVCache, _, _ = _import_qsa()
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    c = _make_qsa_cache(mx, QSAKVCache, 12, multimodal_3d=True, with_blocks=True)
    orig_ik = mx.contiguous(c.index_keys)
    orig_ipos = mx.contiguous(c.index_position_ids)
    assert orig_ipos.shape == (3, 1, 12)

    store = PrefixCacheStore(max_entries=8)
    tokens = list(range(200, 212))
    assert store.store(tokens, [c]) is True

    # Exact lookup preserves 3D shape (3, 1, 12)
    hit = store.lookup_full(tokens + [999])
    assert hit.matched_tokens == 12
    r = hit.layers[0]
    assert r.index_position_ids.shape == (3, 1, 12)
    assert r.index_position_ids.tolist() == orig_ipos.tolist()
    assert float(mx.max(mx.abs(r.index_keys - orig_ik)).item()) == 0.0

    # Partial lookup trims trailing axis only, preserving (3, 1, 5)
    hit_part = store.lookup_full(tokens[:5] + [999, 998])
    assert hit_part.matched_tokens == 5
    rp = hit_part.layers[0]
    assert rp.index_position_ids.shape == (3, 1, 5)
    assert rp.index_position_ids.tolist() == orig_ipos[..., :5].tolist()
    assert rp.index_keys.shape == (1, 5, 8)
    assert float(mx.max(mx.abs(rp.index_keys - orig_ik[:, :5])).item()) == 0.0


@pytest.mark.unit
def test_qsa_inconsistent_state_fails_closed():
    mx, _, _, _, QSAKVCache, _, _ = _import_qsa()
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    store = PrefixCacheStore(max_entries=8)
    tokens = [1, 2, 3, 4, 5, 6]

    # index_keys set without index_position_ids
    c1 = _make_qsa_cache(mx, QSAKVCache, 6)
    c1.index_position_ids = None
    assert store.store(tokens, [c1]) is False

    # index_position_ids set without index_keys
    c2 = _make_qsa_cache(mx, QSAKVCache, 6)
    c2.index_keys = None
    assert store.store(tokens, [c2]) is False

    # index_keys shorter than offset
    c3 = _make_qsa_cache(mx, QSAKVCache, 6)
    c3.index_keys = c3.index_keys[:, :3]
    assert store.store(tokens, [c3]) is False

    # index_position_ids shorter than offset
    c4 = _make_qsa_cache(mx, QSAKVCache, 6)
    c4.index_position_ids = c4.index_position_ids[..., :4]
    assert store.store(tokens, [c4]) is False


@pytest.mark.unit
def test_qsa_mtp_drafter_store_and_restore():
    mx, ArraysCache, _, _, QSAKVCache, _, _ = _import_qsa()
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    arr = ArraysCache(size=4)
    arr[0] = mx.ones((1, 3, 4), dtype=mx.bfloat16) * 1.5
    arr[1] = mx.ones((1, 2, 4, 4), dtype=mx.float32) * 2.0
    target_qsa = _make_qsa_cache(mx, QSAKVCache, 8, with_blocks=True)
    drafter_qsa = _make_qsa_cache(mx, QSAKVCache, 7, with_blocks=True)
    last_hidden = mx.ones((1, 1, 16), dtype=mx.bfloat16) * 3.0

    store = PrefixCacheStore(max_entries=8)
    tokens = list(range(10, 18))
    assert (
        store.store(
            tokens,
            [arr, target_qsa],
            drafter_cache=[drafter_qsa],
            drafter_last_hidden=last_hidden,
        )
        is True
    )

    # Exact hit restores target + drafter QSAKVCache + drafter_last_hidden
    hit = store.lookup_full(tokens + [99])
    assert hit.matched_tokens == 8
    assert hit.drafter_layers is not None and len(hit.drafter_layers) == 1
    dr = hit.drafter_layers[0]
    assert type(dr) is QSAKVCache
    assert dr.offset == 7
    assert dr.index_keys.shape == (1, 7, 8)
    assert dr.index_position_ids.shape == (1, 7)
    assert dr.index_block_keys is not None
    assert dr.index_block_keys.shape == (1, 1, 1, 8)
    assert dr.index_block_ratio == 4
    assert hit.drafter_last_hidden is not None
    assert float(mx.max(mx.abs(hit.drafter_last_hidden - last_hidden)).item()) == 0.0

    # Pure-QSA target + QSA drafter partial trim trims drafter by same drop_tail
    store_trim = PrefixCacheStore(max_entries=8)
    assert (
        store_trim.store(
            tokens,
            [target_qsa],
            drafter_cache=[drafter_qsa],
            drafter_last_hidden=last_hidden,
        )
        is True
    )
    hit_part = store_trim.lookup_full(tokens[:6] + [88, 77])
    assert hit_part.matched_tokens == 6
    assert hit_part.drafter_layers is not None
    dr_part = hit_part.drafter_layers[0]
    assert type(dr_part) is QSAKVCache
    assert dr_part.offset == 5
    assert dr_part.index_keys.shape == (1, 5, 8)
    assert dr_part.index_position_ids.shape == (1, 5)
    assert hit_part.drafter_last_hidden is None


@pytest.mark.unit
def test_qsa_compact_pending_and_bytes_accounting():
    mx, _, _, _, QSAKVCache, _, _ = _import_qsa()
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    # Build a 300-token QSAKVCache so trimming to 10 tokens creates both
    # an oversized KV slab (backing_len >= 300 > 10 + 256) and an oversized
    # index_keys slice (index_backing_len == 300 > 10 + 256).
    c = _make_qsa_cache(mx, QSAKVCache, 300, multimodal_3d=False, with_blocks=True)
    orig_k = mx.contiguous(c.keys[..., :10, :])
    orig_ik = mx.contiguous(c.index_keys[:, :10])
    orig_ipos = mx.contiguous(c.index_position_ids[:, :10])

    store = PrefixCacheStore(max_entries=8)
    tokens = list(range(300))
    assert store.store(tokens, [c], trim_tail=290) is True
    assert store.total_bytes() > 0

    entry = next(iter(store._entries.values()))
    snap = entry.layers[0]
    assert snap.kind == "qsa_kv"
    assert snap.needs_compact is True
    assert snap.index_backing_len == 300
    assert snap.index_block_keys is not None and snap.index_block_keys.shape == (1, 1, 2, 8)
    assert snap.index_block_backing_len == 75

    compacted = store.compact_pending()
    assert compacted >= 1
    assert entry.needs_compact is False
    assert snap.needs_compact is False
    assert snap.backing_len == 10
    assert snap.index_backing_len == 10
    assert snap.index_block_backing_len == 2

    hit = store.lookup_full(tokens[:10] + [999])
    assert hit.matched_tokens == 10
    r = hit.layers[0]
    assert float(mx.max(mx.abs(r.keys - orig_k)).item()) == 0.0
    assert float(mx.max(mx.abs(r.index_keys - orig_ik)).item()) == 0.0
    assert r.index_position_ids.tolist() == orig_ipos.tolist()

    # Second call is a no-op
    assert store.compact_pending() == 0


@pytest.mark.unit
def test_qsa_export_import_snapshot_roundtrip(tmp_path):
    mx, ArraysCache, _, _, QSAKVCache, _, _ = _import_qsa()
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    arr = ArraysCache(size=4)
    arr[0] = mx.ones((1, 3, 4), dtype=mx.bfloat16) * 2.5
    arr[1] = None
    qsa_2d = _make_qsa_cache(mx, QSAKVCache, 6, multimodal_3d=False, with_blocks=True)
    qsa_3d = _make_qsa_cache(mx, QSAKVCache, 6, multimodal_3d=True, with_blocks=True)
    drafter_qsa = _make_qsa_cache(
        mx, QSAKVCache, 5, multimodal_3d=False, with_blocks=True
    )
    dh = mx.ones((1, 1, 8), dtype=mx.bfloat16) * 4.0

    src = PrefixCacheStore(max_entries=8)
    tokens = [10, 20, 30, 40, 50, 60]
    assert (
        src.store(
            tokens,
            [arr, qsa_2d, qsa_3d],
            drafter_cache=[drafter_qsa],
            drafter_last_hidden=dh,
        )
        is True
    )

    snap_path = tmp_path / "qwen4_prefix.safetensors"
    exp = src.export_snapshot(
        snap_path,
        model_id="Qwen4-35B-A3B",
        model_type="qwen4_moe",
        template_sha256="deadbeef",
    )
    assert exp["tokens"] == 6
    assert exp["layers"] == 3
    assert exp["has_drafter"] is True

    dst = PrefixCacheStore(max_entries=8)
    imp = dst.import_snapshot(
        snap_path,
        expected_model_type="qwen4_moe",
        expected_template_sha256="deadbeef",
        expected_layer_count=3,
    )
    assert imp["stored"] is True
    assert imp["has_drafter"] is True

    hit = dst.lookup_full(tokens + [70])
    assert hit.matched_tokens == 6
    r_arr, r_2d, r_3d = hit.layers
    assert type(r_2d) is QSAKVCache
    assert type(r_3d) is QSAKVCache
    assert float(mx.max(mx.abs(r_arr[0] - arr[0])).item()) == 0.0
    assert r_arr[1] is None
    assert r_2d.offset == 6
    assert r_2d.index_position_ids.shape == (1, 6)
    assert r_2d.index_position_ids.tolist() == qsa_2d.index_position_ids.tolist()
    assert float(mx.max(mx.abs(r_2d.index_keys - qsa_2d.index_keys)).item()) == 0.0
    assert r_2d.index_block_keys is not None
    assert r_2d.index_block_ratio == 4
    assert float(mx.max(mx.abs(r_2d.index_block_keys - qsa_2d.index_block_keys)).item()) == 0.0
    assert r_3d.offset == 6
    assert r_3d.index_position_ids.shape == (3, 1, 6)
    assert r_3d.index_position_ids.tolist() == qsa_3d.index_position_ids.tolist()
    assert float(mx.max(mx.abs(r_3d.index_keys - qsa_3d.index_keys)).item()) == 0.0
    assert hit.drafter_layers is not None
    r_dr = hit.drafter_layers[0]
    assert type(r_dr) is QSAKVCache
    assert r_dr.offset == 5
    assert r_dr.index_position_ids.tolist() == drafter_qsa.index_position_ids.tolist()
    assert float(mx.max(mx.abs(hit.drafter_last_hidden - dh)).item()) == 0.0


@pytest.mark.unit
def test_b1_runner_end_to_end_with_qsa_hybrid_cache():
    mx, ArraysCache, _, _, QSAKVCache, _, _ = _import_qsa()
    from heylook_llm.providers.common import b1_runner, prompt_pass

    vocab_size = 32
    seen_prefill_offsets: list[tuple[int, int]] = []

    class _ToyQwen4LM:
        def __init__(self):
            self._rope_deltas = None

        def make_cache(self):
            return [ArraysCache(size=2), QSAKVCache()]

        def __call__(
            self,
            input_ids,
            cache=None,
            inputs_embeds=None,
            logits_to_keep=None,
            **kwargs,
        ):
            seq_len = int(
                inputs_embeds.shape[1]
                if inputs_embeds is not None
                else input_ids.shape[1]
            )
            arr_c, qsa_c = cache
            start = int(qsa_c.offset)
            seen_prefill_offsets.append((start, seq_len))

            prev = arr_c.cache[0] if arr_c.cache[0] is not None else mx.zeros((1, 4))
            arr_c.cache[0] = prev + float(seq_len)

            base = mx.arange(start, start + seq_len, dtype=mx.float32).reshape(
                1, 1, seq_len, 1
            )
            k = mx.broadcast_to(base, (1, 2, seq_len, 4)).astype(mx.bfloat16)
            v = (k * 2.0).astype(mx.bfloat16)
            qsa_c.update_and_fetch(k, v)

            ik = mx.broadcast_to(
                mx.arange(start, start + seq_len, dtype=mx.float32)
                .reshape(1, seq_len, 1)
                .astype(mx.bfloat16),
                (1, seq_len, 8),
            )
            ipos = mx.arange(start, start + seq_len, dtype=mx.int32).reshape(1, seq_len)
            qsa_c.update_indexer(ik, ipos)
            # Populate derived block cache + int ratio so b1_runner's
            # mx.eval([c.state for c in prompt_cache]) exercises the real 6-tuple.
            if qsa_c.offset >= 4:
                qsa_c.index_block_keys = mx.ones(
                    (1, 1, qsa_c.offset // 4, 8), dtype=mx.bfloat16
                )
                qsa_c.index_block_ratio = 4

            target_tok = 4 + (int(qsa_c.offset) % (vocab_size - 6))
            one_hot = (mx.arange(vocab_size) == target_tok).astype(mx.float32) * 20.0
            return SimpleNamespace(logits=one_hot.reshape(1, 1, vocab_size))

    class _ToyOuterModel:
        def __init__(self):
            self.language_model = _ToyQwen4LM()

        def get_input_embeddings(self, input_ids, pixel_values=None, mask=None, **kw):
            n = int(input_ids.shape[1])
            return SimpleNamespace(
                to_dict=lambda: {"inputs_embeds": mx.zeros((1, n, 4), dtype=mx.float32)}
            )

    model = _ToyOuterModel()
    apc = _make_fake_apc()

    prompt1 = [1, 2, 3, 4, 5, 6, 7, 8]
    chunks1 = list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=apc,
            input_ids=mx.array([prompt1], dtype=mx.int32),
            raw_inputs={},
            sampler=lambda x: mx.argmax(x, axis=-1),
            detokenizer=_DummyDetok(),
            processors=[],
            stop_tokens=set(),
            max_tokens=3,
            greedy=True,
        )
    )
    assert len(chunks1) == 3

    # Second turn shares the 8-token prefix and appends 2 new tokens -> should hit cache.
    seen_prefill_offsets.clear()
    prompt2 = prompt1 + [9, 10]
    chunks2 = list(
        b1_runner.generate_b1(
            model=model,
            processor=None,
            apc_manager=apc,
            input_ids=mx.array([prompt2], dtype=mx.int32),
            raw_inputs={},
            sampler=lambda x: mx.argmax(x, axis=-1),
            detokenizer=_DummyDetok(),
            processors=[],
            stop_tokens=set(),
            max_tokens=2,
            greedy=True,
        )
    )
    assert len(chunks2) == 2
    # Warm hit: first forward starts at cached offset (7 or 8), not 0.
    assert seen_prefill_offsets[0][0] >= 7
    store = prompt_pass.get_or_create_b1_cache(apc)
    assert store is not None and store.hits >= 1

    # Verify restored QSAKVCache in the store has exact index_keys & index_position_ids
    hit = store.lookup_full(prompt1 + [99])
    assert hit.matched_tokens >= 7
    r_qsa = hit.layers[1]
    assert type(r_qsa) is QSAKVCache
    assert r_qsa.index_keys.shape == (1, hit.matched_tokens, 8)
    assert r_qsa.index_position_ids.tolist() == [list(range(hit.matched_tokens))]
    assert r_qsa.index_block_keys is not None
    assert r_qsa.index_block_keys.shape == (1, 1, hit.matched_tokens // 4, 8)
    assert r_qsa.index_block_ratio == 4


@pytest.mark.parametrize("bits", [4, 8])
def test_qsa_quantized_kv_cache_roundtrip_trim_compact_export_and_salt_isolation(tmp_path, bits):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.models._primitives.caches import (
        QSAKVCache,
        QSAQuantizedKVCache,
        clone_prompt_cache,
        fork_cache,
        make_qsa_kv_cache,
        select_cache_rows,
    )
    from heylook_llm.providers.common import vlm_engine
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore, cache_layout_supported

    # 1. QSAKVCache.to_quantized preserves sparse indexer state and pooled blocks.
    src = QSAKVCache()
    k = mx.random.normal((1, 2, 16, 64)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 16, 64)).astype(mx.bfloat16)
    src.update_and_fetch(k, v)
    ik = mx.random.normal((1, 16, 8)).astype(mx.bfloat16)
    ipos = mx.arange(16, dtype=mx.int32)[None, :]
    src.update_indexer(ik, ipos)
    src.index_block_keys = mx.random.normal((1, 1, 4, 8)).astype(mx.bfloat16)
    src.index_block_ratio = 4
    mx.eval(src.keys, src.values, src.index_keys, src.index_position_ids, src.index_block_keys)

    q = src.to_quantized(group_size=64, bits=bits)
    assert type(q) is QSAQuantizedKVCache
    assert q.bits == bits and q.group_size == 64 and q.offset == 16
    assert q.index_keys.shape == (1, 16, 8)
    assert q.index_block_keys.shape == (1, 1, 4, 8)
    assert q.index_block_ratio == 4
    assert cache_layout_supported([q]) is True

    # 2. clone_prompt_cache / fork_cache / select_cache_rows preserve QSAQuantizedKVCache.
    cloned = clone_prompt_cache([q])[0]
    assert type(cloned) is QSAQuantizedKVCache
    assert cloned.bits == bits and cloned.offset == 16 and cloned.index_block_ratio == 4
    forked = fork_cache([q], batch_size=2)[0]
    assert type(forked) is QSAQuantizedKVCache
    assert forked.keys[0].shape[0] == 2 and forked.index_keys.shape[0] == 2
    selected = select_cache_rows([forked], [1])[0]
    assert type(selected) is QSAQuantizedKVCache
    assert selected.keys[0].shape[0] == 1 and selected.index_keys.shape[0] == 1

    # 3. trim() preserves complete pooled blocks below offset // ratio.
    assert q.trim(3) == 3
    assert q.offset == 13
    assert q.index_keys.shape == (1, 13, 8)
    assert q.index_block_keys.shape == (1, 1, 3, 8)

    # 4. PrefixCacheStore store/lookup/partial-trim/compact/export/import round-trip.
    q2 = make_qsa_kv_cache(kv_bits=bits, kv_group_size=64)
    assert type(q2) is QSAQuantizedKVCache
    big_k = mx.random.normal((1, 2, 300, 64)).astype(mx.bfloat16)
    big_v = mx.random.normal((1, 2, 300, 64)).astype(mx.bfloat16)
    q2.update_and_fetch(big_k, big_v)
    q2.update_indexer(
        mx.random.normal((1, 300, 8)).astype(mx.bfloat16),
        mx.arange(300, dtype=mx.int32)[None, :],
    )
    q2.index_block_keys = mx.random.normal((1, 1, 75, 8)).astype(mx.bfloat16)
    q2.index_block_ratio = 4
    mx.eval(q2.state[:5])

    store = PrefixCacheStore(max_entries=4, memory_max_bytes=0)
    toks = list(range(12))
    assert store.store(toks, [q2], extra_hash=bits, cache_trim_tail=288) is True
    assert store.compact_pending() >= 1

    hit = store.lookup_full(toks[:10] + [99], extra_hash=bits)
    assert hit.matched_tokens == 10
    rq = hit.layers[0]
    assert type(rq) is QSAQuantizedKVCache
    assert rq.bits == bits and rq.group_size == 64 and rq.offset == 10
    assert rq.keys[0].shape[2] == 10 and rq.index_keys.shape == (1, 10, 8)
    assert rq.index_block_keys.shape == (1, 1, 2, 8)

    snap_path = tmp_path / f"qsa_q{bits}.safetensors"
    store.export_snapshot(snap_path, token_ids=toks, extra_hash=bits, model_type="qwen4")
    store2 = PrefixCacheStore(max_entries=4, memory_max_bytes=0)
    with pytest.raises(ValueError, match="kv_bits mismatch"):
        store2.import_snapshot(
            snap_path,
            expected_model_type="qwen4",
            expected_kv_bits=None,
            check_kv_bits=True,
        )
    res = store2.import_snapshot(
        snap_path,
        expected_model_type="qwen4",
        expected_kv_bits=bits,
        check_kv_bits=True,
    )
    assert res["stored"] is True
    hit2 = store2.lookup_full(toks + [99], extra_hash=bits)
    assert hit2.matched_tokens == 12
    assert type(hit2.layers[0]) is QSAQuantizedKVCache
    assert hit2.layers[0].bits == bits

    # 5. Model apc_key_dependencies() isolates full-precision, 8-bit, and 4-bit salts.
    from heylook_llm.models.qwen4.config import Qwen4TextConfig
    from heylook_llm.models.qwen4.language import Qwen4LanguageModel

    cfg = Qwen4TextConfig.from_dict(
        {
            "model_type": "qwen4_text",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": 128,
            "layer_types": ["full_attention", "full_attention"],
            "indexer_num_heads": 2,
            "indexer_head_dim": 16,
            "indexer_compress_ratio": 4,
            "indexer_block_topk": 1,
            "rope_scaling": {"mrope_section": [8, 12, 12]},
        }
    )
    lm = Qwen4LanguageModel(cfg)
    mx.eval(lm.parameters())
    h_none = vlm_engine.semantic_extra_hash(model=lm)
    lm.configure_kv_quantization(8, kv_group_size=64)
    h_8 = vlm_engine.semantic_extra_hash(model=lm)
    lm.configure_kv_quantization(4, kv_group_size=64)
    h_4 = vlm_engine.semantic_extra_hash(model=lm)
    assert len({h_none, h_8, h_4}) == 3

    # End-to-end quantized QSA prefill + T=1 decode + T=3 verify.
    lm.configure_kv_quantization(bits, kv_group_size=64)
    q_caches = lm.make_cache()
    assert all(type(c) is QSAQuantizedKVCache and c.bits == bits for c in q_caches)
    out_pf = lm(mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=mx.int32), cache=q_caches)
    mx.eval(out_pf.logits)
    assert bool(mx.all(mx.isfinite(out_pf.logits)).item())
    out_dec = lm(mx.array([[11]], dtype=mx.int32), cache=q_caches)
    mx.eval(out_dec.logits)
    assert bool(mx.all(mx.isfinite(out_dec.logits)).item())
    out_ver = lm(mx.array([[12, 13, 14]], dtype=mx.int32), cache=q_caches)
    mx.eval(out_ver.logits)
    assert bool(mx.all(mx.isfinite(out_ver.logits)).item())


@pytest.mark.unit
def test_qsa_quantized_step_and_truthful_kv_bits_skipped():
    _, _, _, _, _, _, _ = _import_qsa()
    from heylook_llm.models._primitives.caches import QSAQuantizedKVCache
    from heylook_llm.providers import mlx_describe

    assert QSAQuantizedKVCache.step == 1024

    provider = SimpleNamespace(
        model_id="non-qsa-test",
        config={"kv_bits": 8, "model_path": "/nonexistent"},
        model=None,
        processor=None,
        is_vlm=False,
        _apc=None,
        _draft=None,
        drafter_skipped=None,
        kv_bits_skipped="kv_bits=8 is not supported by this model family; KV cache is unquantized",
        loaded_chat_template=None,
        _strategies={},
    )
    obs = mlx_describe.observe_mlx_provider(provider)
    assert "kv_bits" in obs.settings
    assert obs.settings["kv_bits"].value is None
    assert obs.settings["kv_bits"].configured == 8
    assert obs.settings["kv_bits"].provenance == "observed"
    assert "not supported" in obs.settings["kv_bits"].reason
