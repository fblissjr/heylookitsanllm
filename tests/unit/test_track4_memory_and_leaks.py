"""Track 4 regression tests: Metal memory & disk leak elimination.

Covers:
- PrefixCacheStore physical slab accounting (deduplicated by backing_token),
  widest-sibling eviction & oversized-G rejection compaction re-arming,
  _BackingTracker.clear() / post-accept commit, and memory_reserve_bytes refusal.
- gc.disable() weakref zero-cycle teardown (P-4) for Gemma 4 runtime/vision
  binders, Qwen 3.5 verify binder, and PrefixCacheStore pipeline APC sync.
- MLXProvider.clear_cache() clearing old _apc, breaking pipeline sync, and
  invoking mx.clear_cache().
- Preset snapshot corrupt-file cleanup, warm-vs-delete TOCTOU 409 + unlink,
  and CLI _SQLitePresetStore snapshot invalidation.
- VisionFeatureCache RAM-derived max_bytes, recursive nested container
  byte accounting, and oversized-entry skip without wiping existing entries.
- Bounded accept_lens / draft_lens history in _record_speculative_round.
"""

from __future__ import annotations

import gc
from types import SimpleNamespace
import weakref

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest


def _make_kv_cache(mx, n_tokens: int, *, reserve: int = 0, dims: int = 2):
    from mlx_vlm.models.cache import KVCache

    kv = KVCache()
    vals = mx.arange(1, n_tokens + 1, dtype=mx.float32).reshape(1, 1, n_tokens, 1)
    k = mx.broadcast_to(vals, (1, 1, n_tokens, dims))
    kv.update_and_fetch(k, k * 2.0)
    mx.eval(kv.keys, kv.values)
    if reserve > 0:
        mx.eval(*kv.prefix_cache_reserve(reserve))
    return kv


def test_prefix_cache_evicting_widest_sibling_rearms_compaction_and_shrinks_bytes():
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    kv = _make_kv_cache(mx, 450, reserve=768, dims=2)
    backing_len = int(kv.keys.shape[2])
    assert backing_len >= 768
    bytes_per_tok = 2 * 4 * 2  # K + V, float32, 2 dims
    backing_bytes = backing_len * bytes_per_tok

    store = PrefixCacheStore(memory_max_bytes=backing_bytes * 4, max_entries=8)
    tokens = list(range(100, 550))

    # Prompt-end P (100 tok, allow_kv_compact=False) + Post-gen G (450 tok)
    assert store.store(
        tokens, [kv], extra_hash=7, trim_tail=350, cache_trim_tail=350, allow_kv_compact=False
    )
    assert store.total_bytes() == backing_bytes

    assert store.store(
        tokens, [kv], extra_hash=7, trim_tail=0, cache_trim_tail=0, allow_kv_compact=True
    )
    # Shared backing_token must deduplicate physical slab bytes (1x, not 2x).
    assert store.total_bytes() == backing_bytes

    # Compact while G is present -> backing_len shrinks to widest sibling (450), P stays uncompacted.
    assert store.compact_pending() == 1
    assert store.total_bytes() == 450 * bytes_per_tok
    assert store.compact_pending() == 0

    # Now evict G (widest sibling). Surviving sibling P (100 tok on 450-tok slab, 450 > 100 + 256)
    # must have needs_compact re-armed automatically!
    g_key = (7, tuple(tokens))
    with store._lock:
        removed = store._evict_key_locked(g_key)
    assert removed is not None
    p_entry = next(iter(store._entries.values()))
    assert p_entry.needs_compact is True
    assert p_entry.layers[0].needs_compact is True

    assert store.compact_pending() == 1
    assert store.total_bytes() == 100 * bytes_per_tok
    assert p_entry.layers[0].backing_len == 100


def test_prefix_cache_rejected_oversized_entry_rearms_sibling_and_leaves_backing_tracker_clean():
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    kv = _make_kv_cache(mx, 450, reserve=768, dims=2)
    backing_len = int(kv.keys.shape[2])
    bytes_per_tok = 2 * 4 * 2
    backing_bytes = backing_len * bytes_per_tok

    store = PrefixCacheStore(memory_max_bytes=backing_bytes + 64, max_entries=8)
    tokens = list(range(1, 451))

    # Store prompt-end P with allow_kv_compact=False (simulating will_store_postgen=True).
    assert store.store(
        tokens, [kv], extra_hash=3, trim_tail=350, cache_trim_tail=350, allow_kv_compact=False
    )
    assert len(store._backing_tracker._by_cache) == 1
    p_entry = next(iter(store._entries.values()))
    assert p_entry.needs_compact is False

    # Now shrink budget so G is rejected on memory_max_bytes -> P must be re-armed!
    store.memory_max_bytes = backing_bytes - 1
    assert not store.store(
        tokens, [kv], extra_hash=3, trim_tail=0, cache_trim_tail=0, allow_kv_compact=True
    )
    assert p_entry.needs_compact is True
    assert store.compact_pending() == 1
    assert store.total_bytes() == 100 * bytes_per_tok

    # Rejected brand-new cache must NOT pollute _BackingTracker._by_cache.
    kv_big = _make_kv_cache(mx, 600, reserve=768, dims=2)
    assert not store.store(list(range(1000, 1600)), [kv_big], extra_hash=9)
    assert kv_big not in store._backing_tracker._by_cache

    # clear() must empty _BackingTracker._by_cache as well as _entries.
    store.clear()
    assert len(store._backing_tracker._by_cache) == 0
    assert store.total_bytes() == 0


def test_prefix_cache_refuses_insertion_when_headroom_stays_below_reserve():
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    store = PrefixCacheStore(
        memory_max_bytes=10 * 1024 * 1024,
        max_entries=8,
        memory_reserve_bytes=100_000,
        headroom_fn=lambda: 50_000,
    )
    kv = _make_kv_cache(mx, 32, dims=2)
    assert not store.store(list(range(1, 33)), [kv], extra_hash=1)
    assert store.is_empty()


def test_weak_bound_methods_zero_cycle_teardown_with_gc_disabled():
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common import (
        gemma4_runtime,
        gemma4_vision,
        mlx_pipeline,
        qwen3_5_runtime,
    )
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    # 1. Gemma 4 text_masks + patch_embedder + logits/shared_kv/verify_hidden
    class _Gemma4TextModel:
        __module__ = "mlx_vlm.models.gemma4.language"

        def __init__(self):
            self.window_size = 4
            self.layers = []
            self.embed_tokens = SimpleNamespace(bits=4, as_linear=lambda h: h)

        def _make_masks(self, h, cache, mm_token_type_ids):
            return None

        def _apply_blockwise_bidirectional_overlay(self, *args, **kwargs):
            return None

    class _Gemma4LM:
        __module__ = "mlx_vlm.models.gemma4.language"

        def __init__(self):
            self.model = _Gemma4TextModel()
            self.final_logit_softcapping = None

        def logits_from_hidden(self, hidden):
            return hidden

        def shared_kv_from_cache(self, caches):
            return {}

        def speculative_verify_hidden(self, inputs, cache):
            return inputs, {}, None

    class _Gemma4PatchEmbedder:
        __module__ = "mlx_vlm.models.gemma4.vision"

        def __init__(self):
            self.position_embedding_table = mx.zeros((2, 4, 4), dtype=mx.float32)

        def _position_embeddings(self, patch_positions, padding_positions):
            return patch_positions

    class _Gemma4Wrapper:
        def __init__(self):
            self.language_model = _Gemma4LM()
            self.vision_tower = SimpleNamespace(patch_embedder=_Gemma4PatchEmbedder())
            self.config = SimpleNamespace(model_type="gemma4")

    # 2. Qwen 3.5 verify binder (satisfies _qwen3_5_lm_looks_compatible)
    class _Qwen35SelfAttn:
        q_proj = staticmethod(lambda x: x)
        k_proj = staticmethod(lambda x: x)
        v_proj = staticmethod(lambda x: x)
        o_proj = staticmethod(lambda x: x)
        _prepare_projected_qkv = staticmethod(lambda x: x)
        scale = 1.0
        rotary_emb = staticmethod(lambda x: x)

    class _Qwen35Layer:
        is_linear = False
        input_layernorm = staticmethod(lambda x: x)
        post_attention_layernorm = staticmethod(lambda x: x)
        mlp = staticmethod(lambda x: x)
        self_attn = _Qwen35SelfAttn()

    class _Qwen35LM:
        __module__ = "mlx_vlm.models.qwen3_5.language"

        def __init__(self):
            self.args = SimpleNamespace(tie_word_embeddings=True)
            self.model = SimpleNamespace(
                layers=[_Qwen35Layer()],
                fa_idx=0,
                ssm_idx=0,
                embed_tokens=lambda x: x,
                norm=lambda x: x,
            )

        def speculative_verify_hidden(self, inputs, cache):
            return inputs, {}, None

        def speculative_logits_from_hidden(self, hidden):
            return hidden

        def speculative_argmax_from_hidden(self, hidden):
            return hidden

    class _FakeGroup:
        def rank(self):
            return 0

        def size(self):
            return 2

    gc.collect()
    gc.disable()
    try:
        # Gemma 4
        wrapper = _Gemma4Wrapper()
        lm_ref = weakref.ref(wrapper.language_model)
        tm_ref = weakref.ref(wrapper.language_model.model)
        emb_ref = weakref.ref(wrapper.vision_tower.patch_embedder)
        assert gemma4_vision.bind_position_gather(wrapper) is True
        assert gemma4_vision.bind_text_masks(wrapper) is True
        assert gemma4_runtime._bind_logits_from_hidden(wrapper.language_model, min_out_rows=1) is True
        assert gemma4_runtime._bind_shared_kv_from_cache(wrapper.language_model) is True
        assert gemma4_runtime._bind_speculative_verify_hidden(wrapper.language_model) is True
        del wrapper
        assert lm_ref() is None, "Gemma4 LM leaked via reference cycle with gc disabled"
        assert tm_ref() is None, "Gemma4 text_model leaked via reference cycle with gc disabled"
        assert emb_ref() is None, "Gemma4 patch_embedder leaked via reference cycle with gc disabled"

        # Qwen 3.5 verify binder
        qwen_lm = _Qwen35LM()
        qwen_ref = weakref.ref(qwen_lm)
        assert qwen3_5_runtime._bind_qwen3_5_verify(qwen_lm) is True
        del qwen_lm
        assert qwen_ref() is None, "Qwen3.5 LM leaked via reference cycle with gc disabled"

        # Parakeet runtime binder (no strong reference to model in _pred_step/_joint_step closures)
        from heylook_llm import audio_runtime

        class ParakeetTDT:
            def __init__(self):
                self.encoder = SimpleNamespace(layers=[])
                self.decoder = SimpleNamespace(
                    prediction={
                        "embed": lambda x: x,
                        "dec_rnn": lambda e, s: (e, s),
                    }
                )
                self.joint = SimpleNamespace(
                    enc=lambda x: x,
                    pred=lambda x: x,
                    joint_net=[],
                )
                self.blank_id = 0
                self.durations = [0, 1]
                self.encoder_config = SimpleNamespace(subsampling_factor=1)
                self.preprocessor_config = SimpleNamespace(sample_rate=16000, hop_length=160)
                self.vocabulary = []

            def parameters(self):
                return {}

            def update(self, params):
                pass

        pk = ParakeetTDT()
        pk_ref = weakref.ref(pk)
        pk_res = audio_runtime.bind_parakeet_runtime(pk)
        assert pk_res.get("tdt_fast_decode") is True or pk_res.get("applied") is False
        del pk
        assert pk_ref() is None, "ParakeetTDT leaked via bind_parakeet_runtime cycle with gc disabled"

        # PrefixCacheStore + install_rank0_apc_sync
        store = PrefixCacheStore(memory_max_bytes=1024 * 1024, max_entries=4)
        store_ref = weakref.ref(store)
        mlx_pipeline.install_rank0_apc_sync(store, group=_FakeGroup())
        assert getattr(store, "_heylook_pipeline_sync_wrapped", False) is True
        del store
        assert store_ref() is None, "PrefixCacheStore leaked via install_rank0_apc_sync cycle with gc disabled"
    finally:
        gc.enable()
        gc.collect()


def test_mlx_provider_clear_cache_clears_old_apc_and_metal_cache(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.generation_gate import GenerationGate
    from heylook_llm.providers.common import mlx_pipeline, vlm_engine
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore
    from heylook_llm.providers.mlx_provider import MLXProvider

    p = MLXProvider.__new__(MLXProvider)
    p.model_id = "mlx-clear-cache-test"
    p.config = {}
    p._gen_gate = GenerationGate()
    p._ensure_lifecycle()
    p._strategies = {}
    p._draft = None
    p._pipeline_group = None
    p._prefix_snapshot_report = {"ok": True}

    old_store = PrefixCacheStore(memory_max_bytes=1024 * 1024, max_entries=4)
    kv = _make_kv_cache(mx, 16, dims=2)
    assert old_store.store(list(range(1, 17)), [kv], extra_hash=1)
    assert not old_store.is_empty()

    class _FakeGroup:
        def rank(self):
            return 0

        def size(self):
            return 2

    mlx_pipeline.install_rank0_apc_sync(old_store, group=_FakeGroup())
    p._apc = old_store

    new_store = PrefixCacheStore(memory_max_bytes=1024 * 1024, max_entries=4)
    monkeypatch.setattr(vlm_engine, "make_prefix_cache_store", lambda: new_store)
    clear_calls = []
    monkeypatch.setattr(mx, "clear_cache", lambda: clear_calls.append(1))

    assert p.clear_cache() is True
    assert old_store.is_empty()
    assert not getattr(old_store, "_heylook_pipeline_sync_wrapped", False)
    assert p._apc is new_store
    assert len(clear_calls) == 1


def test_delete_preset_snapshots_removes_corrupt_files_and_respects_filters(tmp_path, monkeypatch):
    from heylook_llm import preset_snapshots

    monkeypatch.setattr(preset_snapshots, "preset_snapshot_dir", lambda: tmp_path)

    p1_m1 = preset_snapshots.snapshot_path_for("preset-alpha", "model-1")
    p1_m2 = preset_snapshots.snapshot_path_for("preset-alpha", "model-2")
    p2_m1 = preset_snapshots.snapshot_path_for("preset-beta", "model-1")

    # Write corrupt / truncated / 0-byte files
    p1_m1.write_bytes(b"")
    p1_m2.write_bytes(b"\xff\x00not-safetensors")
    p2_m1.write_bytes(b"corrupt-other-preset")

    # Deleting only model-1 for preset-alpha leaves preset-alpha/model-2 and preset-beta intact
    assert preset_snapshots.delete_preset_snapshots("preset-alpha", model_id="model-1") == 1
    assert not p1_m1.exists()
    assert p1_m2.exists()
    assert p2_m1.exists()

    # Deleting all snapshots for preset-alpha removes model-2 without touching preset-beta
    assert preset_snapshots.delete_preset_snapshots("preset-alpha") == 1
    assert not p1_m2.exists()
    assert p2_m1.exists()


def test_create_preset_snapshot_warm_vs_delete_toctou_unlinks_and_returns_409(tmp_path, monkeypatch):
    from heylook_llm import db, preset_api, preset_snapshots

    monkeypatch.setattr(preset_snapshots, "preset_snapshot_dir", lambda: tmp_path)

    app = FastAPI()
    app.include_router(preset_api.preset_router)

    import asyncio

    conn = asyncio.run(db.get_connection(path=tmp_path / "conv.db"))
    preset = asyncio.run(
        db.create_preset(conn, name="toctou-test", system_prompt="You are helpful.")
    )
    app.state.db = conn

    written_paths = []

    class _FakeProvider:
        def check_capacity(self):
            pass

        def warm_and_export_prefix_snapshot(self, out_path, **_kwargs):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"simulated-snapshot")
            written_paths.append(out_path)
            # Simulate a concurrent delete_preset_snapshot invalidating this preset mid-warm
            preset_api._bump_snapshot_epoch(preset["id"])
            return {
                "filename": out_path.name,
                "tokens": 32,
                "layers": 2,
                "file_bytes": 18,
                "backend": "cow_prefix",
            }

    model_cfg = SimpleNamespace(id="mlx-test", provider="mlx")
    app.state.router_instance = SimpleNamespace(
        app_config=SimpleNamespace(models=[model_cfg]),
        get_loaded_models=lambda: {"mlx-test": _FakeProvider()},
    )

    try:
        client = TestClient(app)
        resp = client.post(
            f"/v1/presets/{preset['id']}/snapshot",
            json={"model_id": "mlx-test"},
        )
        assert resp.status_code == 409
        assert written_paths and not written_paths[0].exists()
    finally:
        asyncio.run(conn.close())


def test_cli_sqlite_preset_store_invalidates_snapshots_on_update(tmp_path, monkeypatch):
    from heylook_llm import cli, preset_io, preset_snapshots

    monkeypatch.setattr(preset_snapshots, "preset_snapshot_dir", lambda: tmp_path)
    db_path = tmp_path / "cli_presets.db"
    store = cli._SQLitePresetStore(db_path)

    rec = preset_io.PresetRecord(
        name="cli-snap",
        system_prompt="Prompt v1",
        params={"temperature": 0.5},
        external_key="cli-snap",
    )
    created = store.create_preset(rec)
    snap_path = preset_snapshots.snapshot_path_for(created["id"], "model-x")
    snap_path.write_bytes(b"stale-snap")
    assert snap_path.exists()

    # update_preset_prompt must delete stale snapshot
    store.update_preset_prompt(created["id"], "Prompt v2")
    assert not snap_path.exists()

    # Recreate snapshot and update via update_preset with changed thinking param
    snap_path.write_bytes(b"stale-snap-2")
    rec2 = preset_io.PresetRecord(
        name="cli-snap",
        system_prompt="Prompt v2",
        params={"temperature": 0.5, "enable_thinking": False},
        external_key="cli-snap",
    )
    store.update_preset(created["id"], rec2)
    assert not snap_path.exists()


def test_vision_feature_cache_ram_derived_cap_and_nested_container_accounting(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.vision_feature_cache import (
        VISION_CACHE_MAX_ENV,
        VisionFeatureCache,
        _feature_nbytes,
        default_vision_cache_max_bytes,
    )

    monkeypatch.delenv(VISION_CACHE_MAX_ENV, raising=False)
    # 16 GiB working set -> 5% = 819.2 MiB (between 256 MiB min and 4 GiB max)
    assert default_vision_cache_max_bytes(16 * (1 << 30)) == int(16 * (1 << 30) * 0.05)
    # Tiny working set clamps to 256 MiB
    assert default_vision_cache_max_bytes(1 * (1 << 30)) == 256 * (1 << 20)
    # Huge working set clamps to 4 GiB
    assert default_vision_cache_max_bytes(256 * (1 << 30)) == 4 * (1 << 30)
    # Env override wins
    monkeypatch.setenv(VISION_CACHE_MAX_ENV, "2.5")
    assert default_vision_cache_max_bytes(16 * (1 << 30)) == int(2.5 * (1 << 30))
    monkeypatch.delenv(VISION_CACHE_MAX_ENV, raising=False)

    # Nested dict/list/object container accounting (and aliased array dedupe)
    a = mx.zeros((4, 8), dtype=mx.float32)  # 128 bytes
    b = mx.zeros((2, 8), dtype=mx.float32)  # 64 bytes
    mx.eval(a, b)
    nested = {
        "image_embeds": [a, b],
        "alias": a,  # same array object -> must NOT double count
        "meta": SimpleNamespace(extra=(mx.zeros((1, 4), dtype=mx.float32), "tag")),  # +16 bytes
    }
    assert _feature_nbytes(nested) == 128 + 64 + 16

    # Oversized single entry is skipped without wiping existing cache entries
    cache = VisionFeatureCache(max_entries=4, max_bytes=256)
    cache.put("small", a)
    assert cache.stats()["entries"] == 1
    assert cache.stats()["bytes"] == 128

    huge = mx.zeros((10, 10), dtype=mx.float32)  # 400 bytes > 256 cap
    mx.eval(huge)
    cache.put("huge", huge)
    assert cache.get("huge") is None
    assert cache.get("small") is a
    assert cache.stats()["bytes"] == 128


def test_record_speculative_round_bounds_history_lists():
    from heylook_llm.providers.common.speculative_verify import (
        MAX_SPECULATIVE_HISTORY,
        _record_speculative_round,
    )

    draft = SimpleNamespace(accept_lens=[], draft_lens=[])
    total = MAX_SPECULATIVE_HISTORY + 500
    for i in range(total):
        _record_speculative_round(draft, i % 4, 4)

    assert len(draft.accept_lens) == MAX_SPECULATIVE_HISTORY
    assert len(draft.draft_lens) == MAX_SPECULATIVE_HISTORY
    assert draft.speculative_total_rounds == total
    assert draft.speculative_total_drafted == total * 4
