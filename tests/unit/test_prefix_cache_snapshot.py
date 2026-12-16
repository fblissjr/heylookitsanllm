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


def test_prefix_cache_snapshot_with_attention_sink_roundtrip(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx_vlm.models.cache import ArraysCache, AttentionSinkKVCache, CacheList
    from heylook_llm.providers.common.prefix_cache import (
        PrefixCacheStore,
        cache_layout_supported,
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

    caches = [CacheList(global_sink, arr0), CacheList(sliding_sink, arr1)]
    assert cache_layout_supported(caches) is True

    tokens = list(range(100, 120))  # 20 tokens
    src_store = PrefixCacheStore(max_entries=4)
    assert src_store.store(tokens, caches) is True

    snap_path = tmp_path / "inkling_cow_prefix.safetensors"
    exp = src_store.export_snapshot(
        snap_path,
        model_id="Inkling-2-Mini",
        model_type="inkling2_loop",
        template_sha256="deadbeef12345678",
    )
    assert exp["tokens"] == 20
    assert exp["layers"] == 2

    dst_store = PrefixCacheStore(max_entries=4)
    imp = dst_store.import_snapshot(
        snap_path,
        expected_model_type="inkling2_loop",
        expected_template_sha256="deadbeef12345678",
        expected_layer_count=2,
    )
    assert imp["stored"] is True
    assert imp["tokens"] == 20

    hit = dst_store.lookup_full(tokens + [999])
    assert hit.matched_tokens == 20
    assert hit.layers is not None and len(hit.layers) == 2
    g_restored = hit.layers[0].caches[0]
    s_restored = hit.layers[1].caches[0]
    assert isinstance(g_restored, AttentionSinkKVCache)
    assert isinstance(s_restored, AttentionSinkKVCache)
    assert g_restored.max_size is None and g_restored.offset == 20
    assert s_restored.max_size == 8 and s_restored.offset == 20
    assert s_restored.state[0].shape[2] == 8
    assert float(mx.max(mx.abs(hit.layers[0].caches[1][0] - arr0[0])).item()) == 0.0
    assert float(mx.max(mx.abs(hit.layers[1].caches[1][2] - arr1[2])).item()) == 0.0


def test_admin_prefix_snapshot_endpoint_guards_and_export(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from heylook_llm.admin_api import admin_router
    from heylook_llm.config import GGUFModelConfig, MLXModelConfig, ModelConfig

    model_dir = tmp_path / "inkling-m"
    model_dir.mkdir()
    gguf_file = tmp_path / "m.gguf"
    gguf_file.write_bytes(b"GGUF")

    mlx_cfg = ModelConfig(
        id="inkling-m",
        provider="mlx",
        config=MLXModelConfig(model_path=str(model_dir)),
    )
    gguf_cfg = ModelConfig(
        id="gguf-m",
        provider="gguf",
        config=GGUFModelConfig(model_path=str(gguf_file)),
    )

    class _FakeProvider:
        def __init__(self, *, empty=False):
            self.is_diffusion = False
            self.empty = empty

        def export_prefix_snapshot(self, out_path):
            if self.empty:
                raise KeyError("empty")
            out_path.write_bytes(b"SNAP")
            return {
                "filename": out_path.name,
                "tokens": 128,
                "layers": 48,
                "has_drafter": False,
                "file_bytes": 4,
                "backend": "apc_exact",
            }

    loaded_map = {}

    class _FakeRouter:
        config_path = str(tmp_path / "heylook.toml")
        app_config = SimpleNamespace(models=[mlx_cfg, gguf_cfg])
        derived_configs = {}
        stored_in = {}
        last_scan_failed = []
        loaded_configs = {}

        def get_loaded_models(self):
            return loaded_map

        def reload_config(self):
            pass

    app = FastAPI()
    app.include_router(admin_router)
    app.state.router_instance = _FakeRouter()
    monkeypatch.delenv("HEYLOOK_READONLY_MODEL_CONFIG", raising=False)
    monkeypatch.delenv("HEYLOOK_ADMIN_TOKEN", raising=False)
    monkeypatch.setenv("HEYLOOK_PRESET_SNAPSHOT_DIR", str(tmp_path / "snapshots"))

    # Seed a checkpoint weight file in model_dir to prove HTTP export never touches it.
    (model_dir / "model.safetensors").write_bytes(b"ORIGINAL_WEIGHTS")

    client = TestClient(app)

    # 404 unknown model
    assert client.post("/v1/admin/models/missing/prefix-snapshot").status_code == 404
    # 400 non-MLX model
    assert client.post("/v1/admin/models/gguf-m/prefix-snapshot").status_code == 400
    # 409 unloaded model
    assert client.post("/v1/admin/models/inkling-m/prefix-snapshot").status_code == 409

    # 400 unsafe filename
    loaded_map["inkling-m"] = _FakeProvider(empty=False)
    assert client.post(
        "/v1/admin/models/inkling-m/prefix-snapshot",
        json={"filename": "../escape.safetensors", "pin": False},
    ).status_code == 400
    assert client.post(
        "/v1/admin/models/inkling-m/prefix-snapshot",
        json={"filename": "not_st.bin", "pin": False},
    ).status_code == 400

    # 409 empty prefix cache
    loaded_map["inkling-m"] = _FakeProvider(empty=True)
    assert client.post(
        "/v1/admin/models/inkling-m/prefix-snapshot",
        json={"filename": "prefix_snapshot.safetensors", "pin": False},
    ).status_code == 409

    # 200 success (pin=False writes file under managed snapshot dir, leaving model_dir untouched)
    from heylook_llm.preset_snapshots import model_snapshot_dir

    loaded_map["inkling-m"] = _FakeProvider(empty=False)
    resp = client.post(
        "/v1/admin/models/inkling-m/prefix-snapshot",
        json={"filename": "model.safetensors", "pin": False},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["filename"] == "model.safetensors"
    assert body["tokens"] == 128
    assert body["layers"] == 48
    assert body["backend"] == "apc_exact"
    assert body["pinned"] is False
    managed_out = model_snapshot_dir("inkling-m") / "model.safetensors"
    assert managed_out.read_bytes() == b"SNAP"
    assert (model_dir / "model.safetensors").read_bytes() == b"ORIGINAL_WEIGHTS"

    # 409 when existing target file lacks heylook_prefix_snapshot_v1 header
    resp_conflict = client.post(
        "/v1/admin/models/inkling-m/prefix-snapshot",
        json={"filename": "model.safetensors", "pin": False},
    )
    assert resp_conflict.status_code == 409
    assert managed_out.read_bytes() == b"SNAP"


def test_prefix_cache_snapshot_fail_closed_identity_checks(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx_vlm.models.cache import KVCache
    from heylook_llm.preset_snapshots import compute_checkpoint_identity, inspect_snapshot_file
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    m_dir = tmp_path / "model_4bit"
    m_dir.mkdir()
    (m_dir / "config.json").write_text('{"model_type": "gemma4", "quantization": {"bits": 4, "group_size": 32}}')
    (m_dir / "tokenizer.json").write_text('{"version": "1.0"}')
    (m_dir / "tokenizer_config.json").write_text('{"eos_token": "<eos>"}')

    id_4bit = compute_checkpoint_identity(m_dir, template_body="tpl_v1")
    assert id_4bit["config_sha256"] and id_4bit["tokenizer_sha256"] and id_4bit["template_sha256"]
    assert id_4bit["adapter_sha256"] is None

    # Quantization change produces a different config_sha256
    m_dir_8bit = tmp_path / "model_8bit"
    m_dir_8bit.mkdir()
    (m_dir_8bit / "config.json").write_text('{"model_type": "gemma4", "quantization": {"bits": 8, "group_size": 64}}')
    (m_dir_8bit / "tokenizer.json").write_text('{"version": "1.0"}')
    (m_dir_8bit / "tokenizer_config.json").write_text('{"eos_token": "<eos>"}')
    id_8bit = compute_checkpoint_identity(m_dir_8bit, template_body="tpl_v1")
    assert id_8bit["config_sha256"] != id_4bit["config_sha256"]
    assert id_8bit["tokenizer_sha256"] == id_4bit["tokenizer_sha256"]

    kv = KVCache()
    kv.update_and_fetch(
        mx.ones((1, 2, 4, 4), dtype=mx.bfloat16),
        mx.ones((1, 2, 4, 4), dtype=mx.bfloat16),
    )
    src = PrefixCacheStore(max_entries=4)
    assert src.store([1, 2, 3, 4], [kv]) is True

    snap_path = tmp_path / "gemma4_4bit.safetensors"
    src.export_snapshot(
        snap_path,
        model_id="gemma-4bit",
        model_type="gemma4",
        template_sha256=id_4bit["template_sha256"],
        config_sha256=id_4bit["config_sha256"],
        tokenizer_sha256=id_4bit["tokenizer_sha256"],
        adapter_sha256=id_4bit["adapter_sha256"],
    )

    header = inspect_snapshot_file(snap_path)
    assert header is not None
    assert header["config_sha256"] == id_4bit["config_sha256"]
    assert header["tokenizer_sha256"] == id_4bit["tokenizer_sha256"]

    dst = PrefixCacheStore(max_entries=4)
    with pytest.raises(ValueError, match="config_sha256 mismatch"):
        dst.import_snapshot(
            snap_path,
            expected_model_type="gemma4",
            expected_config_sha256=id_8bit["config_sha256"],
            expected_tokenizer_sha256=id_8bit["tokenizer_sha256"],
        )
    with pytest.raises(ValueError, match="tokenizer_sha256 mismatch"):
        dst.import_snapshot(
            snap_path,
            expected_model_type="gemma4",
            expected_config_sha256=id_4bit["config_sha256"],
            expected_tokenizer_sha256="deadbeef" * 8,
        )
    with pytest.raises(ValueError, match="adapter_sha256 mismatch"):
        dst.import_snapshot(
            snap_path,
            expected_model_type="gemma4",
            expected_config_sha256=id_4bit["config_sha256"],
            expected_tokenizer_sha256=id_4bit["tokenizer_sha256"],
            expected_adapter_sha256="1111" * 16,
        )

    # Legacy snapshot without config_sha256 fails closed when expected_config_sha256 is required
    legacy_path = tmp_path / "legacy.safetensors"
    src.export_snapshot(legacy_path, model_id="gemma-4bit", model_type="gemma4")
    with pytest.raises(ValueError, match="missing config_sha256"):
        dst.import_snapshot(legacy_path, expected_config_sha256=id_4bit["config_sha256"])

    # Exact match succeeds
    imp = dst.import_snapshot(
        snap_path,
        expected_model_type="gemma4",
        expected_template_sha256=id_4bit["template_sha256"],
        expected_config_sha256=id_4bit["config_sha256"],
        expected_tokenizer_sha256=id_4bit["tokenizer_sha256"],
        expected_adapter_sha256=id_4bit["adapter_sha256"],
        expected_layer_count=1,
    )
    assert imp["stored"] is True


def test_export_snapshot_refuses_non_snapshot_overwrite_and_writes_atomically(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from mlx_vlm.models.cache import KVCache
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    store = PrefixCacheStore(max_entries=4)
    c = KVCache()
    c.update_and_fetch(mx.ones((1, 2, 4, 4), dtype=mx.float16), mx.ones((1, 2, 4, 4), dtype=mx.float16))
    assert store.store([1, 2, 3, 4], [c], extra_hash=7)

    # Existing checkpoint weight file (valid safetensors, no snapshot format header)
    weights_path = tmp_path / "model.safetensors"
    mx.save_safetensors(str(weights_path), {"weight": mx.zeros((2, 2), dtype=mx.float16)})
    original_bytes = weights_path.read_bytes()

    with pytest.raises(ValueError, match="Refusing to overwrite non-snapshot safetensors file"):
        store.export_snapshot(weights_path, model_id="m1")
    assert weights_path.read_bytes() == original_bytes

    # Writing a new snapshot then overwriting it succeeds atomically and leaves no temp files
    snap_path = tmp_path / "snap.safetensors"
    store.export_snapshot(snap_path, model_id="m1")
    first_bytes = snap_path.read_bytes()
    store.export_snapshot(snap_path, model_id="m1")
    assert snap_path.is_file()
    assert not list(tmp_path.glob("*.tmp.safetensors"))

    # Failed write cleans up its temp file and preserves the previous valid snapshot
    def _boom(*_a, **_k):
        raise OSError("simulated ENOSPC")

    monkeypatch.setattr(mx, "save_safetensors", _boom)
    with pytest.raises(OSError, match="simulated ENOSPC"):
        store.export_snapshot(snap_path, model_id="m1")
    assert snap_path.read_bytes() == first_bytes
    assert not list(tmp_path.glob("*.tmp.safetensors"))
