"""Unit tests for the model-agnostic MLX Self-Study KV Cartridge builder & CLI.

Pure-Python tests run Metal-free (in sandbox / CI); MLX autograd tests run when
Metal is available and skip cleanly otherwise.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import sys

import pytest

from heylook_llm import cli
from heylook_llm.preset_snapshots import (
    PREFIX_SNAPSHOT_FORMAT,
    inspect_preset_snapshot,
    inspect_snapshot_file,
)
from heylook_llm.providers.common import cartridge


def _write_fake_safetensors(path: Path, manifest: dict, fmt: str = PREFIX_SNAPSHOT_FORMAT) -> None:
    header = {
        "__metadata__": {
            "format": fmt,
            "manifest": json.dumps(manifest, separators=(",", ":")),
        }
    }
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_cartridge_import_is_metal_free():
    """Importing cartridge helpers and CLI must not eagerly pull in mlx.core."""
    assert "cartridge" in cli.build_parser().format_help()
    # Building corpus chunks and parsing JSON works without Metal.
    docs = [
        {
            "path": "guide.md",
            "text": (
                "# Architecture\n\n"
                "## Networking\n"
                "The control daemon listens on TCP port 32423 and uses mx.depends to "
                "order distributed point-to-point sends and receives across Apple Silicon Macs.\n\n"
                "```mermaid\nflowchart TD\nA-->B\n```\n\n"
                "## Persistence\n"
                "SQLite runs in WAL mode with ThreadPoolExecutor(max_workers=1) and "
                "keeps presets and settings outside the destructive schema-bump drop list.\n"
            ),
        }
    ]
    chunks = cartridge.build_corpus_chunks(docs, max_chars=200, min_chars=50)
    assert len(chunks) >= 1
    assert all("doc" in c and "text" in c for c in chunks)

    sec_rows = cartridge.build_section_recall_examples(docs, max_words=100)
    assert len(sec_rows) >= 2
    assert all(r["archetype"] == "section_recall" for r in sec_rows)
    assert all("flowchart TD" not in r["answer"] for r in sec_rows)


def test_parse_qa_json_handles_fences_thoughts_and_trailing_commas():
    raw = (
        "<|thought|>thinking...<|thought|>\n"
        "```json\n"
        "[\n"
        '  {"archetype": "exact_fact", "question": "What port does the worker listen on?", '
        '"answer": "The worker daemon listens on TCP port 32423."},'
        '  {"archetype": "exact_fact", "question": "short", "answer": "no"},'
        "]\n"
        "```\n"
    )
    parsed = cartridge.parse_qa_json(raw)
    assert len(parsed) == 1
    assert parsed[0]["archetype"] == "exact_fact"
    assert "32423" in parsed[0]["answer"]
    assert cartridge.parse_qa_json("not json at all") == []


def test_build_default_trigger_prompt_includes_doc_outline():
    docs = [
        {"path": "a.md", "text": "# Vision\n\n## Principles\nText here.\n"},
        {"path": "b.md", "text": "# Backend\n\n## Routing\nMore text.\n"},
    ]
    prompt = cartridge.build_default_trigger_prompt(docs)
    assert "a.md" in prompt and "b.md" in prompt
    assert "Principles" in prompt and "Routing" in prompt


def test_collect_corpus_files_skips_hidden_and_unsupported(tmp_path: Path):
    (tmp_path / "doc.md").write_text("# Doc\nhello", encoding="utf-8")
    (tmp_path / "ignore.bin").write_bytes(b"\x00\x01")
    hidden = tmp_path / ".git"
    hidden.mkdir()
    (hidden / "config.md").write_text("hidden", encoding="utf-8")

    found = cartridge.collect_corpus_files([tmp_path])
    assert [p.name for p in found] == ["doc.md"]


def test_inspect_snapshot_and_cli_cartridge_inspect(tmp_path: Path):
    snap = tmp_path / "demo_cartridge.safetensors"
    _write_fake_safetensors(
        snap,
        {
            "preset_id": "preset-123",
            "model_id": "gemma-4-26B-A4B-it-8bit",
            "model_type": "gemma4",
            "token_ids": [1, 2, 3, 4],
            "layers": [{"kind": "kv"}, {"kind": "rotating"}],
            "prompt_sha256": "abc123",
            "snapshot_backend": "cow_prefix",
            "cartridge": True,
            "source_tokens": 24000,
            "compression_ratio": 60.0,
            "init_val_kl": 2.89,
            "best_val_kl": 0.95,
        },
    )

    info = inspect_snapshot_file(snap)
    assert info is not None
    assert info["cartridge"] is True
    assert info["source_tokens"] == 24000
    assert info["compression_ratio"] == 60.0
    assert info["tokens"] == 4
    assert info["layers"] == 2

    preset_info = inspect_preset_snapshot(snap)
    assert preset_info is not None
    assert preset_info["cartridge"] is True
    assert preset_info["source_tokens"] == 24000

    buf = io.StringIO()
    err = io.StringIO()
    rc = cli.main(["cartridge", "inspect", str(snap)], out=buf, err=err)
    assert rc == 0
    assert "Cartridge: demo_cartridge.safetensors" in buf.getvalue()
    assert "24000 source tokens" in buf.getvalue()
    assert "2.89 -> 0.95" in buf.getvalue()

    jbuf = io.StringIO()
    rc_json = cli.main(["cartridge", "inspect", str(snap), "--json"], out=jbuf, err=err)
    assert rc_json == 0
    parsed = json.loads(jbuf.getvalue())
    assert parsed["cartridge"] is True
    assert parsed["best_val_kl"] == 0.95


def test_cli_cartridge_inspect_rejects_missing_or_invalid(tmp_path: Path):
    err = io.StringIO()
    assert cli.main(["cartridge", "inspect", str(tmp_path / "nope.safetensors")], out=io.StringIO(), err=err) == 1
    bad = tmp_path / "bad.safetensors"
    _write_fake_safetensors(bad, {"layers": []}, fmt="wrong_format_v0")
    assert cli.main(["cartridge", "inspect", str(bad)], out=io.StringIO(), err=err) == 1


def test_cli_cartridge_build_parser_defaults():
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "cartridge",
            "build",
            "--model",
            "/tmp/fake-model",
            "--corpus",
            "VISION.md",
            "docs/wiki",
            "--preset",
            "Repo Docs",
            "--epochs",
            "4",
        ]
    )
    assert args.group == "cartridge"
    assert args.action == "build"
    assert args.preset == "Repo Docs"
    assert args.epochs == 4
    assert args.lr == pytest.approx(0.02)
    assert args.recurrent_lr_scale == pytest.approx(0.35)
    assert args.weight_decay == pytest.approx(0.05)


def test_cartridge_cli_does_not_force_mlx_import_on_inspect(tmp_path: Path):
    """Running `heylook cartridge inspect` must remain pure-Python / Metal-free."""
    snap = tmp_path / "snap.safetensors"
    _write_fake_safetensors(
        snap,
        {"model_id": "m", "token_ids": [1, 2], "layers": [{"kind": "kv"}], "cartridge": True},
    )
    had_mlx = "mlx.core" in sys.modules
    rc = cli.main(["cartridge", "inspect", str(snap)], out=io.StringIO(), err=io.StringIO())
    assert rc == 0
    if not had_mlx:
        assert "mlx.core" not in sys.modules


def test_template_info_auto_prefers_heylook_override(tmp_path: Path):
    """Cartridge template hashing uses the same AUTO ladder as MLXProvider."""
    import hashlib
    from heylook_llm.providers.common.template_info import AUTO, read_template_info

    (tmp_path / "chat_template.jinja").write_text("{{ 'vendor' }}", encoding="utf-8")
    (tmp_path / "chat_template.heylook.jinja").write_text("{{ 'override' }}", encoding="utf-8")
    tinfo = read_template_info(str(tmp_path), AUTO)
    assert tinfo.template_source == "heylook_override"
    expected = hashlib.sha256("{{ 'override' }}".encode("utf-8")).hexdigest()
    assert hashlib.sha256((tinfo.chat_template or "").encode("utf-8")).hexdigest() == expected


def _metal_available() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


@pytest.mark.skipif(not _metal_available(), reason="Metal device unavailable")
def test_mlx_trainable_caches_and_sparse_kl_autograd():
    """Verify RMS-normalized residual parameterization and sparse KL gradient flow."""
    import mlx.core as mx
    from mlx_vlm.models.cache import ArraysCache, KVCache

    kv = KVCache()
    kv.keys = mx.random.normal((1, 2, 4, 8)).astype(mx.bfloat16) * 0.06
    kv.values = mx.random.normal((1, 2, 4, 8)).astype(mx.bfloat16)
    kv.offset = 4

    arr = ArraysCache(2)
    arr.cache = [
        mx.random.normal((1, 3, 16)).astype(mx.bfloat16),
        mx.random.normal((1, 2, 8, 8)).astype(mx.float32) * 0.05,
    ]
    mx.eval(kv.keys, kv.values, arr.cache[0], arr.cache[1])

    params, specs = cartridge._inspect_cache_structure([kv, arr], k_freeze=1)
    assert set(params.keys()) == {"l0_k", "l0_v", "l1_conv", "l1_ssm"}
    assert specs[0]["scale_k"] < specs[0]["scale_v"]

    # Zero residual reproduces initial tensors exactly.
    caches0 = cartridge._build_trainable_caches(params, specs)
    assert caches0[0].offset == 4
    assert float(mx.max(mx.abs(caches0[0].keys - kv.keys)).item()) == 0.0

    # Verify gradient flows through _TrainableKVCache, _TrainableArraysCache, and _sparse_kl_loss.
    tk_ids = mx.array([[0, 1, 2], [2, 3, 0]], dtype=mx.int32)
    tk_lps = mx.log(mx.array([[0.7, 0.2, 0.05], [0.6, 0.25, 0.1]], dtype=mx.float32))
    rem_lp = mx.log(mx.array([0.05, 0.05], dtype=mx.float32))

    def loss_fn(p):
        cs = cartridge._build_trainable_caches(p, specs)
        new_k = mx.ones((1, 2, 2, 8), dtype=mx.bfloat16)
        new_v = mx.ones((1, 2, 2, 8), dtype=mx.bfloat16)
        kf, vf = cs[0].update_and_fetch(new_k, new_v)
        # Toy linear projection to 5-token logits combining KV + recurrent state
        feat = mx.mean(kf.astype(mx.float32)) + mx.mean(vf.astype(mx.float32))
        feat = feat + mx.mean(cs[1][0].astype(mx.float32)) + mx.mean(cs[1][1].astype(mx.float32))
        logits = mx.arange(10, dtype=mx.float32).reshape(2, 5) * 0.1 + feat
        return cartridge._sparse_kl_loss(logits, tk_ids, tk_lps, rem_lp)

    loss, grads = mx.value_and_grad(loss_fn)(params)
    mx.eval(loss, grads)
    assert float(loss.item()) > 0.0
    for name, g in grads.items():
        assert float(mx.max(mx.abs(g)).item()) > 0.0, f"zero grad for {name}"


@pytest.mark.skipif(not _metal_available(), reason="Metal device unavailable")
def test_cartridge_rejects_qsa_kv_subclass_and_non_2_slot_arrays_cache():
    """Cartridge cache inspection must fail closed on QSAKVCache (KVCache subclass)
    and multi-slot ArraysCache (e.g. Qwen4's 4-slot PLE layer)."""
    import mlx.core as mx
    from mlx_vlm.models.cache import ArraysCache, KVCache
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    qsa = QSAKVCache()
    qsa.update_and_fetch(
        mx.ones((1, 2, 4, 8), dtype=mx.bfloat16),
        mx.ones((1, 2, 4, 8), dtype=mx.bfloat16),
    )
    with pytest.raises(TypeError, match="Unsupported cache class at layer 0: QSAKVCache"):
        cartridge._inspect_cache_structure([qsa], k_freeze=1)

    ple_arr = ArraysCache(4)
    ple_arr.cache = [
        mx.ones((1, 3, 8), dtype=mx.bfloat16),
        mx.ones((1, 2, 4, 4), dtype=mx.float32),
        mx.ones((1, 9, 16), dtype=mx.bfloat16),
        mx.ones((1, 2), dtype=mx.int64),
    ]
    with pytest.raises(TypeError, match="Unsupported ArraysCache at layer 0"):
        cartridge._inspect_cache_structure([ple_arr], k_freeze=1)

    empty_arr = ArraysCache(2)
    empty_arr.cache = [mx.ones((1, 3, 8), dtype=mx.bfloat16), None]
    with pytest.raises(TypeError, match="Unsupported ArraysCache at layer 0"):
        cartridge._inspect_cache_structure([empty_arr], k_freeze=1)

    # Plain KVCache + 2-slot ArraysCache continues to work
    kv = KVCache()
    kv.update_and_fetch(
        mx.ones((1, 2, 4, 8), dtype=mx.bfloat16),
        mx.ones((1, 2, 4, 8), dtype=mx.bfloat16),
    )
    ok_arr = ArraysCache(2)
    ok_arr.cache = [
        mx.ones((1, 3, 8), dtype=mx.bfloat16),
        mx.ones((1, 2, 4, 4), dtype=mx.float32),
    ]
    params, specs = cartridge._inspect_cache_structure([kv, ok_arr], k_freeze=1)
    assert len(specs) == 2
    assert set(params.keys()) == {"l0_k", "l0_v", "l1_conv", "l1_ssm"}

