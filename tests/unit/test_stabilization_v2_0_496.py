"""Unit tests for v2.0.496 post-sprint stabilization fixes."""
from __future__ import annotations

import json
import logging
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest


def _write_fake_snapshot(path: Path, *, model_id: str, preset_id: str | None = None) -> None:
    from heylook_llm.preset_snapshots import PREFIX_SNAPSHOT_FORMAT

    manifest = {
        "model_id": model_id,
        "model_type": "qwen3",
        "token_ids": [1, 2, 3],
        "layers": [],
        "snapshot_backend": "cow_prefix",
    }
    if preset_id is not None:
        manifest["preset_id"] = preset_id
    header = json.dumps(
        {
            "__metadata__": {
                "format": PREFIX_SNAPSHOT_FORMAT,
                "manifest": json.dumps(manifest),
            }
        }
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header)


@pytest.mark.unit
def test_discovered_model_prefix_snapshot_path_stays_relative_and_classifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from heylook_llm.model_importer import ModelImporter
    from heylook_llm.model_service import ModelService
    from heylook_llm.preset_snapshots import (
        delete_model_snapshots,
        model_snapshot_dir,
        resolve_model_prefix_snapshot_path,
    )
    from heylook_llm.storage_api import _classify_prefix_snapshots

    snap_root = tmp_path / "prefix_snapshots"
    monkeypatch.setenv("HEYLOOK_PRESET_SNAPSHOT_DIR", str(snap_root))

    scan_dir = tmp_path / "models"
    model_dir = scan_dir / "org" / "my-model"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "num_hidden_layers": 2}), encoding="utf-8"
    )
    (model_dir / "model.safetensors").write_bytes(b"weights")
    (model_dir / "model.heylook.toml").write_text(
        'prefix_snapshot_path = "prefix_snapshot.safetensors"\n', encoding="utf-8"
    )

    importer = ModelImporter()
    entry = {
        "id": "my-model",
        "provider": "mlx",
        "config": {"model_path": str(model_dir)},
    }
    applied = importer._apply_sidecar(entry, model_dir)
    assert applied is not None
    assert applied["config"]["prefix_snapshot_path"] == "prefix_snapshot.safetensors"

    # ModelService._update_model_file also preserves relative prefix_snapshot_path
    cfg_path = tmp_path / "heylook.toml"
    cfg_path.write_text("", encoding="utf-8")
    svc = ModelService(cfg_path)
    toml_data = {"scan": {"folders": [str(scan_dir)]}, "models": []}
    updated_cfg, _ = svc._update_model_file(
        toml_data, "my-model", {"config": {"prefix_snapshot_path": "custom.safetensors"}}
    )
    assert updated_cfg.config.prefix_snapshot_path == "custom.safetensors"

    # Resolution checks managed model_snapshot_dir first, then falls back to model_folder
    managed_file = model_snapshot_dir("my-model") / "custom.safetensors"
    legacy_file = model_dir / "custom.safetensors"
    legacy_file.write_bytes(b"legacy")
    assert resolve_model_prefix_snapshot_path("my-model", "custom.safetensors", model_dir) == legacy_file
    _write_fake_snapshot(managed_file, model_id="my-model")
    assert resolve_model_prefix_snapshot_path("my-model", "custom.safetensors", model_dir) == managed_file

    # storage_api classifies pinned model snapshots as fresh and unpinned as orphan_model
    orphan_file = model_snapshot_dir("my-model") / "stale.safetensors"
    _write_fake_snapshot(orphan_file, model_id="my-model")
    removed_model_file = model_snapshot_dir("deleted-model") / "old.safetensors"
    _write_fake_snapshot(removed_model_file, model_id="deleted-model")

    mc = SimpleNamespace(
        id="my-model",
        provider="mlx",
        config=SimpleNamespace(model_path=str(model_dir), prefix_snapshot_path="custom.safetensors"),
    )
    classified = {
        item.filename: item.status
        for item, _p in _classify_prefix_snapshots(
            {}, {"my-model"}, root=snap_root, models_by_id={"my-model": mc}
        )
    }
    assert classified[managed_file.relative_to(snap_root).as_posix()] == "fresh"
    assert classified[orphan_file.relative_to(snap_root).as_posix()] == "orphan_model"
    assert classified[removed_model_file.relative_to(snap_root).as_posix()] == "orphan_model"

    # delete_model_snapshots removes all files and cleans empty slug directory
    deleted = delete_model_snapshots("my-model")
    assert deleted == 2
    assert not model_snapshot_dir("my-model").exists()


@pytest.mark.unit
def test_chat_template_source_model_options_emits_keyword_enum() -> None:
    from heylook_llm.admin_api import _field_options
    from heylook_llm.config import CHAT_TEMPLATE_SOURCE_CHOICES, MLXModelConfig

    opts = {entry["name"]: entry for entry in _field_options(MLXModelConfig)}
    assert opts["chat_template_source"]["enum"] == list(CHAT_TEMPLATE_SOURCE_CHOICES)
    assert opts["chat_template_source"]["enum"] == [
        "auto",
        "jinja",
        "tokenizer_config",
        "chat_template_json",
    ]


@pytest.mark.unit
def test_mlx_model_config_rejects_d1_decision_checkpoint(tmp_path: Path) -> None:
    from heylook_llm.config import MLXModelConfig

    d1_arch = tmp_path / "d1-arch"
    d1_arch.mkdir()
    (d1_arch / "config.json").write_text(
        json.dumps({"model_type": "lfm3_omni", "architectures": ["D1Model"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="D1Model"):
        MLXModelConfig(model_path=str(d1_arch))

    d1_auto = tmp_path / "d1-auto"
    d1_auto.mkdir()
    (d1_auto / "config.json").write_text(
        json.dumps({"model_type": "lfm3_vl", "auto_map": {"AutoModel": "modeling_d1.D1Model"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="D1Model"):
        MLXModelConfig(model_path=str(d1_auto))


@pytest.mark.unit
def test_embedding_checkpoint_template_no_eos_warning_and_effective_capabilities(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from heylook_llm.capabilities import effective_capabilities
    from heylook_llm.config import ModelConfig
    from heylook_llm.providers.common.template_info import read_template_info

    emb_dir = tmp_path / "embeddinggemma-2-MLX-BF16"
    emb_dir.mkdir()
    (emb_dir / "config.json").write_text(
        json.dumps({"model_type": "embedding_gemma2", "hidden_size": 768}),
        encoding="utf-8",
    )
    (emb_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<eos>"}),
        encoding="utf-8",
    )
    tpl_body = "{% for m in messages %}{{ m.content }}{% endfor %}"
    (emb_dir / "chat_template.jinja").write_text(tpl_body, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        info = read_template_info(emb_dir, "auto")
    assert info.chat_template == tpl_body
    assert not any("stop token" in r.getMessage() for r in caplog.records)

    mc = ModelConfig(id="emb-gemma2", provider="mlx", config={"model_path": str(emb_dir)})
    caps = effective_capabilities(mc)
    assert caps[0] == "embedding"
    assert "chat" not in caps


@pytest.mark.unit
def test_discover_python_overlays_handles_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from heylook_llm import mlx_overlay

    overlays_dir = tmp_path / "overlays"
    overlays_dir.mkdir()
    monkeypatch.setattr(mlx_overlay, "canonical_overlays_dir", lambda _env: overlays_dir)

    orig_iterdir = Path.iterdir

    def _deny(self: Path):
        if self == overlays_dir:
            raise PermissionError("Operation not permitted")
        return orig_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", _deny)
    assert mlx_overlay.discover_python_overlays({}) == []
