"""Unit tests for managed preset prefix snapshots (storage, API, auto-cleanup)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _write_fake_safetensors(path: Path, metadata: dict[str, str]) -> None:
    header = json.dumps({"__metadata__": metadata}).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)


def test_preset_snapshots_header_reader_list_and_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("HEYLOOK_PRESET_SNAPSHOT_DIR", str(tmp_path))
    from heylook_llm import preset_snapshots as ps

    p1 = ps.snapshot_path_for("preset-a", "Inkling-2-Mini")
    manifest = {
        "preset_id": "preset-a",
        "model_id": "Inkling-2-Mini",
        "token_ids": [1, 2, 3, 4, 5],
        "layers": [{"kind": "kv"}],
        "prompt_sha256": ps.prompt_sha256("hello"),
        "snapshot_backend": "apc_exact",
    }
    _write_fake_safetensors(
        p1,
        {"format": ps.PREFIX_SNAPSHOT_FORMAT, "manifest": json.dumps(manifest)},
    )
    # Unrelated corrupt file should be ignored cleanly
    (tmp_path / "junk.safetensors").write_bytes(b"not valid")

    listed = ps.list_preset_snapshots()
    assert len(listed) == 1
    assert listed[0]["preset_id"] == "preset-a"
    assert listed[0]["model_id"] == "Inkling-2-Mini"
    assert listed[0]["tokens"] == 5
    assert listed[0]["layers"] == 1
    assert listed[0]["backend"] == "apc_exact"

    assert ps.delete_preset_snapshots("preset-a") == 1
    assert ps.list_preset_snapshots() == []


def test_preset_snapshot_api_lifecycle_and_auto_cleanup(tmp_path, monkeypatch):
    import asyncio
    monkeypatch.setenv("HEYLOOK_PRESET_SNAPSHOT_DIR", str(tmp_path / "snaps"))
    from heylook_llm import db, preset_snapshots as ps
    from heylook_llm.config import GGUFModelConfig, MLXModelConfig, ModelConfig
    from heylook_llm.preset_api import preset_router

    conn = asyncio.run(db.get_connection(tmp_path / "store.db"))
    mlx_dir = tmp_path / "inkling"
    mlx_dir.mkdir()
    gguf_file = tmp_path / "m.gguf"
    gguf_file.write_bytes(b"GGUF")

    class _FakeProvider:
        def __init__(self):
            self.imported = []

        def warm_and_export_prefix_snapshot(
            self,
            out_path,
            *,
            system_prompt,
            reasoning_effort=None,
            enable_thinking=None,
            preset_id=None,
            prompt_sha256=None,
        ):
            manifest = {
                "preset_id": preset_id,
                "model_id": "Inkling-2-Mini",
                "token_ids": list(range(42)),
                "layers": [{"kind": "attention_sink"}],
                "prompt_sha256": prompt_sha256,
                "snapshot_backend": "apc_exact",
            }
            _write_fake_safetensors(
                Path(out_path),
                {"format": ps.PREFIX_SNAPSHOT_FORMAT, "manifest": json.dumps(manifest)},
            )
            return {
                "filename": Path(out_path).name,
                "tokens": 42,
                "layers": 1,
                "file_bytes": Path(out_path).stat().st_size,
                "backend": "apc_exact",
            }

        def import_prefix_snapshot(self, snap_path):
            self.imported.append(Path(snap_path).name)
            return {
                "filename": Path(snap_path).name,
                "tokens": 42,
                "backend": "apc_exact",
                "stored": True,
            }

    fake_provider = _FakeProvider()
    loaded = {"Inkling-2-Mini": fake_provider}

    class _FakeRouter:
        app_config = SimpleNamespace(
            models=[
                ModelConfig(id="Inkling-2-Mini", provider="mlx", config=MLXModelConfig(model_path=str(mlx_dir))),
                ModelConfig(id="gguf-m", provider="gguf", config=GGUFModelConfig(model_path=str(gguf_file))),
            ]
        )

        def get_loaded_models(self):
            return loaded

    app = FastAPI()
    app.include_router(preset_router)
    app.state.db = conn
    app.state.router_instance = _FakeRouter()
    client = TestClient(app)

    # Create a preset with a system prompt and one without
    p_with = client.post(
        "/v1/presets",
        json={"name": "Big Arch", "system_prompt": "Detailed system prompt.", "params": {"reasoning_effort": "medium"}},
    ).json()
    p_empty = client.post(
        "/v1/presets",
        json={"name": "Knobs Only", "params": {"temperature": 0.7}},
    ).json()

    # Guard checks
    assert client.post(f"/v1/presets/{p_empty['id']}/snapshot", json={"model_id": "Inkling-2-Mini"}).status_code == 400
    assert client.post(f"/v1/presets/{p_with['id']}/snapshot", json={"model_id": "gguf-m"}).status_code == 400
    assert client.post(f"/v1/presets/{p_with['id']}/snapshot/load", json={"model_id": "Inkling-2-Mini"}).status_code == 404

    # Warm & save snapshot
    r_save = client.post(
        f"/v1/presets/{p_with['id']}/snapshot",
        json={"model_id": "Inkling-2-Mini"},
    )
    assert r_save.status_code == 200, r_save.text
    assert r_save.json()["tokens"] == 42

    # List returns it (regular snapshot has cartridge=False)
    listed = client.get("/v1/presets/snapshots").json()["snapshots"]
    assert len(listed) == 1 and listed[0]["preset_id"] == p_with["id"]
    assert listed[0]["cartridge"] is False

    # Cartridge metadata written by `heylook cartridge build --preset` flows through GET /v1/presets/snapshots
    cart_path = ps.snapshot_path_for(p_with["id"], "gemma-4-26B-A4B-it-8bit")
    _write_fake_safetensors(
        cart_path,
        {
            "format": ps.PREFIX_SNAPSHOT_FORMAT,
            "manifest": json.dumps(
                {
                    "preset_id": p_with["id"],
                    "model_id": "gemma-4-26B-A4B-it-8bit",
                    "token_ids": list(range(396)),
                    "layers": [{"kind": "kv"}],
                    "prompt_sha256": ps.prompt_sha256("Detailed system prompt."),
                    "snapshot_backend": "cow_prefix",
                    "cartridge": True,
                    "source_tokens": 25503,
                    "compression_ratio": 64.4,
                }
            ),
        },
    )
    listed2 = client.get("/v1/presets/snapshots").json()["snapshots"]
    cart_row = next(s for s in listed2 if s["model_id"] == "gemma-4-26B-A4B-it-8bit")
    assert cart_row["cartridge"] is True
    assert cart_row["source_tokens"] == 25503
    assert cart_row["compression_ratio"] == 64.4

    # Load into resident model works
    r_load = client.post(
        f"/v1/presets/{p_with['id']}/snapshot/load",
        json={"model_id": "Inkling-2-Mini"},
    )
    assert r_load.status_code == 200, r_load.text
    assert r_load.json()["stored"] is True
    assert len(fake_provider.imported) == 1

    # Editing system_prompt auto-invalidates and deletes the old snapshot!
    r_upd = client.put(
        f"/v1/presets/{p_with['id']}",
        json={"system_prompt": "Updated system prompt."},
    )
    assert r_upd.status_code == 200
    assert client.get("/v1/presets/snapshots").json()["snapshots"] == []

    # Re-create and verify DELETE preset also cleans up its snapshot
    assert client.post(f"/v1/presets/{p_with['id']}/snapshot", json={"model_id": "Inkling-2-Mini"}).status_code == 200
    assert len(client.get("/v1/presets/snapshots").json()["snapshots"]) == 1
    assert client.delete(f"/v1/presets/{p_with['id']}").status_code == 200
    assert client.get("/v1/presets/snapshots").json()["snapshots"] == []

    asyncio.run(conn.close())
