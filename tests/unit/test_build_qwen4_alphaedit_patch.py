# tests/unit/test_build_qwen4_alphaedit_patch.py
"""Offline unit tests for `scripts/build_qwen4_alphaedit_patch.py` (zero Metal / 35B loads)."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_qwen4_alphaedit_patch.py"


def _load_builder_module():
    spec = importlib.util.spec_from_file_location("build_qwen4_alphaedit_patch", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_qwen4_alphaedit_patch"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_fake_safetensors(path: Path, metadata: dict[str, str], tensor_names: list[str]) -> None:
    header: dict[str, object] = {"__metadata__": metadata}
    payload = bytearray()
    for name in tensor_names:
        start = len(payload)
        payload.extend(b"\x00" * 16)
        header[name] = {"dtype": "BF16", "shape": [2, 4], "data_offsets": [start, len(payload)]}
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + bytes(payload))


def _make_qwen4_dir(root: Path, name: str) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "num_hidden_layers": 40,
                    "hidden_size": 2048,
                },
            }
        ),
        encoding="utf-8",
    )
    return d


@pytest.mark.unit
class TestBuildQwen4AlphaEditPatchScript:
    def test_solve_k0_nullspace_basis_orthonormal_and_suppresses_k0_leak(self):
        mod = _load_builder_module()
        rng = np.random.default_rng(7)
        hidden = 64

        # Construct K0 active in dims 0..7 and contrastive signal spanning dims 0..3 (contaminated) + 16..19 (clean).
        k0 = np.zeros((48, hidden), dtype=np.float32)
        k0[:, :8] = rng.normal(scale=4.0, size=(48, 8))
        k0[:, 8:] = rng.normal(scale=0.05, size=(48, hidden - 8))

        diffs = np.zeros((20, hidden), dtype=np.float32)
        diffs[:, :4] = rng.normal(scale=1.5, size=(20, 4))
        diffs[:, 16:20] = rng.normal(scale=2.0, size=(20, 4))

        q_t, leak = mod.solve_k0_nullspace_basis(diffs, k0, rank=4, nullspace_reg=0.10)
        assert q_t.shape == (4, hidden)
        assert q_t.dtype == np.float32
        np.testing.assert_allclose(q_t @ q_t.T, np.eye(4, dtype=np.float32), atol=1e-5)
        # Unprojected SVD would put substantial energy into dims 0..7; null-space solve suppresses K0 leak < 1%.
        assert leak < 0.01

    def test_status_write_sidecar_clean_legacy_and_sibling_sync_offline(self, tmp_path: Path, capsys):
        mod = _load_builder_module()
        m_e4 = _make_qwen4_dir(tmp_path, "Qwen4-35B-A3B-MLX-8bit-e4bit")
        m_8b = _make_qwen4_dir(tmp_path, "Qwen4-35B-A3B-MLX-8bit")
        # Unrelated non-qwen4 directory ignored by sibling discovery.
        other = tmp_path / "Other-Model"
        other.mkdir()
        (other / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")

        # Seed existing model.heylook.toml with comments + drafter keys + retired cot_thermostat keys,
        # plus legacy safetensors in both Qwen4 directories.
        initial_toml = (
            "# Keep this header comment\n"
            'draft_model_path = "../../../drafters/Qwen4-35B-A3B-MLX-8bit-mtp"\n'
            "draft_block_size = 2\n"
            'cot_thermostat_path = "qwen4_cot_thermostat_v1.safetensors"\n'
            "cot_thermostat_scale = 0.5\n"
        )
        (m_e4 / "model.heylook.toml").write_text(initial_toml, encoding="utf-8")
        (m_8b / "model.heylook.toml").write_text(initial_toml, encoding="utf-8")
        (m_e4 / mod.LEGACY_COT_THERMOSTAT_FILENAME).write_bytes(b"retired")
        (m_8b / mod.LEGACY_COT_THERMOSTAT_FILENAME).write_bytes(b"retired")

        _write_fake_safetensors(
            m_e4 / mod.DEFAULT_PATCH_FILENAME,
            {
                "format": "heylook_weight_patch_v1",
                "base_model_type": "qwen4_moe",
                "allow_quantized": "true",
                "description": "test patch",
            },
            [
                "language_model.model.layers.12.self_attn.o_proj.weight.__delta_a",
                "language_model.model.layers.12.self_attn.o_proj.weight.__delta_b",
            ],
        )

        rc = mod.main(
            [
                "--model",
                str(m_e4),
                "--write-sidecar",
                "--clean-legacy",
                "--sync-siblings",
                "--overwrite",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)

        # Ensure status JSON leaks zero absolute tmp_path strings (only directory basenames).
        assert str(tmp_path) not in json.dumps(payload)
        assert payload["status"]["patch"]["present"] is True
        assert payload["status"]["patch"]["allow_quantized"] == "true"
        assert payload["status"]["patch"]["tensor_pairs"] == 1
        assert payload["status"]["legacy_cot_thermostat_present"] is False
        assert payload["sync_siblings"]["copied"] == ["Qwen4-35B-A3B-MLX-8bit"]
        assert payload["sync_siblings"]["legacy_deleted"] == ["Qwen4-35B-A3B-MLX-8bit"]

        for mdir in (m_e4, m_8b):
            assert not (mdir / mod.LEGACY_COT_THERMOSTAT_FILENAME).exists()
            assert (mdir / mod.DEFAULT_PATCH_FILENAME).is_file()
            raw_toml = (mdir / "model.heylook.toml").read_text(encoding="utf-8")
            assert "# Keep this header comment" in raw_toml
            assert "cot_thermostat" not in raw_toml
            parsed = tomllib.loads(raw_toml)
            assert parsed["draft_model_path"] == "../../../drafters/Qwen4-35B-A3B-MLX-8bit-mtp"
            assert parsed["draft_block_size"] == 2
            assert parsed["reasoning_effort"] == "low"
            assert parsed["weight_patch_path"] == mod.DEFAULT_PATCH_FILENAME
            assert parsed["weight_patch_scale"] == 1.0

    def test_sync_siblings_refuses_when_source_patch_missing(self, tmp_path: Path):
        mod = _load_builder_module()
        m_e4 = _make_qwen4_dir(tmp_path, "Qwen4-35B-A3B-MLX-8bit-e4bit")
        _make_qwen4_dir(tmp_path, "Qwen4-35B-A3B-MLX-8bit")
        with pytest.raises(FileNotFoundError, match="run with --build first"):
            mod.sync_patch_to_siblings(m_e4, write_sidecar=True)

