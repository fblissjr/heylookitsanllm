"""Unit tests for canonical managed data/log path resolution (paths.py)."""
from __future__ import annotations

from pathlib import Path

import pytest

from heylook_llm import paths

_ALL_ENV_VARS = (
    "HEYLOOK_DATA_DIR",
    "HEYLOOK_DB_PATH",
    "HEYLOOK_LOOM_DB_PATH",
    "HEYLOOK_ANATOMY_DIR",
    "HEYLOOK_VOICES_DIR",
    "HEYLOOK_PRESET_SNAPSHOT_DIR",
    "HEYLOOK_STEERING_EVALS_DIR",
    "HEYLOOK_LOGS_DIR",
)


def _clear_path_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ALL_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.mark.unit
def test_paths_defaults(monkeypatch: pytest.MonkeyPatch):
    _clear_path_env(monkeypatch)
    assert paths.data_dir() == Path("data")
    assert paths.db_path() == Path("data/conversations.db")
    assert paths.loom_db_path() == Path("data/loom.db")
    assert paths.anatomy_dir() == Path("data/anatomy")
    assert paths.voices_dir() == Path("data/voices")
    assert paths.preset_snapshot_dir() == Path("data/prefix_snapshots")
    assert paths.steering_evals_dir() == Path("data/steering_evals")
    assert paths.logs_dir() == Path("logs")


@pytest.mark.unit
def test_heylook_data_dir_relocates_all_stores_and_per_store_overrides_win(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _clear_path_env(monkeypatch)
    root = tmp_path / "isolated_data"
    monkeypatch.setenv("HEYLOOK_DATA_DIR", str(root))

    assert paths.data_dir() == root
    assert paths.db_path() == root / "conversations.db"
    assert paths.loom_db_path() == root / "loom.db"
    assert paths.anatomy_dir() == root / "anatomy"
    assert paths.voices_dir() == root / "voices"
    assert paths.preset_snapshot_dir() == root / "prefix_snapshots"
    assert paths.steering_evals_dir() == root / "steering_evals"
    assert paths.logs_dir() == Path("logs")

    # Individual store overrides take precedence over HEYLOOK_DATA_DIR.
    custom_db = tmp_path / "custom.db"
    custom_loom = tmp_path / "custom_loom.db"
    custom_anat = tmp_path / "custom_anat"
    custom_voices = tmp_path / "custom_voices"
    custom_snaps = tmp_path / "custom_snaps"
    custom_evals = tmp_path / "custom_evals"
    custom_logs = tmp_path / "custom_logs"

    monkeypatch.setenv("HEYLOOK_DB_PATH", str(custom_db))
    monkeypatch.setenv("HEYLOOK_LOOM_DB_PATH", str(custom_loom))
    monkeypatch.setenv("HEYLOOK_ANATOMY_DIR", str(custom_anat))
    monkeypatch.setenv("HEYLOOK_VOICES_DIR", str(custom_voices))
    monkeypatch.setenv("HEYLOOK_PRESET_SNAPSHOT_DIR", str(custom_snaps))
    monkeypatch.setenv("HEYLOOK_STEERING_EVALS_DIR", str(custom_evals))
    monkeypatch.setenv("HEYLOOK_LOGS_DIR", str(custom_logs))

    assert paths.db_path() == custom_db
    assert paths.loom_db_path() == custom_loom
    assert paths.anatomy_dir() == custom_anat
    assert paths.voices_dir() == custom_voices
    assert paths.preset_snapshot_dir() == custom_snaps
    assert paths.steering_evals_dir() == custom_evals
    assert paths.logs_dir() == custom_logs

    # Tilde expansion works for HEYLOOK_DATA_DIR.
    monkeypatch.delenv("HEYLOOK_DB_PATH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HEYLOOK_DATA_DIR", "~")
    assert paths.db_path() == tmp_path / "conversations.db"
