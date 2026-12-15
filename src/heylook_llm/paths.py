# src/heylook_llm/paths.py
"""Canonical home for managed data and log paths.

Every runtime data store defaults under ``data/`` (overridable as a unit via
``HEYLOOK_DATA_DIR``) while still honoring its own per-store environment
variable when explicitly set. Logs default under ``logs/`` (overridable via
``HEYLOOK_LOGS_DIR``).
"""
from __future__ import annotations

import os
from pathlib import Path


def _env_path(var: str) -> Path | None:
    raw = os.environ.get(var, "").strip()
    return Path(raw).expanduser() if raw else None


def data_dir() -> Path:
    """Root directory for managed local data stores (``HEYLOOK_DATA_DIR`` or ``data``)."""
    return _env_path("HEYLOOK_DATA_DIR") or Path("data")


def db_path() -> Path:
    """Conversations/presets/voices SQLite DB (``HEYLOOK_DB_PATH`` or ``<data_dir>/conversations.db``)."""
    return _env_path("HEYLOOK_DB_PATH") or (data_dir() / "conversations.db")


def loom_db_path() -> Path:
    """Opt-in Loom weaves SQLite DB (``HEYLOOK_LOOM_DB_PATH`` or ``<data_dir>/loom.db``)."""
    return _env_path("HEYLOOK_LOOM_DB_PATH") or (data_dir() / "loom.db")


def anatomy_dir() -> Path:
    """Steering Anatomy captures directory (``HEYLOOK_ANATOMY_DIR`` or ``<data_dir>/anatomy``)."""
    return _env_path("HEYLOOK_ANATOMY_DIR") or (data_dir() / "anatomy")


def voices_dir() -> Path:
    """Managed content-addressed voice WAV store (``HEYLOOK_VOICES_DIR`` or ``<data_dir>/voices``)."""
    return _env_path("HEYLOOK_VOICES_DIR") or (data_dir() / "voices")


def preset_snapshot_dir() -> Path:
    """Managed preset prefix snapshots (``HEYLOOK_PRESET_SNAPSHOT_DIR`` or ``<data_dir>/prefix_snapshots``)."""
    return _env_path("HEYLOOK_PRESET_SNAPSHOT_DIR") or (data_dir() / "prefix_snapshots")


def steering_evals_dir() -> Path:
    """Optional steering eval artifacts (``HEYLOOK_STEERING_EVALS_DIR`` or ``<data_dir>/steering_evals``)."""
    return _env_path("HEYLOOK_STEERING_EVALS_DIR") or (data_dir() / "steering_evals")


def logs_dir() -> Path:
    """Observability and subprocess logs directory (``HEYLOOK_LOGS_DIR`` or ``logs``)."""
    return _env_path("HEYLOOK_LOGS_DIR") or Path("logs")
