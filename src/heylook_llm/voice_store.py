"""Managed content-addressed voice WAV store and in-memory registry snapshot.

Replaces per-model ``<model_dir>/voices/`` folders with one model-agnostic
content-addressed store under ``data/voices/<sha[:2]>/<sha>.wav`` (overridable
via ``HEYLOOK_VOICES_DIR``) indexed by SQLite ``voices``.

``VoiceRegistry`` holds a lightweight, thread-safe in-memory snapshot refreshed
at startup and on voice writes/deletes so synchronous ``effective_audio_info``
never opens SQLite on ``GET /v1/models``.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_OWNER_APP_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_LAST_USED_MIN_INTERVAL_S = 3600.0
DEFAULT_MAX_MANAGED_VOICES = 256
DEFAULT_MAX_MANAGED_VOICES_BYTES = 512 * 1024 * 1024  # 512 MiB
DEFAULT_ORPHAN_MIN_AGE_S = 60


def voices_dir() -> Path:
    """Return the managed root directory for content-addressed voice WAVs."""
    raw = os.environ.get("HEYLOOK_VOICES_DIR")
    return Path(raw).expanduser() if raw else Path("data/voices")


def max_managed_voices() -> int:
    """Return the maximum number of registered voices (env ``HEYLOOK_MAX_VOICES``)."""
    raw = os.environ.get("HEYLOOK_MAX_VOICES")
    if raw is None or not raw.strip():
        return DEFAULT_MAX_MANAGED_VOICES
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return DEFAULT_MAX_MANAGED_VOICES


def max_managed_voices_bytes() -> int:
    """Return the maximum total unique bytes in the managed voice store (env ``HEYLOOK_MAX_VOICES_BYTES``)."""
    raw = os.environ.get("HEYLOOK_MAX_VOICES_BYTES")
    if raw is None or not raw.strip():
        return DEFAULT_MAX_MANAGED_VOICES_BYTES
    try:
        return max(1024, int(raw.strip()))
    except ValueError:
        return DEFAULT_MAX_MANAGED_VOICES_BYTES


def get_voice_io_lock(request: Any) -> asyncio.Lock:
    """Return a per-app asyncio.Lock serializing voice mutations against orphan pruning."""
    state = request.app.state
    lock = getattr(state, "voice_io_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        state.voice_io_lock = lock
    return lock


def validate_owner_app(owner_app: Optional[str]) -> str:
    """Validate and normalize an ``owner_app`` attribution tag."""
    if owner_app is None:
        return "user"
    clean = owner_app.strip()
    if not clean:
        return "user"
    if not _OWNER_APP_RE.match(clean):
        raise ValueError(
            f"Invalid owner_app {owner_app!r}: must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{{0,63}}$"
        )
    return clean


def _validate_sha256(sha256: str) -> str:
    clean = (sha256 or "").strip().lower()
    if not _SHA256_RE.match(clean):
        raise ValueError(f"Invalid voice sha256: {sha256!r}")
    return clean


def voice_wav_path(sha256: str, root: Optional[Path] = None) -> Path:
    """Return the sharded content-addressed WAV path for ``sha256``."""
    clean = _validate_sha256(sha256)
    base = root if root is not None else voices_dir()
    return base / clean[:2] / f"{clean}.wav"


def _ensure_safe_voice_target(sha256: str, root: Optional[Path] = None) -> tuple[Path, Path, Path]:
    """Return ``(base, shard_dir, target)``, refusing symlinks or path escape."""
    clean = _validate_sha256(sha256)
    base = root if root is not None else voices_dir()
    if base.is_symlink():
        raise ValueError("Refusing to access symlinked voices directory")
    shard = base / clean[:2]
    target = shard / f"{clean}.wav"
    if shard.is_symlink():
        raise ValueError("Refusing to access symlinked voice shard directory")
    if target.is_symlink():
        raise ValueError("Refusing to access symlinked voice file")
    if base.exists():
        resolved_base = base.resolve()
        if shard.exists() and not shard.resolve().is_relative_to(resolved_base):
            raise ValueError("Voice shard directory escapes voices directory")
        if target.exists() and not target.resolve().is_relative_to(resolved_base):
            raise ValueError("Voice file escapes voices directory")
    return base, shard, target


def write_voice_wav(sha256: str, raw: bytes, root: Optional[Path] = None) -> Path:
    """Atomically store ``raw`` WAV bytes under ``data/voices/<sha[:2]>/<sha>.wav``."""
    base, shard, target = _ensure_safe_voice_target(sha256, root=root)
    if target.is_file():
        try:
            if target.stat().st_size == len(raw):
                return target.resolve()
        except OSError:
            pass
    shard.mkdir(parents=True, exist_ok=True)
    # Re-check containment after directory creation.
    if not shard.resolve().is_relative_to(base.resolve()):
        raise ValueError("Voice shard directory escapes voices directory")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(shard))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target.resolve()


def unlink_voice_wav(sha256: str, root: Optional[Path] = None) -> bool:
    """Delete an unreferenced voice WAV and prune its shard directory if empty."""
    _base, shard, target = _ensure_safe_voice_target(sha256, root=root)
    removed = False
    if target.exists():
        target.unlink()
        removed = True
    try:
        if shard.is_dir() and not any(shard.iterdir()):
            shard.rmdir()
    except OSError:
        pass
    return removed


def scan_voice_disk_files(root: Optional[Path] = None) -> list[dict[str, Any]]:
    """List regular files stored under ``data/voices/`` without leaking absolute paths."""
    base = root if root is not None else voices_dir()
    if not base.is_dir() or base.is_symlink():
        return []
    resolved_base = base.resolve()
    out: list[dict[str, Any]] = []
    for path in sorted(base.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            resolved = path.resolve()
            if not resolved.is_relative_to(resolved_base):
                continue
            rel = path.relative_to(base).as_posix()
            st = path.stat()
            size = int(st.st_size)
            mtime = float(st.st_mtime)
        except OSError:
            continue
        is_temp = path.name.startswith(".")
        stem = path.stem.lower()
        sha = stem if (not is_temp and path.suffix.lower() == ".wav" and _SHA256_RE.match(stem)) else None
        out.append({
            "rel_path": rel,
            "sha256": sha,
            "bytes": size,
            "mtime": mtime,
            "is_temp": is_temp,
            "path": path,
        })
    return out


class VoiceRegistry:
    """Thread-safe in-memory snapshot of SQLite ``voices`` for sync model discovery."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self._root = root
        self._lock = threading.Lock()
        self._voices: dict[str, dict[str, Any]] = {}
        self._loaded = False
        self._last_touch_mono: dict[str, float] = {}

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded

    def refresh_from_rows(
        self, rows: list[dict[str, Any]], root: Optional[Path] = None
    ) -> None:
        base = root if root is not None else self._root
        entries: dict[str, dict[str, Any]] = {}
        for row in rows:
            name = str(row.get("name") or "").strip()
            sha = str(row.get("sha256") or "").strip().lower()
            if not name or not _SHA256_RE.match(sha):
                continue
            entries[name] = {
                "name": name,
                "sha256": sha,
                "ref_audio_path": str(voice_wav_path(sha, root=base).resolve()),
                "ref_text": row.get("ref_text"),
                "owner_app": row.get("owner_app") or "user",
                "byte_size": int(row.get("byte_size") or 0),
                "duration_s": float(row.get("duration_s") or 0.0),
                "sample_rate": int(row.get("sample_rate") or 0),
                "acoustics": row.get("acoustics"),
                "created_at": row.get("created_at"),
                "updated_at": row.get("updated_at"),
                "last_used_at": row.get("last_used_at"),
            }
        with self._lock:
            self._voices = entries
            self._loaded = True
            live_keys = {k.lower() for k in entries}
            self._last_touch_mono = {
                k: v for k, v in self._last_touch_mono.items() if k in live_keys
            }

    async def sync_from_db(self, db: Any) -> list[dict[str, Any]]:
        """Reload the snapshot from SQLite ``voices``."""
        from .db import list_voices

        rows = await list_voices(db)
        self.refresh_from_rows(rows)
        return rows

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return a shallow copy of the current managed voices map (pure, sync)."""
        with self._lock:
            return {k: dict(v) for k, v in self._voices.items()}

    def should_touch_last_used(
        self, name: str, *, min_interval_s: float = _LAST_USED_MIN_INTERVAL_S
    ) -> bool:
        """Throttle ``last_used_at`` DB writes to at most once per interval per voice."""
        key = name.lower()
        now = time.monotonic()
        with self._lock:
            prev = self._last_touch_mono.get(key)
            if prev is not None and (now - prev) < min_interval_s:
                return False
            self._last_touch_mono[key] = now
            return True

    def clear_touch_throttle(self, name: str) -> None:
        with self._lock:
            self._last_touch_mono.pop(name.lower(), None)
