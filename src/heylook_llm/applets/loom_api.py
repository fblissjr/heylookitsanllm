"""Loom applet opt-in SQLite persistence mounted at ``/api/applets/loom/*``.

Weaves are ephemeral in memory by default. Nothing creates ``data/loom.db`` on
read (``GET``) or startup; the database file and WAL schema are created lazily
only on the first explicit ``PUT /api/applets/loom/weaves/{weave_id}``.

Never exposes absolute filesystem paths in any API response.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

MAX_WEAVE_PAYLOAD_BYTES = 25 * 1024 * 1024  # 25 MiB
_SAFE_WEAVE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_DB_LOCK = threading.Lock()

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS weaves (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    node_count INTEGER NOT NULL,
    media_count INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
)
"""


def get_loom_db_path() -> Path:
    """Resolve the Loom SQLite database path (env override for tests)."""
    override = os.environ.get("HEYLOOK_LOOM_DB_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    return Path("data/loom.db")


def _connect_ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def _connect_rw(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def _is_no_such_table(exc: sqlite3.OperationalError) -> bool:
    return "no such table" in str(exc).lower()


def _safe_file_size(path: Path) -> int:
    try:
        return int(path.stat().st_size) if path.is_file() else 0
    except OSError:
        return 0


def get_loom_storage_summary() -> dict[str, Any] | None:
    """Return ``{filename, bytes, weave_count}`` if ``data/loom.db`` exists, else ``None``.

    Never creates the database file.
    """
    path = get_loom_db_path()
    if not path.is_file():
        return None

    with _DB_LOCK:
        if not path.is_file():
            return None
        total_bytes = (
            _safe_file_size(path)
            + _safe_file_size(Path(f"{path}-wal"))
            + _safe_file_size(Path(f"{path}-shm"))
        )
        weave_count = 0
        conn: sqlite3.Connection | None = None
        try:
            conn = _connect_ro(path)
            row = conn.execute("SELECT COUNT(*) FROM weaves").fetchone()
            weave_count = int(row[0]) if row else 0
        except sqlite3.Error:
            weave_count = 0
        finally:
            if conn is not None:
                conn.close()

    return {
        "filename": path.name,
        "bytes": total_bytes,
        "weave_count": weave_count,
    }


def _validate_weave_id(weave_id: str) -> str:
    if (
        not isinstance(weave_id, str)
        or not _SAFE_WEAVE_ID_RE.match(weave_id)
        or ".." in weave_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid weave_id: must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        )
    return weave_id


def _validate_and_measure_weave(
    weave: Any,
    title_override: str | None,
) -> tuple[str, int, int, str]:
    if not isinstance(weave, dict):
        raise HTTPException(status_code=422, detail="Weave payload must be a JSON object")

    nodes = weave.get("nodes")
    if not isinstance(nodes, dict):
        raise HTTPException(status_code=422, detail="Weave payload must contain a 'nodes' object")

    root_id = weave.get("rootId")
    if not isinstance(root_id, str) or not root_id.strip():
        raise HTTPException(status_code=422, detail="Weave payload must contain a non-empty string 'rootId'")

    media = weave.get("media")
    media_count = len(media) if isinstance(media, dict) else 0
    node_count = len(nodes)

    raw_title = title_override if (title_override is not None and title_override.strip()) else weave.get("title")
    title = (raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else "Untitled weave")[:256]

    payload_json = json.dumps(weave, separators=(",", ":"), ensure_ascii=False)
    if len(payload_json.encode("utf-8")) > MAX_WEAVE_PAYLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Weave payload exceeds maximum size of {MAX_WEAVE_PAYLOAD_BYTES} bytes",
        )

    return title, node_count, media_count, payload_json


# ---------------------------------------------------------------------------
# Wire models (zero absolute paths)
# ---------------------------------------------------------------------------


class LoomWeaveSummary(BaseModel):
    id: str
    title: str
    node_count: int
    media_count: int
    created_at: float
    updated_at: float


class LoomWeaveListResponse(BaseModel):
    weaves: list[LoomWeaveSummary] = Field(default_factory=list)


class LoomWeaveDetailResponse(LoomWeaveSummary):
    weave: dict[str, Any]


class LoomWeaveSaveRequest(BaseModel):
    title: str | None = Field(default=None, max_length=256)
    weave: dict[str, Any]


class LoomWeaveDeleteResponse(BaseModel):
    deleted: bool = True
    id: str


# ---------------------------------------------------------------------------
# Synchronous SQLite helpers (executed off the event loop via asyncio.to_thread)
# ---------------------------------------------------------------------------


def _list_weaves_sync() -> list[LoomWeaveSummary]:
    path = get_loom_db_path()
    if not path.is_file():
        return []
    with _DB_LOCK:
        if not path.is_file():
            return []
        conn: sqlite3.Connection | None = None
        try:
            conn = _connect_ro(path)
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT id, title, node_count, media_count, created_at, updated_at "
                "FROM weaves ORDER BY updated_at DESC"
            ).fetchall()
            return [
                LoomWeaveSummary(
                    id=str(r["id"]),
                    title=str(r["title"]),
                    node_count=int(r["node_count"]),
                    media_count=int(r["media_count"]),
                    created_at=float(r["created_at"]),
                    updated_at=float(r["updated_at"]),
                )
                for r in rows
            ]
        except sqlite3.OperationalError as exc:
            if _is_no_such_table(exc):
                return []
            raise
        finally:
            if conn is not None:
                conn.close()


def _get_weave_sync(weave_id: str) -> LoomWeaveDetailResponse | None:
    path = get_loom_db_path()
    if not path.is_file():
        return None
    with _DB_LOCK:
        if not path.is_file():
            return None
        conn: sqlite3.Connection | None = None
        try:
            conn = _connect_ro(path)
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT id, title, node_count, media_count, payload_json, created_at, updated_at "
                "FROM weaves WHERE id = ?",
                (weave_id,),
            ).fetchone()
            if row is None:
                return None
            try:
                parsed = json.loads(row["payload_json"])
            except (json.JSONDecodeError, TypeError) as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Corrupted weave payload for '{weave_id}'",
                ) from exc
            return LoomWeaveDetailResponse(
                id=str(row["id"]),
                title=str(row["title"]),
                node_count=int(row["node_count"]),
                media_count=int(row["media_count"]),
                created_at=float(row["created_at"]),
                updated_at=float(row["updated_at"]),
                weave=parsed,
            )
        except sqlite3.OperationalError as exc:
            if _is_no_such_table(exc):
                return None
            raise
        finally:
            if conn is not None:
                conn.close()


def _save_weave_sync(
    weave_id: str,
    title: str,
    node_count: int,
    media_count: int,
    payload_json: str,
) -> LoomWeaveSummary:
    path = get_loom_db_path()
    now = time.time()
    with _DB_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn: sqlite3.Connection | None = None
        try:
            conn = _connect_rw(path)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(_SCHEMA_SQL)
            conn.execute(
                """
                INSERT INTO weaves (id, title, node_count, media_count, payload_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    node_count = excluded.node_count,
                    media_count = excluded.media_count,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (weave_id, title, node_count, media_count, payload_json, now, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT created_at, updated_at FROM weaves WHERE id = ?",
                (weave_id,),
            ).fetchone()
            created_at = float(row[0]) if row else now
            updated_at = float(row[1]) if row else now
            return LoomWeaveSummary(
                id=weave_id,
                title=title,
                node_count=node_count,
                media_count=media_count,
                created_at=created_at,
                updated_at=updated_at,
            )
        finally:
            if conn is not None:
                conn.close()


def _delete_weave_sync(weave_id: str) -> bool:
    path = get_loom_db_path()
    if not path.is_file():
        return False
    with _DB_LOCK:
        if not path.is_file():
            return False
        conn: sqlite3.Connection | None = None
        try:
            conn = _connect_rw(path)
            cur = conn.execute("DELETE FROM weaves WHERE id = ?", (weave_id,))
            conn.commit()
            return cur.rowcount > 0
        except sqlite3.OperationalError as exc:
            if _is_no_such_table(exc):
                return False
            raise
        finally:
            if conn is not None:
                conn.close()


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

loom_router = APIRouter(
    prefix="/api/applets/loom",
    tags=["Applets"],
    include_in_schema=False,
)


@loom_router.get("/weaves", response_model=LoomWeaveListResponse)
async def list_loom_weaves() -> LoomWeaveListResponse:
    """List saved Loom weaves ordered by most recently updated."""
    weaves = await asyncio.to_thread(_list_weaves_sync)
    return LoomWeaveListResponse(weaves=weaves)


@loom_router.get("/weaves/{weave_id}", response_model=LoomWeaveDetailResponse)
async def get_loom_weave(weave_id: str) -> LoomWeaveDetailResponse:
    """Fetch one saved Loom weave by id."""
    _validate_weave_id(weave_id)
    detail = await asyncio.to_thread(_get_weave_sync, weave_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Weave '{weave_id}' not found")
    return detail


@loom_router.put("/weaves/{weave_id}", response_model=LoomWeaveSummary)
async def save_loom_weave(weave_id: str, body: LoomWeaveSaveRequest) -> LoomWeaveSummary:
    """Explicitly save or update a Loom weave in ``data/loom.db`` (creates DB lazily)."""
    _validate_weave_id(weave_id)
    title, node_count, media_count, payload_json = _validate_and_measure_weave(
        body.weave, body.title
    )
    return await asyncio.to_thread(
        _save_weave_sync,
        weave_id,
        title,
        node_count,
        media_count,
        payload_json,
    )


@loom_router.delete("/weaves/{weave_id}", response_model=LoomWeaveDeleteResponse)
async def delete_loom_weave(weave_id: str) -> LoomWeaveDeleteResponse:
    """Delete a saved Loom weave by id."""
    _validate_weave_id(weave_id)
    deleted = await asyncio.to_thread(_delete_weave_sync, weave_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Weave '{weave_id}' not found")
    return LoomWeaveDeleteResponse(deleted=True, id=weave_id)
