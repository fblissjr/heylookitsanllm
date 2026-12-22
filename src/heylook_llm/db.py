# src/heylook_llm/db.py
"""SQLite (WAL) store for conversations and presets.

Messages persist as CONTENT BLOCK lists (Messages-style JSON) so image, audio,
and tool-calling conversations round-trip; reads expose both ``content``
(flattened text of the text blocks -- the back-compatible wire shape) and
``content_blocks`` (the full list). String input normalizes to a single text
block.

Concurrency by construction: stdlib ``sqlite3`` runs on a dedicated
single-worker thread (``ThreadPoolExecutor(max_workers=1)``) with
``isolation_level=None`` and explicit ``BEGIN`` / ``COMMIT`` / ``ROLLBACK`` per
logical operation. Each op is atomic and serialized without shared implicit
transaction state bleeding across async handlers. File-backed stores enable
``WAL`` mode and ``busy_timeout`` so CLI/inspection processes can read
concurrently while the server runs.

DB path defaults to ``data/conversations.db`` relative to the working
directory, overridable with the ``HEYLOOK_DB_PATH`` environment variable.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import re
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from heylook_llm import json_codec

logger = logging.getLogger(__name__)

# v9: adds nullable presets.description (v8 presets survive version bump via
# row-preserving recreate; older legacy tables recreate cleanly).
# Media lives by reference in media_blobs; per-message model_id + presets
# metadata (description, external_key, seeded_sha256, prompt_mode, composition,
# tags) and applied_preset_ids are part of the canonical CREATE TABLE definitions.
_SCHEMA_VERSION = 9

_PRESET_COLUMNS: frozenset[str] = frozenset({
    "id",
    "name",
    "description",
    "system_prompt",
    "params",
    "external_key",
    "seeded_sha256",
    "prompt_mode",
    "composition",
    "tags",
    "created_at",
    "updated_at",
})
_PRESET_V8_COLUMNS: frozenset[str] = _PRESET_COLUMNS - {"description"}

# PUBLIC, unlike its underscore siblings, and that is the point: the
# conversation update route needs the same set to pre-filter with, and it
# carried a hand-written SECOND COPY of these five names until 2026-09-06.
# Adding a field to the route's copy and not this one made the API accept it
# and the UPDATE silently drop it -- the repo's named defect class, on the
# widest table in the store. One name, two consumers.
UPDATABLE_CONVERSATION_FIELDS: frozenset[str] = frozenset(
    {"title", "model_id", "system_prompt", "system_media", "params", "params_patch",
     "applied_preset_id", "applied_preset_ids"}
)

UPDATABLE_MESSAGE_FIELDS: frozenset[str] = frozenset({"content", "thinking"})


def _updatable(fields: dict, allowed: frozenset[str]) -> dict:
    """Narrow an update payload to `allowed`, refusing an empty result.

    The allowlists stay hand-written on purpose -- these names are interpolated
    into UPDATE statements, so they are the injection guard and being explicit
    IS the point. What was worth sharing is this filter-and-refuse pair, which
    stood open-coded at the head of the message and preset updaters
    until 2026-09-06. Refusing an empty result is the load-bearing half: it
    turns "every key you sent was unrecognized" into a loud error instead of an
    UPDATE that silently touches nothing and reports success.
    """
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        raise ValueError(f"No updatable fields provided (allowed: {sorted(allowed)})")
    return updates


_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL DEFAULT 'New Conversation',
    model_id    TEXT,
    system_prompt TEXT,
    params        TEXT NOT NULL DEFAULT '{}',
    applied_preset_id TEXT,
    applied_preset_ids TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL,
    content_blocks  TEXT NOT NULL DEFAULT '[]',
    thinking        TEXT,
    model_id        TEXT,
    position        INTEGER NOT NULL,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    UNIQUE(conversation_id, position)
);

CREATE TABLE IF NOT EXISTS media_blobs (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    id              TEXT NOT NULL,
    media_type      TEXT NOT NULL,
    data            BLOB NOT NULL,
    created_at      TEXT NOT NULL,
    PRIMARY KEY (conversation_id, id)
);

CREATE TABLE IF NOT EXISTS presets (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    description   TEXT,
    system_prompt TEXT,
    params        TEXT NOT NULL DEFAULT '{}',
    external_key  TEXT,
    seeded_sha256 TEXT,
    prompt_mode   TEXT NOT NULL DEFAULT 'replace',
    composition   TEXT,
    tags          TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_presets_external_key
    ON presets(external_key) WHERE external_key IS NOT NULL;

-- Per assistant message, what its generation measured (plan W5): the
-- heylook_saved.timing fields as JSON, counts, rates and enum tokens only
-- (perf_collector.message_stats drops the one sentence field). Additive, so
-- numbers survive a reload with no schema bump; dropped with messages.
CREATE TABLE IF NOT EXISTS message_stats (
    message_id      TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    stats           TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_media (
    owner_kind TEXT NOT NULL,
    owner_id   TEXT NOT NULL,
    position   INTEGER NOT NULL,
    media_id   TEXT NOT NULL,
    media_type TEXT NOT NULL,
    url        TEXT,
    data       BLOB,
    created_at TEXT NOT NULL,
    PRIMARY KEY (owner_kind, owner_id, position)
);

CREATE INDEX IF NOT EXISTS idx_system_media_blob
    ON system_media(owner_kind, owner_id, media_id);

CREATE TABLE IF NOT EXISTS voices (
    name            TEXT PRIMARY KEY COLLATE NOCASE,
    sha256          TEXT NOT NULL,
    byte_size       INTEGER NOT NULL,
    duration_s      REAL NOT NULL,
    sample_rate     INTEGER NOT NULL,
    ref_text        TEXT,
    acoustics_json  TEXT NOT NULL DEFAULT '{}',
    owner_app       TEXT NOT NULL DEFAULT 'user',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    last_used_at    TEXT
);

CREATE INDEX IF NOT EXISTS idx_voices_sha256
    ON voices(sha256);

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


# ---------------------------------------------------------------------------
# Content blocks
# ---------------------------------------------------------------------------

def normalize_blocks(content) -> list[dict]:
    """Normalize message content to a block list.

    Strings become a single text block; block lists pass through
    (shallow-copied). ``None`` behaves like the empty string.

    Raises ``ValueError`` for malformed blocks -- validation lives at this
    boundary so garbage can never persist and then crash every later read
    or render of the conversation.
    """
    if content is None:
        content = ""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    blocks = []
    for b in content:
        if not isinstance(b, dict) or not isinstance(b.get("type"), str):
            raise ValueError("Each content block must be an object with a string 'type'")
        b = dict(b)
        if b["type"] == "text":
            if b.get("text") is not None and not isinstance(b["text"], str):
                raise ValueError("Text block 'text' must be a string")
            b["text"] = b.get("text") or ""
        elif b["type"] in ("image", "audio"):
            kind = b["type"]
            budget = b.get("max_tokens")
            if budget is not None and (
                    isinstance(budget, bool) or not isinstance(budget, int) or not 16 <= budget <= 16384):
                raise ValueError(f"{kind} 'max_tokens' must be a whole number from 16 to 16384")
            src = b.get("source")
            if not isinstance(src, dict):
                raise ValueError(f"{kind.capitalize()} block requires a 'source' object")
            if src.get("media_type") is not None and not isinstance(src.get("media_type"), str):
                raise ValueError(f"{kind} source 'media_type' must be a string")
            if src.get("media_id") is not None and not isinstance(src.get("media_id"), str):
                raise ValueError(f"{kind} source 'media_id' must be a string")
            if src.get("type") == "base64":
                if not (isinstance(src.get("media_type"), str) and isinstance(src.get("data"), str) and src["data"]):
                    raise ValueError(f"base64 {kind} source requires 'media_type' and non-empty 'data'")
            elif src.get("type") == "url":
                if not (isinstance(src.get("url"), str) and src["url"]):
                    raise ValueError(f"url {kind} source requires a non-empty 'url'")
            else:
                raise ValueError(f"{kind.capitalize()} source 'type' must be 'base64' or 'url'")
        elif b["type"] == "video":
            src = b.get("source")
            if not isinstance(src, dict):
                raise ValueError("Video block requires a 'source' object")
            if src.get("media_type") is not None and not isinstance(src.get("media_type"), str):
                raise ValueError("video source 'media_type' must be a string")
            if src.get("media_id") is not None and not isinstance(src.get("media_id"), str):
                raise ValueError("video source 'media_id' must be a string")
            stype = src.get("type")
            if stype == "base64":
                if not (isinstance(src.get("media_type"), str) and isinstance(src.get("data"), str) and src["data"]):
                    raise ValueError("base64 video source requires 'media_type' and non-empty 'data'")
            elif stype == "url":
                if not (isinstance(src.get("url"), str) and src["url"]):
                    raise ValueError("url video source requires a non-empty 'url'")
            elif stype == "frames":
                frames = src.get("frames")
                if not isinstance(frames, list) or not frames:
                    raise ValueError("frames video source requires a non-empty 'frames' list")
                for frame in frames:
                    if not isinstance(frame, dict):
                        raise ValueError("Each video frame must be an object")
                    if frame.get("media_type") is not None and not isinstance(frame.get("media_type"), str):
                        raise ValueError("Each video frame 'media_type' must be a string")
                    if frame.get("media_id") is not None and not isinstance(frame.get("media_id"), str):
                        raise ValueError("Each video frame 'media_id' must be a string")
                    has_data = isinstance(frame.get("data"), str) and bool(frame["data"])
                    has_url = isinstance(frame.get("url"), str) and bool(frame["url"])
                    if not (has_data or has_url):
                        raise ValueError("Each video frame requires non-empty 'data' or 'url'")
            else:
                raise ValueError("Video source 'type' must be 'base64', 'url', or 'frames'")
            fps = src.get("fps")
            if fps is not None and (not isinstance(fps, (int, float)) or isinstance(fps, bool) or fps <= 0):
                raise ValueError("Video source 'fps' must be a positive number")
        # unknown block types pass through untouched -- forward-compatible with
        # future Messages block types; flatten treats them as non-text.
        blocks.append(b)
    return blocks


def flatten_blocks(blocks: list[dict]) -> str:
    """Back-compatible text view: the text blocks joined by newlines."""
    return "\n".join((b.get("text") or "") for b in blocks if b.get("type") == "text")


# ---------------------------------------------------------------------------
# Media by reference (schema v7)
# ---------------------------------------------------------------------------
# Base64 media never persists inside content_blocks: every message WRITE
# relocates it into media_blobs (content-addressed by sha256, per
# conversation) and stores a url source pointing at the serve endpoint, with
# ``media_id`` as the internal marker. This is a relocation, not new storage
# -- the same user-attached bytes the messages table held before, moved so a
# conversation read is text-sized instead of shipping every image inline.
# Consumers: the browser fetches the url (immutable, cacheable); the generate
# saga resolves media_id blocks back to bytes at wire-build time.

def _externalize_media(conn, conv_id: str, blocks: list[dict], now: str) -> list[dict]:
    """Rewrite base64 media blocks to blob-backed url sources. Runs inside a
    write op (single writer thread, same transaction as the message row).

    A caller-supplied url source carrying ``media_id`` (a stored row round-
    tripped back through a write) is honored only if that blob exists in THIS
    conversation -- otherwise the marker is stripped and the block is treated
    as a plain external url, so a cross-conversation or dangling reference
    can never persist.
    """
    out = []
    for b in blocks:
        src = b.get("source")
        if b.get("type") not in ("image", "audio", "video") or not isinstance(src, dict):
            out.append(b)
            continue
        if src.get("type") == "base64" and src.get("data"):
            try:
                raw = base64.b64decode(src["data"])
            except Exception:
                raise ValueError(f"{b['type']} block carries invalid base64 data")
            media_id = hashlib.sha256(raw).hexdigest()
            # The stored media_type is later SERVED verbatim as a same-origin
            # Content-Type -- constrain it to the block type's own family and
            # exclude scriptable XML/SVG types (e.g. image/svg+xml), or a block
            # opened directly as a document becomes stored XSS at the serve
            # endpoint (FB-37). Off-family or scriptable claims degrade to
            # octet-stream (served with nosniff + sandbox CSP), never to trust.
            raw_type = (src.get("media_type") or "").split(";", 1)[0].strip().lower()
            if (
                not raw_type.startswith(f"{b['type']}/")
                or "svg" in raw_type
                or "xml" in raw_type
            ):
                media_type = "application/octet-stream"
            else:
                media_type = raw_type
            conn.execute(
                "INSERT OR IGNORE INTO media_blobs (conversation_id, id, media_type, data, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (conv_id, media_id, media_type, raw, now),
            )
            b = dict(b)
            new_src = {
                "type": "url",
                "url": f"/v1/conversations/{conv_id}/media/{media_id}",
                "media_type": media_type,
                "media_id": media_id,
            }
            if b["type"] == "video" and src.get("fps") is not None:
                new_src["fps"] = src["fps"]
            b["source"] = new_src
        elif b.get("type") == "video" and src.get("type") == "frames" and isinstance(src.get("frames"), list):
            new_frames = []
            for frame in src["frames"]:
                if not isinstance(frame, dict):
                    new_frames.append(frame)
                    continue
                if frame.get("data"):
                    try:
                        raw = base64.b64decode(frame["data"])
                    except Exception:
                        raise ValueError("video frame carries invalid base64 data")
                    media_id = hashlib.sha256(raw).hexdigest()
                    raw_type = (frame.get("media_type") or "image/jpeg").split(";", 1)[0].strip().lower()
                    if not raw_type.startswith("image/") or "svg" in raw_type or "xml" in raw_type:
                        media_type = "application/octet-stream"
                    else:
                        media_type = raw_type
                    conn.execute(
                        "INSERT OR IGNORE INTO media_blobs (conversation_id, id, media_type, data, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (conv_id, media_id, media_type, raw, now),
                    )
                    new_frames.append({
                        "type": "url",
                        "url": f"/v1/conversations/{conv_id}/media/{media_id}",
                        "media_type": media_type,
                        "media_id": media_id,
                    })
                elif frame.get("media_id"):
                    exists = conn.execute(
                        "SELECT 1 FROM media_blobs WHERE conversation_id = ? AND id = ?",
                        (conv_id, frame["media_id"]),
                    ).fetchone()
                    if not exists:
                        f_copy = dict(frame)
                        f_copy.pop("media_id", None)
                        new_frames.append(f_copy)
                    else:
                        new_frames.append(frame)
                else:
                    new_frames.append(frame)
            b = dict(b)
            new_src = dict(src)
            new_src["frames"] = new_frames
            b["source"] = new_src
        elif src.get("type") == "url" and src.get("media_id"):
            exists = conn.execute(
                "SELECT 1 FROM media_blobs WHERE conversation_id = ? AND id = ?",
                (conv_id, src["media_id"]),
            ).fetchone()
            if not exists:
                b = dict(b)
                stripped = dict(src)
                stripped.pop("media_id")
                b["source"] = stripped
        out.append(b)
    return out


def _gc_orphans(conn, conv_id: str) -> None:
    """Drop blobs and stats rows no message in this conversation references
    any more. Every path that deletes or rewrites messages calls this.

    Blobs: the reference check is a substring LIKE on the JSON text. Its
    only false-positive direction is RETENTION (a 64-hex blob id pasted into
    a text block keeps the blob alive); it can never delete a blob a media
    block still references. Do not "fix" this into a JSON parse -- the safe
    direction is the point.
    """
    conn.execute(
        "DELETE FROM media_blobs WHERE conversation_id = ? AND NOT EXISTS ("
        "  SELECT 1 FROM messages m WHERE m.conversation_id = media_blobs.conversation_id"
        "  AND m.content_blocks LIKE '%' || media_blobs.id || '%')",
        (conv_id,),
    )
    conn.execute(
        "DELETE FROM message_stats WHERE conversation_id = ? AND NOT EXISTS ("
        "  SELECT 1 FROM messages m WHERE m.id = message_stats.message_id)",
        (conv_id,),
    )


async def get_media_blob(db: Store, conv_id: str, media_id: str) -> tuple[str, bytes] | None:
    """Return (media_type, bytes) for one blob, or None."""
    def op(conn):
        row = conn.execute(
            "SELECT media_type, data FROM media_blobs WHERE conversation_id = ? AND id = ?",
            (conv_id, media_id),
        ).fetchone()
        return (row[0], bytes(row[1])) if row else None
    return await db.run(op, readonly=True)


async def get_media_blobs(db: Store, conv_id: str, media_ids: list[str]) -> dict[str, tuple[str, bytes]]:
    """Batch fetch for the generate saga's wire build: id -> (media_type, bytes)."""
    if not media_ids:
        return {}
    def op(conn):
        placeholders = ", ".join("?" for _ in media_ids)
        rows = conn.execute(
            f"SELECT id, media_type, data FROM media_blobs WHERE conversation_id = ? AND id IN ({placeholders})",
            (conv_id, *media_ids),
        ).fetchall()
        return {r[0]: (r[1], bytes(r[2])) for r in rows}
    return await db.run(op, readonly=True)


# ---------------------------------------------------------------------------
# System-prompt media (additive table, shared by conversations/presets)
# ---------------------------------------------------------------------------

_SYSTEM_MEDIA_OWNER_ROUTES = {
    "conversation": "conversations",
    "preset": "presets",
}
_SYSTEM_MEDIA_ROUTE_OWNERS = {v: k for k, v in _SYSTEM_MEDIA_OWNER_ROUTES.items()}
_SYSTEM_MEDIA_URL_RE = re.compile(
    r"^/v1/(conversations|presets)/([^/]+)/system-media/([^/?#]+)$"
)


def _safe_image_media_type(raw_type: str | None) -> str:
    cleaned = (raw_type or "").split(";", 1)[0].strip().lower()
    if not cleaned.startswith("image/") or "svg" in cleaned or "xml" in cleaned:
        return "application/octet-stream"
    return cleaned


def normalize_system_media(blocks: list[dict] | None) -> list[dict]:
    """Validate and normalize a list of system-prompt image blocks.

    Accepts both Anthropic nested ``{"type":"image","source":{...}}`` and flat
    ``{"type":"image","source_type":...}`` spellings; always returns normalized
    nested-source dicts.
    """
    if blocks is None:
        return []
    if not isinstance(blocks, list):
        raise ValueError("system_media must be a list of image blocks")
    out: list[dict] = []
    for raw in blocks:
        if not isinstance(raw, dict):
            raise ValueError("Each system_media entry must be an object")
        btype = raw.get("type", "image")
        if btype != "image":
            raise ValueError(f"system_media only supports 'image' blocks (got {btype!r})")
        src = raw.get("source")
        if not isinstance(src, dict):
            src = {
                "type": raw.get("source_type"),
                "media_type": raw.get("media_type"),
                "data": raw.get("data"),
                "url": raw.get("url"),
            }
        else:
            src = dict(src)
        stype = src.get("type")
        if stype == "base64":
            if not (isinstance(src.get("media_type"), str) and isinstance(src.get("data"), str) and src["data"]):
                raise ValueError("base64 system_media block requires 'media_type' and non-empty 'data'")
            out.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": src["media_type"],
                    "data": src["data"],
                },
            })
        elif stype == "url":
            if not (isinstance(src.get("url"), str) and src["url"]):
                raise ValueError("url system_media block requires a non-empty 'url'")
            norm_src: dict[str, Any] = {"type": "url", "url": src["url"]}
            if isinstance(src.get("media_type"), str) and src["media_type"]:
                norm_src["media_type"] = src["media_type"]
            if isinstance(src.get("media_id"), str) and src["media_id"]:
                norm_src["media_id"] = src["media_id"]
            out.append({"type": "image", "source": norm_src})
        else:
            raise ValueError("system_media source 'type' must be 'base64' or 'url'")
    return out


def _system_media_url(owner_kind: str, owner_id: str, media_id: str) -> str:
    route = _SYSTEM_MEDIA_OWNER_ROUTES[owner_kind]
    return f"/v1/{route}/{owner_id}/system-media/{media_id}"


def _format_system_media_row(owner_kind: str, owner_id: str, row) -> dict:
    media_id, media_type, url, has_data = row
    if has_data:
        return {
            "type": "image",
            "source": {
                "type": "url",
                "url": _system_media_url(owner_kind, owner_id, media_id),
                "media_type": media_type,
                "media_id": media_id,
            },
        }
    src: dict[str, Any] = {"type": "url", "url": url or ""}
    if media_type and media_type != "application/octet-stream":
        src["media_type"] = media_type
    return {"type": "image", "source": src}


def _read_system_media(conn, owner_kind: str, owner_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT media_id, media_type, url, (data IS NOT NULL) "
        "FROM system_media WHERE owner_kind = ? AND owner_id = ? ORDER BY position",
        (owner_kind, owner_id),
    ).fetchall()
    return [_format_system_media_row(owner_kind, owner_id, r) for r in rows]


def _read_system_media_map(conn, owner_kind: str, owner_ids: list[str]) -> dict[str, list[dict]]:
    if not owner_ids:
        return {}
    placeholders = ", ".join("?" for _ in owner_ids)
    rows = conn.execute(
        f"SELECT owner_id, media_id, media_type, url, (data IS NOT NULL) "
        f"FROM system_media WHERE owner_kind = ? AND owner_id IN ({placeholders}) "
        f"ORDER BY owner_id, position",
        (owner_kind, *owner_ids),
    ).fetchall()
    out: dict[str, list[dict]] = {oid: [] for oid in owner_ids}
    for owner_id, media_id, media_type, url, has_data in rows:
        out.setdefault(owner_id, []).append(
            _format_system_media_row(owner_kind, owner_id, (media_id, media_type, url, has_data))
        )
    return out


def _write_system_media(
    conn,
    owner_kind: str,
    owner_id: str,
    blocks: list[dict],
    now: str,
) -> list[dict]:
    """Replace all system_media rows for ``(owner_kind, owner_id)``.

    Snapshot any existing blobs belonging to this owner BEFORE deleting rows so
    round-tripping its own URLs keeps their bytes, and allow cross-owner copy
    from our own ``/v1/{kind}/{id}/system-media/{media_id}`` URLs (e.g. applying
    a preset with system media to a conversation, or saving a conversation as a
    preset) so each owner holds an independent copy.
    """
    existing_own: dict[str, tuple[str, bytes]] = {}
    for mid, mtype, blob in conn.execute(
        "SELECT media_id, media_type, data FROM system_media "
        "WHERE owner_kind = ? AND owner_id = ? AND data IS NOT NULL",
        (owner_kind, owner_id),
    ).fetchall():
        existing_own[mid] = (mtype, bytes(blob))

    resolved_rows: list[tuple[int, str, str, str | None, bytes | None]] = []
    for pos, b in enumerate(blocks):
        src = b["source"]
        if src["type"] == "base64":
            try:
                raw = base64.b64decode(src["data"])
            except Exception:
                raise ValueError("system_media image block carries invalid base64 data")
            media_id = hashlib.sha256(raw).hexdigest()
            media_type = _safe_image_media_type(src.get("media_type"))
            resolved_rows.append((pos, media_id, media_type, None, raw))
        else:
            url = src["url"]
            blob_entry: tuple[str, bytes] | None = None
            m = _SYSTEM_MEDIA_URL_RE.match(url)
            if m:
                src_kind = _SYSTEM_MEDIA_ROUTE_OWNERS[m.group(1)]
                src_owner, src_mid = m.group(2), m.group(3)
                if src_kind == owner_kind and src_owner == owner_id and src_mid in existing_own:
                    blob_entry = existing_own[src_mid]
                else:
                    row = conn.execute(
                        "SELECT media_type, data FROM system_media "
                        "WHERE owner_kind = ? AND owner_id = ? AND media_id = ? AND data IS NOT NULL "
                        "LIMIT 1",
                        (src_kind, src_owner, src_mid),
                    ).fetchone()
                    if row is not None:
                        blob_entry = (row[0], bytes(row[1]))
            elif src.get("media_id") and src["media_id"] in existing_own:
                blob_entry = existing_own[src["media_id"]]

            if blob_entry is not None:
                mtype, raw = blob_entry
                media_id = hashlib.sha256(raw).hexdigest()
                resolved_rows.append((pos, media_id, mtype, None, raw))
            elif m or src.get("media_id"):
                raise ValueError(
                    f"Referenced system_media blob not found: {src.get('media_id') or url}"
                )
            else:
                media_id = hashlib.sha256(url.encode("utf-8")).hexdigest()
                media_type = _safe_image_media_type(src.get("media_type")) if src.get("media_type") else "application/octet-stream"
                resolved_rows.append((pos, media_id, media_type, url, None))

    conn.execute(
        "DELETE FROM system_media WHERE owner_kind = ? AND owner_id = ?",
        (owner_kind, owner_id),
    )
    for pos, media_id, media_type, url, raw in resolved_rows:
        conn.execute(
            "INSERT INTO system_media (owner_kind, owner_id, position, media_id, media_type, url, data, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (owner_kind, owner_id, pos, media_id, media_type, url, raw, now),
        )
    return _read_system_media(conn, owner_kind, owner_id)


async def inline_system_media(db: Store, blocks: list[dict] | None) -> list[dict]:
    """System media of a document that is not stored yet, with every image this
    server holds (a preset's, another conversation's) carried as its bytes."""
    norm = normalize_system_media(blocks)

    def op(conn):
        out = []
        for b in norm:
            m = _SYSTEM_MEDIA_URL_RE.match(b["source"].get("url") or "")
            if m:
                row = conn.execute(
                    "SELECT media_type, data FROM system_media WHERE owner_kind = ? "
                    "AND owner_id = ? AND media_id = ? AND data IS NOT NULL LIMIT 1",
                    (_SYSTEM_MEDIA_ROUTE_OWNERS[m.group(1)], m.group(2), m.group(3)),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Referenced system_media blob not found: {m.group(3)}")
                b = {"type": "image", "source": {
                    "type": "base64", "media_type": row[0],
                    "data": base64.b64encode(bytes(row[1])).decode()}}
            out.append(b)
        return out
    return await db.run(op, readonly=True) if norm else []


async def get_system_media_blob(
    db: Store, owner_kind: str, owner_id: str, media_id: str
) -> tuple[str, bytes] | None:
    """Return (media_type, bytes) for one system-media blob, or None."""
    def op(conn):
        row = conn.execute(
            "SELECT media_type, data FROM system_media "
            "WHERE owner_kind = ? AND owner_id = ? AND media_id = ? AND data IS NOT NULL "
            "LIMIT 1",
            (owner_kind, owner_id, media_id),
        ).fetchone()
        return (row[0], bytes(row[1])) if row else None
    return await db.run(op, readonly=True)


async def get_system_media_blobs(
    db: Store, owner_kind: str, owner_id: str, media_ids: list[str]
) -> dict[str, tuple[str, bytes]]:
    """Batch fetch system-media blobs for wire assembly: id -> (media_type, bytes)."""
    if not media_ids:
        return {}
    def op(conn):
        placeholders = ", ".join("?" for _ in media_ids)
        rows = conn.execute(
            f"SELECT media_id, media_type, data FROM system_media "
            f"WHERE owner_kind = ? AND owner_id = ? AND media_id IN ({placeholders}) "
            f"AND data IS NOT NULL",
            (owner_kind, owner_id, *media_ids),
        ).fetchall()
        return {r[0]: (r[1], bytes(r[2])) for r in rows}
    return await db.run(op, readonly=True)


async def set_message_stats(db: Store, conv_id: str, message_id: str, stats: dict) -> None:
    """Keep one assistant message's generation stats (replacing any earlier
    run's: a continuation's latest run is the one described)."""
    payload = json_codec.dumps(stats)
    now = _now_iso()

    def op(conn):
        if conn.execute("SELECT 1 FROM messages WHERE id = ? AND conversation_id = ?",
                        (message_id, conv_id)).fetchone() is None:
            return  # deleted meanwhile: keep no orphan
        conn.execute(
            "INSERT OR REPLACE INTO message_stats (message_id, conversation_id, stats, created_at) "
            "VALUES (?, ?, ?, ?)", (message_id, conv_id, payload, now))
    await db.run(op)


def _message_row_to_dict(names: list[str], row) -> dict:
    d = dict(zip(names, row))
    if "stats" in d:
        d["stats"] = json.loads(d["stats"]) if d["stats"] else None
    blocks = json.loads(d.pop("content_blocks"))
    d["content"] = flatten_blocks(blocks)
    d["content_blocks"] = blocks
    return d


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

def _default_db_path() -> Path:
    from heylook_llm import paths
    return paths.db_path()


class Store:
    """Single-connection SQLite (WAL) store on its own dedicated worker thread.

    A max_workers=1 executor gives strict serialization (stronger than a
    lock: queued ops don't pile up blocking pooled threads) and keeps DB ops
    off asyncio's shared default executor, where long-running model loads and
    generation consumption would otherwise contend with trivial reads.

    Every operation runs inside an explicit transaction (``isolation_level=None``
    + ``BEGIN`` / ``COMMIT`` / ``ROLLBACK``) so multi-statement logical ops stay
    atomic and an error mid-transaction never wedges the shared connection.
    """

    _BUSY_TIMEOUT_MS = 10_000

    def __init__(self, resolved: str):
        self._db_path = resolved
        self._is_memory = resolved == ":memory:"
        self._conn = sqlite3.connect(
            resolved,
            timeout=self._BUSY_TIMEOUT_MS / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.execute(f"PRAGMA busy_timeout = {self._BUSY_TIMEOUT_MS}")
        self._conn.execute("PRAGMA foreign_keys = ON")
        if not self._is_memory:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.execute("PRAGMA cache_size = -64000")
            self._conn.execute("PRAGMA temp_store = MEMORY")
            self._conn.execute("PRAGMA journal_size_limit = 67108864")
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sqlite-store")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing_tables = {
                r[0]
                for r in self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            user_version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
            # True only for a store built from nothing, never for a version
            # recreate: get_connection seeds the starter presets off this.
            self.created = not existing_tables
            if not existing_tables:
                self._create_schema()
                self._set_user_version(_SCHEMA_VERSION)
            elif user_version != _SCHEMA_VERSION:
                # Recreate versioned tables rather than writing migrations.
                # `presets` and `voices` survive version bumps when their column
                # set already matches the current schema; legacy preset tables
                # missing canonical columns are recreated cleanly.
                logger.warning(
                    "SQLite PRAGMA user_version %d != v%d -- recreating (fresh-start store)",
                    user_version, _SCHEMA_VERSION,
                )
                for table in ("message_stats", "media_blobs", "messages", "conversations", "schema_meta"):
                    self._conn.execute(f"DROP TABLE IF EXISTS {table}")
                if "system_media" in existing_tables:
                    self._conn.execute("DELETE FROM system_media WHERE owner_kind = 'conversation'")
                saved_v8_presets: list[tuple] = []
                if "presets" in existing_tables:
                    preset_cols = {
                        r[1] for r in self._conn.execute("PRAGMA table_info(presets)").fetchall()
                    }
                    if _PRESET_COLUMNS.issubset(preset_cols):
                        pass
                    elif _PRESET_V8_COLUMNS.issubset(preset_cols):
                        v8_order = (
                            "id", "name", "system_prompt", "params",
                            "external_key", "seeded_sha256", "prompt_mode",
                            "composition", "tags", "created_at", "updated_at",
                        )
                        saved_v8_presets = self._conn.execute(
                            f"SELECT {', '.join(v8_order)} FROM presets"
                        ).fetchall()
                        self._conn.execute("DROP TABLE IF EXISTS presets")
                    else:
                        self._conn.execute("DROP TABLE IF EXISTS presets")
                        if "system_media" in existing_tables:
                            self._conn.execute("DELETE FROM system_media WHERE owner_kind = 'preset'")
                self._create_schema()
                if saved_v8_presets:
                    self._conn.executemany(
                        "INSERT INTO presets "
                        "(id, name, description, system_prompt, params, external_key, "
                        "seeded_sha256, prompt_mode, composition, tags, created_at, updated_at) "
                        "VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        saved_v8_presets,
                    )
                self._set_user_version(_SCHEMA_VERSION)
            else:
                self._create_schema()
            if self._conn.in_transaction:
                self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    logger.warning("SQLite Store.__init__: ROLLBACK failed", exc_info=True)
            raise

    @property
    def path(self) -> str:
        return self._db_path

    def _set_user_version(self, version: int) -> None:
        self._conn.execute(f"PRAGMA user_version = {int(version)}")

    def _create_schema(self):
        for stmt in _SCHEMA_SQL.split(";\n\n"):
            if stmt.strip():
                self._conn.execute(stmt)

    async def run(self, fn, *args, readonly: bool = False):
        """Run a sync store operation, transactionally, on the store thread."""
        begin_sql = "BEGIN DEFERRED" if readonly else "BEGIN IMMEDIATE"

        def op():
            if self._conn.in_transaction:
                logger.warning(
                    "SQLite Store.run: rolling back leftover open transaction before %s",
                    begin_sql,
                )
                self._conn.execute("ROLLBACK")
            self._conn.execute(begin_sql)
            try:
                result = fn(self._conn, *args)
                if self._conn.in_transaction:
                    self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    try:
                        self._conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        logger.warning("SQLite Store.run: ROLLBACK failed", exc_info=True)
                raise
            return result
        return await asyncio.get_running_loop().run_in_executor(self._executor, op)

    async def checkpoint_wal(self) -> dict[str, int]:
        """Run ``PRAGMA wal_checkpoint(TRUNCATE)`` outside any transaction."""
        def _checkpoint():
            if self._is_memory:
                return {"busy": 0, "log_frames": 0, "checkpointed_frames": 0}
            row = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if row is None:
                return {"busy": 0, "log_frames": 0, "checkpointed_frames": 0}
            result = {
                "busy": int(row[0]),
                "log_frames": int(row[1]),
                "checkpointed_frames": int(row[2]),
            }
            if result["busy"] != 0:
                logger.warning(
                    "SQLite wal_checkpoint(TRUNCATE) incomplete: busy=%d log=%d checkpointed=%d",
                    result["busy"], result["log_frames"], result["checkpointed_frames"],
                )
            return result

        return await asyncio.get_running_loop().run_in_executor(self._executor, _checkpoint)

    async def maybe_vacuum(
        self,
        interval_days: int,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Run ``VACUUM`` on startup when overdue and freelist pages exist.

        Runs on the dedicated store thread outside any explicit transaction.
        Never raises on SQLite/OS lock errors: logs a warning and returns
        ``{"ran": False, "reason": "error", ...}`` so startup stays resilient.
        """
        now_dt = now or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        now_iso = now_dt.isoformat()

        def _vacuum() -> dict[str, Any]:
            if self._is_memory:
                return {
                    "ran": False,
                    "reason": "memory_db",
                    "freelist_before": 0,
                    "bytes_before": 0,
                    "bytes_after": 0,
                    "reclaimed_bytes": 0,
                    "last_vacuum_at": None,
                }
            if interval_days <= 0:
                return {
                    "ran": False,
                    "reason": "disabled",
                    "freelist_before": 0,
                    "bytes_before": 0,
                    "bytes_after": 0,
                    "reclaimed_bytes": 0,
                    "last_vacuum_at": None,
                }
            try:
                row = self._conn.execute(
                    "SELECT value FROM schema_meta WHERE key = 'last_vacuum_at'"
                ).fetchone()
                raw_last = row[0] if row is not None else None
                if raw_last:
                    try:
                        last_dt = datetime.fromisoformat(raw_last)
                        if last_dt.tzinfo is None:
                            last_dt = last_dt.replace(tzinfo=timezone.utc)
                        if (now_dt - last_dt).total_seconds() < interval_days * 86400:
                            return {
                                "ran": False,
                                "reason": "not_due",
                                "freelist_before": 0,
                                "bytes_before": 0,
                                "bytes_after": 0,
                                "reclaimed_bytes": 0,
                                "last_vacuum_at": raw_last,
                            }
                    except ValueError:
                        pass

                freelist_row = self._conn.execute("PRAGMA freelist_count").fetchone()
                freelist_before = int(freelist_row[0]) if freelist_row else 0
                db_file = Path(self._db_path)
                bytes_before = db_file.stat().st_size if db_file.exists() else 0

                if freelist_before == 0:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('last_vacuum_at', ?)",
                        (now_iso,),
                    )
                    return {
                        "ran": False,
                        "reason": "no_freelist",
                        "freelist_before": 0,
                        "bytes_before": bytes_before,
                        "bytes_after": bytes_before,
                        "reclaimed_bytes": 0,
                        "last_vacuum_at": now_iso,
                    }

                self._conn.execute("VACUUM")
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                self._conn.execute(
                    "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('last_vacuum_at', ?)",
                    (now_iso,),
                )
                bytes_after = db_file.stat().st_size if db_file.exists() else 0
                return {
                    "ran": True,
                    "reason": "vacuumed",
                    "freelist_before": freelist_before,
                    "bytes_before": bytes_before,
                    "bytes_after": bytes_after,
                    "reclaimed_bytes": max(0, bytes_before - bytes_after),
                    "last_vacuum_at": now_iso,
                }
            except (sqlite3.OperationalError, OSError) as exc:
                logger.warning("SQLite startup vacuum skipped: %s", exc)
                return {
                    "ran": False,
                    "reason": "error",
                    "error": str(exc),
                    "freelist_before": 0,
                    "bytes_before": 0,
                    "bytes_after": 0,
                    "reclaimed_bytes": 0,
                    "last_vacuum_at": None,
                }

        return await asyncio.get_running_loop().run_in_executor(self._executor, _vacuum)

    async def close(self):
        def _close():
            try:
                self._conn.execute("PRAGMA optimize")
                if not self._is_memory:
                    row = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                    if row is not None and int(row[0]) != 0:
                        logger.warning(
                            "SQLite shutdown wal_checkpoint(TRUNCATE) incomplete: "
                            "busy=%d log=%d checkpointed=%d",
                            int(row[0]), int(row[1]), int(row[2]),
                        )
            except Exception:
                logger.debug("SQLite shutdown optimize/checkpoint skipped", exc_info=True)
            finally:
                self._conn.close()

        await asyncio.get_running_loop().run_in_executor(self._executor, _close)
        self._executor.shutdown(wait=True)


async def get_connection(path: Path | str | None = None) -> Store:
    """Open (or create) the database and return the store.

    Creating the DEFAULT store (``path`` omitted) also seeds the bundled starter
    presets. An explicit ``path`` is opened as is. An existing store is never
    seeded, so a starter preset the user deleted stays deleted.

    Caller is responsible for closing the store. ``:memory:`` is supported.
    """
    if isinstance(path, str) and path == ":memory:":
        resolved = ":memory:"
    else:
        resolved_path = Path(path) if isinstance(path, str) else (path or _default_db_path())
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        resolved = str(resolved_path)

    store = await asyncio.to_thread(Store, resolved)
    logger.info("Database ready at %s (schema v%d, SQLite WAL)", resolved, _SCHEMA_VERSION)
    if path is None and store.created:
        await _seed_bundled_presets(store)
    return store


async def _seed_bundled_presets(store: Store) -> None:
    """Insert the bundled starter presets into a new store, all or none.

    A failure is logged, not raised: presets are optional, opening the store
    is not.
    """
    # Lazy: preset_io imports this module.
    from heylook_llm.data.presets import bundled_presets_dir
    from heylook_llm.preset_io import load_presets_from_paths

    try:
        records = load_presets_from_paths([bundled_presets_dir()])
        await apply_preset_sync_batch(store, [
            {
                "op": "create",
                "kwargs": {
                    "name": rec.name,
                    "description": rec.description,
                    "system_prompt": rec.system_prompt,
                    "params": rec.params,
                    "external_key": rec.external_key,
                    "prompt_mode": rec.prompt_mode or "replace",
                    "composition": list(rec.composition) if rec.composition else None,
                    "tags": list(rec.tags) if rec.tags else None,
                },
            }
            for rec in records
        ])
    except Exception:
        logger.warning(
            "Could not seed the starter presets; run `heylook presets sync --bundled --apply`",
            exc_info=True,
        )
        return
    logger.info("New database: seeded %d starter presets", len(records))


def get_db(request):
    """Get the shared store from app state. For use in FastAPI route handlers."""
    from fastapi import HTTPException
    conn = getattr(request.app.state, "db", None)
    if conn is None:
        raise HTTPException(status_code=503, detail="Database not initialized")
    return conn


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return uuid.uuid4().hex


async def clear_all_data(db: Store) -> dict:
    """Delete all conversations and messages. Returns counts.

    Presets and registered voices deliberately survive -- they're durable
    configuration/assets, not ephemeral conversation transcripts.
    """
    def op(conn):
        conv_count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        conn.execute("DELETE FROM messages")
        conn.execute("DELETE FROM message_stats")
        conn.execute("DELETE FROM media_blobs")
        conn.execute("DELETE FROM system_media WHERE owner_kind != 'preset'")
        conn.execute("DELETE FROM conversations")
        return {"conversations_deleted": conv_count}
    return await db.run(op)


# ---------------------------------------------------------------------------
# Conversation CRUD
# ---------------------------------------------------------------------------

# Single source of truth per table: the SELECT string derives from the names
# list, so the two can never drift (zip would silently mispair otherwise).
_CONV_NAMES = [
    "id", "title", "model_id", "system_prompt", "params",
    "applied_preset_id", "applied_preset_ids", "created_at", "updated_at",
]
_MSG_NAMES = ["id", "role", "content_blocks", "thinking", "model_id", "position", "created_at", "updated_at"]
# What the LIST needs, which is not what a single conversation needs. The
# sidebar renders a title and orders by recency; it reads neither the stored
# system prompt nor the sampler bag, and both are unbounded. Shipping them for
# every conversation on page load AND on every foreground (the resume path
# re-lists) is the "load what it needs when it needs it" rule broken at the
# one place it costs the most. Derived by subtraction so a new column joins
# the list only if someone decides it should.
_CONV_LIST_NAMES = [n for n in _CONV_NAMES if n not in ("system_prompt", "params")]
_CONV_COLS = ", ".join(_CONV_NAMES)
_CONV_LIST_COLS = ", ".join(_CONV_LIST_NAMES)
_MSG_COLS = ", ".join(_MSG_NAMES)
# A message as READ: its stored columns plus its generation stats (null when
# none were kept), so every row the API returns carries the same keys.
_MSG_READ_NAMES = _MSG_NAMES + ["stats"]
_MSG_READ_COLS = (_MSG_COLS + ", (SELECT s.stats FROM message_stats s "
                  "WHERE s.message_id = messages.id) AS stats")


# Per-document sampler settings (`params`) are stored as a JSON TEXT blob, like
# `presets.params`.

def _decode_params(d: dict) -> dict:
    """JSON-decode the ``params`` blob on a conversation/preset row dict."""
    try:
        d["params"] = json.loads(d["params"]) if d.get("params") else {}
    except (json.JSONDecodeError, TypeError):
        d["params"] = {}
    return d


def _encode_params(params) -> str:
    """Validate + JSON-encode a document's ``params`` at the write boundary."""
    if not isinstance(params, dict):
        raise ValueError("'params' must be an object")
    try:
        return json_codec.dumps(params)
    except (TypeError, ValueError) as e:  # a set, an arbitrary object, a cycle
        raise ValueError(f"'params' is not JSON-serializable: {e}")


def _normalize_applied_preset_ids(value: Any) -> list[str]:
    """Validate, trim, and deduplicate (preserving order) preset IDs for conversation provenance."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("'applied_preset_ids' must be a list of strings")
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Each entry in 'applied_preset_ids' must be a non-empty string")
        cleaned = item.strip()
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    if len(out) > MAX_COMPOSITION_REFS:
        raise ValueError(f"'applied_preset_ids' exceeds maximum length ({MAX_COMPOSITION_REFS})")
    return out


def _decode_applied_preset_ids(d: dict) -> dict:
    """Decode `applied_preset_ids`, backfilling from legacy `applied_preset_id` when null."""
    raw = d.get("applied_preset_ids")
    parsed: list[str] | None = None
    if isinstance(raw, list):
        parsed = [str(x) for x in raw if isinstance(x, str) and x.strip()]
    elif isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, list):
                parsed = [str(x) for x in loaded if isinstance(x, str) and x.strip()]
        except (json.JSONDecodeError, TypeError):
            parsed = None
    if parsed is None:
        legacy = d.get("applied_preset_id")
        parsed = [legacy] if isinstance(legacy, str) and legacy.strip() else []
    d["applied_preset_ids"] = parsed
    return d


def _conv_row_to_dict(row) -> dict:
    return _decode_applied_preset_ids(_decode_params(dict(zip(_CONV_NAMES, row))))


def _conv_list_row_to_dict(row) -> dict:
    # No params column to decode -- the list does not carry one.
    return _decode_applied_preset_ids(dict(zip(_CONV_LIST_NAMES, row)))


def _touch_conversation(conn, conv_id: str, now: str) -> None:
    conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))


async def list_conversations(db: Store) -> list[dict]:
    """Return all conversations ordered by updated_at desc.

    Excludes system_prompt and params for efficiency. Fetch one conversation
    to get either.
    """
    def op(conn):
        rows = conn.execute(
            f"SELECT {_CONV_LIST_COLS} FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
        return [_conv_list_row_to_dict(r) for r in rows]
    return await db.run(op, readonly=True)


async def get_conversation(db: Store, conv_id: str) -> dict | None:
    """Return a conversation with its messages, or None."""
    def op(conn):
        row = conn.execute(
            f"SELECT {_CONV_COLS} FROM conversations WHERE id = ?", (conv_id,)
        ).fetchone()
        if row is None:
            return None
        conv = _conv_row_to_dict(row)
        conv["system_media"] = _read_system_media(conn, "conversation", conv_id)
        msgs = conn.execute(
            f"SELECT {_MSG_READ_COLS} FROM messages WHERE conversation_id = ? ORDER BY position",
            (conv_id,),
        ).fetchall()
        conv["messages"] = [_message_row_to_dict(_MSG_READ_NAMES, m) for m in msgs]
        return conv
    return await db.run(op, readonly=True)


async def create_conversation(
    db: Store,
    *,
    title: str = "New Conversation",
    model_id: str | None = None,
    system_prompt: str | None = None,
    system_media: list[dict] | None = None,
    params: dict | None = None,
    applied_preset_id: str | None = None,
    applied_preset_ids: list[str] | None = None,
) -> dict:
    """Create a new conversation and return it.

    ``applied_preset_id`` / ``applied_preset_ids`` at creation is the
    new-document preset inheritance: the document explicitly STARTS as that
    preset stack, which is an apply, so the stamp is legitimate under the
    explicit-stamps-only rule. A dangling id stays harmless -- readers resolve
    stamps against the live preset list.
    """
    conv_id = new_id()
    now = _now_iso()
    params = params or {}
    params_json = _encode_params(params)
    norm_media = normalize_system_media(system_media)
    if applied_preset_ids is not None:
        norm_preset_ids = _normalize_applied_preset_ids(applied_preset_ids)
        eff_preset_id = norm_preset_ids[0] if norm_preset_ids else None
    elif applied_preset_id is not None:
        clean_pid = applied_preset_id.strip() if isinstance(applied_preset_id, str) and applied_preset_id.strip() else None
        eff_preset_id = clean_pid
        norm_preset_ids = [clean_pid] if clean_pid else []
    else:
        eff_preset_id = None
        norm_preset_ids = []
    preset_ids_json = json_codec.dumps(norm_preset_ids) if norm_preset_ids else None

    def op(conn):
        conn.execute(
            "INSERT INTO conversations "
            "(id, title, model_id, system_prompt, params, applied_preset_id, applied_preset_ids, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (conv_id, title, model_id, system_prompt, params_json, eff_preset_id, preset_ids_json, now, now),
        )
        return _write_system_media(conn, "conversation", conv_id, norm_media, now) if norm_media else []
    stored_media = await db.run(op)
    return {
        "id": conv_id,
        "title": title,
        "model_id": model_id,
        "system_prompt": system_prompt,
        "system_media": stored_media,
        "params": params,
        "applied_preset_id": eff_preset_id,
        "applied_preset_ids": norm_preset_ids,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


async def update_conversation(
    db: Store,
    conv_id: str,
    **fields: Any,
) -> dict | None:
    """Update mutable conversation fields. Returns updated conversation or None.

    Pass only the fields to change. Supports explicit ``None`` to clear nullable
    columns (model_id, system_prompt, system_media). Allowed fields: title,
    model_id, system_prompt, system_media, params, applied_preset_id.
    ``params`` replaces the stored bag; ``params_patch`` merges into it (null
    clears a key), read and written in one store operation.
    """
    updates = {k: v for k, v in fields.items() if k in UPDATABLE_CONVERSATION_FIELDS}
    if not updates:
        return None
    # A null patch changes nothing, like an empty one.
    params_patch = updates.pop("params_patch", None)
    if params_patch is not None and "params" in updates:
        raise ValueError("send params or params_patch, not both")
    if "title" in updates:
        raw_title = updates["title"]
        if not isinstance(raw_title, str) or not raw_title.strip():
            raise ValueError("title must be a non-empty string")
        updates["title"] = raw_title.strip()

    has_media_update = "system_media" in updates
    norm_media = normalize_system_media(updates.pop("system_media")) if has_media_update else None

    has_ids_list = "applied_preset_ids" in updates and updates["applied_preset_ids"] is not None
    if has_ids_list:
        norm_ids = _normalize_applied_preset_ids(updates["applied_preset_ids"])
        updates["applied_preset_ids"] = norm_ids
        updates["applied_preset_id"] = norm_ids[0] if norm_ids else None
    elif "applied_preset_id" in updates and updates["applied_preset_id"] is not None:
        pid = updates["applied_preset_id"]
        clean_pid = pid.strip() if isinstance(pid, str) and pid.strip() else None
        updates["applied_preset_id"] = clean_pid
        updates["applied_preset_ids"] = [clean_pid] if clean_pid else []
    elif "applied_preset_ids" in updates or "applied_preset_id" in updates:
        updates["applied_preset_id"] = None
        updates["applied_preset_ids"] = []

    sql_updates = dict(updates)
    if "params" in sql_updates:
        sql_updates["params"] = _encode_params(sql_updates["params"])
    if "applied_preset_ids" in sql_updates:
        ids_val = sql_updates["applied_preset_ids"]
        sql_updates["applied_preset_ids"] = json_codec.dumps(ids_val) if ids_val else None

    now = _now_iso()
    def op(conn):
        row = conn.execute(
            f"SELECT {_CONV_COLS} FROM conversations WHERE id = ?", (conv_id,)
        ).fetchone()
        if row is None:
            return None
        existing = _conv_row_to_dict(row)
        if params_patch is not None:
            merged = {**(existing.get("params") or {}), **params_patch}
            updates["params"] = {k: v for k, v in merged.items() if v is not None}
            sql_updates["params"] = _encode_params(updates["params"])
        if sql_updates:
            set_clause = ", ".join(f"{k}=?" for k in sql_updates)
            values = list(sql_updates.values()) + [now, conv_id]
            conn.execute(
                f"UPDATE conversations SET {set_clause}, updated_at=? WHERE id=?", values
            )
        else:
            conn.execute(
                "UPDATE conversations SET updated_at=? WHERE id=?", (now, conv_id)
            )
        if has_media_update:
            stored_media = _write_system_media(conn, "conversation", conv_id, norm_media or [], now)
        else:
            stored_media = _read_system_media(conn, "conversation", conv_id)
        existing.update(**updates, system_media=stored_media, updated_at=now)
        return existing
    return await db.run(op)


async def delete_conversation(db: Store, conv_id: str) -> bool:
    """Delete a conversation and its cascaded child rows. Returns True if it existed."""
    def op(conn):
        exists = conn.execute(
            "SELECT 1 FROM conversations WHERE id = ?", (conv_id,)
        ).fetchone() is not None
        if not exists:
            return False
        conn.execute(
            "DELETE FROM system_media WHERE owner_kind = 'conversation' AND owner_id = ?",
            (conv_id,),
        )
        conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        return True
    return await db.run(op)


async def clone_conversation(
    db: Store,
    conv_id: str,
    *,
    title: str | None = None,
) -> dict | None:
    """Clone a conversation and all its messages and media blobs into a new conversation.

    Returns the new cloned conversation dict (with its messages) or None if source conversation doesn't exist.
    """
    new_conv_id = new_id()
    now = _now_iso()

    def op(conn):
        row = conn.execute(
            f"SELECT {_CONV_COLS} FROM conversations WHERE id = ?", (conv_id,)
        ).fetchone()
        if row is None:
            return None
        src_conv = _conv_row_to_dict(row)

        cloned_title = title if (title is not None and title.strip()) else f"Copy of {src_conv['title']}"

        cloned_preset_ids = src_conv["applied_preset_ids"]
        conn.execute(
            "INSERT INTO conversations "
            "(id, title, model_id, system_prompt, params, applied_preset_id, applied_preset_ids, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                new_conv_id,
                cloned_title,
                src_conv["model_id"],
                src_conv["system_prompt"],
                _encode_params(src_conv["params"]),
                src_conv["applied_preset_id"],
                json_codec.dumps(cloned_preset_ids) if cloned_preset_ids else None,
                now,
                now,
            ),
        )

        conn.execute(
            "INSERT INTO media_blobs (conversation_id, id, media_type, data, created_at) "
            "SELECT ?, id, media_type, data, ? FROM media_blobs WHERE conversation_id = ?",
            (new_conv_id, now, conv_id),
        )
        conn.execute(
            "INSERT INTO system_media (owner_kind, owner_id, position, media_id, media_type, url, data, created_at) "
            "SELECT 'conversation', ?, position, media_id, media_type, url, data, ? "
            "FROM system_media WHERE owner_kind = 'conversation' AND owner_id = ?",
            (new_conv_id, now, conv_id),
        )
        cloned_sys_media = _read_system_media(conn, "conversation", new_conv_id)

        src_msgs = conn.execute(
            f"SELECT {_MSG_COLS} FROM messages WHERE conversation_id = ? ORDER BY position",
            (conv_id,),
        ).fetchall()

        cloned_msgs = []
        old_url_prefix = f"/v1/conversations/{conv_id}/media/"
        new_url_prefix = f"/v1/conversations/{new_conv_id}/media/"

        for msg_row in src_msgs:
            msg_dict = _message_row_to_dict(_MSG_NAMES, msg_row)
            msg_id = new_id()
            blocks = msg_dict.get("content_blocks", [])

            rewritten_blocks = []
            for b in blocks:
                if isinstance(b, dict) and b.get("type") in ("image", "audio", "video"):
                    src = b.get("source")
                    if isinstance(src, dict) and src.get("type") == "url":
                        b_copy = dict(b)
                        src_copy = dict(src)
                        url = src_copy.get("url", "")
                        if old_url_prefix in url:
                            src_copy["url"] = url.replace(old_url_prefix, new_url_prefix)
                        b_copy["source"] = src_copy
                        rewritten_blocks.append(b_copy)
                        continue
                    if b.get("type") == "video" and isinstance(src, dict) and src.get("type") == "frames" and isinstance(src.get("frames"), list):
                        b_copy = dict(b)
                        src_copy = dict(src)
                        rw_frames = []
                        for frame in src["frames"]:
                            if isinstance(frame, dict) and isinstance(frame.get("url"), str) and old_url_prefix in frame["url"]:
                                f_copy = dict(frame)
                                f_copy["url"] = frame["url"].replace(old_url_prefix, new_url_prefix)
                                rw_frames.append(f_copy)
                            else:
                                rw_frames.append(frame)
                        src_copy["frames"] = rw_frames
                        b_copy["source"] = src_copy
                        rewritten_blocks.append(b_copy)
                        continue
                rewritten_blocks.append(b)

            blocks_json = json_codec.dumps(rewritten_blocks)

            conn.execute(
                "INSERT INTO messages (id, conversation_id, role, content_blocks, thinking, model_id, position, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    msg_id,
                    new_conv_id,
                    msg_dict["role"],
                    blocks_json,
                    msg_dict.get("thinking"),
                    msg_dict.get("model_id"),
                    msg_dict["position"],
                    now,
                    now,
                ),
            )

            cloned_msg = {
                "id": msg_id,
                "role": msg_dict["role"],
                "content": flatten_blocks(rewritten_blocks),
                "content_blocks": rewritten_blocks,
                "thinking": msg_dict.get("thinking"),
                "model_id": msg_dict.get("model_id"),
                "position": msg_dict["position"],
                "created_at": now,
                "updated_at": now,
            }
            cloned_msgs.append(cloned_msg)

        return {
            "id": new_conv_id,
            "title": cloned_title,
            "model_id": src_conv["model_id"],
            "system_prompt": src_conv["system_prompt"],
            "system_media": cloned_sys_media,
            "params": src_conv["params"],
            "applied_preset_id": src_conv["applied_preset_id"],
            "applied_preset_ids": cloned_preset_ids,
            "created_at": now,
            "updated_at": now,
            "messages": cloned_msgs,
        }

    return await db.run(op)


# ---------------------------------------------------------------------------
# Message CRUD
# ---------------------------------------------------------------------------

async def append_message(
    db: Store,
    conv_id: str,
    *,
    role: str,
    content: str | list[dict] = "",
    thinking: str | None = None,
    model_id: str | None = None,
) -> dict | None:
    """Append a message to a conversation. Returns the message or None if conv not found.

    ``content`` may be a plain string (stored as one text block) or a
    content-block list. Base64 media blocks are relocated to media_blobs and
    stored as url sources (_externalize_media). ``model_id`` records which
    model produced the row (assistant rows only by convention; None for
    user turns).
    """
    blocks = normalize_blocks(content)
    msg_id = new_id()
    now = _now_iso()

    def op(conn):
        if conn.execute("SELECT 1 FROM conversations WHERE id = ?", (conv_id,)).fetchone() is None:
            return None
        stored = _externalize_media(conn, conv_id, blocks, now)
        position = conn.execute(
            "SELECT COALESCE(MAX(position), -1) + 1 FROM messages WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO messages (id, conversation_id, role, content_blocks, thinking, model_id, position, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (msg_id, conv_id, role, json_codec.dumps(stored), thinking, model_id, position, now, now),
        )
        _touch_conversation(conn, conv_id, now)
        return position, stored

    result = await db.run(op)
    if result is None:
        return None
    position, stored = result
    return {
        "id": msg_id,
        "role": role,
        "content": flatten_blocks(stored),
        "content_blocks": stored,
        "thinking": thinking,
        "model_id": model_id,
        "position": position,
        "created_at": now,
        "updated_at": now,
    }


async def update_message(
    db: Store,
    conv_id: str,
    msg_id: str,
    **fields,
) -> dict | None:
    """Update a message's content and/or thinking. Returns updated message or None.

    ``content`` accepts a string or a content-block list. Raises ``ValueError``
    if no recognized fields are provided.
    """
    updates = _updatable(fields, UPDATABLE_MESSAGE_FIELDS)

    now = _now_iso()
    col_updates = dict(updates)
    # Validation (normalize_blocks raises on garbage) happens BEFORE the op;
    # media externalization needs the connection, so it happens inside it.
    new_blocks = normalize_blocks(col_updates.pop("content")) if "content" in col_updates else None

    def op(conn):
        row = conn.execute(
            f"SELECT {_MSG_READ_COLS} FROM messages WHERE id = ? AND conversation_id = ?",
            (msg_id, conv_id),
        ).fetchone()
        if row is None:
            return None
        if new_blocks is not None:
            stored = _externalize_media(conn, conv_id, new_blocks, now)
            col_updates["content_blocks"] = json_codec.dumps(stored)
        set_clause = ", ".join(f"{k}=?" for k in col_updates)
        values = list(col_updates.values()) + [now, msg_id]
        conn.execute(f"UPDATE messages SET {set_clause}, updated_at=? WHERE id=?", values)
        _touch_conversation(conn, conv_id, now)
        if new_blocks is not None:
            _gc_orphans(conn, conv_id)  # an edit can drop the last reference to a blob
        # Merge locally instead of re-SELECTing -- content_blocks can carry
        # multi-MB base64 images; one fetch is enough.
        raw = dict(zip(_MSG_READ_NAMES, row))
        raw.update(col_updates, updated_at=now)
        return _message_row_to_dict(_MSG_READ_NAMES, [raw[k] for k in _MSG_READ_NAMES])
    return await db.run(op)


async def truncate_messages_after(
    db: Store,
    conv_id: str,
    after_position: int,
) -> int | None:
    """Delete all messages with position > after_position. Returns count deleted, or None if conversation missing."""
    now = _now_iso()
    def op(conn):
        if conn.execute("SELECT 1 FROM conversations WHERE id = ?", (conv_id,)).fetchone() is None:
            return None
        count = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE conversation_id = ? AND position > ?",
            (conv_id, after_position),
        ).fetchone()[0]
        conn.execute(
            "DELETE FROM messages WHERE conversation_id = ? AND position > ?",
            (conv_id, after_position),
        )
        _touch_conversation(conn, conv_id, now)
        _gc_orphans(conn, conv_id)
        return count
    return await db.run(op)


async def delete_message(db: Store, conv_id: str, msg_id: str) -> bool:
    """Delete exactly one message. Returns True if it existed.

    Later rows keep their positions (gaps are fine: ordering and MAX+1
    appends are position-based, nothing assumes density). Blobs the deleted
    row was the last reference to are collected.
    """
    now = _now_iso()
    def op(conn):
        exists = conn.execute(
            "SELECT 1 FROM messages WHERE id = ? AND conversation_id = ?",
            (msg_id, conv_id),
        ).fetchone() is not None
        if not exists:
            return False
        conn.execute(
            "DELETE FROM messages WHERE id = ? AND conversation_id = ?",
            (msg_id, conv_id),
        )
        _touch_conversation(conn, conv_id, now)
        _gc_orphans(conn, conv_id)
        return True
    return await db.run(op)


# ---------------------------------------------------------------------------
# Generation commits (conversation-scoped generate endpoint)
# ---------------------------------------------------------------------------
# The server-side generation saga commits its DESTRUCTIVE truncation only
# together with the row it produced, in one transaction -- a failed or empty
# generation leaves the conversation untouched. This is the invariant the
# client-orchestrated flow could never offer (its DELETE ?after and POST were
# separate HTTP calls, and a failure between them stranded a truncated
# thread). Holds no prompt/response beyond what the messages table already
# stores by design.


async def replace_tail_with_message(
    db: Store,
    conv_id: str,
    after_position: int,
    *,
    role: str,
    content: str | list[dict] = "",
    thinking: str | None = None,
    model_id: str | None = None,
) -> dict | None:
    """Atomically delete position > after_position and append one message.

    Returns the appended message, or None if the conversation is gone.
    With after_position = the current last position this is a plain atomic
    append (nothing to truncate). ``model_id`` stamps which model produced
    the row -- unambiguous here (fresh row, one producer).
    """
    blocks = normalize_blocks(content)
    msg_id = new_id()
    now = _now_iso()

    def op(conn):
        if conn.execute("SELECT 1 FROM conversations WHERE id = ?", (conv_id,)).fetchone() is None:
            return None
        conn.execute(
            "DELETE FROM messages WHERE conversation_id = ? AND position > ?",
            (conv_id, after_position),
        )
        stored = _externalize_media(conn, conv_id, blocks, now)
        position = conn.execute(
            "SELECT COALESCE(MAX(position), -1) + 1 FROM messages WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO messages (id, conversation_id, role, content_blocks, thinking, model_id, position, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (msg_id, conv_id, role, json_codec.dumps(stored), thinking, model_id, position, now, now),
        )
        _touch_conversation(conn, conv_id, now)
        _gc_orphans(conn, conv_id)  # the truncated tail may have held the last references
        return position, stored

    result = await db.run(op)
    if result is None:
        return None
    position, stored = result
    return {
        "id": msg_id,
        "role": role,
        "content": flatten_blocks(stored),
        "content_blocks": stored,
        "thinking": thinking,
        "model_id": model_id,
        "position": position,
        "created_at": now,
        "updated_at": now,
    }


async def replace_tail_with_update(
    db: Store,
    conv_id: str,
    after_position: int,
    msg_id: str,
    *,
    content: str | list[dict],
    thinking: str | None = None,
) -> dict | None:
    """Atomically delete position > after_position and update the anchor row.

    The continuation commit: the anchor (at after_position) absorbs the
    combined text; everything after it goes in the same transaction.
    ``thinking`` is written only when not None (a continuation never clears
    prior thinking). Returns the updated message, or None if it is gone.
    The row's model_id is deliberately NOT restamped: a continuation merges
    onto a row possibly co-written by another model, and any single stamp
    would misattribute half of it -- the original stamp stands.
    """
    blocks = normalize_blocks(content)
    now = _now_iso()

    def op(conn):
        row = conn.execute(
            f"SELECT {_MSG_READ_COLS} FROM messages WHERE id = ? AND conversation_id = ?",
            (msg_id, conv_id),
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "DELETE FROM messages WHERE conversation_id = ? AND position > ?",
            (conv_id, after_position),
        )
        stored = _externalize_media(conn, conv_id, blocks, now)
        col_updates: dict = {"content_blocks": json_codec.dumps(stored)}
        if thinking is not None:
            col_updates["thinking"] = thinking
        set_clause = ", ".join(f"{k}=?" for k in col_updates)
        conn.execute(
            f"UPDATE messages SET {set_clause}, updated_at=? WHERE id=?",
            list(col_updates.values()) + [now, msg_id],
        )
        _touch_conversation(conn, conv_id, now)
        _gc_orphans(conn, conv_id)
        raw = dict(zip(_MSG_READ_NAMES, row))
        raw.update(col_updates, updated_at=now)
        return _message_row_to_dict(_MSG_READ_NAMES, [raw[k] for k in _MSG_READ_NAMES])

    return await db.run(op)


# ---------------------------------------------------------------------------
# Preset CRUD
# ---------------------------------------------------------------------------
# User presets: named system_prompt + sampler-params bundles authored from the
# UI, and expanded client-side into explicit request fields. Since v2.0.30
# they are the only named-bundle system; the bundled TOML sampler registry
# that was server-side and request-scoped is gone. Name uniqueness is
# enforced in code, not a constraint: the single serialized writer makes the
# check race-free (same rationale as the dropped messages FK). Deliberately
# NOT touched by clear_all_data -- presets are configuration, not data.

class PresetNameTaken(ValueError):
    """Raised when a preset name is already in use."""


class PresetExternalKeyTaken(ValueError):
    """Raised when a preset external_key is already in use."""


VALID_PROMPT_MODES: frozenset[str] = frozenset({"replace", "prepend", "append"})
VALID_PRESET_KINDS: frozenset[str] = frozenset({"base", "addon", "media", "sampler", "bundle", "recipe"})
MAX_COMPOSITION_REFS = 32


def normalize_preset_prompt(system_prompt: str | None) -> str | None:
    """Normalize line endings; whitespace-only counts as None."""
    if system_prompt is None:
        return None
    cleaned = system_prompt.replace("\r\n", "\n").replace("\r", "\n")
    return cleaned if cleaned.strip() else None


def compute_prompt_sha256(system_prompt: str | None) -> str | None:
    """SHA-256 hex digest of normalized system_prompt, or None when empty."""
    normalized = normalize_preset_prompt(system_prompt)
    if normalized is None:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_preset_composition(value: Any) -> list[str] | None:
    """Validate and normalize an ordered list of preset composition refs.

    Empty lists normalize to None (clears composition).
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError("Preset 'composition' must be a list of preset references or null")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Each entry in preset 'composition' must be a non-empty string")
        out.append(item.strip())
    if len(out) > MAX_COMPOSITION_REFS:
        raise ValueError(f"Preset 'composition' exceeds maximum length ({MAX_COMPOSITION_REFS})")
    return out or None


MAX_PRESET_TAGS = 32


def normalize_preset_tags(value: Any) -> list[str]:
    """Validate and normalize preset tags (trimmed, lowercased, deduplicated, preserving order)."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("Preset 'tags' must be a list of strings or null")
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            raise ValueError("Each entry in preset 'tags' must be a string")
        cleaned = item.strip().lower()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
    if len(out) > MAX_PRESET_TAGS:
        raise ValueError(f"Preset 'tags' exceeds maximum length ({MAX_PRESET_TAGS})")
    return out


_NAMESPACE_DELIM_RE = re.compile(r"[:/]")


def derive_preset_namespace(external_key: str | None) -> str | None:
    """Derive client/app namespace from an `external_key` prefix before `:` or `/`."""
    if not isinstance(external_key, str):
        return None
    m = _NAMESPACE_DELIM_RE.search(external_key)
    if m is None:
        return None
    prefix = external_key[:m.start()].strip()
    return prefix or None


def normalize_preset_description(description: str | None) -> str | None:
    """Trim description; whitespace-only counts as None."""
    if description is None:
        return None
    if not isinstance(description, str):
        raise ValueError("Preset 'description' must be a string or null")
    cleaned = description.replace("\r\n", "\n").replace("\r", "\n").strip()
    return cleaned or None


def derive_preset_kind(preset: dict[str, Any]) -> str:
    """Derive a preset's semantic display label strictly from its stored fields.

    - ``recipe``: carries a non-empty ``composition`` stack of preset references.
    - ``addon``: ``prompt_mode`` is ``prepend`` or ``append`` and carries prompt text.
    - ``media``: carries ``system_media`` without prompt text or sampler ``params``.
    - ``sampler``: no prompt/media, carries sampler ``params`` (or ``"reset"`` tag).
    - ``bundle``: ``replace`` prompt/media AND non-empty ``params``.
    - ``base``: ``replace`` prompt/media without ``params`` (or empty shell).
    """
    if preset.get("composition"):
        return "recipe"
    has_prompt = normalize_preset_prompt(preset.get("system_prompt")) is not None
    has_media = bool(preset.get("system_media"))
    has_content = has_prompt or has_media
    params = preset.get("params") or {}
    has_params = any(v is not None for v in params.values()) if isinstance(params, dict) else False
    tags = preset.get("tags") or ()
    is_reset = "reset" in tags if isinstance(tags, (list, tuple, set, frozenset)) else False
    mode = (preset.get("prompt_mode") or "replace").lower()
    if has_prompt and mode in ("prepend", "append"):
        return "addon"
    if has_media and not has_prompt and not has_params:
        return "media"
    if not has_content and (has_params or is_reset):
        return "sampler"
    if has_content and has_params:
        return "bundle"
    return "base"


def derive_preset_channels(preset: dict[str, Any]) -> list[str]:
    """Return the ordered list of orthogonal channels populated on this preset."""
    channels: list[str] = []
    if preset.get("composition"):
        channels.append("composition")
    if normalize_preset_prompt(preset.get("system_prompt")) is not None:
        channels.append("text")
    if preset.get("system_media"):
        channels.append("media")
    params = preset.get("params") or {}
    if isinstance(params, dict) and any(v is not None for v in params.values()):
        channels.append("params")
    if preset.get("tags"):
        channels.append("tags")
    return channels


def _attach_preset_derived(preset: dict[str, Any]) -> dict[str, Any]:
    """Attach server-derived ``kind``, ``channels``, and ``namespace`` once ``system_media`` is populated."""
    preset["kind"] = derive_preset_kind(preset)
    preset["channels"] = derive_preset_channels(preset)
    preset["namespace"] = derive_preset_namespace(preset.get("external_key"))
    return preset


_PRESET_NAMES = [
    "id", "name", "description", "system_prompt", "params",
    "external_key", "seeded_sha256", "prompt_mode", "composition", "tags",
    "created_at", "updated_at",
]
_PRESET_COLS = ", ".join(_PRESET_NAMES)
_UPDATABLE_PRESET_FIELDS: frozenset[str] = frozenset({
    "name", "description", "system_prompt", "system_media", "params",
    "external_key", "seeded_sha256", "prompt_mode", "composition", "tags",
})


def _validate_preset_fields(fields: dict) -> dict:
    """Normalize name/params/metadata in place-of-write; ValueError at the boundary so
    garbage never persists (same policy as normalize_blocks)."""
    out = dict(fields)
    if "name" in out:
        if not isinstance(out["name"], str) or not out["name"].strip():
            raise ValueError("Preset 'name' must be a non-empty string")
        out["name"] = out["name"].strip()
    if "description" in out:
        out["description"] = normalize_preset_description(out["description"])
    if "params" in out:
        if not isinstance(out["params"], dict):
            raise ValueError("Preset 'params' must be an object")
        try:
            json_codec.dumps(out["params"])
        except (TypeError, ValueError) as e:  # a set, an arbitrary object, a cycle
            raise ValueError(f"Preset 'params' is not JSON-serializable: {e}")
    if "external_key" in out:
        ek = out["external_key"]
        if ek is not None:
            if not isinstance(ek, str):
                raise ValueError("Preset 'external_key' must be a string or null")
            ek = ek.strip() or None
        out["external_key"] = ek
    if "seeded_sha256" in out:
        sh = out["seeded_sha256"]
        if sh is not None:
            if not isinstance(sh, str):
                raise ValueError("Preset 'seeded_sha256' must be a string or null")
            sh = sh.strip() or None
        out["seeded_sha256"] = sh
    if "prompt_mode" in out:
        pm = out["prompt_mode"]
        if pm is None:
            out["prompt_mode"] = "replace"
        else:
            if not isinstance(pm, str) or pm.strip().lower() not in VALID_PROMPT_MODES:
                raise ValueError(
                    f"Preset 'prompt_mode' must be one of {sorted(VALID_PROMPT_MODES)}"
                )
            out["prompt_mode"] = pm.strip().lower()
    if "composition" in out:
        out["composition"] = normalize_preset_composition(out["composition"])
    if "tags" in out:
        out["tags"] = normalize_preset_tags(out["tags"])
    return out


def _preset_row_to_dict(row) -> dict:
    d = dict(zip(_PRESET_NAMES, row))
    d["params"] = json.loads(d["params"])
    d["prompt_mode"] = d.get("prompt_mode") or "replace"
    raw_comp = d.get("composition")
    if isinstance(raw_comp, str) and raw_comp.strip():
        try:
            loaded = json.loads(raw_comp)
            d["composition"] = loaded if isinstance(loaded, list) and loaded else None
        except (json.JSONDecodeError, TypeError):
            d["composition"] = None
    elif isinstance(raw_comp, list) and raw_comp:
        d["composition"] = raw_comp
    else:
        d["composition"] = None
    raw_tags = d.get("tags")
    if isinstance(raw_tags, str) and raw_tags.strip():
        try:
            loaded_tags = json.loads(raw_tags)
            d["tags"] = normalize_preset_tags(loaded_tags) if isinstance(loaded_tags, list) else []
        except (json.JSONDecodeError, TypeError, ValueError):
            d["tags"] = []
    elif isinstance(raw_tags, list):
        d["tags"] = normalize_preset_tags(raw_tags)
    else:
        d["tags"] = []
    d["prompt_sha256"] = compute_prompt_sha256(d.get("system_prompt"))
    return d


def _preset_name_taken(conn, name: str, *, exclude_id: str | None = None) -> bool:
    row = conn.execute(
        "SELECT id FROM presets WHERE name = ?", (name,)
    ).fetchone()
    return row is not None and row[0] != exclude_id


def _preset_external_key_taken(conn, external_key: str, *, exclude_id: str | None = None) -> bool:
    row = conn.execute(
        "SELECT id FROM presets WHERE external_key = ?", (external_key,)
    ).fetchone()
    return row is not None and row[0] != exclude_id


async def list_presets(db: Store) -> list[dict]:
    """Return all presets ordered by name."""
    def op(conn):
        rows = conn.execute(
            f"SELECT {_PRESET_COLS} FROM presets ORDER BY name"
        ).fetchall()
        presets = [_preset_row_to_dict(r) for r in rows]
        media_map = _read_system_media_map(conn, "preset", [p["id"] for p in presets])
        for p in presets:
            p["system_media"] = media_map.get(p["id"], [])
            _attach_preset_derived(p)
        return presets
    return await db.run(op, readonly=True)


async def get_preset(db: Store, id_or_key: str) -> dict | None:
    """Return one preset by id first, falling back to external_key, or None."""
    def op(conn):
        row = conn.execute(
            f"SELECT {_PRESET_COLS} FROM presets WHERE id = ?", (id_or_key,)
        ).fetchone()
        if row is None:
            row = conn.execute(
                f"SELECT {_PRESET_COLS} FROM presets WHERE external_key = ?", (id_or_key,)
            ).fetchone()
        if row is None:
            return None
        preset = _preset_row_to_dict(row)
        preset["system_media"] = _read_system_media(conn, "preset", preset["id"])
        return _attach_preset_derived(preset)
    return await db.run(op, readonly=True)


async def get_preset_by_ref(db: Store, ref: str) -> dict | None:
    """Resolve a preset reference by id, then external_key, then exact name."""
    def op(conn):
        for col in ("id", "external_key", "name"):
            row = conn.execute(
                f"SELECT {_PRESET_COLS} FROM presets WHERE {col} = ?", (ref,)
            ).fetchone()
            if row is not None:
                preset = _preset_row_to_dict(row)
                preset["system_media"] = _read_system_media(conn, "preset", preset["id"])
                return _attach_preset_derived(preset)
        return None
    return await db.run(op, readonly=True)


def _prepare_create_preset(
    *,
    name: str,
    description: str | None = None,
    system_prompt: str | None = None,
    system_media: list[dict] | None = None,
    params: dict | None = None,
    external_key: str | None = None,
    seeded_sha256: str | None = None,
    prompt_mode: str = "replace",
    composition: list[str] | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    fields = _validate_preset_fields({
        "name": name,
        "description": description,
        "params": params or {},
        "external_key": external_key,
        "seeded_sha256": seeded_sha256,
        "prompt_mode": prompt_mode,
        "composition": composition,
        "tags": tags,
    })
    norm_media = normalize_system_media(system_media)
    for item in norm_media:
        src = item.get("source")
        if isinstance(src, dict) and src.get("type") == "base64" and src.get("data"):
            try:
                base64.b64decode(src["data"])
            except Exception:
                raise ValueError("system_media block carries invalid base64 data")
    return {
        "fields": fields,
        "system_prompt": system_prompt,
        "norm_media": norm_media,
        "comp_json": json_codec.dumps(fields["composition"]) if fields["composition"] else None,
        "tags_json": json_codec.dumps(fields["tags"]) if fields["tags"] else None,
    }


def _create_preset_conn(conn, prep: dict[str, Any], now: str) -> dict:
    fields = prep["fields"]
    system_prompt = prep["system_prompt"]
    norm_media = prep["norm_media"]
    preset_id = new_id()
    if _preset_name_taken(conn, fields["name"]):
        raise PresetNameTaken(f"Preset name already exists: {fields['name']}")
    if fields["external_key"] is not None and _preset_external_key_taken(conn, fields["external_key"]):
        raise PresetExternalKeyTaken(f"Preset external_key already exists: {fields['external_key']}")
    conn.execute(
        "INSERT INTO presets "
        "(id, name, description, system_prompt, params, external_key, seeded_sha256, prompt_mode, composition, tags, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            preset_id,
            fields["name"],
            fields["description"],
            system_prompt,
            json_codec.dumps(fields["params"]),
            fields["external_key"],
            fields["seeded_sha256"],
            fields["prompt_mode"],
            prep["comp_json"],
            prep["tags_json"],
            now,
            now,
        ),
    )
    stored_media = _write_system_media(conn, "preset", preset_id, norm_media, now) if norm_media else []
    return _attach_preset_derived({
        "id": preset_id,
        "name": fields["name"],
        "description": fields["description"],
        "system_prompt": system_prompt,
        "system_media": stored_media,
        "params": fields["params"],
        "external_key": fields["external_key"],
        "seeded_sha256": fields["seeded_sha256"],
        "prompt_mode": fields["prompt_mode"],
        "composition": fields["composition"],
        "tags": fields["tags"],
        "prompt_sha256": compute_prompt_sha256(system_prompt),
        "created_at": now,
        "updated_at": now,
    })


def _prepare_update_preset(preset_id: str, fields: dict[str, Any]) -> dict[str, Any]:
    updates = _updatable(fields, _UPDATABLE_PRESET_FIELDS)
    has_media_update = "system_media" in updates
    norm_media = normalize_system_media(updates.pop("system_media")) if has_media_update else None
    if norm_media:
        for item in norm_media:
            src = item.get("source")
            if isinstance(src, dict) and src.get("type") == "base64" and src.get("data"):
                try:
                    base64.b64decode(src["data"])
                except Exception:
                    raise ValueError("system_media block carries invalid base64 data")
    updates = _validate_preset_fields(updates)
    if "params" in updates:
        updates["params"] = json_codec.dumps(updates["params"])
    if "composition" in updates:
        comp_val = updates["composition"]
        updates["composition"] = json_codec.dumps(comp_val) if comp_val else None
    if "tags" in updates:
        tags_val = updates["tags"]
        updates["tags"] = json_codec.dumps(tags_val) if tags_val else None
    return {
        "preset_id": preset_id,
        "updates": updates,
        "has_media_update": has_media_update,
        "norm_media": norm_media,
    }


def _update_preset_conn(conn, prep: dict[str, Any], now: str) -> dict | None:
    preset_id = prep["preset_id"]
    updates = prep["updates"]
    has_media_update = prep["has_media_update"]
    norm_media = prep["norm_media"]
    row = conn.execute(
        f"SELECT {_PRESET_COLS} FROM presets WHERE id = ?", (preset_id,)
    ).fetchone()
    if row is None:
        return None
    if "name" in updates and _preset_name_taken(conn, updates["name"], exclude_id=preset_id):
        raise PresetNameTaken(f"Preset name already exists: {updates['name']}")
    if (
        "external_key" in updates
        and updates["external_key"] is not None
        and _preset_external_key_taken(conn, updates["external_key"], exclude_id=preset_id)
    ):
        raise PresetExternalKeyTaken(
            f"Preset external_key already exists: {updates['external_key']}"
        )
    if updates:
        set_clause = ", ".join(f"{k}=?" for k in updates)
        values = list(updates.values()) + [now, preset_id]
        conn.execute(f"UPDATE presets SET {set_clause}, updated_at=? WHERE id=?", values)
    else:
        conn.execute("UPDATE presets SET updated_at=? WHERE id=?", (now, preset_id))
    if has_media_update:
        stored_media = _write_system_media(conn, "preset", preset_id, norm_media or [], now)
    else:
        stored_media = _read_system_media(conn, "preset", preset_id)
    existing = dict(zip(_PRESET_NAMES, row))
    existing.update(**updates, updated_at=now)
    out = _preset_row_to_dict([existing[k] for k in _PRESET_NAMES])
    out["system_media"] = stored_media
    return _attach_preset_derived(out)


async def create_preset(
    db: Store,
    *,
    name: str,
    description: str | None = None,
    system_prompt: str | None = None,
    system_media: list[dict] | None = None,
    params: dict | None = None,
    external_key: str | None = None,
    seeded_sha256: str | None = None,
    prompt_mode: str = "replace",
    composition: list[str] | None = None,
    tags: list[str] | None = None,
) -> dict:
    """Create a preset. Raises PresetNameTaken or PresetExternalKeyTaken on conflict."""
    prep = _prepare_create_preset(
        name=name,
        description=description,
        system_prompt=system_prompt,
        system_media=system_media,
        params=params,
        external_key=external_key,
        seeded_sha256=seeded_sha256,
        prompt_mode=prompt_mode,
        composition=composition,
        tags=tags,
    )
    now = _now_iso()
    return await db.run(lambda conn: _create_preset_conn(conn, prep, now))


async def update_preset(db: Store, preset_id: str, **fields) -> dict | None:
    """Update preset fields. Returns the updated preset, or None if not found.

    Omitting ``system_media`` preserves existing preset media; passing ``[]`` or
    ``None`` clears it. Raises ValueError on no/invalid fields, PresetNameTaken
    or PresetExternalKeyTaken on collision.
    """
    prep = _prepare_update_preset(preset_id, fields)
    now = _now_iso()
    return await db.run(lambda conn: _update_preset_conn(conn, prep, now))


async def apply_preset_sync_batch(db: Store, ops: list[dict[str, Any]]) -> list[dict]:
    """Execute a batch of preset create/update operations atomically in one SQLite transaction.

    Pre-validates every op (including base64 media payloads) before opening the
    transaction. If any create/update fails or an update target was deleted
    concurrently (raises ``LookupError``), the entire batch rolls back.
    """
    prepared: list[tuple[str, dict[str, Any]]] = []
    for item in ops:
        kind = item["op"]
        if kind == "create":
            prepared.append(("create", _prepare_create_preset(**item["kwargs"])))
        elif kind == "update":
            prepared.append(("update", _prepare_update_preset(item["preset_id"], item["kwargs"])))
        else:
            raise ValueError(f"Unknown preset sync batch op: {kind!r}")

    now = _now_iso()

    def _run_batch(conn):
        results: list[dict] = []
        for kind, prep in prepared:
            if kind == "create":
                results.append(_create_preset_conn(conn, prep, now))
            else:
                updated = _update_preset_conn(conn, prep, now)
                if updated is None:
                    raise LookupError(
                        f"Preset '{prep['preset_id']}' was deleted concurrently during sync"
                    )
                results.append(updated)
        return results

    return await db.run(_run_batch)


async def delete_preset(db: Store, preset_id: str) -> bool:
    """Delete a preset. Returns True if it existed."""
    def op(conn):
        exists = conn.execute(
            "SELECT 1 FROM presets WHERE id = ?", (preset_id,)
        ).fetchone() is not None
        if exists:
            conn.execute(
                "DELETE FROM system_media WHERE owner_kind = 'preset' AND owner_id = ?",
                (preset_id,),
            )
            conn.execute("DELETE FROM presets WHERE id = ?", (preset_id,))
        return exists
    return await db.run(op)


# ---------------------------------------------------------------------------
# Voice registry CRUD (model-agnostic, preserved across /v1/data/clear)
# ---------------------------------------------------------------------------

class VoiceNameTaken(ValueError):
    """Raised when registering a voice name that already exists with overwrite=False."""


_VOICE_NAMES = [
    "name",
    "sha256",
    "byte_size",
    "duration_s",
    "sample_rate",
    "ref_text",
    "acoustics_json",
    "owner_app",
    "created_at",
    "updated_at",
    "last_used_at",
]
_VOICE_COLS = ", ".join(_VOICE_NAMES)


def _voice_row_to_dict(row) -> dict:
    d = dict(zip(_VOICE_NAMES, row))
    raw_acoustics = d.pop("acoustics_json", "{}")
    try:
        parsed = json.loads(raw_acoustics) if raw_acoustics else {}
    except ValueError:
        parsed = {}
    d["acoustics"] = parsed if isinstance(parsed, dict) and parsed else None
    d["has_ref_text"] = bool(d.get("ref_text"))
    return d


async def list_voices(db: Store, *, owner_app: str | None = None) -> list[dict]:
    """List managed voices ordered case-insensitively by name."""
    def op(conn):
        if owner_app is not None:
            rows = conn.execute(
                f"SELECT {_VOICE_COLS} FROM voices WHERE owner_app = ? ORDER BY LOWER(name)",
                (owner_app,),
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT {_VOICE_COLS} FROM voices ORDER BY LOWER(name)"
            ).fetchall()
        return [_voice_row_to_dict(r) for r in rows]
    return await db.run(op, readonly=True)


async def get_voice(db: Store, name: str) -> dict | None:
    """Fetch one managed voice by case-insensitive name, or None."""
    def op(conn):
        row = conn.execute(
            f"SELECT {_VOICE_COLS} FROM voices WHERE name = ?",
            (name,),
        ).fetchone()
        return _voice_row_to_dict(row) if row is not None else None
    return await db.run(op, readonly=True)


async def upsert_voice(
    db: Store,
    *,
    name: str,
    sha256: str,
    byte_size: int,
    duration_s: float,
    sample_rate: int,
    ref_text: str | None,
    acoustics: dict | None,
    owner_app: str = "user",
    overwrite: bool = True,
) -> dict:
    """Insert or replace a managed voice row.

    Returns ``{"voice", "existed", "previous_sha256", "previous_sha256_refs"}``.
    Raises ``VoiceNameTaken`` when a voice with the same case-insensitive name
    already exists and ``overwrite`` is False.
    """
    now = _now_iso()
    acoustics_str = json_codec.dumps(acoustics) if acoustics else "{}"

    def op(conn):
        existing = conn.execute(
            "SELECT name, sha256, created_at, last_used_at FROM voices WHERE name = ?",
            (name,),
        ).fetchone()
        existed = existing is not None
        if existed and not overwrite:
            raise VoiceNameTaken(
                f"Voice {name!r} already exists (set overwrite=true to replace)"
            )
        prev_sha = str(existing[1]) if existed else None
        created_at = str(existing[2]) if existed else now
        last_used_at = existing[3] if existed else None

        if existed:
            conn.execute(
                "UPDATE voices SET name=?, sha256=?, byte_size=?, duration_s=?, "
                "sample_rate=?, ref_text=?, acoustics_json=?, owner_app=?, "
                "updated_at=? WHERE name = ?",
                (
                    name,
                    sha256,
                    int(byte_size),
                    float(duration_s),
                    int(sample_rate),
                    ref_text,
                    acoustics_str,
                    owner_app,
                    now,
                    existing[0],
                ),
            )
        else:
            conn.execute(
                "INSERT INTO voices "
                "(name, sha256, byte_size, duration_s, sample_rate, ref_text, "
                "acoustics_json, owner_app, created_at, updated_at, last_used_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    name,
                    sha256,
                    int(byte_size),
                    float(duration_s),
                    int(sample_rate),
                    ref_text,
                    acoustics_str,
                    owner_app,
                    created_at,
                    now,
                    last_used_at,
                ),
            )

        prev_refs = 0
        if prev_sha is not None:
            prev_refs = int(
                conn.execute(
                    "SELECT COUNT(*) FROM voices WHERE sha256 = ?", (prev_sha,)
                ).fetchone()[0]
            )
        row = conn.execute(
            f"SELECT {_VOICE_COLS} FROM voices WHERE name = ?",
            (name,),
        ).fetchone()
        return {
            "voice": _voice_row_to_dict(row),
            "existed": existed,
            "previous_sha256": prev_sha,
            "previous_sha256_refs": prev_refs,
        }

    return await db.run(op)


async def delete_voice(db: Store, name: str) -> dict | None:
    """Delete a managed voice by case-insensitive name.

    Returns ``None`` if not found, else ``{"voice", "remaining_sha256_refs"}``.
    """
    def op(conn):
        row = conn.execute(
            f"SELECT {_VOICE_COLS} FROM voices WHERE name = ?",
            (name,),
        ).fetchone()
        if row is None:
            return None
        voice = _voice_row_to_dict(row)
        conn.execute("DELETE FROM voices WHERE name = ?", (voice["name"],))
        remaining = int(
            conn.execute(
                "SELECT COUNT(*) FROM voices WHERE sha256 = ?",
                (voice["sha256"],),
            ).fetchone()[0]
        )
        return {"voice": voice, "remaining_sha256_refs": remaining}

    return await db.run(op)


async def touch_voice_last_used(
    db: Store, name: str, timestamp: str | None = None
) -> bool:
    """Record ``last_used_at`` for a managed voice. Returns True if matched."""
    ts = timestamp or _now_iso()

    def op(conn):
        cur = conn.execute(
            "UPDATE voices SET last_used_at = ? WHERE name = ?",
            (ts, name),
        )
        return cur.rowcount > 0

    return await db.run(op)


async def referenced_voice_sha256s(db: Store) -> set[str]:
    """Return every content SHA-256 currently referenced by the ``voices`` table."""
    def op(conn):
        rows = conn.execute("SELECT DISTINCT sha256 FROM voices").fetchall()
        return {str(r[0]) for r in rows if r[0]}

    return await db.run(op, readonly=True)


async def get_storage_table_counts(db: Store) -> dict[str, int]:
    """Return exact row counts for all tables in the SQLite store."""
    tables = (
        "conversations",
        "messages",
        "media_blobs",
        "message_stats",
        "presets",
        "system_media",
        "voices",
    )

    def op(conn):
        return {
            table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in tables
        }

    return await db.run(op, readonly=True)


