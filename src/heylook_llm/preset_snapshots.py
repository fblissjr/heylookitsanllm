"""Managed disk storage for preset-scoped MLX prefix snapshots.

Stores ``heylook_prefix_snapshot_v1`` ``.safetensors`` files under a single
managed directory (``data/prefix_snapshots/`` by default, overridable via
``HEYLOOK_PRESET_SNAPSHOT_DIR``) keyed by ``(preset_id, model_id)``.

Listing reads ONLY the safetensors JSON header (via stdlib ``struct`` + ``json``)
so ``GET /v1/presets/snapshots`` never loads tensor weights or requires Metal.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import struct
from typing import Any, Optional

# Kept in sync with providers/common/prefix_cache.PREFIX_SNAPSHOT_FORMAT without
# importing mlx.core so preset snapshot listing works in Metal-free processes.
PREFIX_SNAPSHOT_FORMAT = "heylook_prefix_snapshot_v1"

_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_MAX_HEADER_BYTES = 16 * 1024 * 1024  # 16 MiB defensive cap


def preset_snapshot_dir() -> Path:
    """Return the managed directory where preset prefix snapshots live."""
    raw = os.environ.get("HEYLOOK_PRESET_SNAPSHOT_DIR")
    return Path(raw).expanduser() if raw else Path("data/prefix_snapshots")


def prompt_sha256(system_prompt: str) -> str:
    """Deterministic SHA-256 hex digest of a preset's system prompt (CRLF-normalized)."""
    normalized = (system_prompt or "").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _slug(value: str, *, max_len: int = 40) -> str:
    clean = _SAFE_RE.sub("_", value.strip()).strip("._-") or "x"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"{clean[:max_len]}_{digest}"


def snapshot_path_for(preset_id: str, model_id: str) -> Path:
    """Deterministic ``.safetensors`` path for ``(preset_id, model_id)``."""
    return preset_snapshot_dir() / f"{_slug(preset_id)}__{_slug(model_id)}.safetensors"


def read_safetensors_header_metadata(path: Path) -> Optional[dict[str, str]]:
    """Read ``__metadata__`` from a safetensors header without touching tensor bytes."""
    try:
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > _MAX_HEADER_BYTES:
                return None
            header = json.loads(f.read(header_len).decode("utf-8"))
        meta = header.get("__metadata__")
        return meta if isinstance(meta, dict) else None
    except (OSError, ValueError, struct.error, UnicodeDecodeError):
        return None


def inspect_snapshot_file(path: Path) -> Optional[dict[str, Any]]:
    """Return lightweight header metadata for any ``heylook_prefix_snapshot_v1`` file.

    Reads only the safetensors JSON header (zero tensor loading, Metal-free).
    """
    if not path.is_file():
        return None
    meta = read_safetensors_header_metadata(path)
    if not meta or meta.get("format") != PREFIX_SNAPSHOT_FORMAT:
        return None
    raw_manifest = meta.get("manifest")
    if not raw_manifest:
        return None
    try:
        manifest = json.loads(raw_manifest)
    except ValueError:
        return None
    tokens = manifest.get("token_ids")
    layers = manifest.get("layers")
    info: dict[str, Any] = {
        "preset_id": manifest.get("preset_id"),
        "model_id": manifest.get("model_id"),
        "model_type": manifest.get("model_type"),
        "filename": path.name,
        "tokens": len(tokens) if isinstance(tokens, list) else 0,
        "layers": len(layers) if isinstance(layers, list) else 0,
        "file_bytes": int(path.stat().st_size),
        "prompt_sha256": manifest.get("prompt_sha256"),
        "template_sha256": manifest.get("template_sha256"),
        "backend": manifest.get("snapshot_backend", "cow_prefix"),
        "cartridge": bool(manifest.get("cartridge", False)),
    }
    for key in ("source_tokens", "compression_ratio", "init_val_kl", "best_val_kl"):
        if key in manifest:
            info[key] = manifest[key]
    return info


def inspect_preset_snapshot(path: Path) -> Optional[dict[str, Any]]:
    """Return lightweight metadata for one managed preset snapshot file, or None."""
    info = inspect_snapshot_file(path)
    if info is None:
        return None
    preset_id = info.get("preset_id")
    model_id = info.get("model_id")
    if not isinstance(preset_id, str) or not isinstance(model_id, str):
        return None
    out: dict[str, Any] = {
        "preset_id": preset_id,
        "model_id": model_id,
        "filename": info["filename"],
        "tokens": info["tokens"],
        "layers": info["layers"],
        "file_bytes": info["file_bytes"],
        "prompt_sha256": info["prompt_sha256"],
        "backend": info["backend"],
    }
    if info.get("cartridge"):
        out["cartridge"] = True
        for key in ("source_tokens", "compression_ratio"):
            if key in info:
                out[key] = info[key]
    return out


def list_preset_snapshots(preset_id: Optional[str] = None) -> list[dict[str, Any]]:
    """List valid managed preset snapshots (optionally filtered by ``preset_id``)."""
    root = preset_snapshot_dir()
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.safetensors")):
        info = inspect_preset_snapshot(path)
        if info is None:
            continue
        if preset_id is not None and info["preset_id"] != preset_id:
            continue
        out.append(info)
    return out


def delete_preset_snapshots(
    preset_id: str, *, model_id: Optional[str] = None
) -> int:
    """Delete managed snapshot files belonging to ``preset_id`` (optionally one model)."""
    root = preset_snapshot_dir()
    if not root.is_dir():
        return 0
    removed = 0
    for path in list(root.glob("*.safetensors")):
        info = inspect_preset_snapshot(path)
        if info is None or info["preset_id"] != preset_id:
            continue
        if model_id is not None and info["model_id"] != model_id:
            continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed
