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
    from heylook_llm import paths
    return paths.preset_snapshot_dir()


def prompt_sha256(system_prompt: str) -> str:
    """Deterministic SHA-256 hex digest of a preset's system prompt (CRLF-normalized)."""
    normalized = (system_prompt or "").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


_TOKENIZER_IDENTITY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
)


def compute_checkpoint_identity(
    model_path: str | Path | None,
    *,
    template_body: str | None = None,
    adapter_path: str | Path | None = None,
) -> dict[str, Optional[str]]:
    """Compute fail-closed checkpoint identity hashes without importing MLX/Metal.

    Returns ``{config_sha256, tokenizer_sha256, template_sha256, adapter_sha256}``.
    """
    config_sha: Optional[str] = None
    tokenizer_sha: Optional[str] = None
    template_sha: Optional[str] = (
        hashlib.sha256(template_body.encode("utf-8")).hexdigest()
        if template_body
        else None
    )
    adapter_sha: Optional[str] = None

    if model_path:
        model_dir = Path(str(model_path)).expanduser()
        if model_dir.is_dir():
            cfg_file = model_dir / "config.json"
            if cfg_file.is_file():
                try:
                    raw = cfg_file.read_bytes()
                    try:
                        canonical = json.dumps(
                            json.loads(raw.decode("utf-8")),
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    except (ValueError, UnicodeDecodeError):
                        canonical = raw
                    config_sha = hashlib.sha256(canonical).hexdigest()
                except OSError:
                    config_sha = None

            tok_hasher = hashlib.sha256()
            tok_found = False
            for fname in _TOKENIZER_IDENTITY_FILES:
                fpath = model_dir / fname
                if fpath.is_file():
                    try:
                        raw = fpath.read_bytes()
                    except OSError:
                        continue
                    tok_hasher.update(f"{fname}:{len(raw)}:\n".encode("utf-8"))
                    tok_hasher.update(raw)
                    tok_found = True
            if tok_found:
                tokenizer_sha = tok_hasher.hexdigest()

    if adapter_path:
        ap = Path(str(adapter_path)).expanduser()
        if ap.is_file():
            try:
                adapter_sha = hashlib.sha256(ap.read_bytes()).hexdigest()
            except OSError:
                adapter_sha = None
        elif ap.is_dir():
            ah = hashlib.sha256()
            found = False
            acfg = ap / "adapter_config.json"
            if acfg.is_file():
                try:
                    raw = acfg.read_bytes()
                    ah.update(f"adapter_config.json:{len(raw)}:\n".encode("utf-8"))
                    ah.update(raw)
                    found = True
                except OSError:
                    pass
            for child in sorted(ap.iterdir()):
                if child.is_file() and child.name != "adapter_config.json":
                    try:
                        st = child.stat()
                    except OSError:
                        continue
                    ah.update(f"{child.name}:{st.st_size}\n".encode("utf-8"))
                    found = True
            if found:
                adapter_sha = ah.hexdigest()

    return {
        "config_sha256": config_sha,
        "tokenizer_sha256": tokenizer_sha,
        "template_sha256": template_sha,
        "adapter_sha256": adapter_sha,
    }


def _slug(value: str, *, max_len: int = 40) -> str:
    clean = _SAFE_RE.sub("_", value.strip()).strip("._-") or "x"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"{clean[:max_len]}_{digest}"


def snapshot_path_for(preset_id: str, model_id: str) -> Path:
    """Deterministic ``.safetensors`` path for ``(preset_id, model_id)``."""
    return preset_snapshot_dir() / f"{_slug(preset_id)}__{_slug(model_id)}.safetensors"


def model_snapshot_dir(model_id: str, *, root: Optional[Path] = None) -> Path:
    """Managed directory for model-level HTTP prefix snapshots (keeps weight dirs read-only)."""
    base = root if root is not None else preset_snapshot_dir()
    return base / "models" / _slug(model_id)


def resolve_model_prefix_snapshot_path(
    model_id: str,
    raw_path: str | Path,
    model_folder: str | Path | None = None,
    *,
    root: Optional[Path] = None,
) -> Path:
    """Resolve a model's ``prefix_snapshot_path``.

    Absolute paths are returned as-is (after ``~`` expansion). Relative paths
    check the managed ``data/prefix_snapshots/models/<slug>/`` directory first,
    then ``model_folder`` for legacy files colocated beside weights, and
    otherwise return the canonical managed path so missing-file errors name it.
    """
    candidate = Path(str(raw_path)).expanduser()
    if candidate.is_absolute():
        return candidate
    managed = model_snapshot_dir(model_id, root=root) / candidate
    if managed.is_file():
        return managed
    if model_folder is not None:
        folder_candidate = Path(str(model_folder)).expanduser() / candidate
        if folder_candidate.is_file():
            return folder_candidate
    return managed


def delete_model_snapshots(
    model_id: str,
    *,
    filename: Optional[str] = None,
    root: Optional[Path] = None,
) -> int:
    """Delete managed model-level prefix snapshot file(s) for ``model_id``.

    When ``filename`` is given, deletes only that file inside the model's
    managed directory; otherwise deletes all ``*.safetensors`` there. Removes
    the directory if it becomes empty. Never creates the directory.
    """
    snap_dir = model_snapshot_dir(model_id, root=root)
    if not snap_dir.is_dir():
        return 0
    targets = (
        [snap_dir / Path(filename).name]
        if filename is not None
        else list(snap_dir.glob("*.safetensors"))
    )
    removed = 0
    for path in targets:
        try:
            if path.is_file() or path.is_symlink():
                path.unlink()
                removed += 1
        except OSError:
            pass
    try:
        snap_dir.rmdir()
    except OSError:
        pass
    return removed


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
        "config_sha256": manifest.get("config_sha256"),
        "tokenizer_sha256": manifest.get("tokenizer_sha256"),
        "adapter_sha256": manifest.get("adapter_sha256"),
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
        if path.name.startswith("."):
            continue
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
    """Delete managed snapshot files belonging to ``preset_id`` (optionally one model).

    Removes both valid snapshots whose manifest matches ``preset_id`` (and optional
    ``model_id``) and corrupt/truncated ``.safetensors`` files whose filename matches
    the deterministic slug prefix for ``preset_id`` (or exact ``(preset_id, model_id)``
    slug when ``model_id`` is specified).
    """
    root = preset_snapshot_dir()
    if not root.is_dir():
        return 0
    preset_prefix = f"{_slug(preset_id)}__"
    exact_name = (
        f"{_slug(preset_id)}__{_slug(model_id)}.safetensors"
        if model_id is not None
        else None
    )
    removed = 0
    for path in list(root.glob("*.safetensors")):
        info = inspect_preset_snapshot(path)
        if info is not None:
            if info["preset_id"] != preset_id:
                continue
            if model_id is not None and info["model_id"] != model_id:
                continue
        else:
            if exact_name is not None:
                if path.name != exact_name:
                    continue
            elif not path.name.startswith(preset_prefix):
                continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed
