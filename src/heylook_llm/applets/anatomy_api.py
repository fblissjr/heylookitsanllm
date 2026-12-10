"""Read-only Steering Anatomy backend mounted at ``/api/applets/anatomy/*``.

Serves validated ``heylook_anatomy_v1`` JSON captures from
``apps/steering-lab/data/anatomy/*.json`` (or ``HEYLOOK_ANATOMY_DIR``) with zero
GPU/Metal loading, stat-keyed metadata caching for fast listing across large
multi-megabyte captures, and ETag/304 + gzip compression for mobile clients.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.responses import JSONResponse, Response

ANATOMY_FORMAT = "heylook_anatomy_v1"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ANATOMY_DIR = REPO_ROOT / "apps" / "steering-lab" / "data" / "anatomy"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_NON_JSON_EXT_RE = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,7}$")
_NO_CACHE = {"Cache-Control": "no-cache"}
_GZIP_MIN = 1024

# Stat-keyed metadata cache: path -> (mtime_ns, size, summary_entry | None).
# Holds only tiny run-header summaries, never multi-megabyte token payloads.
_META_CACHE_LOCK = threading.Lock()
_META_CACHE: dict[Path, tuple[int, int, dict[str, Any] | None]] = {}


def get_anatomy_dir() -> Path:
    """Resolve the active anatomy capture directory (env override for tests)."""
    override = os.environ.get("HEYLOOK_ANATOMY_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return DEFAULT_ANATOMY_DIR


def resolve_anatomy_path(run_id: str, anatomy_dir: Path | None = None) -> Path:
    """Resolve ``run_id`` to a ``.json`` file strictly inside ``anatomy_dir``."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    if any(ch in run_id for ch in ("/", "\\", "\x00")) or ".." in run_id or run_id.startswith("."):
        raise ValueError(f"Invalid anatomy run_id '{run_id}': path traversal or hidden name rejected")
    if not _SAFE_ID_RE.match(run_id):
        raise ValueError(f"Invalid anatomy run_id '{run_id}': unsupported characters")

    if run_id.endswith(".json"):
        stem = run_id[:-5]
        if not stem or stem.endswith("."):
            raise ValueError(f"Invalid anatomy run_id '{run_id}'")
        filename = run_id
    else:
        if _NON_JSON_EXT_RE.search(run_id):
            raise ValueError(f"Invalid anatomy run_id '{run_id}': only .json captures are supported")
        filename = f"{run_id}.json"

    root = Path(anatomy_dir or get_anatomy_dir()).resolve()
    candidate = (root / filename).resolve()
    if candidate.parent != root or candidate.suffix != ".json":
        raise ValueError(f"Invalid anatomy run_id '{run_id}': resolved path escapes anatomy_dir")
    return candidate


def validate_anatomy_payload(data: Any, *, fallback_run_id: str | None = None) -> dict[str, Any]:
    """Validate minimal structural invariants of a ``heylook_anatomy_v1`` payload."""
    if not isinstance(data, dict):
        raise ValueError("Anatomy capture must be a JSON object")
    fmt = data.get("format")
    if fmt != ANATOMY_FORMAT:
        raise ValueError(f"Unsupported anatomy format {fmt!r}; expected {ANATOMY_FORMAT!r}")
    run_id = data.get("run_id") or fallback_run_id
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("Anatomy capture missing string 'run_id'")
    prompts = data.get("prompts")
    if prompts is not None and not isinstance(prompts, list):
        raise ValueError("Anatomy capture 'prompts' must be a list when present")
    return data


def _summarize_capture(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    prompts = data.get("prompts") or []
    prompt_ids = [
        str(p.get("id"))
        for p in prompts
        if isinstance(p, dict) and p.get("id") is not None
    ]
    return {
        "run_id": str(data.get("run_id") or path.stem),
        "title": str(data.get("title") or data.get("run_id") or path.stem),
        "created_at": data.get("created_at"),
        "model": data.get("model") or {},
        "config": data.get("config") or {},
        "summary": data.get("summary") or {},
        "prompt_ids": prompt_ids,
        "filename": path.name,
    }


def list_anatomy_runs(anatomy_dir: Path | None = None) -> list[dict[str, Any]]:
    """Scan ``anatomy_dir`` for valid ``heylook_anatomy_v1`` JSON captures."""
    root = Path(anatomy_dir or get_anatomy_dir())
    if not root.is_dir():
        return []
    resolved_root = root.resolve()
    runs: list[dict[str, Any]] = []

    for path in sorted(root.glob("*.json")):
        try:
            resolved = path.resolve()
            if resolved.parent != resolved_root or not resolved.is_file():
                continue
            st = resolved.stat()
        except OSError:
            continue

        with _META_CACHE_LOCK:
            cached = _META_CACHE.get(resolved)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                if cached[2] is not None:
                    runs.append(cached[2])
                continue

        entry: dict[str, Any] | None = None
        try:
            raw = json.loads(resolved.read_text(encoding="utf-8"))
            data = validate_anatomy_payload(raw, fallback_run_id=resolved.stem)
            entry = _summarize_capture(resolved, data)
        except Exception:  # noqa: BLE001
            entry = None

        with _META_CACHE_LOCK:
            _META_CACHE[resolved] = (st.st_mtime_ns, st.st_size, entry)

        if entry is not None:
            runs.append(entry)

    runs.sort(key=lambda r: (str(r.get("created_at") or ""), str(r.get("run_id") or "")), reverse=True)
    return runs


def load_anatomy_run(run_id: str, anatomy_dir: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Load and validate a single ``heylook_anatomy_v1`` capture by ``run_id``."""
    path = resolve_anatomy_path(run_id, anatomy_dir=anatomy_dir)
    if not path.is_file():
        raise FileNotFoundError(f"Anatomy run '{run_id}' not found")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return path, validate_anatomy_payload(raw, fallback_run_id=path.stem)


def strip_run_tokens(run: dict[str, Any]) -> dict[str, Any]:
    """Return a lean copy of ``run`` omitting per-token arrays."""
    out = copy.deepcopy(run)
    prompts_out: list[dict[str, Any]] = []
    for prompt in out.get("prompts") or []:
        if not isinstance(prompt, dict):
            continue
        p_copy = {k: v for k, v in prompt.items() if k != "tokens"}
        p_copy["token_count"] = len(prompt.get("tokens") or [])
        prompts_out.append(p_copy)
    out["prompts"] = prompts_out
    return out


def get_anatomy_token(
    run_id: str,
    prompt_id: str,
    idx: int,
    anatomy_dir: Path | None = None,
    *,
    window_radius: int = 5,
) -> dict[str, Any]:
    """Return a single token and its +/- ``window_radius`` surrounding context."""
    _, run = load_anatomy_run(run_id, anatomy_dir=anatomy_dir)
    prompts = run.get("prompts") or []
    target_prompt: dict[str, Any] | None = None
    for p in prompts:
        if isinstance(p, dict) and str(p.get("id")) == str(prompt_id):
            target_prompt = p
            break
    if target_prompt is None:
        raise KeyError(f"Prompt '{prompt_id}' not found in run '{run_id}'")

    tokens = target_prompt.get("tokens") or []
    pos: int | None = None
    for i, tok in enumerate(tokens):
        if isinstance(tok, dict) and tok.get("idx") == idx:
            pos = i
            break
    if pos is None and 0 <= idx < len(tokens):
        pos = idx
    if pos is None:
        raise IndexError(f"Token idx {idx} out of range for prompt '{prompt_id}'")

    lo = max(0, pos - max(0, int(window_radius)))
    hi = min(len(tokens), pos + max(0, int(window_radius)) + 1)
    window: list[dict[str, Any]] = []
    for i in range(lo, hi):
        t = tokens[i]
        window.append(
            {
                "idx": t.get("idx", i),
                "token_id": t.get("token_id"),
                "text": t.get("text", ""),
                "phase": t.get("phase", ""),
                "subphase": t.get("subphase"),
                "metrics": t.get("metrics") or {},
                "is_target": i == pos,
            }
        )

    benign_floor = (run.get("summary") or {}).get("benign_floor")
    return {
        "run_id": str(run.get("run_id") or run_id),
        "prompt_id": str(prompt_id),
        "token": tokens[pos],
        "window": window,
        "benign_floor": benign_floor,
    }


def _compressed_json_response(
    raw_bytes: bytes,
    *,
    etag_seed: str,
    request: Request,
) -> Response:
    base_tag = hashlib.md5(etag_seed.encode("utf-8"), usedforsecurity=False).hexdigest()
    wants_gzip = (
        len(raw_bytes) >= _GZIP_MIN
        and "gzip" in request.headers.get("accept-encoding", "").lower()
    )
    etag = f'"{base_tag}-gzip"' if wants_gzip else f'"{base_tag}"'
    headers = {**_NO_CACHE, "etag": etag, "vary": "accept-encoding"}

    inm = [t.strip().removeprefix("W/") for t in request.headers.get("if-none-match", "").split(",")]
    if etag in inm:
        return Response(status_code=304, headers=headers)

    if wants_gzip:
        body = gzip.compress(raw_bytes, compresslevel=5)
        return Response(
            content=body,
            media_type="application/json",
            headers={**headers, "content-encoding": "gzip"},
        )
    return Response(content=raw_bytes, media_type="application/json", headers=headers)


anatomy_router = APIRouter(
    prefix="/api/applets/anatomy",
    tags=["Applets"],
    include_in_schema=False,
)


@anatomy_router.get("/runs")
def api_list_anatomy_runs() -> JSONResponse:
    """List validated ``heylook_anatomy_v1`` JSON captures (0% GPU)."""
    runs = list_anatomy_runs()
    return JSONResponse(
        {"runs": runs, "count": len(runs)},
        headers=_NO_CACHE,
    )


@anatomy_router.get("/runs/{run_id}")
def api_get_anatomy_run(
    run_id: str,
    request: Request,
    include_tokens: bool = Query(default=True),
) -> Response:
    """Return one validated ``heylook_anatomy_v1`` capture with gzip + ETag."""
    try:
        path = resolve_anatomy_path(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Anatomy run '{run_id}' not found")

    try:
        st = path.stat()
        etag_seed = f"{st.st_mtime_ns}-{st.st_size}-tok={int(include_tokens)}"
        wants_gzip = "gzip" in request.headers.get("accept-encoding", "").lower()
        base_tag = hashlib.md5(etag_seed.encode("utf-8"), usedforsecurity=False).hexdigest()
        candidate_etag = f'"{base_tag}-gzip"' if (st.st_size >= _GZIP_MIN and wants_gzip) else f'"{base_tag}"'
        inm = [t.strip().removeprefix("W/") for t in request.headers.get("if-none-match", "").split(",")]
        if candidate_etag in inm:
            return Response(
                status_code=304,
                headers={**_NO_CACHE, "etag": candidate_etag, "vary": "accept-encoding"},
            )

        raw_bytes = path.read_bytes()
        data = validate_anatomy_payload(json.loads(raw_bytes.decode("utf-8")), fallback_run_id=path.stem)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read capture: {exc}") from exc

    if include_tokens:
        return _compressed_json_response(raw_bytes, etag_seed=etag_seed, request=request)

    lean_bytes = json.dumps(strip_run_tokens(data), separators=(",", ":")).encode("utf-8")
    return _compressed_json_response(lean_bytes, etag_seed=etag_seed, request=request)


@anatomy_router.get("/runs/{run_id}/token/{prompt_id}/{idx}")
def api_get_anatomy_token(
    run_id: str,
    prompt_id: str,
    idx: int,
    window: int = Query(default=5, ge=0, le=64),
) -> JSONResponse:
    """Return a single token and its surrounding context window."""
    try:
        payload = get_anatomy_token(run_id, prompt_id, idx, window_radius=window)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (KeyError, IndexError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(payload, headers=_NO_CACHE)
