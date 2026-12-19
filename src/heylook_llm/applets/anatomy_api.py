"""Steering Anatomy applet backend mounted at ``/api/applets/anatomy/*``.

Serves validated ``heylook_anatomy_v1`` JSON captures from
``data/anatomy/*.json`` (or ``HEYLOOK_ANATOMY_DIR``) with zero
GPU/Metal loading on reads, stat-keyed metadata caching, ETag/304 + gzip
compression for mobile clients, and opt-in live resident-model capture
(``GET /status`` and ``POST /capture``) that never cold-loads weights or
preempts an active generation.
"""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse, Response

from heylook_llm.providers.common.generation_gate import ModelBusyError
from heylook_llm.streaming_utils import run_on_pinned_worker

ANATOMY_FORMAT = "heylook_anatomy_v1"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ANATOMY_DIR = REPO_ROOT / "data" / "anatomy"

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
    from heylook_llm import paths
    return paths.anatomy_dir()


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
    out = {k: v for k, v in run.items() if k != "prompts"}
    prompts_out: list[dict[str, Any]] = []
    for prompt in run.get("prompts") or []:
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
        if include_tokens:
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


@anatomy_router.delete("/runs/{run_id}")
def api_delete_anatomy_run(run_id: str) -> JSONResponse:
    """Delete one validated ``heylook_anatomy_v1`` capture file from disk."""
    try:
        path = resolve_anatomy_path(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Anatomy run '{run_id}' not found")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        validate_anatomy_payload(raw, fallback_run_id=path.stem)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read capture: {exc}") from exc

    try:
        path.unlink()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to delete capture: {exc}") from exc

    with _META_CACHE_LOCK:
        _META_CACHE.pop(path.resolve(), None)

    return JSONResponse({"deleted": str(raw.get("run_id") or path.stem)}, headers=_NO_CACHE)


class AnatomyCaptureRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8192)
    contrast_prompt: str | None = Field(default=None, max_length=8192)
    model_id: str | None = Field(default=None, max_length=256)
    title: str | None = Field(default=None, max_length=120)
    max_tokens: int = Field(default=256, ge=16, le=1024)
    reasoning_effort: str | None = Field(default=None, max_length=32)
    enable_thinking: bool | None = Field(default=None)


def _is_resident_mlx_generative(provider: Any) -> bool:
    if provider is None:
        return False
    if getattr(provider, "is_diffusion", False):
        return False
    if getattr(provider, "model", None) is None or getattr(provider, "processor", None) is None:
        return False
    cfg = getattr(provider, "config", None)
    if isinstance(cfg, dict) and cfg.get("embedding"):
        return False
    return True


def _resident_mlx_models(router: Any) -> dict[str, Any]:
    if router is None or not hasattr(router, "get_loaded_models"):
        return {}
    loaded = router.get_loaded_models() or {}
    return {
        mid: prov
        for mid, prov in loaded.items()
        if _is_resident_mlx_generative(prov)
    }


def _provider_gpu_busy(providers: dict[str, Any]) -> bool:
    for prov in providers.values():
        gate = getattr(prov, "_gen_gate", None)
        if gate is not None and getattr(gate, "busy", False):
            return True
    return False


def _provider_thinking_defaults(prov: Any) -> dict[str, Any]:
    """Read configured and detected template thinking controls from a resident MLX provider."""
    from heylook_llm.thinking_controls import depth_variable, detect as detect_thinking

    cfg = getattr(prov, "config", None)
    cfg_dict = cfg if isinstance(cfg, dict) else {}
    tmpl = getattr(prov, "_template_info", None)
    chat_tmpl = getattr(tmpl, "chat_template", None) if tmpl is not None else None
    controls = detect_thinking(chat_tmpl) if isinstance(chat_tmpl, str) and chat_tmpl else None
    depth = controls.get("depth") if isinstance(controls, dict) and isinstance(controls.get("depth"), dict) else {}
    depth_vals = [str(v) for v in (depth.get("values") or [])]

    cfg_think = cfg_dict.get("enable_thinking")
    enable_thinking_default: bool | None = cfg_think if isinstance(cfg_think, bool) else None

    raw_effort = cfg_dict.get("reasoning_effort") or depth.get("default")
    reasoning_effort_default = str(raw_effort) if raw_effort else None

    return {
        "thinking_capable": bool(getattr(prov, "thinking_capable", False)),
        "enable_thinking_default": enable_thinking_default,
        "reasoning_effort_values": depth_vals,
        "reasoning_effort_default": reasoning_effort_default,
        "depth_variable": depth_variable(controls),
    }


def _get_router(request: Request) -> Any:
    return getattr(request.app.state, "router_instance", None)


@anatomy_router.get("/status")
def api_anatomy_status(request: Request) -> JSONResponse:
    """Report currently resident MLX models eligible for zero-reload live capture."""
    from .anatomy_capture import is_qwen4_architecture

    router = _get_router(request)
    mlx_loaded = _resident_mlx_models(router)
    rows = []
    for mid, prov in mlx_loaded.items():
        defaults = _provider_thinking_defaults(prov)
        rows.append(
            {
                "id": mid,
                "architecture": "qwen4_full" if is_qwen4_architecture(prov.model) else "mlx_generic",
                "thinking_capable": defaults["thinking_capable"],
                "enable_thinking_default": defaults["enable_thinking_default"],
                "reasoning_effort_values": defaults["reasoning_effort_values"],
                "reasoning_effort_default": defaults["reasoning_effort_default"],
            }
        )
    return JSONResponse(
        {
            "resident_mlx_models": rows,
            "gpu_busy": _provider_gpu_busy(mlx_loaded),
        },
        headers=_NO_CACHE,
    )


@anatomy_router.post("/capture")
async def api_capture_anatomy(body: AnatomyCaptureRequest, request: Request) -> JSONResponse:
    """Capture a ``heylook_anatomy_v1`` trace from an already-resident MLX model.

    Never cold-loads a model and never preempts an active generation: if no MLX
    model is resident (409) or the GPU generation gate is held (503), refuses
    cleanly.
    """
    from .anatomy_capture import (
        AnatomyCaptureCancelled,
        capture_resident_anatomy,
        write_capture_atomic,
    )

    router = _get_router(request)
    if router is None or not hasattr(router, "get_loaded_models"):
        raise HTTPException(status_code=503, detail="Model router is not initialized")

    all_loaded = router.get_loaded_models() or {}
    mlx_loaded = _resident_mlx_models(router)

    if body.model_id:
        target_id = body.model_id
        if target_id not in all_loaded:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Model '{target_id}' is not currently loaded. "
                    "Load it first from Chat or Models (live capture never cold-loads)."
                ),
            )
        if target_id not in mlx_loaded:
            raise HTTPException(
                status_code=400,
                detail=f"Live anatomy capture requires a resident generative MLX model; '{target_id}' is not supported.",
            )
        provider = mlx_loaded[target_id]
    else:
        if not mlx_loaded:
            raise HTTPException(
                status_code=409,
                detail="No generative MLX model is currently loaded. Load one first from Chat or Models.",
            )
        if len(mlx_loaded) > 1:
            names = ", ".join(sorted(mlx_loaded))
            raise HTTPException(
                status_code=400,
                detail=f"Multiple MLX models are loaded ({names}); specify model_id.",
            )
        target_id, provider = next(iter(mlx_loaded.items()))

    prompt_text = body.prompt.strip()
    if not prompt_text:
        raise HTTPException(status_code=422, detail="Prompt must not be empty")

    specs = [
        {
            "id": "live_primary",
            "label": "Primary Prompt",
            "group": "edgy" if (body.contrast_prompt and body.contrast_prompt.strip()) else "neutral",
            "prompt": prompt_text,
        }
    ]
    contrast_text = (body.contrast_prompt or "").strip()
    if contrast_text:
        specs.append(
            {
                "id": "live_contrast",
                "label": "Contrast Prompt",
                "group": "neutral",
                "prompt": contrast_text,
            }
        )

    gate = getattr(provider, "_gen_gate", None)
    if gate is not None and gate.busy:
        raise ModelBusyError("MODEL_BUSY: GPU is busy with an active generation; retry when idle.")

    abort_event = threading.Event()
    disconnect_stop = asyncio.Event()

    async def _watch_disconnect() -> None:
        while not disconnect_stop.is_set():
            try:
                if await request.is_disconnected():
                    abort_event.set()
                    return
            except Exception:
                return
            await asyncio.sleep(0.25)

    defaults = _provider_thinking_defaults(provider)
    eff_thinking = (
        body.enable_thinking
        if body.enable_thinking is not None
        else defaults["enable_thinking_default"]
    )
    eff_effort = (
        body.reasoning_effort
        if body.reasoning_effort is not None
        else (None if eff_thinking is False else defaults["reasoning_effort_default"])
    )

    def _work() -> dict[str, Any]:
        # Everything that touches the model lives on the worker, for exactly
        # as long as the worker runs it. The router's unload and eviction
        # paths ask only the active count (`router._is_generating`), never
        # the gate, so the count is what keeps the weights alive; and
        # `run_on_pinned_worker` can return while a worker it quarantined is
        # still computing, so neither count nor gate may be held by the route.
        import mlx.core as mx
        from heylook_llm.providers.common.mlx_stream import generation_stream

        cache_lock = getattr(router, "cache_lock", None) or contextlib.nullcontext()
        with contextlib.ExitStack() as stack:
            with cache_lock:
                providers_map = getattr(router, "providers", None)
                resident = (
                    providers_map.get(target_id)
                    if isinstance(providers_map, dict)
                    else router.get_loaded_models().get(target_id)
                )
                if resident is not provider or getattr(provider, "model", None) is None:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Model '{target_id}' was unloaded before the capture started.",
                    )
                stack.enter_context(provider.generation_active())
            if gate is not None and not gate.try_acquire():
                raise ModelBusyError("MODEL_BUSY: GPU is busy with an active generation; retry when idle.")
            try:
                if getattr(provider, "model", None) is None:
                    raise HTTPException(status_code=409, detail=f"Model '{target_id}' was unloaded before the capture started.")
                with mx.stream(generation_stream):
                    tinfo = (
                        provider.template_info()
                        if callable(getattr(provider, "template_info", None))
                        else getattr(provider, "_template_info", None)
                    )
                    payload = capture_resident_anatomy(
                        provider.model,
                        provider.processor,
                        model_id=target_id,
                        prompts=specs,
                        max_tokens=body.max_tokens,
                        reasoning_effort=eff_effort,
                        depth_variable=defaults["depth_variable"],
                        enable_thinking=eff_thinking,
                        title=body.title.strip() if body.title and body.title.strip() else None,
                        abort_event=abort_event,
                        template_info=tinfo,
                    )
            finally:
                if gate is not None:
                    gate.release()
        # A capture is several MB of indented JSON: written here, off the event loop.
        write_capture_atomic(payload)
        return payload

    watcher = asyncio.create_task(_watch_disconnect())
    try:
        payload = await run_on_pinned_worker(_work, abort_event=abort_event)
    except AnatomyCaptureCancelled as exc:
        raise HTTPException(status_code=499, detail=str(exc)) from exc
    finally:
        disconnect_stop.set()
        watcher.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            pass

    run_id = str(payload["run_id"])
    return JSONResponse(
        {
            "run_id": run_id,
            "url": f"/#/anatomy?run={run_id}",
            "model_id": target_id,
            "mode": (payload.get("config") or {}).get("mode", "mlx_generic"),
            "prompt_count": len(payload.get("prompts") or []),
            "elapsed_s": (payload.get("config") or {}).get("elapsed_s"),
        },
        status_code=201,
        headers=_NO_CACHE,
    )
