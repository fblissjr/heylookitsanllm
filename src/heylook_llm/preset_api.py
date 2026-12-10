# src/heylook_llm/preset_api.py
"""User preset API endpoints.

CRUD for named system_prompt + sampler-params bundles, backed by the SQLite
store (db.py). These are UI-authored and expanded client-side into explicit
request fields. They are now the ONLY named-bundle system: the bundled TOML
sampler registry that used to sit beside them, server-side and request-scoped
via ``ChatRequest.preset``, was removed in v2.0.30.
Wire contract: docs/frontend_v3_spec.md §4.
"""

import asyncio
import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from heylook_llm import db, preset_snapshots
from heylook_llm.conversation_api import serve_media_blob_response
from heylook_llm.db import get_db as _get_db
from heylook_llm.schema.sampler_params import SamplerParams

logger = logging.getLogger(__name__)

preset_router = APIRouter(
    prefix="/v1/presets",
    tags=["Presets"],
)


# `params` uses the INTERNAL sampler spellings, the same ones the conversation
# generate route's `overrides` takes -- `enable_thinking`, not `thinking`.
# That is deliberate and not a drift: `/v1/messages` is the odd one out
# because it is Anthropic-conformant, and the rename happens at that boundary
# the same way `stop_reason` does. The consequence for a client is real
# though, and it is stated on every one of these models rather than only on
# the read one: a preset's params forwarded VERBATIM to /v1/messages is a 422
# on `enable_thinking` (v2.0.50 -- before that it was silently dropped and the
# request answered with the cascade default). Found by a client author who
# hit it on the presets people actually use.
_PARAMS_DOC = (
    "Sampler knobs the preset pins, in the INTERNAL spellings (`enable_thinking`, "
    "not `thinking`). The server never applies them -- a client copies each key "
    "onto the request itself. They go verbatim into the conversation generate "
    "route's `overrides`; on /v1/messages, `enable_thinking` must be renamed to "
    "`thinking` or the request is refused. Absent keys stay unset."
)


class PresetCreate(BaseModel):
    name: str
    system_prompt: str | None = None
    system_media: list[dict] | None = Field(
        default=None,
        description="Optional list of system-prompt image blocks stored with the preset.",
    )
    params: SamplerParams = Field(default_factory=dict, description=_PARAMS_DOC)


class PresetUpdate(BaseModel):
    name: str | None = None
    system_prompt: str | None = None
    system_media: list[dict] | None = Field(
        default=None,
        description="Replace preset system media when provided (`[]` clears). Omitting preserves existing media.",
    )
    params: SamplerParams | None = Field(default=None, description=_PARAMS_DOC)


class Preset(BaseModel):
    """A stored preset. Mirrors db._preset_row_to_dict."""
    id: str
    name: str
    system_prompt: str | None = Field(
        default=None,
        description="Null or empty means the preset carries no prompt: applying it "
                    "leaves the document's prompt alone rather than blanking it.",
    )
    system_media: list[dict] = Field(
        default_factory=list,
        description="Optional system-prompt image blocks attached to this preset.",
    )
    params: dict = Field(default_factory=dict, description=_PARAMS_DOC)
    created_at: str = Field(description="ISO-8601 UTC timestamp")
    updated_at: str = Field(description="ISO-8601 UTC timestamp")


class PresetList(BaseModel):
    presets: list[Preset]
    total: int


class PresetDeleted(BaseModel):
    status: Literal["deleted"]
    id: str


class PresetSnapshotRequest(BaseModel):
    model_id: str = Field(description="ID of the currently loaded MLX model to warm or load for.")


class PresetSnapshotInfo(BaseModel):
    preset_id: str
    model_id: str
    filename: str
    tokens: int
    layers: int
    file_bytes: int
    prompt_sha256: str | None = Field(default=None)
    backend: str = Field(default="cow_prefix")
    cartridge: bool = Field(default=False)
    source_tokens: int | None = Field(default=None)
    compression_ratio: float | None = Field(default=None)


class PresetSnapshotList(BaseModel):
    snapshots: list[PresetSnapshotInfo]


class PresetSnapshotLoadResponse(BaseModel):
    status: Literal["loaded"]
    preset_id: str
    model_id: str
    filename: str
    tokens: int
    backend: str
    stored: bool


class PresetSnapshotDeleted(BaseModel):
    status: Literal["deleted"]
    preset_id: str
    removed: int


_Responses = dict[int | str, dict[str, Any]]
_ERR_400: _Responses = {400: {"description": "Blank name, `params` not an object, or no fields to update"}}
_ERR_404: _Responses = {404: {"description": "Preset not found"}}
_ERR_409: _Responses = {409: {"description": "Preset name already exists"}}


@preset_router.get(
    "/snapshots",
    summary="List Preset Prefix Snapshots",
    description="List managed disk prefix snapshots cached for presets (reads safetensors headers only).",
    response_model=PresetSnapshotList,
)
async def list_preset_snapshots():
    items = await asyncio.to_thread(preset_snapshots.list_preset_snapshots)
    return {"snapshots": items}


@preset_router.get(
    "",
    summary="List Presets",
    description="List all saved presets (system prompt + sampler params), ordered by name.",
    response_model=PresetList,
)
async def list_presets(request: Request):
    conn = _get_db(request)
    presets = await db.list_presets(conn)
    return {"presets": presets, "total": len(presets)}


@preset_router.post(
    "",
    summary="Create Preset",
    description="Create a named preset. Names are unique.",
    status_code=201,
    response_model=Preset,
    responses={**_ERR_400, **_ERR_409},
)
async def create_preset(request: Request, body: PresetCreate):
    conn = _get_db(request)
    try:
        return await db.create_preset(
            conn,
            name=body.name,
            system_prompt=body.system_prompt,
            system_media=body.system_media,
            params=body.params,
        )
    except db.PresetNameTaken as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@preset_router.put(
    "/{preset_id}",
    summary="Update Preset",
    description="Update preset fields (name, system prompt, params). Only set fields are "
                "patched; a sent `params` REPLACES the stored object, it is not merged.",
    response_model=Preset,
    responses={**_ERR_400, **_ERR_404, **_ERR_409},
)
async def update_preset(preset_id: str, request: Request, body: PresetUpdate):
    conn = _get_db(request)
    # PresetUpdate's fields ARE the updatable set -- db.update_preset
    # re-filters against _UPDATABLE_PRESET_FIELDS and 400s on empty.
    kwargs = {k: getattr(body, k) for k in body.model_fields_set}
    try:
        preset = await db.update_preset(conn, preset_id, **kwargs)
    except db.PresetNameTaken as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:  # no/invalid fields
        raise HTTPException(status_code=400, detail=str(e))
    if preset is None:
        raise HTTPException(status_code=404, detail="Preset not found")
    if "system_prompt" in kwargs or "system_media" in kwargs:
        await asyncio.to_thread(preset_snapshots.delete_preset_snapshots, preset_id)
    return preset


@preset_router.get(
    "/{preset_id}/system-media/{media_id}",
    summary="Get Preset System Media Blob",
    description="Serve one system-prompt media blob attached to this preset.",
)
async def get_preset_system_media(preset_id: str, media_id: str, request: Request):
    conn = _get_db(request)
    blob = await db.get_system_media_blob(conn, "preset", preset_id, media_id)
    return serve_media_blob_response(blob)


@preset_router.post(
    "/{preset_id}/snapshot",
    summary="Warm and Save Preset Prefix Snapshot",
    description=(
        "Prefill only this preset's system prompt on the currently loaded MLX model "
        "and save it to the managed preset snapshot directory. Never loads an idle model (409)."
    ),
    response_model=PresetSnapshotInfo,
)
async def create_preset_snapshot(
    preset_id: str, request: Request, body: PresetSnapshotRequest
):
    conn = _get_db(request)
    presets = await db.list_presets(conn)
    preset = next((p for p in presets if p["id"] == preset_id), None)
    if preset is None:
        raise HTTPException(status_code=404, detail="Preset not found")
    sys_prompt = (preset.get("system_prompt") or "").strip()
    if not sys_prompt:
        raise HTTPException(
            status_code=400,
            detail="Preset has no system prompt to cache",
        )

    router = request.app.state.router_instance
    model_cfg = next(
        (m for m in router.app_config.models if m.id == body.model_id), None
    )
    if model_cfg is None:
        raise HTTPException(status_code=404, detail=f"Model '{body.model_id}' not found")
    if model_cfg.provider != "mlx":
        raise HTTPException(
            status_code=400,
            detail="Preset prefix snapshots are only supported on MLX models",
        )
    provider = router.get_loaded_models().get(body.model_id)
    if provider is None:
        raise HTTPException(
            status_code=409,
            detail=f"Model '{body.model_id}' is not loaded; load it first",
        )

    out_path = preset_snapshots.snapshot_path_for(preset_id, body.model_id)
    p_hash = preset_snapshots.prompt_sha256(sys_prompt)
    params = preset.get("params") or {}
    from heylook_llm.streaming_utils import run_on_pinned_worker

    try:
        exported = await run_on_pinned_worker(
            lambda: provider.warm_and_export_prefix_snapshot(
                out_path,
                system_prompt=sys_prompt,
                reasoning_effort=params.get("reasoning_effort"),
                enable_thinking=params.get("enable_thinking"),
                preset_id=preset_id,
                prompt_sha256=p_hash,
            )
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=409, detail=str(e))

    return PresetSnapshotInfo(
        preset_id=preset_id,
        model_id=body.model_id,
        filename=exported["filename"],
        tokens=int(exported["tokens"]),
        layers=int(exported["layers"]),
        file_bytes=int(exported["file_bytes"]),
        prompt_sha256=p_hash,
        backend=str(exported.get("backend", "cow_prefix")),
    )


@preset_router.post(
    "/{preset_id}/snapshot/load",
    summary="Load Preset Prefix Snapshot Into Loaded Model",
    description=(
        "Load an existing managed prefix snapshot for `(preset_id, model_id)` into "
        "the currently loaded MLX model's prefix cache. Returns 404 if none exists "
        "and 409 if the model is not loaded or the preset prompt changed."
    ),
    response_model=PresetSnapshotLoadResponse,
)
async def load_preset_snapshot(
    preset_id: str, request: Request, body: PresetSnapshotRequest
):
    conn = _get_db(request)
    presets = await db.list_presets(conn)
    preset = next((p for p in presets if p["id"] == preset_id), None)
    if preset is None:
        raise HTTPException(status_code=404, detail="Preset not found")
    sys_prompt = (preset.get("system_prompt") or "").strip()
    if not sys_prompt:
        raise HTTPException(status_code=404, detail="Preset has no cached prefix snapshot")

    snap_path = preset_snapshots.snapshot_path_for(preset_id, body.model_id)
    info = await asyncio.to_thread(preset_snapshots.inspect_preset_snapshot, snap_path)
    if info is None:
        raise HTTPException(
            status_code=404,
            detail=f"No cached prefix snapshot for preset '{preset_id}' on '{body.model_id}'",
        )
    if info.get("prompt_sha256") and info["prompt_sha256"] != preset_snapshots.prompt_sha256(sys_prompt):
        raise HTTPException(
            status_code=409,
            detail="Cached prefix snapshot is stale (preset system prompt changed); re-cache it.",
        )

    router = request.app.state.router_instance
    provider = router.get_loaded_models().get(body.model_id)
    if provider is None:
        raise HTTPException(
            status_code=409,
            detail=f"Model '{body.model_id}' is not loaded",
        )
    from heylook_llm.streaming_utils import run_on_pinned_worker

    try:
        imp = await run_on_pinned_worker(lambda: provider.import_prefix_snapshot(snap_path))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Snapshot file not found")

    return PresetSnapshotLoadResponse(
        status="loaded",
        preset_id=preset_id,
        model_id=body.model_id,
        filename=imp["filename"],
        tokens=int(imp["tokens"]),
        backend=str(imp.get("backend", "cow_prefix")),
        stored=bool(imp.get("stored", False)),
    )


@preset_router.delete(
    "/{preset_id}/snapshot",
    summary="Delete Preset Prefix Snapshot(s)",
    description="Delete managed disk prefix snapshot(s) belonging to this preset.",
    response_model=PresetSnapshotDeleted,
)
async def delete_preset_snapshot(preset_id: str, model_id: str | None = None):
    removed = await asyncio.to_thread(
        preset_snapshots.delete_preset_snapshots, preset_id, model_id=model_id
    )
    return {"status": "deleted", "preset_id": preset_id, "removed": removed}


@preset_router.delete(
    "/{preset_id}",
    summary="Delete Preset",
    description="Delete a preset.",
    response_model=PresetDeleted,
    responses=_ERR_404,
)
async def delete_preset(preset_id: str, request: Request):
    conn = _get_db(request)
    deleted = await db.delete_preset(conn, preset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Preset not found")
    await asyncio.to_thread(preset_snapshots.delete_preset_snapshots, preset_id)
    return {"status": "deleted", "id": preset_id}
