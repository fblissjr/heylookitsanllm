# src/heylook_llm/notebook_api.py
"""Notebook storage API endpoints.

CRUD for notebooks (simple text documents with optional LLM generation).
"""

import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from heylook_llm import db
from heylook_llm.conversation_api import serve_media_blob_response
from heylook_llm.db import get_db as _get_db
from heylook_llm.schema.sampler_params import SamplerParams

logger = logging.getLogger(__name__)

notebook_router = APIRouter(
    prefix="/v1/notebooks",
    tags=["Notebooks"],
)


class NotebookCreate(BaseModel):
    title: str = "Untitled"
    content: str = ""
    system_prompt: str | None = None
    system_media: list[dict] | None = Field(default=None)
    model_id: str | None = None
    params: SamplerParams = {}  # per-notebook sampler settings (same shape as conversations)
    # A new document can START as a preset (v3's new-document inheritance) --
    # an explicit apply at birth, so it stamps. Same contract as
    # NotebookUpdate.applied_preset_id otherwise.
    applied_preset_id: str | None = None


class NotebookUpdate(BaseModel):
    title: str | None = None
    content: str | None = None
    system_prompt: str | None = None
    system_media: list[dict] | None = Field(default=None)
    model_id: str | None = None
    params: SamplerParams | None = None
    # Explicit preset stamp -- same contract as conversations (see
    # ConversationUpdate.applied_preset_id).
    applied_preset_id: str | None = None


@notebook_router.get(
    "",
    summary="List Notebooks",
    description="List all notebooks, ordered by most recently updated.",
)
async def list_notebooks(request: Request):
    conn = _get_db(request)
    notebooks = await db.list_notebooks(conn)
    return {"notebooks": notebooks, "total": len(notebooks)}


@notebook_router.post(
    "",
    summary="Create Notebook",
    description="Create a new notebook.",
    status_code=201,
)
async def create_notebook(request: Request, body: NotebookCreate):
    conn = _get_db(request)
    try:
        nb = await db.create_notebook(
            conn, title=body.title, content=body.content,
            system_prompt=body.system_prompt, system_media=body.system_media,
            model_id=body.model_id, params=body.params,
            applied_preset_id=body.applied_preset_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return nb


@notebook_router.get(
    "/{notebook_id}",
    summary="Get Notebook",
    description="Get a notebook by ID.",
)
async def get_notebook(notebook_id: str, request: Request):
    conn = _get_db(request)
    nb = await db.get_notebook(conn, notebook_id)
    if nb is None:
        raise HTTPException(status_code=404, detail="Notebook not found")
    return nb


@notebook_router.put(
    "/{notebook_id}",
    summary="Update Notebook",
    description="Update notebook fields (title, content, system_prompt, system_media, model_id, params, applied_preset_id).",
)
async def update_notebook(notebook_id: str, request: Request, body: NotebookUpdate):
    conn = _get_db(request)
    kwargs = {k: getattr(body, k) for k in body.model_fields_set if k in db.UPDATABLE_NOTEBOOK_FIELDS}
    if not kwargs:
        raise HTTPException(status_code=400, detail="No fields to update")
    try:
        nb = await db.update_notebook(conn, notebook_id, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if nb is None:
        raise HTTPException(status_code=404, detail="Notebook not found")
    return nb


@notebook_router.get(
    "/{notebook_id}/system-media/{media_id}",
    summary="Get Notebook System Media Blob",
    description="Serve one system-prompt media blob attached to this notebook.",
)
async def get_notebook_system_media(notebook_id: str, media_id: str, request: Request):
    conn = _get_db(request)
    blob = await db.get_system_media_blob(conn, "notebook", notebook_id, media_id)
    return serve_media_blob_response(blob)


@notebook_router.delete(
    "/{notebook_id}",
    summary="Delete Notebook",
    description="Delete a notebook.",
)
async def delete_notebook(notebook_id: str, request: Request):
    conn = _get_db(request)
    deleted = await db.delete_notebook(conn, notebook_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Notebook not found")
    return {"status": "deleted", "id": notebook_id}
