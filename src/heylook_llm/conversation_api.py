# src/heylook_llm/conversation_api.py
"""Conversation storage API endpoints.

CRUD for conversations and their messages, backed by the SQLite store
(db.py). Message content persists as content-block lists; see
docs/api_contract.md for the wire contract.
"""

import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from heylook_llm import db
from heylook_llm.db import get_db as _get_db
from heylook_llm.schema.sampler_params import SamplerParams, SamplerParamsPatch

logger = logging.getLogger(__name__)


def _refuse_while_generating(conv_id: str) -> None:
    """409 message mutations while a generation streams into this conversation.

    The generate endpoint's commit deletes `position > commit_after` in the
    same transaction that writes its row -- rows another client appends
    mid-generation would be silently destroyed at that commit (review
    finding 2026-08-13; the phone+desktop case). The server is the
    arbiter now: mutate after the stream ends, or stop it first.
    Metadata PUTs (title/prompt/params) stay open -- they are not
    position-destructive and don't touch the pending commit.
    """
    from heylook_llm.conversation_generate_api import _ACTIVE, GenerationInProgress
    if conv_id in _ACTIVE:
        # Reaches a PERSON: v3 surfaces this verbatim as "Send failed: ...".
        # So no HTTP verb, no route, and no "mutate" -- the route is in
        # OpenAPI for the clients that need it, and a reader who just pressed
        # Send needs to know what to do, not which endpoint to call. The app
        # handler answers it in the generate route's envelope
        # (`error.code: generation_in_progress`).
        raise GenerationInProgress(
            "A reply is still being generated in this conversation. Wait for "
            "it to finish, or stop it first.")

conversation_router = APIRouter(
    prefix="/v1/conversations",
    tags=["Conversations"],
)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class ConversationCreate(BaseModel):
    title: str = "New Conversation"
    model_id: str | None = None
    system_prompt: str | None = None
    system_media: list[dict] | None = Field(default=None)
    params: SamplerParams = Field(default_factory=dict)  # per-conversation sampler settings (temperature, top_p, ...)
    # A new document can START as a preset (v3's new-conversation inheritance)
    # -- that is an explicit apply at birth, so it stamps. Same contract as
    # ConversationUpdate.applied_preset_id otherwise.
    applied_preset_id: str | None = Field(default=None)
    applied_preset_ids: list[str] | None = Field(
        default=None,
        description="Ordered list of preset IDs explicitly applied/composed onto this conversation.",
    )


class ConversationUpdate(BaseModel):
    title: str | None = None
    model_id: str | None = None
    system_prompt: str | None = None
    system_media: list[dict] | None = Field(default=None)
    params: SamplerParams | None = None
    # The same column written key by key. A client that has not loaded the
    # document (a failed fetch, another device's newer edit) cannot erase
    # settings it never saw, which a whole-bag `params` write does.
    params_patch: SamplerParamsPatch | None = None
    # Which preset(s) this conversation is running. EXPLICIT stamps only (an
    # Apply or a Save writes it); a document whose state merely happens to
    # match a preset is labelled by live client-side inference and never
    # stamped -- storing an inference could bind stale state to the wrong
    # document (the v1.39.7 lesson). null / [] clears the association.
    applied_preset_id: str | None = Field(default=None)
    applied_preset_ids: list[str] | None = Field(
        default=None,
        description="Ordered list of preset IDs explicitly applied/composed onto this conversation.",
    )


class ConversationClone(BaseModel):
    title: str | None = None


# content accepts a plain string OR a content-block list (Messages-style,
# e.g. [{"type":"image","source":{...}}, {"type":"text","text":"..."}]).
# Responses always carry both: `content` (flattened text, back-compatible)
# and `content_blocks` (the full list). Spec: docs/api_contract.md.
class MessageCreate(BaseModel):
    role: Literal["user", "assistant", "system", "tool"]
    content: str | list[dict] = ""
    thinking: str | None = None


class MessageUpdate(BaseModel):
    content: str | list[dict] | None = None
    thinking: str | None = None


# ---------------------------------------------------------------------------
# Conversation endpoints
# ---------------------------------------------------------------------------

@conversation_router.get(
    "",
    summary="List Conversations",
    description="List all conversations, ordered by most recently updated.",
)
async def list_conversations(request: Request):
    conn = _get_db(request)
    convs = await db.list_conversations(conn)
    # A generation now OUTLIVES the response that started it, so a client that
    # navigated away has no other way to know one is running -- or to stop it.
    # In-process and free: the same dict the 409 check and Stop endpoint read.
    from heylook_llm.conversation_generate_api import active_conversation_ids
    active = active_conversation_ids()
    for c in convs:
        c["generating"] = c["id"] in active
    return {"conversations": convs, "total": len(convs)}


@conversation_router.post(
    "",
    summary="Create Conversation",
    description="Create a new conversation.",
    status_code=201,
)
async def create_conversation(request: Request, body: ConversationCreate):
    conn = _get_db(request)
    try:
        conv = await db.create_conversation(
            conn, title=body.title, model_id=body.model_id,
            system_prompt=body.system_prompt, system_media=body.system_media,
            params=body.params, applied_preset_id=body.applied_preset_id,
            applied_preset_ids=body.applied_preset_ids,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return conv


@conversation_router.get(
    "/{conv_id}",
    summary="Get Conversation",
    description="Get a conversation with all its messages.",
)
async def get_conversation(conv_id: str, request: Request):
    conn = _get_db(request)
    conv = await db.get_conversation(conn, conv_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    from heylook_llm.conversation_generate_api import is_generating
    conv["generating"] = is_generating(conv_id)
    return conv


@conversation_router.put(
    "/{conv_id}",
    summary="Update Conversation",
    description="Update conversation metadata (title, system prompt, model).",
)
async def update_conversation(conv_id: str, request: Request, body: ConversationUpdate):
    conn = _get_db(request)
    # The store's own set, never a second copy: a field added to one spelling
    # and not the other is accepted here and silently dropped by the UPDATE.
    kwargs = {k: getattr(body, k) for k in body.model_fields_set
              if k in db.UPDATABLE_CONVERSATION_FIELDS}
    if not kwargs:
        raise HTTPException(status_code=400, detail="No fields to update")
    try:
        conv = await db.update_conversation(conn, conv_id, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@conversation_router.delete(
    "/{conv_id}",
    summary="Delete Conversation",
    description="Delete a conversation and all its messages.",
)
async def delete_conversation(conv_id: str, request: Request):
    _refuse_while_generating(conv_id)
    conn = _get_db(request)
    deleted = await db.delete_conversation(conn, conv_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"status": "deleted", "id": conv_id}


@conversation_router.post(
    "/{conv_id}/clone",
    summary="Clone Conversation",
    description="Clone a conversation and all its messages into a new conversation.",
    status_code=201,
)
async def clone_conversation(
    conv_id: str,
    request: Request,
    body: ConversationClone | None = None,
):
    _refuse_while_generating(conv_id)
    conn = _get_db(request)
    title = body.title if body else None
    conv = await db.clone_conversation(conn, conv_id, title=title)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


# ---------------------------------------------------------------------------
# Message endpoints
# ---------------------------------------------------------------------------

@conversation_router.post(
    "/{conv_id}/messages",
    summary="Append Message",
    description="Append a message to a conversation.",
    status_code=201,
)
async def append_message(conv_id: str, request: Request, body: MessageCreate):
    _refuse_while_generating(conv_id)
    conn = _get_db(request)
    try:
        msg = await db.append_message(
            conn, conv_id, role=body.role, content=body.content, thinking=body.thinking
        )
    except ValueError as e:  # malformed content blocks
        raise HTTPException(status_code=400, detail=str(e))
    if msg is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return msg


@conversation_router.put(
    "/{conv_id}/messages/{msg_id}",
    summary="Update Message",
    description="Update a message's content or thinking.",
)
async def update_message(conv_id: str, msg_id: str, request: Request, body: MessageUpdate):
    _refuse_while_generating(conv_id)
    conn = _get_db(request)
    kwargs = {k: getattr(body, k) for k in body.model_fields_set if k in db.UPDATABLE_MESSAGE_FIELDS}
    try:
        msg = await db.update_message(conn, conv_id, msg_id, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if msg is None:
        raise HTTPException(status_code=404, detail="Message not found")
    return msg


@conversation_router.delete(
    "/{conv_id}/messages",
    summary="Truncate Messages",
    description="Delete all messages after the given position.",
)
async def truncate_messages(conv_id: str, request: Request, after: int):
    _refuse_while_generating(conv_id)
    conn = _get_db(request)
    count = await db.truncate_messages_after(conn, conv_id, after)
    if count is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": count, "after_position": after}


@conversation_router.delete(
    "/{conv_id}/messages/{msg_id}",
    summary="Delete Message",
    description="Delete exactly one message. Later messages keep their "
                "positions (gaps are fine -- ordering and appends are "
                "position-based, nothing assumes density).",
)
async def delete_message(conv_id: str, msg_id: str, request: Request):
    _refuse_while_generating(conv_id)
    conn = _get_db(request)
    if not await db.delete_message(conn, conv_id, msg_id):
        raise HTTPException(status_code=404, detail="Message not found")
    return {"deleted": 1, "id": msg_id}


def serve_media_blob_response(
    blob: tuple[str, bytes] | None,
    range_header: str | None = None,
) -> Response:
    """Serve one stored media blob with immutable + nosniff + sandbox headers.

    Supports single-range ``bytes=start-end`` requests (206 Partial Content) so
    browsers (especially Safari/WebKit) can scrub ``<video>`` and ``<audio>``
    blobs served from SQLite.
    """
    if blob is None:
        raise HTTPException(status_code=404, detail="Media not found")
    media_type, data = blob
    lowered = (media_type or "").split(";", 1)[0].strip().lower()
    if "svg" in lowered or "xml" in lowered or "html" in lowered:
        media_type = "application/octet-stream"
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, max-age=31536000, immutable",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; sandbox",
    }
    total = len(data)
    if range_header and range_header.strip().lower().startswith("bytes=") and total > 0:
        spec = range_header.strip()[6:].split(",", 1)[0].strip()
        if "-" in spec:
            start_s, end_s = spec.split("-", 1)
            try:
                if start_s == "":
                    suffix = int(end_s)
                    if suffix <= 0:
                        raise ValueError("non-positive suffix")
                    start = max(0, total - suffix)
                    end = total - 1
                else:
                    start = int(start_s)
                    end = int(end_s) if end_s else total - 1
                if start < 0 or start >= total or end < start:
                    return Response(
                        status_code=416,
                        headers={**headers, "Content-Range": f"bytes */{total}"},
                    )
                end = min(end, total - 1)
                chunk = data[start : end + 1]
                return Response(
                    content=chunk,
                    status_code=206,
                    media_type=media_type,
                    headers={
                        **headers,
                        "Content-Range": f"bytes {start}-{end}/{total}",
                        "Content-Length": str(len(chunk)),
                    },
                )
            except ValueError:
                pass
    return Response(
        content=data,
        media_type=media_type,
        headers=headers,
    )


@conversation_router.get(
    "/{conv_id}/media/{media_id}",
    summary="Get Media Blob",
    description="Serve one media blob (schema v7: media lives by reference; "
                "message rows carry url sources pointing here). "
                "Content-addressed, so the response is immutable and "
                "cacheable forever.",
)
async def get_media(conv_id: str, media_id: str, request: Request):
    conn = _get_db(request)
    blob = await db.get_media_blob(conn, conv_id, media_id)
    return serve_media_blob_response(blob, range_header=request.headers.get("range"))


@conversation_router.get(
    "/{conv_id}/system-media/{media_id}",
    summary="Get Conversation System Media Blob",
    description="Serve one system-prompt media blob attached to this conversation.",
)
async def get_system_media(conv_id: str, media_id: str, request: Request):
    conn = _get_db(request)
    blob = await db.get_system_media_blob(conn, "conversation", conv_id, media_id)
    return serve_media_blob_response(blob)


# Store-wide destructive data wipe mounted on its own router so api.py holds
# zero inline routes. Presets and voices deliberately survive it.
from heylook_llm.auth import require_admin_token

data_router = APIRouter(tags=["Conversations"])


@data_router.post(
    "/v1/data/clear",
    summary="Clear All Data",
    description="Delete all conversations and messages from the database.",
    dependencies=[Depends(require_admin_token)],
)
async def clear_all_data(request: Request):
    conn = _get_db(request)
    return await db.clear_all_data(conn)
