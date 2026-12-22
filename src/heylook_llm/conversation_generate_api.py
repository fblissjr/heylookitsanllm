# src/heylook_llm/conversation_generate_api.py
"""Conversation-scoped generation: the server-side saga.

POST /v1/conversations/{conv_id}/generate replaces the client-orchestrated
truncate -> stream -> persist sequence (plan_chat_orchestration.md Phase 1).
The server builds the provider request FROM THE STORE (system prompt, sampler
params, model, message rows), anchors truncation by message id, owns
persistence (completion, abort, and client disconnect all persist), and emits
the authoritative saved rows as the stream's final event -- the client's
post-stream state is assignment, not arithmetic.

Wire shape: the Messages SSE grammar (message_start / content_block_* /
message_delta / message_stop via StreamingEventTranslator -- this endpoint is
Phase 3b's first consumer) plus one namespaced extension event:

    event: heylook_saved
    data: {"type": "heylook_saved", "conversation_id", "mode",
           "end_reason": "complete"|"aborted"|"error",
           "messages": [<full stored rows, position order>],
           "dropped_media": {"images": n, "audio": m},
           "timing": {...ChunkTelemetry fields...}}

Modes:
- append:     optionally persist ``user_content`` as a new user turn first,
              then generate a fresh assistant turn.
- regenerate: drop the anchor message and everything after it (prompt-side),
              generate a replacement. The truncation COMMITS only together
              with the replacement row (db.replace_tail_with_message), so a
              failed/empty generation leaves the thread untouched.
- continue:   prefill with the anchor (any role; user-role is MLX-only and
              the provider 400s it as today), drop everything after it, and
              merge the continuation back onto the anchor row
              (db.replace_tail_with_update) -- same commit-together rule.

Arbitration: one active generation per conversation. A second POST gets 409;
DELETE /{conv_id}/generate aborts the active one (abort persists the partial,
same contract as the client Stop button).

Media gating: history blocks the model cannot take are dropped AT THE WIRE
(never from the store), counted in ``dropped_media`` -- the server-side twin
of v3's toWireContent, keyed off the same effective_capabilities.
"""

import asyncio
import base64
from contextlib import aclosing
import logging
import time
import uuid
from typing import Annotated, AsyncGenerator, List, Literal, Optional, cast

import anyio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints, ValidationError

from heylook_llm import db
from heylook_llm.capabilities import config_dict, effective_capabilities
from heylook_llm.providers.contract import thinking_controls
from heylook_llm.thinking_controls import check_depth
from heylook_llm.config import ChatMessage, ChatRequest
from heylook_llm.db import get_db as _get_db
from heylook_llm.messages_api import StreamOutcome, StreamingEventTranslator, translate_stream
from heylook_llm.stop_sequences import MAX_STOP_SEQUENCE_CHARS, MAX_STOP_SEQUENCES, truncate as truncate_at_stop
from heylook_llm.samplers import REQUEST_SAMPLER_FIELDS, SAMPLER_FIELD_SPECS, thinking_runs, thinking_unset
from heylook_llm import json_codec
from heylook_llm.perf_collector import (
    ChunkTelemetry,
    RequestEvent,
    build_performance,
    get_perf_collector,
    headline_tps,
    message_stats,
)
from heylook_llm.providers.abort import AbortEvent
from heylook_llm.providers.base import InvalidGenerationRequest
from heylook_llm.busy_response import map_provider_error, model_busy_response
from heylook_llm.cache_warm import background_provider, run_warm, skipped
from heylook_llm.providers.common.generation_gate import ModelBusyError
from heylook_llm.request_registry import resolve_request_id, track_request
from heylook_llm.schema.messages import CacheWarmResponse
from heylook_llm.schema.sampler_params import SamplerParams
from heylook_llm.reasoning_parser import (
    merge_presplit_thinking,
    parse_reasoning,
    parser_factory_for,
    specials_stripper,
)

logger = logging.getLogger(__name__)

generate_router = APIRouter(
    prefix="/v1/conversations",
    tags=["Conversations"],
)

class _Run:
    """A generation the SERVER owns, not the HTTP response that started it.

    Switching tabs or conversations used to kill the generation outright: the
    client aborted its fetch, the server saw the disconnect, set the abort
    event, and persisted whatever partial had accumulated. The work is the
    expensive half and the server already owns persistence -- so the response
    is now a SUBSCRIBER to a run that finishes and commits either way, and a
    reader who walks away gets the whole answer when they come back rather
    than a truncated one.

    `detached` is what keeps a walked-away run from growing a queue nobody
    drains: the pump keeps generating and stops enqueueing.
    """

    __slots__ = ("abort_event", "queue", "detached", "task")

    def __init__(self, abort_event: AbortEvent):
        self.abort_event = abort_event
        self.queue: asyncio.Queue = asyncio.Queue()
        self.detached = False
        self.task: asyncio.Task | None = None


# conv_id -> the _Run currently generating into it.
# Single event loop, claimed before the first await after the 409 check --
# two concurrent POSTs cannot both pass. NOT persisted: a server restart has
# no active generations by construction.
_ACTIVE: dict[str, _Run] = {}


class GenerationInProgress(Exception):
    """A conversation already has a generation streaming into it.

    Raised by the message-mutation gate (conversation_api) and answered by
    the app-level handler with the same envelope a second generate gets, so
    a client keys on `error.code` for both. Until v2.0.181 the gate answered
    `{"detail": ...}` with no code."""


def generation_in_progress_response(message: str) -> JSONResponse:
    # The message can reach a person verbatim ("Send failed: ..."), so it
    # carries no verb and no route; `code` is what a program keys on.
    return JSONResponse(status_code=409, content={"error": {
        "message": message,
        "type": "invalid_request_error",
        "code": "generation_in_progress",
    }})


def install_generation_in_progress_handler(app) -> None:
    """Register the GenerationInProgress handler: the one registration
    api.py and the conversation test apps share."""
    async def _handler(request, exc: GenerationInProgress):
        return generation_in_progress_response(str(exc))
    app.add_exception_handler(GenerationInProgress, _handler)


def is_generating(conv_id: str) -> bool:
    """Is a generation running for this conversation right now?

    In-process and authoritative: `_ACTIVE` is the same dict the 409 check and
    the Stop endpoint read. Exposed so the conversation list can say so --
    without it, a run that outlives its response is invisible and unstoppable
    from any client that navigated away.
    """
    return conv_id in _ACTIVE


def active_conversation_ids() -> set[str]:
    return set(_ACTIVE)


async def shutdown_active_runs(timeout: float = 5.0) -> None:
    """Abort and drain all active conversation generation runs during server shutdown."""
    runs = list(_ACTIVE.values())
    if not runs:
        return
    for run in runs:
        try:
            run.abort_event.set()
        except Exception:
            pass
    tasks = [run.task for run in runs if run.task is not None and not run.task.done()]
    if not tasks:
        return
    try:
        await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _pump(conv_id: str, run: _Run, agen, *, release=None) -> None:
    """Drive the generation to completion, independent of any subscriber.

    Single owner of ``_ACTIVE[conv_id]`` once scheduled: closes ``agen`` (which
    completes any shielded disconnect persistence) BEFORE releasing the claim.
    """
    try:
        async for event_str in agen:
            if run.detached:
                continue  # nobody listening; the run still finishes and persists
            run.queue.put_nowait(event_str)
    except Exception as exc:
        logger.warning(f"[CONV-GEN {conv_id[:8]}] generation task failed", exc_info=True)
        if not run.detached:
            payload = json_codec.dumps({
                "type": "error",
                "error": {"type": "api_error",
                          "message": str(exc) or exc.__class__.__name__},
            })
            run.queue.put_nowait(f"event: error\ndata: {payload}\n\n")
    finally:
        try:
            with anyio.CancelScope(shield=True):
                try:
                    await agen.aclose()
                except Exception:
                    logger.warning(f"[CONV-GEN {conv_id[:8]}] generator close failed", exc_info=True)
        finally:
            run.queue.put_nowait(None)  # sentinel: end of stream for any subscriber
            if release is not None:
                release("run finished")


async def _subscribe(run: _Run):
    """Yield the run's events to one HTTP response."""
    try:
        while True:
            event_str = await run.queue.get()
            if event_str is None:
                return
            yield event_str
    finally:
        # The response is over -- the client disconnected, or the stream
        # ended. Either way stop enqueueing and drop anything buffered; the
        # run continues on its own and commits its own result.
        run.detached = True
        while not run.queue.empty():
            run.queue.get_nowait()


# Sampler-bag keys that may reach ChatRequest from conv.params / overrides.
# An allowlist, not passthrough: params is the sampler bag by contract, but a
# stray key must never become a ChatRequest field by accident.
# DERIVED, not hand-listed. This was a copy of samplers.REQUEST_SAMPLER_FIELDS
# that drifted the moment a field was added to one and not the other:
# reasoning_effort landed in the cascade and NOT here, so v3 chat -- the only
# surface that generates server-side -- accepted the setting, stored it on the
# conversation, sent it, and silently dropped it (2026-08-17).
_SAMPLER_KEYS = REQUEST_SAMPLER_FIELDS
# Cap-gated keys (derived from ChatRequest sampler specs, matching PARAM_META requiresCap).
_CAP_GATED = {
    k: spec["capability"]
    for k, spec in SAMPLER_FIELD_SPECS.items()
    if spec.get("capability")
}


class GenerateRequest(BaseModel):
    mode: Literal["append", "regenerate", "continue"] = "append"
    # Anchor message for regenerate/continue.
    message_id: str | None = None
    # append mode: a new user turn to persist before generating (string or
    # Messages-style content-block list). Omit to generate from the current
    # tail (e.g. after an edit).
    user_content: str | list[dict] | None = None
    # One-shot sampler overrides layered over the conversation's params
    # (same allowlist + cap gates). May carry "model" to generate with a
    # model other than the conversation's stamped one.
    overrides: dict = Field(default_factory=dict)
    # The /v1/messages field, applied the same way (stop_sequences.py): the
    # reply is cut before the first match, never the thinking, and the
    # persisted row is cut where the stream was. Per request, not a stored
    # param: a document's `params` is the sampler bag.
    stop_sequences: Optional[List[Annotated[str, StringConstraints(
        min_length=1, max_length=MAX_STOP_SEQUENCE_CHARS)]]] = Field(
        default=None, max_length=MAX_STOP_SEQUENCES)

class PromptPreviewRequest(BaseModel):
    """What the generate saga WOULD send, rendered instead of run.

    The same mode/anchor/overrides vocabulary as GenerateRequest, so the
    preview is built by the same request builder over the same rows. Nothing
    is persisted: `user_content` is rendered as if it were the next user turn
    and `edits` as if they were saved onto the anchor row -- the editor's
    unsaved boxes, so "what will Save & Continue send?" is answerable before
    the destructive save."""
    mode: Literal["append", "regenerate", "continue"] = "append"
    message_id: str | None = None
    user_content: str | list[dict] | None = None
    overrides: dict = Field(default_factory=dict)
    # Unsaved editor text overlaid on ONE stored row before the render: the
    # row named by `message_id` (any mode -- a user turn being edited ahead
    # of Save & Regenerate, say), else the continue anchor. Keys present
    # replace the stored value (null thinking = no thinking); absent = stored.
    edits: dict | None = None


class PromptPreviewResponse(BaseModel):
    markers: list[str] = Field(
        default_factory=list,
        description="The model's own added tokens (special or not: turn markers, "
                    "<think>, tool tags) that occur in `prompt`, longest first -- "
                    "what a client highlights, read from the model's tokenizer "
                    "files rather than guessed from a pattern.")
    prompt: str = Field(description="The exact prompt string the model would be fed: "
                                    "special tokens, role markers and thinking blocks "
                                    "as the template renders them. Images in history "
                                    "are not represented on MLX (text template only); "
                                    "on gguf they appear as the media markers "
                                    "llama-server renders in place.")
    model_id: str
    provider: str
    mode: str
    continuation: Literal["thinking", "content"] | None = Field(
        default=None,
        description="continue mode only: 'thinking' when the anchor carries thinking "
                    "and no content, so generation resumes inside the open thinking "
                    "block; 'content' when the turn's content is being continued.")
    dropped_media: dict = Field(default_factory=dict)
    unrendered_media: dict = Field(
        default_factory=dict,
        description="Media that IS being sent to the model but does not appear "
                    "in `prompt`, because this provider's renderer has no way "
                    "to show it (the MLX vision path renders through mlx-vlm "
                    "and has no text-only render, so the preview is the text "
                    "template alone). Distinct from `dropped_media`, which is "
                    "media the model will NOT receive. A client must disclose "
                    "this: a preview silently missing the picture reads as "
                    "'no image will be sent'.")
    char_count: int = 0
    system_media_placement: Literal["native", "first_user", "dropped"] | None = Field(
        default=None,
        description="Where conversation system_media was placed: 'native' (system turn), "
                    "'first_user' (hoisted to start of first user turn), 'dropped' (model lacks "
                    "vision or no user turn exists), or null when no system_media is present.",
    )


# The ONE media-type -> capability mapping. Both the prefetch filter
# (_media_ids_for_wire) and the wire build (_wire_content) read it -- a
# hand-copied second spelling drifted once already in review: a type added to
# one and not the other means a blob is never prefetched and blob_b64 raises
# "store corruption" for a blob that exists.
_MEDIA_CAPS = {"image": "vision", "audio": "audio", "video": "video"}


def _media_ids_for_wire(rows: list[dict], caps: list[str]) -> list[str]:
    """Blob ids the wire build will need bytes for (schema v7 url sources).
    Cap-excluded media is dropped at the wire, so its bytes are never
    fetched."""
    ids = []
    for row in rows:
        for b in row.get("content_blocks") or []:
            cap = _MEDIA_CAPS.get(b.get("type") or "")
            src = b.get("source") or {}
            if cap not in caps:
                continue
            if src.get("media_id"):
                ids.append(src["media_id"])
            if b.get("type") == "video" and src.get("type") == "frames":
                for frame in src.get("frames") or []:
                    if isinstance(frame, dict) and frame.get("media_id"):
                        ids.append(frame["media_id"])
    return list(dict.fromkeys(ids))


def _wire_content(blocks: list[dict], caps: list[str], dropped: dict,
                  media: dict[str, tuple[str, bytes]]) -> str | list[dict]:
    """Stored content blocks -> OpenAI wire content, dropping cap-excluded
    media (counted in ``dropped``). Text-only messages travel as a plain
    string -- the shape MLX templates see today.

    Blob-backed sources (schema v7: ``media_id`` on a url source) resolve to
    inline bytes from ``media`` -- providers cannot fetch our own relative
    URLs. A referenced blob missing from ``media`` is store corruption and
    raises (ValueError -> 500 before any stream starts), never a silent
    drop."""
    def blob_b64(src: dict) -> tuple[str, str]:
        entry = media.get(src["media_id"])
        if entry is None:
            raise ValueError(f"media blob {src['media_id']} referenced by a message is missing")
        media_type, raw = entry
        import base64
        return media_type, base64.b64encode(raw).decode()

    parts: list[dict] = []
    text_parts: list[str] = []
    for b in blocks:
        btype = b.get("type")
        if btype == "text":
            text_parts.append(b.get("text") or "")
            parts.append({"type": "text", "text": b.get("text") or ""})
        elif btype == "image":
            if _MEDIA_CAPS["image"] not in caps:
                dropped["images"] += 1
                continue
            src = b.get("source") or {}
            if src.get("type") == "url" and src.get("media_id"):
                media_type, b64 = blob_b64(src)
                url = f"data:{media_type};base64,{b64}"
            elif src.get("type") == "url":
                url = src.get("url")
            else:
                url = f"data:{src.get('media_type')};base64,{src.get('data')}"
            budget = {"max_tokens": b["max_tokens"]} if b.get("max_tokens") else {}
            parts.append({"type": "image_url", "image_url": {"url": url, **budget}})
        elif btype == "audio":
            if _MEDIA_CAPS["audio"] not in caps:
                dropped["audio"] += 1
                continue
            src = b.get("source") or {}
            if src.get("type") == "url" and src.get("media_id"):
                media_type, b64 = blob_b64(src)
                input_audio: dict = {"data": b64}
                if "/" in media_type:
                    input_audio["format"] = media_type.split("/", 1)[1]
            elif src.get("type") == "url":
                input_audio = {"url": src.get("url")}
            else:
                input_audio = {"data": src.get("data")}
                media_type = src.get("media_type") or ""
                if "/" in media_type:
                    input_audio["format"] = media_type.split("/", 1)[1]
            parts.append({"type": "input_audio", "input_audio": input_audio})
        elif btype == "video":
            if _MEDIA_CAPS["video"] not in caps:
                dropped["video"] = dropped.get("video", 0) + 1
                continue
            src = b.get("source") or {}
            if src.get("type") == "url" and src.get("media_id"):
                media_type, b64 = blob_b64(src)
                input_video: dict = {"data": b64, "media_type": media_type}
            elif src.get("type") == "url":
                input_video = {"url": src.get("url")}
                if src.get("media_type"):
                    input_video["media_type"] = src.get("media_type")
            elif src.get("type") == "frames":
                frame_urls: list[str] = []
                for frame in src.get("frames") or []:
                    if not isinstance(frame, dict):
                        continue
                    if frame.get("media_id"):
                        media_type, b64 = blob_b64(frame)
                        frame_urls.append(f"data:{media_type};base64,{b64}")
                    elif frame.get("url"):
                        frame_urls.append(frame["url"])
                    elif frame.get("data"):
                        mt = frame.get("media_type") or "image/jpeg"
                        frame_urls.append(f"data:{mt};base64,{frame['data']}")
                input_video = {"frames": frame_urls}
            else:
                input_video = {"data": src.get("data")}
                if src.get("media_type"):
                    input_video["media_type"] = src.get("media_type")
            if src.get("fps") is not None:
                input_video["fps"] = src["fps"]
            parts.append({"type": "input_video", "input_video": input_video})
        # unknown block types are not wire-able; skipped
    has_media = any(p.get("type") != "text" for p in parts)
    if not has_media:
        return "\n".join(text_parts)
    return parts if parts else "\n".join(text_parts)


def _system_media_placement(
    conv: dict,
    rows: list[dict],
    caps: list[str],
) -> Literal["native", "first_user", "dropped"] | None:
    """How conversation system_media will be wired for this model and row list."""
    sys_media = [
        b for b in (conv.get("system_media") or [])
        if isinstance(b, dict) and b.get("type") == "image"
    ]
    if not sys_media:
        return None
    if "system_media" in caps:
        return "native"
    if "vision" in caps and any(r.get("role") == "user" for r in rows):
        return "first_user"
    return "dropped"


def _system_media_ids_for_wire(conv: dict, caps: list[str]) -> list[str]:
    """System-media blob ids needed on the wire (native system_media OR vision first_user hoist)."""
    if "system_media" not in caps and "vision" not in caps:
        return []
    ids = []
    for b in conv.get("system_media") or []:
        src = b.get("source") or {}
        if b.get("type") == "image" and src.get("media_id"):
            ids.append(src["media_id"])
    return list(dict.fromkeys(ids))


def _build_chat_request(conv: dict, rows: list[dict], caps: list[str],
                        model_id: str, overrides: dict, *, continuing: bool,
                        dropped: dict, media: dict[str, tuple[str, bytes]],
                        thinking: dict | None = None,
                        thinking_defaults: tuple[bool, str | None] = (False, None),
                        system_media_blobs: dict[str, tuple[str, bytes]] | None = None) -> ChatRequest:
    """The store IS the request: system prompt + system media + sampler bag + rows."""
    messages: list[ChatMessage] = []
    sys_prompt = conv.get("system_prompt")
    sys_media = conv.get("system_media") or []
    placement = _system_media_placement(conv, rows, caps)
    hoisted_sys_media: list[dict] = []
    if placement == "native":
        sys_blocks: list[dict] = []
        if sys_prompt:
            sys_blocks.append({"type": "text", "text": sys_prompt})
        sys_blocks.extend(sys_media)
        messages.append(ChatMessage(
            role="system",
            content=cast(
                "str | list",
                _wire_content(sys_blocks, caps, dropped, system_media_blobs or {}),
            ),
        ))
    elif placement == "first_user":
        hoisted_sys_media = [
            b for b in sys_media if isinstance(b, dict) and b.get("type") == "image"
        ]
        if sys_prompt:
            messages.append(ChatMessage(role="system", content=sys_prompt))
    elif placement == "dropped":
        dropped["images"] += sum(
            1 for b in sys_media if isinstance(b, dict) and b.get("type") == "image"
        )
        if sys_prompt:
            messages.append(ChatMessage(role="system", content=sys_prompt))
    elif sys_prompt:
        messages.append(ChatMessage(role="system", content=sys_prompt))

    hoisted_used = False
    for row in rows:
        # cast: pydantic validates the dict parts into ContentPart at
        # construction (same shape converters.to_chat_request builds).
        # `thinking` rides along on assistant rows (v1.79.62): the template
        # decides what to render of it (Qwen3.8 keeps every turn's reasoning
        # by default, gemma-4 only the last), and a `continue` from a reply
        # stopped mid-thought resumes INSIDE the block instead of restarting
        # it -- before this the column never reached the wire at all.
        if hoisted_sys_media and not hoisted_used and row["role"] == "user":
            hoisted_used = True
            hoisted_parts = _wire_content(
                hoisted_sys_media, caps, dropped, system_media_blobs or {}
            )
            row_parts = _wire_content(row.get("content_blocks") or [], caps, dropped, media)
            combined_parts: list[dict] = []
            if isinstance(hoisted_parts, list):
                combined_parts.extend(hoisted_parts)
            if isinstance(row_parts, list):
                combined_parts.extend(row_parts)
            elif isinstance(row_parts, str) and row_parts:
                combined_parts.append({"type": "text", "text": row_parts})
            wire_content: str | list = combined_parts
        else:
            wire_content = _wire_content(row.get("content_blocks") or [], caps, dropped, media)
        messages.append(ChatMessage(
            role=row["role"],
            content=cast("str | list", wire_content),
            thinking=(row.get("thinking") or None) if row["role"] == "assistant" else None,
        ))

    params = {**(conv.get("params") or {}), **overrides}
    kwargs = {k: params[k] for k in _SAMPLER_KEYS if params.get(k) is not None}
    for key, cap in _CAP_GATED.items():
        if cap not in caps:
            kwargs.pop(key, None)
    # The VALUE twin of the gate above: a stored depth this model's template
    # does not offer is left off, so the model runs at its own default. v3
    # removes such a value from the document before it could get here
    # (settings.reconcileSettings, v2.0.184); this drop is the safety net for
    # any other client writing params.
    if kwargs.get("reasoning_effort") is not None and check_depth(
            kwargs["reasoning_effort"], thinking,
            enable_thinking=kwargs.get("enable_thinking")):
        kwargs.pop("reasoning_effort")
    # A stored thinking opener applies only to a fresh reply that thinks. It
    # stays on the document (the page keeps it for when thinking is back on)
    # but is left off here: on a continue, or any prompt ending in an
    # assistant turn, and with thinking switched off or at an off depth, the
    # engines refuse it (400); with thinking off only by the model's default
    # (its switch, or a default depth such as `none`), the opener would
    # reopen thinking the page shows as off.
    default_on, default_depth = thinking_defaults
    if kwargs.get("thinking_prefix") is not None and (
            continuing or (rows and rows[-1]["role"] == "assistant")
            or not thinking_runs(kwargs.get("enable_thinking"), kwargs.get("reasoning_effort"),
                                 thinking=thinking, default_on=default_on,
                                 default_depth=default_depth)):
        kwargs.pop("thinking_prefix")

    return ChatRequest(
        model=model_id,
        messages=messages,
        stream=True,
        continue_final_message=True if continuing else None,
        **kwargs,
    )


def _conversation_model(router, conv: dict, overrides: dict):
    """(model id, its config) a conversation runs on, or a 400 saying why not."""
    model_id = overrides.get("model") or conv.get("model_id")
    if not model_id:
        raise HTTPException(status_code=400, detail="Conversation has no model; pick one")
    model_config = router.app_config.get_model_config(model_id)
    if model_config is None:
        raise HTTPException(status_code=400, detail=f"Unknown or disabled model: {model_id}")
    return model_id, model_config


async def _request_from_store(conn, conv: dict, rows: list[dict], model_config,
                              overrides: dict, *, continuing: bool,
                              dropped: dict) -> ChatRequest:
    """The request ``rows`` would send. Generate, preview and warm all build it
    here, so a preview shows and a warm caches exactly what a send feeds."""
    caps = effective_capabilities(model_config)
    # Blob bytes for the wire (schema v7): resolved HERE, before any stream
    # starts, so a missing blob is a clean 500 rather than an in-band error
    # mid-stream. Cap-excluded media never fetches.
    media = await db.get_media_blobs(conn, conv["id"], _media_ids_for_wire(rows, caps))
    sys_media_blobs = await db.get_system_media_blobs(
        conn, "conversation", conv["id"], _system_media_ids_for_wire(conv, caps))
    controls = thinking_controls(model_config)
    try:
        return _build_chat_request(
            conv, rows, caps, model_config.id, overrides,
            continuing=continuing, dropped=dropped, media=media,
            thinking=controls,
            thinking_defaults=thinking_unset(
                config_dict(model_config.config), thinking_capable="thinking" in caps,
                thinking=controls),
            system_media_blobs=sys_media_blobs)
    except ValidationError as e:
        bad = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                        for err in e.errors())
        raise HTTPException(status_code=400, detail=f"Invalid sampler setting: {bad}")
    except ValueError as e:  # referenced blob missing = store corruption
        raise HTTPException(status_code=500, detail=str(e))


def _strip_history_specials(request: ChatRequest, provider) -> None:
    """Remove the model's DECLARED specials from replayed ASSISTANT text.

    Rows are stripped at generation now (v2.0.38 removed the pref that could
    keep them), so this is the SECOND layer rather than the only one -- and it
    stays, because the store IS the request: the next turn replays those rows
    verbatim, and a fast tokenizer
    matches a declared special's STRING and encodes the real control-token id.
    Left alone, an end-of-turn marker inside prior assistant content becomes a
    real turn boundary mid-prompt -- and in `continue` mode the prefill would
    END with one. A display pref that reached the model that way would be a
    generation-settings path wearing a display label (DESIGN.md §6), so the
    strip on REPLAY is what keeps "display-only" true rather than aspirational.

    ASSISTANT rows only: those are the ones this server chose to record
    unstripped. User-authored text keeps the semantics every other API surface
    gives it -- untouched, whatever the user typed or pasted.

    Uses the parser module's own one-shot stripper, so the strip SET and the
    compiled pattern are shared with the streaming filter by construction --
    `reasoning_parser` owns what "declared special" means, and asking it is what
    keeps this path from drifting onto a stale spelling of that set.
    """
    strip = specials_stripper(provider.template_info())
    if strip is None:   # model declares none (gguf routes here too)
        return
    for msg in request.messages:
        if msg.role != "assistant":
            continue
        # The thinking column is model output too, recorded under the same
        # pref, and it replays into the prompt the same way (v1.79.62).
        if msg.thinking:
            msg.thinking = strip(msg.thinking)
        if isinstance(msg.content, str):
            msg.content = strip(msg.content)
            continue
        for part in msg.content or []:
            # getattr/setattr rather than `part.text`: the content union
            # includes Image/AudioContentPart, which have no `text`, and the
            # isinstance guard is on the VALUE so a checker cannot narrow the
            # part from it. Runtime behaviour is unchanged -- getattr already
            # returned None for those -- this just stops a false positive
            # standing in the diagnostics panel, where standing noise is how
            # real findings get skimmed past.
            text = getattr(part, "text", None)
            if isinstance(text, str):
                setattr(part, "text", strip(text))


def _validate_inline_base64_blocks(blocks: list[dict]) -> None:
    """Verify inline base64 payloads decode cleanly before committing a user message."""
    for b in blocks:
        btype = b.get("type")
        src = b.get("source")
        if btype not in ("image", "audio", "video") or not isinstance(src, dict):
            continue
        if src.get("type") == "base64" and src.get("data"):
            try:
                base64.b64decode("".join(src["data"].split()), validate=True)
            except Exception:
                raise ValueError(f"{btype} block carries invalid base64 data")
        elif btype == "video" and src.get("type") == "frames" and isinstance(src.get("frames"), list):
            for frame in src["frames"]:
                if isinstance(frame, dict) and frame.get("data"):
                    try:
                        base64.b64decode("".join(frame["data"].split()), validate=True)
                    except Exception:
                        raise ValueError("video frame carries invalid base64 data")


@generate_router.post(
    "/{conv_id}/generate",
    summary="Generate Into Conversation",
    description="Server-side generation saga: builds the request from the "
                "stored conversation, streams Messages-grammar SSE, persists "
                "the result (completion, abort, and disconnect all persist), "
                "and emits the saved rows as a final heylook_saved event. "
                "One active generation per conversation (409 otherwise).",
)
async def generate_in_conversation(conv_id: str, request: Request, body: GenerateRequest):
    conn = _get_db(request)
    router = request.app.state.router_instance
    request_start_time = time.time()

    if conv_id in _ACTIVE:
        return generation_in_progress_response(
            "A reply is already being generated in this conversation. Wait "
            "for it to finish, or stop it first.")
    # Claim BEFORE the row snapshot, not merely before the provider awaits
    # (second review, 2026-08-13): with the claim first, any message write
    # that passed the CRUD gate earlier has already committed before our
    # snapshot read -- the store's single FIFO writer serializes it -- and
    # any later write 409s. Snapshot-before-claim left an interleaving where
    # a row landed between the two and was destroyed by the positional
    # commit: the exact phone+desktop hole the gate exists to close.
    abort_event = AbortEvent()
    run = _Run(abort_event)
    _ACTIVE[conv_id] = run

    # The ONE releaser, defined WITH the claim rather than 130 lines further
    # down. Every release goes through it so the identity guard cannot be
    # forgotten at a call site, and it has to be in scope for all of them --
    # including the `except BaseException` below, which can fire from anywhere
    # inside the try, and the MODEL_BUSY return, which is above where this used
    # to be defined.
    task_started = False

    def _release_claim(source: str):
        if _ACTIVE.get(conv_id) is run:
            level = logging.DEBUG if source == "run finished" else logging.WARNING
            logger.log(level, f"[CONV-GEN {conv_id[:8]}] claim released by {source}")
            _ACTIVE.pop(conv_id, None)

    try:
        conv = await db.get_conversation(conn, conv_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")

        model_id, model_config = _conversation_model(router, conv, body.overrides)
        caps = effective_capabilities(model_config)

        # -- resolve mode against the stored rows --------------------------
        msgs: list[dict] = conv.get("messages") or []
        saved_user_row: dict | None = None
        continue_row: dict | None = None
        pending_user_content = None

        if body.mode == "append":
            user_content = body.user_content
            if user_content is not None and user_content != "":
                try:
                    norm_user_blocks = db.normalize_blocks(user_content)
                    _validate_inline_base64_blocks(norm_user_blocks)
                except ValueError as e:  # malformed content blocks
                    raise HTTPException(status_code=400, detail=str(e))
                pending_user_content = user_content
                next_pos = (msgs[-1]["position"] + 1) if msgs else 0
                preview_row = {
                    "role": "user",
                    "content_blocks": norm_user_blocks,
                    "position": next_pos,
                }
                prompt_rows = msgs + [preview_row]
                commit_after = next_pos
            else:
                if not msgs:
                    raise HTTPException(status_code=400, detail=(
                        "Nothing to generate from: the conversation is empty and "
                        "no user_content was provided"))
                prompt_rows = msgs
                commit_after = msgs[-1]["position"]
        else:
            if not body.message_id:
                raise HTTPException(status_code=400, detail=f"mode={body.mode} requires message_id")
            anchor = next((m for m in msgs if m["id"] == body.message_id), None)
            if anchor is None:
                raise HTTPException(status_code=404, detail="Anchor message not found")
            if body.mode == "regenerate":
                prompt_rows = [m for m in msgs if m["position"] < anchor["position"]]
                if not prompt_rows:
                    raise HTTPException(status_code=400, detail=(
                        "Cannot regenerate the first message: nothing precedes it"))
                commit_after = anchor["position"] - 1
            else:  # continue
                prompt_rows = [m for m in msgs if m["position"] <= anchor["position"]]
                commit_after = anchor["position"]
                continue_row = anchor

        dropped = {"images": 0, "audio": 0}
        chat_request = await _request_from_store(
            conn, conv, prompt_rows, model_config, body.overrides,
            continuing=continue_row is not None, dropped=dropped)

        # -- provider, capacity, and generator BEFORE committing user_content --
        provider = None
        try:
            provider_get_start = time.time()
            provider = await asyncio.to_thread(router.get_provider, chat_request.model)
            provider_get_ms = (time.time() - provider_get_start) * 1000
            provider.check_capacity()
            # AFTER the provider resolves (it owns template_info) and BEFORE
            # the request is handed over -- see _strip_history_specials.
            _strip_history_specials(chat_request, provider)
            generator = await asyncio.to_thread(
                provider.create_chat_completion, chat_request, abort_event)
        except ModelBusyError as e:
            _release_claim("model busy before the stream started")
            return model_busy_response(e, provider)
        except Exception as e:
            return map_provider_error(e, provider=provider, log_prefix="[CONV-GEN]")

        # Validation, provider resolution, capacity, and generator creation all
        # succeeded: NOW persist the user message so 400/503 retries never
        # create duplicate user rows.
        if pending_user_content is not None:
            try:
                saved_user_row = await db.append_message(
                    conn, conv_id, role="user", content=pending_user_content)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            if saved_user_row is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
            commit_after = saved_user_row["position"]

        # Built from the REQUEST the provider was handed (post-strip), so the
        # parser starts in the state the engine's prompt is in.
        make_parser = parser_factory_for(provider, chat_request)
        sys_placement = _system_media_placement(conv, prompt_rows, caps)
        perf_ctx = {"request_start_time": request_start_time,
                    "provider_get_ms": provider_get_ms,
                    "had_images": any(
                        b.get("type") in ("image", "video")
                        for r in prompt_rows for b in (r.get("content_blocks") or []))
                    or sys_placement in ("native", "first_user")}

        # The generation runs as its own task (single owner of _ACTIVE[conv_id]
        # from spawn through persistence completion) and the response merely
        # subscribes. A client disconnect ends the subscription; the task runs
        # to completion and commits.
        run.task = asyncio.create_task(_pump(conv_id, run, _stream_generate(
            conn, conv_id, generator, request,
            provider=provider, abort_event=abort_event,
            model_id=model_id, mode=body.mode,
            saved_user_row=saved_user_row, continue_row=continue_row,
            commit_after=commit_after, dropped=dropped,
            make_parser=make_parser, stop_sequences=body.stop_sequences,
            perf_ctx=perf_ctx,
            # Blank counts as unset, as it does in the engines.
            thinking_prefix=(chat_request.thinking_prefix
                             if (chat_request.thinking_prefix or "").strip() else None),
        ), release=_release_claim))
        task_started = True
        return StreamingResponse(
            _subscribe(run),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
    finally:
        if not task_started:
            _release_claim("request ended before run task started")


@generate_router.post(
    "/{conv_id}/prompt",
    summary="Render Prompt Preview",
    response_model=PromptPreviewResponse,
    description="What the generate saga would feed the model, as the exact "
                "prompt string (special tokens included), rendered by the "
                "model's own engine: llama-server's /apply-template for gguf, "
                "the tokenizer's chat template for MLX. Same builder, same "
                "rows, same overrides as POST .../generate; nothing is "
                "persisted. 409 when the model is not resident -- rendering "
                "needs its tokenizer or its process, and a preview must "
                "never be the thing that silently loads a model.",
)
async def preview_prompt(conv_id: str, request: Request, body: PromptPreviewRequest):
    conn = _get_db(request)
    router = request.app.state.router_instance

    conv = await db.get_conversation(conn, conv_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    model_id, model_config = _conversation_model(router, conv, body.overrides)
    caps = effective_capabilities(model_config)

    msgs: list[dict] = list(conv.get("messages") or [])
    edits = dict(body.edits or {})
    edited_id = edits.pop("message_id", None)

    def overlay(row: dict) -> dict:
        row = dict(row)
        if "content" in edits:
            # The editor sends a BLOCK LIST when the row it is editing holds
            # media, and a plain string otherwise. Coercing everything to one
            # text block (what this did until v2.0.15) silently dropped the
            # images from the preview, so a row whose generation WOULD carry a
            # picture rendered as if it carried none -- the preview lying about
            # exactly the thing it exists to show. normalize_blocks validates,
            # so a malformed block list is a 400 here rather than a corrupt
            # render.
            try:
                row["content_blocks"] = db.normalize_blocks(edits.get("content"))
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        if "thinking" in edits:
            row["thinking"] = edits.get("thinking") or None
        return row

    if edited_id is not None:
        if not any(m["id"] == edited_id for m in msgs):
            raise HTTPException(status_code=404, detail="Edited message not found")
        msgs = [overlay(m) if m["id"] == edited_id else m for m in msgs]
    continue_row: dict | None = None
    if body.mode == "append":
        if body.user_content is not None and body.user_content != "":
            try:
                blocks = db.normalize_blocks(body.user_content)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            msgs.append({"role": "user", "content_blocks": blocks,
                         "position": (msgs[-1]["position"] + 1) if msgs else 0})
        if not msgs:
            raise HTTPException(status_code=400, detail=(
                "Nothing to render: the conversation is empty and no user_content was provided"))
        prompt_rows = msgs
    else:
        if not body.message_id:
            raise HTTPException(status_code=400, detail=f"mode={body.mode} requires message_id")
        anchor = next((m for m in msgs if m["id"] == body.message_id), None)
        if anchor is None:
            raise HTTPException(status_code=404, detail="Anchor message not found")
        if body.mode == "regenerate":
            prompt_rows = [m for m in msgs if m["position"] < anchor["position"]]
            if not prompt_rows:
                raise HTTPException(status_code=400, detail=(
                    "Cannot regenerate the first message: nothing precedes it"))
        else:
            # No message_id in `edits` = the anchor is the edited row.
            if edited_id is None:
                anchor = overlay(anchor)
            prompt_rows = [m for m in msgs if m["position"] < anchor["position"]] + [anchor]
            continue_row = anchor

    dropped = {"images": 0, "audio": 0}
    chat_request = await _request_from_store(
        conn, conv, prompt_rows, model_config, body.overrides,
        continuing=continue_row is not None, dropped=dropped)

    # Resident only. router.get_provider would LOAD the model, and a preview
    # that costs a multi-GB load (and possibly evicts the resident one) is a
    # generation-settings action wearing a display label.
    provider = router.get_loaded_models().get(model_id)
    if provider is None:
        raise HTTPException(status_code=409, detail=(
            f"{model_id} is not loaded -- load it to preview its exact prompt"))
    _strip_history_specials(chat_request, provider)
    # Counted off the REQUEST, so it is what the model actually receives --
    # cap-dropped media is already gone by here and is reported separately.
    unrendered = {"images": 0, "audio": 0}
    if not getattr(provider, "render_prompt_represents_media", False):
        for m in chat_request.messages:
            if not isinstance(m.content, list):
                continue
            for part in m.content:
                ptype = getattr(part, "type", None)
                if ptype == "image_url":
                    unrendered["images"] += 1
                elif ptype == "input_audio":
                    unrendered["audio"] += 1
                elif ptype == "input_video":
                    unrendered["video"] = unrendered.get("video", 0) + 1
    if not (unrendered["images"] or unrendered["audio"] or unrendered.get("video")):
        unrendered = {}
    try:
        prompt = await asyncio.to_thread(provider.render_prompt, chat_request)
    except InvalidGenerationRequest as e:
        raise HTTPException(status_code=400, detail=str(e))
    except NotImplementedError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[CONV-GEN] prompt preview failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    # The request decides the continuation shape (ChatRequest.resumes_thinking,
    # the same predicate the provider and the parser selection read), asked
    # AFTER the specials strip so a thinking column that was all markers
    # reads the same here as it does on the engine.
    return PromptPreviewResponse(
        prompt=prompt, model_id=model_id, provider=model_config.provider,
        mode=body.mode,
        continuation=(None if continue_row is None
                      else "thinking" if chat_request.resumes_thinking() else "content"),
        dropped_media=dropped, unrendered_media=unrendered, char_count=len(prompt),
        system_media_placement=_system_media_placement(conv, prompt_rows, caps),
        markers=sorted((t for t in provider.added_tokens() if t in prompt),
                       key=lambda t: (-len(t), t)),
    )


class ConversationWarmRequest(BaseModel):
    # The overrides the next generate will carry (same allowlist and gates).
    overrides: dict = Field(default_factory=dict)
    # Media blocks attached to the message being written, in send order. The
    # prefill then runs to where that message's text starts.
    staged: list[dict] = Field(default_factory=list)


class DraftWarmRequest(ConversationWarmRequest):
    """A conversation that has not been created: what its create would carry."""
    model_id: str | None = None
    system_prompt: str | None = None
    system_media: list[dict] | None = None
    params: SamplerParams = Field(default_factory=dict)


async def _warm(request: Request, conv: dict, body: ConversationWarmRequest):
    """Prefill ``conv`` plus the staged media as the next send would feed them."""
    started = time.perf_counter()
    router = request.app.state.router_instance
    request_id = resolve_request_id(request.headers.get("x-request-id"), prefix="warm")
    model_id, model_config = _conversation_model(router, conv, body.overrides)
    provider, reason = background_provider(router, model_id)
    if provider is None:
        return skipped(request_id, model_id, reason)
    if is_generating(conv["id"]):
        return skipped(request_id, model_id, "busy")
    rows: list[dict] = list(conv.get("messages") or [])
    try:
        staged = [b for b in db.normalize_blocks(body.staged) if b["type"] in _MEDIA_CAPS]
        _validate_inline_base64_blocks(staged)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if staged:
        rows.append({"role": "user", "content_blocks": staged})
    if not rows and not conv.get("system_prompt") and not conv.get("system_media"):
        return skipped(request_id, model_id, "nothing_to_warm")

    chat_request = await _request_from_store(
        _get_db(request), conv, rows, model_config, body.overrides,
        continuing=False, dropped={"images": 0, "audio": 0})
    chat_request.warm_only = True
    chat_request.background = True
    chat_request.open_final_user_turn = bool(staged)
    if staged or not rows or rows[-1]["role"] != "user":
        chat_request.thinking_prefix = None  # opens a reply; this stops before one
    _strip_history_specials(chat_request, provider)

    abort_event = AbortEvent()
    try:
        with track_request(request_id, abort_event):
            return await run_warm(provider, chat_request, request_id, abort_event, started=started)
    except Exception as e:
        return map_provider_error(e, provider=provider, log_prefix="[CONV-WARM]")


@generate_router.post(
    "/warm",
    summary="Warm A New Conversation",
    response_model=CacheWarmResponse,
    description="POST /{id}/warm for a conversation that has not been created yet: "
                "prefills the system prompt and any staged media its first message "
                "will carry. Persists nothing.",
)
async def warm_draft(request: Request, body: DraftWarmRequest):
    try:
        media = await db.inline_system_media(_get_db(request), body.system_media)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return await _warm(request, {
        "id": "", "model_id": body.model_id, "system_prompt": body.system_prompt,
        "system_media": media, "params": body.params, "messages": []}, body)


@generate_router.post(
    "/{conv_id}/warm",
    summary="Warm A Conversation",
    response_model=CacheWarmResponse,
    description="Prefill this conversation as the next send would feed it, so the "
                "reply starts sooner after its prompt, thinking setting or history "
                "changed. `staged` adds media attached to a message still being "
                "written. Always a background warm (see POST /v1/cache/warm): it "
                "answers `skipped` unless the model is loaded and idle, and any real "
                "request stops it and continues from what it finished. Persists nothing.",
)
async def warm_conversation(conv_id: str, request: Request, body: ConversationWarmRequest):
    conv = await db.get_conversation(_get_db(request), conv_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return await _warm(request, conv, body)


@generate_router.get(
    "/{conv_id}/generate",
    summary="Is A Generation Running",
    description="Whether a generation is running for this conversation right "
                "now. Cheap on purpose (no store read): a client that lost its "
                "subscription to a run asks this until the run ends, then "
                "fetches the conversation once. An unknown id answers false.",
)
async def generation_status(conv_id: str):
    return {"conversation_id": conv_id, "generating": is_generating(conv_id)}


@generate_router.delete(
    "/{conv_id}/generate",
    summary="Stop Active Generation",
    description="Abort the generation currently streaming into this "
                "conversation. The partial output is persisted (same "
                "contract as the Stop button). 404 if none is active.",
)
async def stop_generation(conv_id: str):
    run = _ACTIVE.get(conv_id)
    if run is None:
        raise HTTPException(status_code=404, detail="No active generation for this conversation")
    run.abort_event.set()
    return {"status": "stopping", "conversation_id": conv_id}


@generate_router.post(
    "/{conv_id}/generate/reasoning-end",
    summary="End Reasoning Early",
    description="Signal the active generation on this conversation to close "
                "its open thinking block at the next token boundary and "
                "transition to content generation. 404 if none is active.",
)
async def end_conversation_reasoning(conv_id: str):
    run = _ACTIVE.get(conv_id)
    if run is None:
        raise HTTPException(status_code=404, detail="No active generation for this conversation")
    run.abort_event.end_reasoning()
    # Same shape as POST /v1/requests/{id}/reasoning-end: a count of runs
    # signalled (one generation per conversation, so 1), not a claim that the
    # thinking block closed.
    return {"signalled": 1, "conversation_id": conv_id}


# ---------------------------------------------------------------------------
# Streaming + persistence
# ---------------------------------------------------------------------------

async def _persist_result(conn, conv_id: str, *,
                          continue_row: dict | None, commit_after: int,
                          content: str, thinking: str | None,
                          model_id: str | None) -> dict | None:
    """Commit the generation outcome atomically (truncate + write together).

    ``model_id`` stamps a FRESH assistant row only. A continuation keeps the
    anchor's original stamp: the merged row was co-written, and any single
    stamp would misattribute half of it (see replace_tail_with_update)."""
    if continue_row is not None:
        existing_blocks = continue_row.get("content_blocks")
        if isinstance(existing_blocks, list) and any(
            isinstance(b, dict) and b.get("type") != "text" for b in existing_blocks
        ):
            combined: str | list[dict] = [dict(b) for b in existing_blocks if isinstance(b, dict)]
            if combined and combined[-1].get("type") == "text":
                combined[-1] = {**combined[-1], "text": (combined[-1].get("text") or "") + content}
            elif content:
                combined.append({"type": "text", "text": content})
        else:
            combined = (continue_row.get("content") or "") + content
        combined_thinking = None
        new_thinking = thinking or ""
        if continue_row.get("thinking") or new_thinking:
            combined_thinking = (continue_row.get("thinking") or "") + new_thinking
        return await db.replace_tail_with_update(
            conn, conv_id, commit_after, continue_row["id"],
            content=combined, thinking=combined_thinking)
    return await db.replace_tail_with_message(
        conn, conv_id, commit_after,
        role="assistant", content=content, thinking=thinking, model_id=model_id)


async def _stream_generate(conn, conv_id, generator, http_request, *,
                           provider, abort_event, model_id, mode,
                           saved_user_row, continue_row, commit_after,
                           dropped, make_parser, perf_ctx,
                           stop_sequences=None,
                           thinking_prefix: str | None = None) -> AsyncGenerator[str, None]:
    message_id = f"msg_{uuid.uuid4().hex[:16]}"
    # ONE factory, both parsers: the streamed split and the persisted split
    # must be built the same way or the row would disagree with what was
    # rendered. Every input is the request's own answer (parser_factory_for),
    # never re-derived from the row here.
    translator = StreamingEventTranslator(
        message_id, model_id, thinking_parser=make_parser(),
        stop_sequences=stop_sequences)

    yield translator.message_start_event()

    telemetry = ChunkTelemetry()
    outcome = StreamOutcome()
    end_reason = "complete"
    error_message: str | None = None
    persisted = False
    perf_recorded = False

    def _duration_kwargs(end_ts: float) -> dict[str, int | None]:
        req_start = perf_ctx["request_start_time"] if perf_ctx else None
        thinking_ms = content_ms = None
        if translator.thinking_start is not None:
            t_end = translator.thinking_end or end_ts
            thinking_ms = int((t_end - translator.thinking_start) * 1000)
        if translator.content_start is not None:
            content_ms = int((end_ts - translator.content_start) * 1000)
        return {
            "request_duration_ms": (
                int((end_ts - req_start) * 1000) if req_start is not None else None
            ),
            "generation_duration_ms": int((end_ts - translator.start_time) * 1000),
            "thinking_duration_ms": thinking_ms,
            "content_duration_ms": content_ms,
        }

    def split_final():
        # A FRESH parser over the accumulated text: parser output is
        # chunk-invariant (TestParserInvariants), so this equals what the
        # translator streamed -- cut at the stop sequence the same way
        # (stop_sequences.truncate is the filter's one-shot form).
        content, thinking = parse_reasoning(outcome.full_text, make_parser())
        if stop_sequences:
            content, _ = truncate_at_stop(content, stop_sequences)
        return content, merge_presplit_thinking(outcome.pre_thinking, thinking)

    async def persist(durations: dict[str, int | None] | None = None):
        content, thinking = split_final()
        if not content and not thinking:
            return None  # nothing generated: the thread stays untouched
        row = await _persist_result(
            conn, conv_id, continue_row=continue_row,
            commit_after=commit_after, content=content, thinking=thinking,
            model_id=model_id)
        if row is not None:
            # The row the client adopts carries its stats line (plan W5),
            # and so does every later read of it. Best-effort: a stats
            # write that fails loses the line, never the message.
            stats = message_stats(telemetry, **(durations or _duration_kwargs(time.time())))
            try:
                await db.set_message_stats(conn, conv_id, row["id"], stats)
                row["stats"] = stats
            except Exception:
                logger.warning(f"[CONV-GEN {conv_id[:8]}] message stats not kept", exc_info=True)
        return row

    try:
        async with aclosing(translate_stream(
                generator, translator, telemetry, outcome,
                http_request=http_request, abort_event=abort_event,
                abort_on_disconnect=False,
                log_prefix=f"[CONV-GEN {conv_id[:8]}] ",
                # The opener this reply's thinking began with: streamed and
                # saved with it, so a later turn that keeps prior thinking
                # replays what the model really thought, not its tail.
                lead_thinking=thinking_prefix)) as sse_stream:
            async for event_str in sse_stream:
                yield event_str
        if outcome.error == "invalid":
            if perf_ctx and not perf_recorded:
                _record_perf(perf_ctx, translator, telemetry, model_id, success=False)
                perf_recorded = True
            return  # nothing generated, nothing to persist
        if outcome.error == "failed":
            # a partial that exists is persisted, not vanished
            end_reason, error_message = "error", outcome.error_message
        elif outcome.aborted:
            # heylook_saved says "aborted"; the shared loop already made the
            # SSE grammar say so too (max_tokens, never end_turn).
            end_reason = "aborted"

        for event_str in translator.flush():
            yield event_str
        end_ts = time.time()
        durations = _duration_kwargs(end_ts)
        if end_reason != "error":
            yield translator.message_delta_event()
            # Passes its telemetry now (v1.79.58). This route shares the
            # Messages grammar with /v1/messages but called this bare, so its
            # performance object carried durations alone while the other
            # carried the full set -- the same per-path divergence
            # TestStopReasonHasOneMapper exists for, on the payload next door.
            yield translator.message_stop_event(
                telemetry,
                request_start_time=perf_ctx["request_start_time"] if perf_ctx else None)

        saved_row = await persist(durations)
        persisted = True

        saved_rows = [r for r in (saved_user_row, saved_row) if r]
        payload = {
            "type": "heylook_saved",
            "conversation_id": conv_id,
            "mode": mode,
            "end_reason": end_reason,
            "messages": saved_rows,
            "dropped_media": dropped,
            # The SAME builder message_stop uses (plan W5): the per-message
            # stats the client adopts with these rows are the performance
            # object's fields, not a hand-kept second copy.
            "timing": build_performance(telemetry, **durations),
        }
        if error_message:
            payload["error"] = error_message
        yield f"event: heylook_saved\ndata: {json_codec.dumps(payload)}\n\n"

        if perf_ctx and not perf_recorded:
            _record_perf(
                perf_ctx,
                translator,
                telemetry,
                model_id,
                success=(end_reason == "complete"),
            )
            perf_recorded = True
    finally:
        if perf_ctx and not perf_recorded:
            _record_perf(perf_ctx, translator, telemetry, model_id, success=False)
            perf_recorded = True
        if not persisted:
            # Complete partial persistence inline while _ACTIVE[conv_id] is
            # still held by _pump, shielded from task cancellation so a
            # concurrent message write can never race with positional commit.
            with anyio.CancelScope(shield=True):
                try:
                    row = await persist()
                    persisted = True
                    if row is not None:
                        logger.info(f"[CONV-GEN {conv_id[:8]}] partial persisted on generator close")
                except Exception:
                    logger.warning(f"[CONV-GEN {conv_id[:8]}] close persistence failed", exc_info=True)


def _record_perf(perf_ctx, translator, telemetry, model_id, *, success: bool = True):
    now = time.time()
    total_ms = (now - perf_ctx["request_start_time"]) * 1000
    gen_tokens = translator.completion_tokens or (translator.thinking_tokens + translator.content_tokens)
    gen_time_s = now - translator.start_time
    tps = headline_tps(telemetry.generation_tps, gen_tokens, gen_time_s, telemetry.queue_wait_ms)
    get_perf_collector().record_request(RequestEvent(
        timestamp=now,
        model=model_id,
        success=bool(success),
        total_ms=total_ms,
        model_load_ms=perf_ctx["provider_get_ms"] if perf_ctx["provider_get_ms"] >= 100 else 0.0,
        token_generation_ms=gen_time_s * 1000,
        prompt_tokens=translator.prompt_tokens,
        completion_tokens=gen_tokens,
        tokens_per_second=0.0 if (not success and gen_tokens == 0) else tps,
        had_images=perf_ctx.get("had_images", False),
        was_streaming=True,
        queue_wait_ms=round(telemetry.queue_wait_ms, 1),
        prompt_tps=telemetry.prompt_tps,
        **RequestEvent.report_fields(telemetry),
    ))
