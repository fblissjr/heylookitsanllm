# src/heylook_llm/messages_api.py
#
# /v1/messages endpoint -- Anthropic Messages-inspired API.
#
# Uses the existing provider infrastructure via converters:
#   MessageCreateRequest -> to_chat_request() -> ChatRequest -> provider
#   provider response -> from_openai_response_dict() -> MessageResponse
#
# Streaming uses StreamingEventTranslator to emit structured SSE events
# instead of the flat OpenAI chat.completion.chunk format.

import asyncio
import json
import logging
import time
import uuid
from contextlib import aclosing, closing
from dataclasses import dataclass, field
from typing import AsyncGenerator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from heylook_llm.providers.abort import AbortEvent
from heylook_llm.providers.base import GenerationFailed, InvalidGenerationRequest
from heylook_llm.busy_response import map_provider_error, model_busy_response
from heylook_llm.providers.common.generation_gate import ModelBusyError
from heylook_llm import json_codec
from heylook_llm.request_registry import resolve_request_id, track_request, tracked_stream
from heylook_llm.schema.converters import (
    from_openai_response_dict,
    to_chat_request,
    to_stop_reason,
    warm_to_chat_request,
)
from heylook_llm.schema.messages import (
    CacheWarmRequest,
    CacheWarmResponse,
    MessageBranchesCreateRequest,
    MessageBranchesResponse,
    MessageCreateRequest,
)
from heylook_llm.schema.responses import MessageResponse
from heylook_llm.perf_collector import (
    ChunkTelemetry,
    RequestEvent,
    get_perf_collector,
    build_performance,
    headline_tps,
    usage_counts,
)
from heylook_llm.schema.content_blocks import ImageBlock, VideoBlock
from heylook_llm.tool_calling import openai_tool_call_to_anthropic
from heylook_llm.reasoning_parser import (
    merge_presplit_thinking,
    parse_reasoning,
    PassThroughParser,
    parser_factory_for,
)
from heylook_llm.thinking_parser import StreamingThinkingParser
from heylook_llm.stop_sequences import StopSequenceFilter, truncate as truncate_at_stop

messages_router = APIRouter(
    prefix="/v1",
    tags=["Messages API"],
)


# ---------------------------------------------------------------------------
# StreamingEventTranslator
# ---------------------------------------------------------------------------

class StreamingEventTranslator:
    """State machine that translates provider token chunks into structured SSE events.

    Tracks the current content block (thinking vs text) and emits
    content_block_start / content_block_delta / content_block_stop events
    as needed.

    Event sequence:
      message_start -> [content_block_start -> content_block_delta* -> content_block_stop]*
                    -> message_delta -> message_stop
    """

    def __init__(self, message_id: str, model: str, thinking_parser=None,
                 stop_sequences=None, tool_filter=None):
        self.message_id = message_id
        self.model = model
        self.block_index = -1
        self.current_block_type: str | None = None
        # Format-aware parser injected per model (select_reasoning_parser);
        # the <think>-marker parser stays the default for direct constructions.
        self.thinking_parser = thinking_parser if thinking_parser is not None else StreamingThinkingParser()
        # Post-thinking tool-call extractor (MLX inline tool markers -> tool_use
        # blocks; None on GGUF where llama-server parses them natively).
        self._tool_filter = tool_filter

        # Counters
        self.thinking_tokens = 0
        self.content_tokens = 0
        self.prompt_tokens = 0  # the WHOLE prompt (ChunkTelemetry's)
        self.completion_tokens = 0
        self.cache = None  # the request's CacheReport, copied from telemetry
        self.stop_reason: str = "end_turn"
        # Client stop sequences (stop_sequences.py): matched against the
        # reply text only. `stopped` tells the route to end the generation;
        # everything after the match is dropped here, on every engine.
        self._stop = StopSequenceFilter(stop_sequences) if stop_sequences else None
        self.stop_sequence: str | None = None
        self.stopped = False

        # Timing
        self.start_time = time.time()
        self.thinking_start: float | None = None
        self.thinking_end: float | None = None
        self.content_start: float | None = None

    # -- SSE helpers --------------------------------------------------------

    @staticmethod
    def _sse(event_type: str, data: dict) -> str:
        return f"event: {event_type}\ndata: {json_codec.dumps(data)}\n\n"

    # -- Public API ---------------------------------------------------------

    def message_start_event(self) -> str:
        """Emit the initial message_start SSE event."""
        msg_shell = {
            "id": self.message_id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [],
            "usage": {"input_tokens": self.prompt_tokens, "output_tokens": 0},
        }
        return self._sse("message_start", {"type": "message_start", "message": msg_shell})

    def process_chunk(self, text: str, token_id: int | None = None) -> list[str]:
        """Process a generation chunk and return SSE event strings."""
        events = []
        deltas = self.thinking_parser.process_chunk(text, token_id=token_id)

        for delta_type, delta_text in deltas:
            events.extend(self._emit_delta(delta_type, delta_text))

        return events

    def process_presplit_thinking(self, text: str) -> list[str]:
        """Emit pre-split reasoning (GenerationChunk.thinking) straight to the
        thinking block, bypassing the text parser -- the engine already did
        the split, re-parsing another engine's output is how markers leak."""
        return self._emit_delta("thinking", text)

    def _emit_delta(self, delta_type: str, delta_text: str) -> list[str]:
        """Block bookkeeping shared by parser output and pre-split thinking."""
        if not delta_text or self.stopped:
            return []
        events = []
        block_type = "thinking" if delta_type == "thinking" else "text"
        if block_type == "text" and self._tool_filter is not None:
            safe_text, extracted = self._tool_filter.feed(delta_text)
            if safe_text:
                events.extend(self._emit_text_or_thinking("text", safe_text))
            if extracted and not self.stopped:
                events.extend(self._emit_tool_blocks(extracted))
            return events
        return self._emit_text_or_thinking(block_type, delta_text)

    def _emit_text_or_thinking(self, block_type: str, delta_text: str) -> list[str]:
        if not delta_text or self.stopped:
            return []
        events = []
        if self._stop is not None:
            if block_type == "text":
                delta_text = self._stop.feed(delta_text)
                if self._stop.matched is not None:
                    self.stopped = True
                    self.stop_sequence = self._stop.matched
                    self.stop_reason = to_stop_reason("stop_sequence")
                if not delta_text:
                    return []
            elif self.current_block_type == "text":
                # Text is ending without a match: send what was held back.
                held = self._stop.flush()
                if held:
                    events.append(self._block_delta("text", held))

        # Start a new block if type changed
        if block_type != self.current_block_type:
            # Close previous block
            if self.current_block_type is not None:
                events.append(self._block_stop())
            # Open new block
            events.append(self._block_start(block_type))

        # Emit delta
        events.append(self._block_delta(block_type, delta_text))

        # Track timing + counts
        if block_type == "thinking":
            if self.thinking_start is None:
                self.thinking_start = time.time()
            self.thinking_tokens += 1
        else:
            if self.thinking_start is not None and self.thinking_end is None:
                self.thinking_end = time.time()
            if self.content_start is None:
                self.content_start = time.time()
            self.content_tokens += 1

        return events

    def flush(self) -> list[str]:
        """Flush remaining parser state and close any open block."""
        events = []
        for delta_type, text in self.thinking_parser.flush():
            if self.stopped:
                break
            if text:
                events.extend(self._emit_delta(delta_type, text))

        if self._tool_filter is not None and not self.stopped:
            rem_text, extracted = self._tool_filter.flush()
            if rem_text:
                events.extend(self._emit_text_or_thinking("text", rem_text))
            if extracted and not self.stopped:
                events.extend(self._emit_tool_blocks(extracted))

        # The reply ended without a match: the held-back tail is reply text.
        if self._stop is not None and not self.stopped:
            held = self._stop.flush()
            if held:
                if self.current_block_type != "text":
                    if self.current_block_type is not None:
                        events.append(self._block_stop())
                    events.append(self._block_start("text"))
                events.append(self._block_delta("text", held))

        # Close last block
        if self.current_block_type is not None:
            events.append(self._block_stop())
            self.current_block_type = None

        return events

    def _emit_tool_blocks(self, tool_calls: list[dict]) -> list[str]:
        if not tool_calls:
            return []
        events = []
        if self.current_block_type is not None:
            events.append(self._block_stop())
            self.current_block_type = None
        for tc in tool_calls:
            anth = openai_tool_call_to_anthropic(tc)
            self.block_index += 1
            events.append(self._sse("content_block_start", {
                "type": "content_block_start",
                "index": self.block_index,
                "content_block": {
                    "type": "tool_use",
                    "id": anth["id"],
                    "name": anth["name"],
                    "input": {},
                },
            }))
            events.append(self._sse("content_block_delta", {
                "type": "content_block_delta",
                "index": self.block_index,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": json_codec.dumps(anth["input"]),
                },
            }))
            events.append(self._block_stop())
        self.stop_reason = to_stop_reason("tool_calls")
        return events

    def emit_tool_calls(self, tool_calls: list[dict]) -> list[str]:
        """Emit Anthropic tool_use SSE blocks for completed tool calls."""
        if not tool_calls:
            return []
        events = self.flush()
        events.extend(self._emit_tool_blocks(tool_calls))
        return events

    def message_delta_event(self) -> str:
        """Emit message_delta with stop reason and usage."""
        output_tokens = self.completion_tokens or (self.thinking_tokens + self.content_tokens)
        input_tokens, cache_read = usage_counts(self.prompt_tokens, self.cache)
        usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        if cache_read is not None:
            usage["cache_read_input_tokens"] = cache_read
        if self.thinking_tokens:
            usage["thinking_tokens"] = self.thinking_tokens
            usage["content_tokens"] = self.content_tokens
        return self._sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": self.stop_reason,
                      **({"stop_sequence": self.stop_sequence} if self.stop_sequence else {})},
            "usage": usage,
        })

    def message_stop_event(
        self,
        telemetry: "ChunkTelemetry | None" = None,
        *,
        request_start_time: float | None = None,
    ) -> str:
        """Emit terminal ``message_stop`` with the performance object.

        Takes the TELEMETRY, not a pre-built ``timing`` dict. That is the
        change: a caller-supplied dict was where the drift entered, because
        each of the two builders on this wire spelled the same fields
        differently and no test could see it (any test supplies its own dict,
        so it asserts "given declared keys, the output is declared" and stays
        green through the bug). The spelling now lives once, in
        ``perf_collector.build_performance``.

        ``request_start_time`` is optional because not every caller has one --
        ``/v1/conversations/{id}/generate`` does, ``/v1/messages`` does, a bare
        translator constructed in a test does not. When it is absent the
        request span is simply not reported, which under this wire's contract
        means exactly what it says: not measurable here.
        """
        end_time = time.time()
        thinking_ms = content_ms = None
        if self.thinking_start is not None:
            t_end = self.thinking_end or end_time
            thinking_ms = int((t_end - self.thinking_start) * 1000)
        if self.content_start is not None:
            content_ms = int((end_time - self.content_start) * 1000)

        perf = build_performance(
            telemetry if telemetry is not None else ChunkTelemetry(),
            # The translator's own clock starts when the stream does, which is
            # AFTER get_provider -- so it is the generation span, never the
            # request span. Naming it that way is the fix: it used to be
            # reported as `total_duration_ms`, the same key the non-streaming
            # builder filled from request arrival.
            generation_duration_ms=int((end_time - self.start_time) * 1000),
            request_duration_ms=(int((end_time - request_start_time) * 1000)
                                 if request_start_time is not None else None),
            thinking_duration_ms=thinking_ms,
            content_duration_ms=content_ms,
        )
        return self._sse("message_stop", {"type": "message_stop", "performance": perf})

    # -- Private helpers ----------------------------------------------------

    def _block_start(self, block_type: str) -> str:
        self.block_index += 1
        self.current_block_type = block_type
        # Anthropic opens a block with its content field present and empty
        # ({"type":"text","text":""}), so a client that accumulates into
        # content_block has something to accumulate into.
        content_block = {"type": block_type}
        if block_type == "thinking":
            content_block["thinking"] = ""
            content_block["text"] = ""
        else:
            content_block["text"] = ""
        return self._sse("content_block_start", {
            "type": "content_block_start",
            "index": self.block_index,
            "content_block": content_block,
        })

    def _block_stop(self) -> str:
        return self._sse("content_block_stop", {
            "type": "content_block_stop",
            "index": self.block_index,
        })

    def _block_delta(self, block_type: str, text: str) -> str:
        if block_type == "thinking":
            # Anthropic's thinking_delta carries `thinking`, not `text`. Both
            # go out: `thinking` is the conformant field a Messages client
            # reads, `text` is what v3's streaming.js reads today. Dropping
            # `text` here would blank the reasoning pane on notebook and
            # explore, so it stays until those readers move.
            delta = {"type": "thinking_delta", "thinking": text, "text": text}
        else:
            delta = {"type": "text_delta", "text": text}
        return self._sse("content_block_delta", {
            "type": "content_block_delta",
            "index": self.block_index,
            "delta": delta,
        })


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

def _refuse_unoffered_depth(router, chat_request) -> None:
    """A thinking depth the model's template does not offer is a 400 BEFORE
    any stream opens and before any load (plan W2). The provider checks
    again inside the cascade; this is the half that keeps it out of a 200.
    Detection reads files only, so it answers for unloaded models."""
    value = chat_request.reasoning_effort
    model_id = chat_request.model
    if value is None or not model_id:
        return
    model_config = router.app_config.get_model_config(model_id)
    if model_config is None:
        return  # routing reports the unknown model with its own 400
    from heylook_llm.providers.contract import thinking_controls
    from heylook_llm.thinking_controls import check_depth

    why = check_depth(
        value,
        thinking_controls(model_config),
        enable_thinking=chat_request.enable_thinking,
    )
    if why:
        raise HTTPException(status_code=400, detail=why)


@messages_router.post(
    "/cache/warm",
    summary="Warm Prompt Prefix Cache",
    description=(
        "Prefill a prompt prefix into the loaded model's in-memory prefix cache "
        "without generating tokens. Supports system-only warm (`messages: []` with "
        "`system`), open trailing user turns (`open_final_user_turn: true`, "
        "checkpointing right after `<|vision_end|>` or user prefix text so "
        "recurrent/DeltaNet caches overlap visual prefill with parallel STT), "
        "and cooperative cancellation via `X-Request-ID` + `DELETE /v1/requests/{id}`."
    ),
    response_model=CacheWarmResponse,
)
async def warm_cache(request: Request, warm_request: CacheWarmRequest):
    request_id = resolve_request_id(
        request.headers.get("x-request-id"), prefix="warm"
    )
    abort_event = AbortEvent()
    with track_request(request_id, abort_event):
        return await _warm_cache(request, warm_request, request_id, abort_event)


async def _warm_cache(
    request: Request,
    warm_request: CacheWarmRequest,
    request_id: str,
    abort_event: AbortEvent,
):
    router = request.app.state.router_instance
    started = time.perf_counter()

    if not warm_request.messages and not warm_request.system:
        raise HTTPException(
            status_code=400,
            detail="Nothing to warm: provide `system` or at least one message.",
        )
    if warm_request.open_final_user_turn and (
        not warm_request.messages or warm_request.messages[-1].role != "user"
    ):
        raise HTTPException(
            status_code=400,
            detail="`open_final_user_turn=true` requires `messages` to end with a `user` message.",
        )
    warm_prefix = getattr(warm_request.thinking, "prefix", None)
    if warm_prefix:
        if warm_request.open_final_user_turn:
            raise HTTPException(
                status_code=400,
                detail="`thinking.prefix` cannot be combined with `open_final_user_turn=true`.",
            )
        if not warm_request.messages or warm_request.messages[-1].role != "user":
            raise HTTPException(
                status_code=400,
                detail="`thinking.prefix` on /v1/cache/warm requires `messages` to end with a `user` message.",
            )

    try:
        chat_request = warm_to_chat_request(warm_request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    _refuse_unoffered_depth(router, chat_request)

    provider = None
    try:
        provider = await asyncio.to_thread(router.get_provider, chat_request.model)
        provider.check_capacity()
        generator = await asyncio.to_thread(
            provider.create_chat_completion, chat_request, abort_event
        )
    except ModelBusyError as e:
        return model_busy_response(e, provider)
    except Exception as e:
        return map_provider_error(e, provider=provider, log_prefix="[CACHE WARM]")

    telemetry = ChunkTelemetry()

    def consume():
        with closing(generator):
            for chunk in generator:
                telemetry.absorb(chunk)

    from heylook_llm.streaming_utils import run_on_pinned_worker

    try:
        await run_on_pinned_worker(consume, abort_event=abort_event)
    except InvalidGenerationRequest as e:
        raise HTTPException(status_code=400, detail=str(e))
    except GenerationFailed as e:
        raise HTTPException(status_code=500, detail=str(e))

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    cache_rep = telemetry.cache
    prompt_tokens = int(getattr(cache_rep, "prompt_tokens", None) or telemetry.prompt_tokens or 0)
    cached_tokens = int(getattr(cache_rep, "cached_tokens", 0) or 0)
    processed_tokens = (
        int(cache_rep.processed_tokens)
        if cache_rep is not None
        else max(0, prompt_tokens - cached_tokens)
    )
    outcome = (
        cache_rep.outcome
        if cache_rep is not None
        else ("reused" if cached_tokens > 0 else "cold")
    )
    resp = CacheWarmResponse(
        status="aborted" if abort_event.is_set() else "warmed",
        model=chat_request.model or getattr(provider, "model_id", "unknown"),
        request_id=request_id,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        processed_tokens=processed_tokens,
        outcome=outcome,
        vision_cached_images=getattr(cache_rep, "vision_cached_images", None),
        vision_total_images=getattr(cache_rep, "vision_total_images", None),
        elapsed_ms=elapsed_ms,
        open_final_user_turn=bool(warm_request.open_final_user_turn),
    )
    return Response(
        content=resp.model_dump_json(),
        media_type="application/json",
        headers={"X-Request-ID": request_id},
    )


@messages_router.post(
    "/messages",
    summary="Create a Message",
    description="""
Create a message using the Anthropic Messages-conformant API format.

Accepts typed content blocks (`text`, `image`, user-turn `video` frame bursts
or clips on `"video"` MLX models, `audio` on the gguf arm -- MLX answers 400
for audio -- plus `tool_use` / `tool_result` and replayed `thinking` blocks)
and returns structured output blocks (`thinking`, `text`, `tool_use`). Top-level
`system` accepts a plain string or ordered text/image blocks on `"system_media"`
models. Supports `tools`/`tool_choice`,
`thinking`/`reasoning_effort`, and `stop_sequences`.

Supports streaming via `stream: true`, which returns Server-Sent Events
with distinct event types (message_start, content_block_start,
content_block_delta, content_block_stop, message_delta, message_stop, plus
`ping` keepalives and `heylook_progress` prefill updates; no `[DONE]`).
    """,
    response_model=MessageResponse,
    # No tags= here: the router already carries ["Messages API"], and a second
    # copy on the route emitted it twice in /openapi.json.
)
async def create_message(request: Request, msg_request: MessageCreateRequest):
    # Honour the client's X-Request-ID. This endpoint used to always generate
    # its own, which meant the id a client sends -- and which the docs tell it
    # to send -- named nothing the server could find. DELETE /v1/requests/{id}
    # cancels by exactly this value, so a rewritten id would be uncancellable.
    request_id = resolve_request_id(
        request.headers.get("x-request-id"), prefix="msg")
    # Per-request cooperative abort signal: shared with the streaming layer so a
    # disconnect cancels only THIS request, not a concurrent one.
    abort_event = AbortEvent()
    # Registered from the start, model load included. Until v2.0.182 it was
    # registered only once the provider resolved, so a DELETE during a cold
    # load answered 404 ("nothing running") and the run then went ahead. Now
    # the flag is set, the generation gate sees it, and the run ends with no
    # tokens once the load (which is not interruptible) finishes. The streaming
    # body's own registration (`tracked_stream`) is refcounted on the same
    # event, so it overlaps this outer `with` cleanly across the handoff.
    with track_request(request_id, abort_event):
        return await _create_message(request, msg_request, request_id, abort_event)


async def _create_message(request: Request, msg_request: MessageCreateRequest,
                          request_id: str, abort_event: AbortEvent):
    router = request.app.state.router_instance
    request_start_time = time.time()

    # Convert to internal ChatRequest
    chat_request = to_chat_request(msg_request)
    _refuse_unoffered_depth(router, chat_request)

    provider_get_ms = 0.0
    provider = None
    try:
        # Get provider and create generator (CPU-bound, run in thread)
        provider_get_start = time.time()
        provider = await asyncio.to_thread(router.get_provider, chat_request.model)
        provider_get_ms = (time.time() - provider_get_start) * 1000
        # Backpressure: reject early (503) if the generation queue is full,
        # before committing to a streaming response.
        provider.check_capacity()
        generator = await asyncio.to_thread(provider.create_chat_completion, chat_request, abort_event)

    except ModelBusyError as e:
        # One speller for all three endpoints -- see busy_response.py.
        return model_busy_response(e, provider)
    except Exception as e:
        return map_provider_error(e, provider=provider, log_prefix="[MESSAGES]")

    # Detect images/videos in messages or system blocks for perf tracking
    had_images = any(
        isinstance(block, (ImageBlock, VideoBlock))
        for msg in msg_request.messages
        if isinstance(msg.content, list)
        for block in msg.content
    ) or (
        isinstance(msg_request.system, list)
        and any(isinstance(block, ImageBlock) for block in msg_request.system)
    )

    perf_ctx = {
        "request_start_time": request_start_time,
        "provider_get_ms": provider_get_ms,
        "had_images": had_images,
    }

    # Resolved ONCE, here, where the converted ChatRequest still exists: the
    # handlers below only carry the MessageCreateRequest (whose raw `thinking`
    # field is missing the whole sampler layer), so they are handed a parser
    # FACTORY rather than the facts to build one from.
    make_parser = parser_factory_for(provider, chat_request)
    get_extractor = getattr(provider, "tool_extractor", None)
    tool_filter = (
        get_extractor(chat_request.tools)
        if callable(get_extractor) and chat_request.tools and chat_request.tool_choice != "none"
        else None
    )

    if msg_request.stream:
        # Tracking lives INSIDE the async generator, not here: the response
        # body outlives this function, so a `with` block around the return
        # would unregister before a single token was produced.
        return StreamingResponse(
            tracked_stream(
                _stream_messages(
                    generator, msg_request, request_id,
                    http_request=request, provider=provider, perf_ctx=perf_ctx,
                    abort_event=abort_event, make_parser=make_parser,
                    tool_filter=tool_filter,
                ),
                request_id, abort_event),
            media_type="text/event-stream",
            headers={
                "X-Request-ID": request_id,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        # The case this exists for. Nothing is written to the connection until
        # the generation finishes, so an abandoned client is undetectable and
        # the run continues; registering the abort signal under the client's
        # own id is what makes it nameable from another connection.
        result = await _non_stream_messages(
            generator, msg_request, request_id, request_start_time, perf_ctx=perf_ctx,
            provider=provider, make_parser=make_parser,
            abort_event=abort_event, tool_filter=tool_filter,
        )
        # Echo the id the server actually tracked. This is the one path DELETE
        # /v1/requests/{id} exists for, and it was the one giving the client no
        # way to learn its header had been rejected (a space, a slash, >128
        # chars -> a server-generated id). Without it, a later DELETE 404s with
        # nothing to explain why -- the "believing it stopped something"
        # failure the endpoint's own description says it prevents.
        # model_dump_json, not JSONResponse(model_dump()): the latter
        # re-serializes the whole tree (repo convention).
        return Response(content=result.model_dump_json(),
                        media_type="application/json",
                        headers={"X-Request-ID": request_id})


# ---------------------------------------------------------------------------
# Non-streaming handler
# ---------------------------------------------------------------------------

async def _non_stream_messages(
    generator,
    msg_request: MessageCreateRequest,
    request_id: str,
    request_start_time: float,
    perf_ctx: dict | None = None,
    provider=None,
    # Zero-arg parser factory from `parser_factory_for` (the route builds it
    # where the ChatRequest exists). The default is the neutral one -- no
    # provider facts means nothing to split on -- not a second way to select.
    make_parser=PassThroughParser,
    abort_event=None,
    tool_filter=None,
) -> MessageResponse:
    """Consume the provider generator and build a MessageResponse."""
    full_text = ""
    token_count = 0
    pre_thinking_parts: list = []  # chunk.thinking -- engine pre-split reasoning
    collected_tool_calls: list[dict] = []  # chunk.tool_calls -- engine-extracted calls
    telemetry = ChunkTelemetry()  # per-chunk counters/rates tagged by the engine (mlx-lm or llama-server)

    # Thinking/content spans, the way the streaming translator keeps them:
    # the first thinking output opens the thinking span, the first content
    # output closes it and opens the content span. This mode parses the text
    # once at the end, so a SECOND parser instance (same selection, so the
    # same split) watches the chunks as they land purely for the clock. It
    # sees engine pre-split reasoning (`chunk.thinking`) as thinking too.
    # Before this the non-streaming `performance` carried both durations as
    # null while the stream filled them -- the schema promises the two modes
    # the same telemetry.
    # The same watcher counts thinking and content deltas the way the
    # streaming translator counts them (one per emitted segment), so
    # `usage.thinking_tokens` / `content_tokens` mean the same thing in both
    # modes. Non-streaming used to leave them null.
    timing_parser = make_parser()
    stop_watch = (StopSequenceFilter(msg_request.stop_sequences)
                  if msg_request.stop_sequences else None)
    thinking_start = thinking_end = content_start = None
    seen = {"thinking": 0, "text": 0}

    def _saw(kind: str, at: float) -> None:
        nonlocal thinking_start, thinking_end, content_start
        seen["thinking" if kind == "thinking" else "text"] += 1
        if kind == "thinking":
            if thinking_start is None:
                thinking_start = at
        else:
            if thinking_start is not None and thinking_end is None:
                thinking_end = at
            if content_start is None:
                content_start = at

    def consume():
        nonlocal full_text, token_count
        # closing() runs the provider generator's finally now (releases the
        # generation gate) even if consumption raised -- not at GC.
        with closing(generator):
            for chunk in generator:
                at = time.time()
                chunk_thinking = getattr(chunk, 'thinking', None)
                if chunk_thinking:
                    pre_thinking_parts.append(chunk_thinking)
                    _saw("thinking", at)
                chunk_tools = getattr(chunk, 'tool_calls', None)
                if chunk_tools:
                    collected_tool_calls.extend(chunk_tools)
                full_text += chunk.text
                token_count += 1
                telemetry.absorb(chunk)
                for kind, text in timing_parser.process_chunk(chunk.text):
                    if text:
                        _saw(kind, at)
                        if stop_watch is not None and kind != "thinking":
                            stop_watch.feed(text)
                            if (stop_watch.matched is not None and abort_event is not None
                                    and not abort_event.is_set()):
                                # End the generation now; the reply is cut at
                                # the match below, after the one final parse.
                                abort_event.set()
            at = time.time()
            for kind, text in timing_parser.flush():
                if text:
                    _saw(kind, at)

    from heylook_llm.streaming_utils import run_on_pinned_worker

    generation_start = time.time()
    try:
        await run_on_pinned_worker(consume, abort_event=abort_event)
    except InvalidGenerationRequest as e:
        raise HTTPException(status_code=400, detail=str(e))
    except GenerationFailed as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Parse thinking with the model's format-aware parser (harmony channels,
    # gemma channels, or <think> markers -- one selection for every route)
    content_text, thinking = parse_reasoning(full_text, make_parser())

    thinking = merge_presplit_thinking(pre_thinking_parts, thinking)
    if tool_filter is not None and content_text:
        safe_a, calls_a = tool_filter.feed(content_text)
        safe_b, calls_b = tool_filter.flush()
        extracted = calls_a + calls_b
        if extracted:
            collected_tool_calls.extend(extracted)
            content_text = (safe_a + safe_b).strip()
    matched_stop = None
    if msg_request.stop_sequences:
        content_text, matched_stop = truncate_at_stop(content_text, msg_request.stop_sequences)

    # Build an OpenAI-shaped dict so we can reuse from_openai_response_dict.
    # mlx-lm's own reason: "length" (budget exhausted) must not read as "stop"
    # -- from_openai_response_dict maps it to the Messages stop_reason.
    finish_reason = telemetry.finish_reason or "stop"
    # A CANCELLED run must not claim the model finished its turn. Without this
    # the generator simply ends early and `stop_reason` falls through to
    # `end_turn`, which positively asserts completion -- the precise defect
    # v1.79.40 fixed on the conversation-generate route, reappearing here the
    # moment this path became cancellable (v1.79.44). Same value for the same
    # reason: Anthropic has no cancellation stop reason, because cancellation
    # there is a dropped connection rather than an end state, so `max_tokens`
    # is the closest spec-defined "stopped early, and not by the model's own
    # choice". Set through `finish_reason` rather than by assigning
    # `stop_reason` directly, so it still goes through the ONE mapper
    # `TestStopReasonHasOneMapper` exists to keep as the only writer.
    # Guarded on the DEFAULT, exactly like the streaming half below. Overwriting
    # unconditionally would clobber a genuine `length` or stop-sequence when a
    # DELETE lands between the last token and the response build -- and the two
    # halves of one rule quietly disagreeing is worse than either policy.
    if matched_stop is not None:
        finish_reason = "stop_sequence"
    elif (abort_event is not None and abort_event.is_set()
            and finish_reason == "stop"):
        finish_reason = "length"
    elif collected_tool_calls and finish_reason == "stop":
        finish_reason = "tool_calls"
    message: dict = {"role": "assistant", "content": content_text}
    if thinking is not None:
        message["thinking"] = thinking
    if collected_tool_calls:
        message["tool_calls"] = collected_tool_calls

    choice: dict = {"message": message, "index": 0, "finish_reason": finish_reason}
    input_tokens, cache_read = usage_counts(telemetry.prompt_tokens, telemetry.cache)
    openai_dict = {
        "model": msg_request.model or "unknown",
        "choices": [choice],
        "usage": {
            "input_tokens": input_tokens,
            "cache_read_input_tokens": cache_read,
            "completion_tokens": telemetry.completion_tokens or token_count,
        },
    }
    if seen["thinking"]:
        openai_dict["usage"]["thinking_tokens"] = seen["thinking"]
        openai_dict["usage"]["content_tokens"] = seen["text"]

    # Performance: the SAME builder the streaming half uses, so the two
    # payloads cannot disagree by hand (v1.79.58). `generation_start` is
    # recorded just before the consume loop below -- it is what lets this mode
    # report a generation span at all; it never could before, which is why
    # `total_duration_ms` here meant something different from the same key on
    # the stream.
    # No token gate (until v2.0.183 a run with no tokens -- a cancel during the
    # load, an immediate stop -- got `performance: null` here while the stream
    # reported the same run's durations). The two spans are measured whatever
    # was generated; the builder drops what was not.
    elapsed = time.time() - request_start_time
    total_tokens = (telemetry.completion_tokens or token_count)
    if elapsed > 0:
        end_time = time.time()
        thinking_ms = content_ms = None
        if thinking_start is not None:
            thinking_ms = int(((thinking_end or end_time) - thinking_start) * 1000)
        if content_start is not None:
            content_ms = int((end_time - content_start) * 1000)
        openai_dict["performance"] = build_performance(
            telemetry,
            request_duration_ms=int(elapsed * 1000),
            generation_duration_ms=(int((end_time - generation_start) * 1000)
                                    if generation_start is not None else None),
            thinking_duration_ms=thinking_ms,
            content_duration_ms=content_ms,
        )

    response = from_openai_response_dict(
        openai_dict,
        metadata=msg_request.metadata,
    )
    response.stop_sequence = matched_stop

    _first_ts = min(
        (t for t in (thinking_start, content_start) if t is not None),
        default=None,
    )
    _ttft_ms = int((_first_ts - request_start_time) * 1000) if _first_ts is not None else -1
    _cache = telemetry.cache
    _cache_tag = (
        f"{_cache.outcome}({_cache.cause or '-'},{_cache.cached_tokens}/{_cache.prompt_tokens})"
        if _cache is not None
        else "none"
    )
    _had_imgs = perf_ctx.get("had_images", False) if perf_ctx else False
    logging.info(
        "[MESSAGES] %s completed | model=%s | prompt=%d gen=%d | ttft=%dms qwait=%.0fms "
        "| ptps=%.1f gtps=%.1f | cache=%s | images=%s | %.2fs",
        request_id,
        msg_request.model,
        telemetry.prompt_tokens,
        total_tokens,
        _ttft_ms,
        telemetry.queue_wait_ms,
        telemetry.prompt_tps,
        telemetry.generation_tps,
        _cache_tag,
        _had_imgs,
        elapsed,
    )

    # Record perf event
    if perf_ctx:
        now = time.time()
        tps = headline_tps(telemetry.generation_tps, total_tokens, elapsed, telemetry.queue_wait_ms)
        p_get_ms = perf_ctx["provider_get_ms"]
        had_imgs = perf_ctx.get("had_images", False)
        get_perf_collector().record_request(RequestEvent(
            timestamp=now,
            model=msg_request.model or "unknown",
            success=True,
            total_ms=elapsed * 1000,
            model_load_ms=p_get_ms if p_get_ms >= 100 else 0.0,
            token_generation_ms=elapsed * 1000 - p_get_ms,
            prompt_tokens=telemetry.prompt_tokens,
            completion_tokens=total_tokens,
            tokens_per_second=tps,
            had_images=had_imgs,
            was_streaming=False,
            queue_wait_ms=round(telemetry.queue_wait_ms, 1),
            prompt_tps=telemetry.prompt_tps,
            **RequestEvent.report_fields(telemetry),
        ))

    return response


# ---------------------------------------------------------------------------
# Streaming handler
# ---------------------------------------------------------------------------

@dataclass
class StreamOutcome:
    """What one streamed generation ended as, for the route that owns it.

    ``translate_stream`` fills it; each route decides its own ending from it
    (Messages closes the grammar, the conversation route also persists)."""
    full_text: str = ""
    pre_thinking: list = field(default_factory=list)
    tool_calls: list = field(default_factory=list)
    # "invalid" (a request guard fired at the first advance) or "failed"
    # (the engine failed mid-stream); None when the run ended normally.
    error: str | None = None
    error_message: str | None = None
    # Cancelled by the client or the stop route -- NOT ended by a stop
    # sequence, which ends the generation through the same abort signal.
    aborted: bool = False


async def translate_stream(generator, translator, telemetry, outcome, *,
                           http_request, abort_event, log_prefix: str,
                           abort_on_disconnect: bool = True,
                           lead_thinking: str | None = None) -> AsyncGenerator[str, None]:
    """THE provider-chunk -> Messages-SSE loop, shared by /v1/messages and the
    conversation generate route.

    It was two copies until v2.0.153, and they drifted: each renamed the
    provider's finish_reason on its own (TestStopReasonHasOneMapper exists
    because one kept emitting "length" for a release after the other was
    fixed), and each had its own cancel rule. It yields the block events and
    in-band error events, and never flushes or closes the message: the
    caller does, because the two routes end differently.

    ``lead_thinking`` is text the prompt already opened the thinking with (a
    ``thinking.prefix`` opener). It goes out as pre-split thinking just before
    the first real chunk, so the saved row and the live view both start with
    it; never earlier, so a request refused at its first advance or cancelled
    before any output shows no thinking it did not do. Only the conversation
    route passes it: ``/v1/messages`` does not echo a prompt the client wrote.
    """
    from heylook_llm.streaming_utils import async_generator_with_abort, control_frame

    try:
        async with aclosing(async_generator_with_abort(
                generator, http_request, abort_event,
                abort_on_disconnect=abort_on_disconnect, log_prefix=log_prefix)) as chunk_stream:
            async for chunk in chunk_stream:
                # Marker guard FIRST: keepalive is the grammar's own `ping`,
                # progress the namespaced heylook_progress.
                frame = control_frame(chunk)
                if frame:
                    yield frame
                    continue
                # The provider speaks OpenAI's finish_reason vocabulary; the ONE
                # mapper renames it at this boundary.
                chunk_finish = getattr(chunk, "finish_reason", None)
                if chunk_finish and not translator.stopped and translator.stop_reason != "tool_use":
                    translator.stop_reason = to_stop_reason(chunk_finish)
                if lead_thinking and (chunk.text or getattr(chunk, "thinking", None)):
                    outcome.pre_thinking.append(lead_thinking)
                    for event_str in translator.process_presplit_thinking(lead_thinking):
                        yield event_str
                    lead_thinking = None
                telemetry.absorb(chunk)
                translator.prompt_tokens = telemetry.prompt_tokens
                translator.completion_tokens = telemetry.completion_tokens
                translator.cache = telemetry.cache
                # Pre-split reasoning (chunk.thinking) goes straight to the
                # thinking block; the parser only ever sees chunk.text.
                chunk_thinking = getattr(chunk, "thinking", None)
                if chunk_thinking:
                    outcome.pre_thinking.append(chunk_thinking)
                    for event_str in translator.process_presplit_thinking(chunk_thinking):
                        yield event_str
                if chunk.text:
                    outcome.full_text += chunk.text
                    for event_str in translator.process_chunk(
                            chunk.text, token_id=getattr(chunk, "token", None)):
                        yield event_str
                chunk_tools = getattr(chunk, "tool_calls", None)
                if chunk_tools:
                    outcome.tool_calls.extend(chunk_tools)
                    for event_str in translator.emit_tool_calls(chunk_tools):
                        yield event_str
                if not chunk.text and not chunk_tools:
                    continue
                # A stop sequence matched: end the generation between tokens.
                # The loop keeps draining (the translator drops what follows), so
                # the provider's own finally still runs in order.
                if translator.stopped and abort_event is not None and not abort_event.is_set():
                    abort_event.set()
    except InvalidGenerationRequest as e:
        # Request-shape guards fire at the first advance, after headers --
        # typed in-band as the CLIENT error it is (invalid_request_error).
        outcome.error, outcome.error_message = "invalid", str(e)
        yield translator._sse("error", {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": str(e)},
        })
        return
    except GenerationFailed as e:
        # Mid-stream failure: headers already sent -- an error event, never
        # content.
        outcome.error, outcome.error_message = "failed", str(e)
        yield translator._sse("error", {
            "type": "error",
            "error": {"type": "api_error", "message": str(e)},
        })
        return

    # A cancelled run must not report the model's own end. It stops between
    # tokens, so the last chunk carries no finish_reason and `stop_reason`
    # would stay at `end_turn`, which asserts completion. `max_tokens` is the
    # closest spec value for "stopped early, not by the model's choice"
    # (Anthropic has no cancellation reason: there it is a dropped
    # connection). Only over the default: an engine's own `length` or a
    # matched stop sequence is the more specific truth.
    if abort_event is not None and abort_event.is_set() and not translator.stopped:
        outcome.aborted = True
        if translator.stop_reason == "end_turn":
            translator.stop_reason = "max_tokens"


async def _stream_messages(
    generator,
    msg_request: MessageCreateRequest,
    request_id: str,
    http_request=None,
    provider=None,
    perf_ctx: dict | None = None,
    abort_event=None,
    # Zero-arg parser factory from `parser_factory_for` (the route builds it
    # where the ChatRequest exists). The default is the neutral one -- no
    # provider facts means nothing to split on -- not a second way to select.
    make_parser=PassThroughParser,
    tool_filter=None,
) -> AsyncGenerator[str, None]:
    """Async SSE generator using StreamingEventTranslator."""
    message_id = f"msg_{uuid.uuid4().hex[:16]}"
    model = msg_request.model or "unknown"
    translator = StreamingEventTranslator(
        message_id, model,
        thinking_parser=make_parser(),
        stop_sequences=msg_request.stop_sequences,
        tool_filter=tool_filter,
    )

    # message_start
    yield translator.message_start_event()

    telemetry = ChunkTelemetry()  # per-chunk counters/rates tagged by the engine
    outcome = StreamOutcome()
    async with aclosing(translate_stream(
            generator, translator, telemetry, outcome,
            http_request=http_request, abort_event=abort_event,
            log_prefix=f"[MESSAGES {request_id[:12]}] ")) as sse_stream:
        async for event_str in sse_stream:
            yield event_str
    if outcome.error:
        return

    # Flush parser
    for event_str in translator.flush():
        yield event_str

    # message_delta + message_stop (timing/KV telemetry rides message_stop's
    # performance object -- the extension the v3 status lines read)
    yield translator.message_delta_event()
    yield translator.message_stop_event(
        telemetry, request_start_time=perf_ctx["request_start_time"] if perf_ctx else None
    )

    _req_t0 = perf_ctx["request_start_time"] if perf_ctx else translator.start_time
    _first_ts = min(
        (t for t in (translator.thinking_start, translator.content_start) if t is not None),
        default=None,
    )
    _ttft_ms = int((_first_ts - _req_t0) * 1000) if _first_ts is not None else -1
    _cache = telemetry.cache
    _cache_tag = (
        f"{_cache.outcome}({_cache.cause or '-'},{_cache.cached_tokens}/{_cache.prompt_tokens})"
        if _cache is not None
        else "none"
    )
    _gen_tokens = translator.completion_tokens or (translator.thinking_tokens + translator.content_tokens)
    _had_imgs = perf_ctx.get("had_images", False) if perf_ctx else False
    logging.info(
        "[MESSAGES] %s stream complete | model=%s | prompt=%d gen=%d | ttft=%dms qwait=%.0fms "
        "| ptps=%.1f gtps=%.1f | cache=%s | images=%s",
        request_id,
        model,
        translator.prompt_tokens,
        _gen_tokens,
        _ttft_ms,
        telemetry.queue_wait_ms,
        telemetry.prompt_tps,
        telemetry.generation_tps,
        _cache_tag,
        _had_imgs,
    )

    # Record perf event
    if perf_ctx:
        now = time.time()
        total_ms = (now - perf_ctx["request_start_time"]) * 1000
        gen_tokens = translator.completion_tokens or (translator.thinking_tokens + translator.content_tokens)
        gen_time_s = now - translator.start_time
        tps = headline_tps(telemetry.generation_tps, gen_tokens, gen_time_s, telemetry.queue_wait_ms)
        p_get_ms = perf_ctx["provider_get_ms"]
        had_imgs = perf_ctx.get("had_images", False)

        get_perf_collector().record_request(RequestEvent(
            timestamp=now,
            model=model,
            success=not outcome.aborted,
            total_ms=total_ms,
            model_load_ms=p_get_ms if p_get_ms >= 100 else 0.0,
            token_generation_ms=gen_time_s * 1000,
            prompt_tokens=translator.prompt_tokens,
            completion_tokens=gen_tokens,
            tokens_per_second=0.0 if (outcome.aborted and gen_tokens == 0) else tps,
            had_images=had_imgs,
            was_streaming=True,
            queue_wait_ms=round(telemetry.queue_wait_ms, 1),
            prompt_tps=telemetry.prompt_tps,
            **RequestEvent.report_fields(telemetry),
        ))


def _tag_branch_sse_event(sse_frame: str, branch_index: int) -> str:
    """Inject ``branch_index`` into an Anthropic SSE frame's JSON ``data:`` payload."""
    lines = sse_frame.split("\n")
    out_lines: list[str] = []
    for line in lines:
        if line.startswith("data: "):
            try:
                payload = json.loads(line[6:])
                if isinstance(payload, dict):
                    payload["branch_index"] = branch_index
                    out_lines.append(f"data: {json_codec.dumps(payload)}")
                    continue
            except (ValueError, TypeError):
                pass
        out_lines.append(line)
    return "\n".join(out_lines)


@messages_router.post(
    "/messages/branches",
    summary="Create Shared-Prefix Message Branches",
    description=(
        "Generate 2..8 sibling branches sharing one prompt prefill on MLX models "
        "carrying `shared_prefix_batch`. Supports non-streaming JSON and "
        "multiplexed SSE (each Anthropic event carries `branch_index`, ending "
        "with `event: branches_stop`). Cancel all arms with `DELETE /v1/requests/{id}`."
    ),
    response_model=MessageBranchesResponse,
)
async def create_message_branches(
    request: Request, msg_request: MessageBranchesCreateRequest
):
    request_id = resolve_request_id(request.headers.get("x-request-id"), prefix="br")
    abort_event = AbortEvent()
    with track_request(request_id, abort_event):
        return await _create_message_branches(request, msg_request, request_id, abort_event)


async def _create_message_branches(
    request: Request,
    msg_request: MessageBranchesCreateRequest,
    request_id: str,
    abort_event: AbortEvent,
):
    router = request.app.state.router_instance
    request_start_time = time.time()

    chat_request = to_chat_request(msg_request)
    _refuse_unoffered_depth(router, chat_request)
    if msg_request.layer_contrast is not None and float(msg_request.layer_contrast) > 0.0:
        raise HTTPException(
            status_code=400,
            detail="POST /v1/messages/branches does not support layer_contrast > 0.",
        )

    provider = None
    try:
        provider = await asyncio.to_thread(router.get_provider, chat_request.model)
        if not callable(getattr(provider, "create_branch_completion", None)):
            raise InvalidGenerationRequest(
                f"Model '{chat_request.model}' does not support shared_prefix_batch "
                "(POST /v1/messages/branches is MLX-only)."
            )
        provider.check_capacity()
        branch_overrides = [
            arm.model_dump(exclude_none=True) for arm in msg_request.branches
        ]
        # Inherit base stop_sequences when an arm omits them.
        for ov in branch_overrides:
            if "stop_sequences" not in ov and msg_request.stop_sequences:
                ov["stop_sequences"] = list(msg_request.stop_sequences)
        generator = await asyncio.to_thread(
            provider.create_branch_completion, chat_request, branch_overrides, abort_event
        )
    except ModelBusyError as e:
        return model_busy_response(e, provider)
    except Exception as e:
        return map_provider_error(e, provider=provider, log_prefix="[BRANCHES]")

    make_parser = parser_factory_for(provider, chat_request)
    model_name = msg_request.model or "unknown"
    n_branches = len(msg_request.branches)
    arm_stops = [
        (arm.stop_sequences if arm.stop_sequences is not None else msg_request.stop_sequences)
        for arm in msg_request.branches
    ]

    if msg_request.stream:
        return StreamingResponse(
            tracked_stream(
                _stream_message_branches(
                    generator,
                    model=model_name,
                    n_branches=n_branches,
                    arm_stops=arm_stops,
                    request_id=request_id,
                    http_request=request,
                    abort_event=abort_event,
                    request_start_time=request_start_time,
                    make_parser=make_parser,
                ),
                request_id,
                abort_event,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Request-ID": request_id,
            },
        )

    return await _non_stream_message_branches(
        generator,
        model=model_name,
        n_branches=n_branches,
        arm_stops=arm_stops,
        request_id=request_id,
        abort_event=abort_event,
        request_start_time=request_start_time,
        make_parser=make_parser,
    )


async def _non_stream_message_branches(
    generator,
    *,
    model: str,
    n_branches: int,
    arm_stops: list,
    request_id: str,
    abort_event: AbortEvent,
    request_start_time: float,
    make_parser,
) -> Response:
    from heylook_llm.reasoning_parser import parse_reasoning
    from heylook_llm.stop_sequences import truncate as truncate_stop

    raw_texts = [""] * n_branches
    finish_reasons: list[str | None] = [None] * n_branches
    gen_counts = [0] * n_branches
    telemetry = ChunkTelemetry()
    prompt_tokens = 0

    def consume() -> None:
        nonlocal prompt_tokens
        with closing(generator):
            for chunk in generator:
                telemetry.absorb(chunk)
                bi = int(chunk.branch_index)
                raw_texts[bi] += chunk.text or ""
                if chunk.prompt_tokens:
                    prompt_tokens = int(chunk.prompt_tokens)
                if chunk.generation_tokens:
                    gen_counts[bi] = int(chunk.generation_tokens)
                if chunk.finish_reason is not None:
                    finish_reasons[bi] = chunk.finish_reason

    from heylook_llm.streaming_utils import run_on_pinned_worker

    try:
        await run_on_pinned_worker(consume, abort_event=abort_event)
    except Exception as e:
        return map_provider_error(e, log_prefix="[BRANCHES]")

    branches_out: list[dict] = []
    total_out = 0
    for bi in range(n_branches):
        reply, thinking = parse_reasoning(raw_texts[bi], make_parser())
        matched_stop = None
        if arm_stops[bi]:
            reply, matched_stop = truncate_stop(reply, arm_stops[bi])
        fin = finish_reasons[bi]
        if matched_stop is not None:
            stop_reason = "stop_sequence"
        elif fin == "abort" or abort_event.is_set():
            stop_reason = "max_tokens"
        else:
            stop_reason = to_stop_reason(fin or "stop")
        blocks = []
        if thinking:
            blocks.append({"type": "thinking", "thinking": thinking, "text": thinking})
        blocks.append({"type": "text", "text": reply})
        total_out += gen_counts[bi]
        branches_out.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "type": "message",
                "role": "assistant",
                "model": model,
                "branch_index": bi,
                "content": blocks,
                "stop_reason": stop_reason,
                "stop_sequence": matched_stop,
                "usage": {
                    "input_tokens": prompt_tokens,
                    "output_tokens": gen_counts[bi],
                },
            }
        )

    cache_rep = telemetry.cache
    cached_toks = cache_rep.cached_tokens if cache_rep is not None else 0
    perf = build_performance(
        telemetry,
        request_duration_ms=int((time.time() - request_start_time) * 1000),
    )
    resp = MessageBranchesResponse(
        id=request_id,
        model=model,
        branches=branches_out,
        usage={
            "input_tokens": max(0, prompt_tokens - (cached_toks or 0)),
            "cache_read_input_tokens": cached_toks,
            "output_tokens": total_out,
        },
        performance=perf,
    )
    return Response(
        content=json_codec.dumps(resp.model_dump()),
        media_type="application/json",
        headers={"X-Request-ID": request_id},
    )


async def _stream_message_branches(
    generator,
    *,
    model: str,
    n_branches: int,
    arm_stops: list,
    request_id: str,
    http_request,
    abort_event: AbortEvent,
    request_start_time: float,
    make_parser,
) -> AsyncGenerator[str, None]:
    translators = [
        StreamingEventTranslator(
            f"msg_{uuid.uuid4().hex[:16]}",
            model,
            thinking_parser=make_parser(),
            stop_sequences=arm_stops[i],
        )
        for i in range(n_branches)
    ]
    closed = [False] * n_branches
    telemetry = ChunkTelemetry()
    prompt_tokens = 0

    for bi, tr in enumerate(translators):
        yield _tag_branch_sse_event(tr.message_start_event(), bi)

    from heylook_llm.streaming_utils import async_generator_with_abort, control_frame

    try:
        async with aclosing(async_generator_with_abort(
                generator, http_request, abort_event,
                log_prefix=f"[BRANCHES {request_id[:12]}] ")) as chunk_stream:
            async for chunk in chunk_stream:
                frame = control_frame(chunk)
                if frame:
                    yield frame
                    continue
                telemetry.absorb(chunk)
                bi = int(chunk.branch_index)
                tr = translators[bi]
                if chunk.prompt_tokens:
                    prompt_tokens = int(chunk.prompt_tokens)
                    tr.prompt_tokens = prompt_tokens
                if chunk.generation_tokens:
                    tr.completion_tokens = int(chunk.generation_tokens)
                if closed[bi]:
                    continue
                if chunk.text:
                    for ev in tr.process_chunk(chunk.text, token_id=chunk.token):
                        yield _tag_branch_sse_event(ev, bi)
                if tr.stop_sequence is not None:
                    tr.stop_reason = "stop_sequence"
                    for ev in tr.flush():
                        yield _tag_branch_sse_event(ev, bi)
                    yield _tag_branch_sse_event(tr.message_delta_event(), bi)
                    yield _tag_branch_sse_event(
                        tr.message_stop_event(telemetry, request_start_time=request_start_time), bi
                    )
                    closed[bi] = True
                elif chunk.finish_reason is not None:
                    tr.stop_reason = (
                        "max_tokens"
                        if (chunk.finish_reason == "abort" or abort_event.is_set())
                        else to_stop_reason(chunk.finish_reason)
                    )
                    for ev in tr.flush():
                        yield _tag_branch_sse_event(ev, bi)
                    yield _tag_branch_sse_event(tr.message_delta_event(), bi)
                    yield _tag_branch_sse_event(
                        tr.message_stop_event(telemetry, request_start_time=request_start_time), bi
                    )
                    closed[bi] = True
    except Exception as exc:
        logging.error("[BRANCHES %s] stream error: %s", request_id[:12], exc, exc_info=True)
        yield StreamingEventTranslator._sse(
            "error",
            {"type": "error", "error": {"type": "server_error", "code": "generation_failed", "message": str(exc)}},
        )
        return

    for bi, tr in enumerate(translators):
        if not closed[bi]:
            if abort_event.is_set() and tr.stop_reason == "end_turn":
                tr.stop_reason = "max_tokens"
            for ev in tr.flush():
                yield _tag_branch_sse_event(ev, bi)
            yield _tag_branch_sse_event(tr.message_delta_event(), bi)
            yield _tag_branch_sse_event(
                tr.message_stop_event(telemetry, request_start_time=request_start_time), bi
            )

    total_out = sum(
        tr.completion_tokens or (tr.thinking_tokens + tr.content_tokens)
        for tr in translators
    )
    cache_rep = telemetry.cache
    cached_toks = cache_rep.cached_tokens if cache_rep is not None else 0
    perf = build_performance(
        telemetry,
        request_duration_ms=int((time.time() - request_start_time) * 1000),
    )
    yield StreamingEventTranslator._sse(
        "branches_stop",
        {
            "type": "branches_stop",
            "id": request_id,
            "model": model,
            "branch_count": n_branches,
            "usage": {
                "input_tokens": max(0, prompt_tokens - (cached_toks or 0)),
                "cache_read_input_tokens": cached_toks,
                "output_tokens": total_out,
            },
            "performance": perf,
        },
    )
