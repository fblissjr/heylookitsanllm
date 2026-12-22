# src/heylook_llm/cache_warm.py
"""Run one cache warm: prefill a prompt into the prefix cache, generate nothing.

Shared by POST /v1/cache/warm (the caller supplies the prompt) and
POST /v1/conversations/{id}/warm (the store does).
"""
import asyncio
import time
from contextlib import closing

from heylook_llm.config import ChatRequest
from heylook_llm.perf_collector import ChunkTelemetry
from heylook_llm.providers.abort import AbortEvent
from heylook_llm.schema.messages import CacheWarmResponse


def background_provider(router, model_id: str | None):
    """(provider, None) when a background warm may run on ``model_id`` now,
    else (None, reason). Never loads a model."""
    provider = router.get_loaded_models().get(model_id)
    if provider is None:
        return None, "not_loaded"
    if provider.background_warm is not True:
        return None, "unsupported"
    return provider, None


def skipped(request_id: str, model_id: str | None, reason: str) -> CacheWarmResponse:
    return CacheWarmResponse(
        status="skipped", reason=reason, model=model_id or "unknown",
        request_id=request_id, outcome="skipped")


async def run_warm(provider, chat_request: ChatRequest, request_id: str,
                   abort_event: AbortEvent, *, started: float) -> CacheWarmResponse:
    """Drive the prefill to its end or its stop. Provider errors propagate."""
    from heylook_llm.streaming_utils import run_on_pinned_worker

    generator = await asyncio.to_thread(
        provider.create_chat_completion, chat_request, abort_event)
    telemetry = ChunkTelemetry()
    ran = False

    def consume():
        nonlocal ran
        with closing(generator):
            for chunk in generator:
                ran = True
                telemetry.absorb(chunk)

    await run_on_pinned_worker(consume, abort_event=abort_event)

    # A background warm that found a request ahead of it ends without a chunk.
    if chat_request.background and not ran and not abort_event.is_set():
        return skipped(request_id, chat_request.model, "busy")

    if not ran:  # stopped mid-prefill: no chunk, only the progress it reported
        done, _ = abort_event.prefill_progress() or (0, 0)
        return CacheWarmResponse(
            status="aborted", model=chat_request.model or "unknown", request_id=request_id,
            processed_tokens=done, outcome="aborted",
            elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2))

    cache = telemetry.cache
    prompt_tokens = int(getattr(cache, "prompt_tokens", None) or telemetry.prompt_tokens or 0)
    cached_tokens = int(getattr(cache, "cached_tokens", 0) or 0)
    return CacheWarmResponse(
        status="aborted" if abort_event.is_set() else "warmed",
        model=chat_request.model or getattr(provider, "model_id", "unknown"),
        request_id=request_id,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        processed_tokens=(
            int(cache.processed_tokens) if cache is not None
            else max(0, prompt_tokens - cached_tokens)),
        outcome=(
            cache.outcome if cache is not None
            else ("reused" if cached_tokens > 0 else "cold")),
        vision_cached_images=getattr(cache, "vision_cached_images", None),
        vision_total_images=getattr(cache, "vision_total_images", None),
        elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
        open_final_user_turn=chat_request.open_final_user_turn,
    )
