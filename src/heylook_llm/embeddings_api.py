"""Non-streaming multimodal embeddings on the existing model lifecycle."""
import asyncio
import logging
import time

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response

from .embedding_models import embedding_info, is_coreai_embedding
from .capabilities import config_dict
from .providers.abort import AbortEvent
from .providers.base import GenerationFailed, InvalidGenerationRequest
from .providers.common.embedding import is_oom_error
from .providers.common.generation_gate import GenerationCancelled, ModelBusyError
from .request_registry import resolve_request_id, track_request
from .schema.embeddings import EmbeddingRequest, EmbeddingResult
from .streaming_utils import _executor_pool

embeddings_router = APIRouter(prefix="/v1", tags=["Embeddings"])


def _pre_resolve_coreai_media_urls(payload: dict) -> dict:
    """Resolve all ``source.type == 'url'`` blocks at the Python API boundary before CoreAI."""
    from .schema.embeddings import MAX_REQUEST_MEDIA_BYTES, MEDIA_BYTES_BY_TYPE
    from .utils import resolve_remote_media_to_base64

    remaining = MAX_REQUEST_MEDIA_BYTES
    for item in payload.get("input") or ():
        if not isinstance(item, dict):
            continue
        for block in item.get("content") or ():
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype not in MEDIA_BYTES_BY_TYPE:
                continue
            src = block.get("source")
            if not isinstance(src, dict):
                continue
            src_type = src.get("type")
            if src_type == "base64":
                approx_bytes = (len(src.get("data") or "") * 3) // 4
                remaining -= approx_bytes
                if remaining < 0:
                    raise ValueError(
                        f"Request media exceeds {MAX_REQUEST_MEDIA_BYTES // (1024 * 1024)} MiB total limit"
                    )
            elif src_type == "url":
                cap = min(MEDIA_BYTES_BY_TYPE[btype], max(0, remaining))
                if cap <= 0:
                    raise ValueError(
                        f"Request media exceeds {MAX_REQUEST_MEDIA_BYTES // (1024 * 1024)} MiB total limit"
                    )
                b64, _mt, raw_len = resolve_remote_media_to_base64(
                    str(src.get("url") or ""), max_bytes=cap, label=btype
                )
                remaining -= raw_len
                block["source"] = {
                    "type": "base64",
                    "media_type": src["media_type"],
                    "data": b64,
                }
    return payload


@embeddings_router.post(
    "/embeddings",
    response_model=EmbeddingResult,
    summary="Create Embeddings",
    description=(
        "Compute L2-normalized pooled embeddings (one vector per input item) "
        "on MLX, gguf, or non-evicting Apple Neural Engine (`coreai-ane`) "
        "embedding models. Supports mixed text/image/audio/video items, "
        "Matryoshka `dimensions`, capability-gated `vision_tokens`, "
        "model-advertised `prompt_name`, sliding `video_windows` (`seconds`, "
        "`stride`, `sampling`: `'fps' | 'content'`), and sliding `audio_windows` "
        "(`seconds`, `stride`). Strict schema (`extra='forbid'`); unknown model "
        "returns 404; transient Metal/ANE OOM clears cache and returns retryable 503."
    ),
)
async def create_embeddings(body: EmbeddingRequest, request: Request, response: Response):
    router = request.app.state.router_instance
    config = router.app_config.get_model_config(body.model)
    if config is None:
        raise HTTPException(status_code=404, detail="Unknown embedding model")
    cfg = config_dict(config.config)
    info = embedding_info(config.provider, cfg)
    if info is None:
        raise HTTPException(status_code=400, detail="Model does not support embeddings")
    if body.dimensions is not None and body.dimensions not in info["dimensions"]:
        raise HTTPException(status_code=400, detail=f"Unsupported dimensions; choose {info['dimensions']}")
    if body.vision_tokens is not None:
        allowed_vt = info.get("vision_tokens") or []
        if body.vision_tokens not in allowed_vt:
            detail = (
                f"Unsupported vision_tokens; choose {allowed_vt}"
                if allowed_vt
                else "Model does not support vision_tokens"
            )
            raise HTTPException(status_code=400, detail=detail)
    for index, item in enumerate(body.input):
        if item.prompt_name is not None and item.prompt_name not in info["prompts"]:
            raise HTTPException(status_code=400, detail=f"input[{index}]: unknown prompt_name")
        if any(block.type not in info["modalities"] for block in item.content):
            raise HTTPException(status_code=400, detail=f"input[{index}]: unsupported modality")
        windowed_blocks = [b for b in item.content if getattr(b, "windows", None) is not None]
        if windowed_blocks:
            block = windowed_blocks[0]
            win = block.windows
            if block.type == "audio":
                offered = info.get("audio_windows")
                if not offered:
                    raise HTTPException(
                        status_code=400,
                        detail=f"input[{index}]: audio windows run on MLX/CoreAI embedding models only",
                    )
            else:
                offered = info.get("video_windows")
                if not offered:
                    raise HTTPException(
                        status_code=400,
                        detail=f"input[{index}]: video windows run on MLX/CoreAI embedding models only",
                    )
            if win.seconds is not None and win.seconds > offered["max_seconds"]:
                raise HTTPException(
                    status_code=400,
                    detail=f"input[{index}]: windows.seconds exceeds {offered['max_seconds']}",
                )

    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="emb")
    response.headers["X-Request-ID"] = request_id
    abort = AbortEvent()
    started = time.perf_counter()

    # CoreAI ANE embeddings run in the isolated, non-evicting CoreAIRouter
    # subprocess -- never touching ModelRouter's LRU cache or GenerationGate.
    if is_coreai_embedding(info):
        from .audio_api import get_coreai_router
        from .audio_router import AudioWorkerError

        from .subprocess_lifecycle import fire_and_forget_daemon

        coreai_router = get_coreai_router(request)
        abort.set_abort_callback(
            lambda: fire_and_forget_daemon(
                lambda: coreai_router.cancel_request_sync(request_id),
                name=f"coreai-cancel-{request_id[:12]}",
            )
        )
        model_path = str(Path(str(cfg["model_path"])).expanduser())
        payload = body.model_dump(exclude_none=True)
        try:
            payload = await asyncio.to_thread(_pre_resolve_coreai_media_urls, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to fetch remote media URL: {exc}") from exc
        try:
            with track_request(request_id, abort):
                raw = await coreai_router.embed(
                    request_id=request_id,
                    model_id=body.model,
                    model_path=model_path,
                    payload=payload,
                )
        except AudioWorkerError as exc:
            if is_oom_error(exc):
                # Do not sweep Python's MLX Metal cache from the asyncio event loop
                # while a resident MLX LLM may be mid-decode in another thread.
                logging.warning("embeddings %s (coreai-ane): OOM detected: %s", request_id, exc.detail)
                raise HTTPException(
                    status_code=503,
                    detail=f"Memory exhausted during ANE embedding; retry: {exc.detail}",
                    headers={"Retry-After": "2"},
                ) from exc
            status = 409 if exc.status_code == 499 else exc.status_code
            raise HTTPException(status_code=status, detail=exc.detail) from exc
        except asyncio.CancelledError:
            abort.set()
            raise

        from .providers.common.embedding import validate_embedding_result

        try:
            result = EmbeddingResult.model_validate(raw)
            expected_dims = body.dimensions or info["native_dimensions"]
            validate_embedding_result(
                result,
                expected_items=len(body.input),
                expected_dims=expected_dims,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"CoreAI ANE worker returned invalid embedding payload: {exc}",
            ) from exc
        result.request_id = request_id
        result.elapsed_ms = (time.perf_counter() - started) * 1000
        logging.debug(
            "embeddings %s (coreai-ane): model=%s items=%d dims=%d tokens=%s elapsed=%.1fms",
            request_id, body.model, len(body.input), result.dimensions,
            result.input_tokens, result.elapsed_ms,
        )
        from .observability import record_event
        record_event(
            "embedding",
            tier="metrics",
            min_level="minimal",
            source="embeddings",
            fields={
                "model": body.model,
                "items": len(body.input),
                "dimensions": result.dimensions,
                "elapsed_ms": result.elapsed_ms,
                "compute": "ane",
            },
        )
        return result

    executor = _executor_pool.acquire()

    def work():
        with track_request(request_id, abort):
            provider = router.get_provider(body.model)
            # Reserve activity under the same lock eviction uses, before waiting
            # for the inference gate. Never run an already-evicted provider.
            with router.cache_lock:
                if router.providers.get(body.model) is not provider:
                    raise ModelBusyError("Model was evicted before embedding admission; retry")
                active = provider.generation_active()
                active.__enter__()
            try:
                result = provider.embed(body, abort)
                result.request_id = request_id
                result.elapsed_ms = (time.perf_counter() - started) * 1000
                logging.debug(
                    "embeddings %s: model=%s items=%d dims=%d tokens=%s elapsed=%.1fms",
                    request_id, body.model, len(body.input), result.dimensions,
                    result.input_tokens, result.elapsed_ms,
                )
                from .observability import record_event
                record_event("embedding", tier="metrics", min_level="minimal", source="embeddings",
                             fields={"model": body.model, "items": len(body.input),
                                     "dimensions": result.dimensions, "elapsed_ms": result.elapsed_ms})
                return result
            except (TimeoutError, OSError, GenerationFailed):
                # gguf_embeddings unloads the dead subprocess on timeout/socket error;
                # evict the dead provider entry so the next call cleanly reloads.
                if getattr(provider, "provider_name", "") == "gguf" and getattr(provider, "_base_url", True) is None:
                    with router.cache_lock:
                        if router.providers.get(body.model) is provider:
                            router.providers.pop(body.model, None)
                            router._last_used_ts.pop(body.model, None)
                raise
            finally:
                active.__exit__(None, None, None)

    future = asyncio.get_running_loop().run_in_executor(executor, work)
    # Worker ownership survives HTTP-task cancellation. A callback returns the
    # executor only when work (and all media cleanup) has actually completed.
    future.add_done_callback(lambda done: _executor_pool.release(executor))
    try:
        return await asyncio.shield(future)
    except InvalidGenerationRequest as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GenerationCancelled as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except asyncio.CancelledError:
        abort.set()
        raise
    except Exception as exc:
        if is_oom_error(exc):
            # MLX allocator cleanup already ran on the pinned worker thread under
            # _gen_gate inside BaseProvider.embed before releasing the gate.
            logging.warning("embeddings %s: OOM detected (cache cleared on worker): %s", request_id, exc)
            raise HTTPException(
                status_code=503,
                detail=f"Memory exhausted during embedding; cache cleared, retry: {exc}",
                headers={"Retry-After": "2"},
            ) from exc
        raise
