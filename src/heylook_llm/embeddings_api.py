"""Non-streaming multimodal embeddings on the existing model lifecycle."""
import asyncio
import logging
import time

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response

from .embedding_models import embedding_info, is_coreai_embedding
from .capabilities import config_dict
from .providers.abort import AbortEvent
from .providers.base import InvalidGenerationRequest
from .providers.common.generation_gate import GenerationCancelled, ModelBusyError
from .request_registry import resolve_request_id, track_request
from .schema.embeddings import EmbeddingRequest, EmbeddingResult
from .streaming_utils import _executor_pool

embeddings_router = APIRouter(prefix="/v1", tags=["Embeddings"])


@embeddings_router.post(
    "/embeddings",
    response_model=EmbeddingResult,
    summary="Create Embeddings",
    description=(
        "Compute L2-normalized pooled embeddings (one vector per input item) "
        "on MLX, gguf, or non-evicting Apple Neural Engine (`coreai-ane`) "
        "embedding models. Supports mixed text/image/audio/video items, "
        "Matryoshka `dimensions`, model-advertised `prompt_name`, and sliding "
        "`video_windows` (`seconds`, `stride`, `sampling`: `'fps' | 'content'`). "
        "Strict schema (`extra='forbid'`); unknown model returns 404."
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
    for index, item in enumerate(body.input):
        if item.prompt_name is not None and item.prompt_name not in info["prompts"]:
            raise HTTPException(status_code=400, detail=f"input[{index}]: unknown prompt_name")
        if any(block.type not in info["modalities"] for block in item.content):
            raise HTTPException(status_code=400, detail=f"input[{index}]: unsupported modality")
        windows = [w for b in item.content if (w := getattr(b, "windows", None)) is not None]
        if windows:
            offered = info.get("video_windows")
            if not offered:
                raise HTTPException(status_code=400, detail=f"input[{index}]: video windows run on MLX/CoreAI embedding models only")
            if windows[0].seconds is not None and windows[0].seconds > offered["max_seconds"]:
                raise HTTPException(status_code=400, detail=f"input[{index}]: windows.seconds exceeds {offered['max_seconds']}")

    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="emb")
    response.headers["X-Request-ID"] = request_id
    abort = AbortEvent()
    started = time.perf_counter()

    # CoreAI ANE embeddings run in the isolated, non-evicting CoreAIRouter
    # subprocess -- never touching ModelRouter's LRU cache or GenerationGate.
    if is_coreai_embedding(info):
        from .audio_router import AudioWorkerError
        from .coreai_router import CoreAIRouter

        coreai_router = (
            getattr(request.app.state, "coreai_router", None)
            or getattr(router, "coreai_router", None)
        )
        if coreai_router is None:
            coreai_router = CoreAIRouter()
            request.app.state.coreai_router = coreai_router
            router.coreai_router = coreai_router
        abort.set_abort_callback(lambda: coreai_router.cancel_request_sync(request_id))
        model_path = str(Path(str(cfg["model_path"])).expanduser())
        payload = body.model_dump(exclude_none=True)
        try:
            with track_request(request_id, abort):
                raw = await coreai_router.embed(
                    request_id=request_id,
                    model_id=body.model,
                    model_path=model_path,
                    payload=payload,
                )
        except AudioWorkerError as exc:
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
