# src/heylook_llm/monitoring_api.py
"""Monitoring and discovery routes: system metrics, the performance profile,
server capabilities, and the prompt-cache clear. Split out of api.py in
v1.79.67; the resource-snapshot loop in api.py shares the metrics collector
through get_metrics_collector()."""
import asyncio
import threading

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from starlette.responses import JSONResponse, Response

from heylook_llm.auth import require_admin_token
from heylook_llm.config import (
    CacheClearRequest,
    CacheClearResponse,
    SystemMetricsResponse,
)
from heylook_llm.perf_collector import VALID_TIME_RANGES, get_perf_collector
from heylook_llm.providers.common.generation_gate import ModelBusyError
from heylook_llm.router import ModelRouter
from heylook_llm.streaming_utils import is_worker_stalled, run_on_pinned_worker
from heylook_llm.system_metrics import SystemMetricsCollector

monitoring_router = APIRouter(tags=["Monitoring"])


@monitoring_router.get(
    "/health",
    summary="Health Check",
    description=(
        "Unauthenticated liveness check returning only `{\"status\": \"ok\"}` "
        "(or HTTP 503 `{\"status\": \"stalled\"}` when an active generation worker "
        "has stalled). Discloses no version, hardware, configuration, or model information."
    ),
)
async def health_check():
    if is_worker_stalled():
        return JSONResponse({"status": "stalled"}, status_code=503)
    return {"status": "ok"}


@monitoring_router.head("/health", include_in_schema=False)
async def health_check_head():
    return Response(status_code=503 if is_worker_stalled() else 200)


# The system metrics collector: created on first use, shared by the metrics
# route and api.py's resource-snapshot loop (double-checked locking).
_metrics_collector: SystemMetricsCollector | None = None
_metrics_collector_lock = threading.Lock()


def get_metrics_collector(router: ModelRouter) -> SystemMetricsCollector:
    """Get or create the system metrics collector (thread-safe)."""
    global _metrics_collector
    if _metrics_collector is None or _metrics_collector.router is not router:
        with _metrics_collector_lock:
            # Double-check after acquiring lock
            if _metrics_collector is None or _metrics_collector.router is not router:
                _metrics_collector = SystemMetricsCollector(router, cache_ttl_seconds=30.0)
    return _metrics_collector


@monitoring_router.get("/v1/system/metrics",
    summary="Get System Metrics",
    description="""
Get current system resource and model metrics for monitoring dashboards.

**Returns:**
- System metrics: RAM usage, CPU percentage
- Per-model metrics: Context usage, memory, active requests
- Cached for 30 seconds to minimize polling overhead

**Use Cases:**
- Build monitoring dashboards
- Track context window usage during conversations
- Monitor system resource consumption
- Alert on high memory/context usage

**Polling:**
- Recommended poll interval: 5-10 seconds
- Backend caches metrics for 30 seconds
    """,
    response_model=SystemMetricsResponse,
    response_description="Current system and model metrics",
)
async def get_system_metrics(request: Request, force_refresh: bool = False):
    """
    Get current system and model metrics.

    Args:
        force_refresh: If true, bypass cache and collect fresh metrics
    """
    router = request.app.state.router_instance
    collector = get_metrics_collector(router)
    return await asyncio.to_thread(collector.collect, force_refresh=force_refresh)


@monitoring_router.get("/v1/performance/profile/{time_range}",
    summary="Performance Profile",
    description="Aggregated performance profiling data for the Performance applet. "
                "Valid time_range values: 1h, 6h, 24h, 7d.",
)
async def get_performance_profile(time_range: str):
    """Return aggregated performance profile from in-memory ring buffer."""
    if time_range not in VALID_TIME_RANGES:
        raise HTTPException(status_code=400, detail=f"Invalid time_range. Must be one of: {', '.join(sorted(VALID_TIME_RANGES))}")
    return get_perf_collector().build_profile(time_range)


@monitoring_router.get("/v1/capabilities",
    summary="Get Server Capabilities",
    description="""
Get detailed information about server capabilities.

**Returns:**
- Metal device information
- Supported features and endpoints
- Optimal usage recommendations
- API extensions

**Use this endpoint to:**
- Get recommendations for best performance
- Understand server limits and capabilities

**Client Integration:**
Clients should query this endpoint on startup to discover:
1. Preferred image format
2. Request patterns
3. Available performance features

Generation is serialized through ONE process-wide queue, so concurrent
requests wait their turn whatever model they name.
    """,
    response_description="Server capabilities",
)
async def get_capabilities(request: Request):
    """Get server capabilities."""
    from heylook_llm import __version__ as server_version

    # Check Metal availability
    try:
        import mlx.core as mx
        has_metal = mx.metal.is_available()
        if has_metal:
            device_info = mx.device_info()
            metal_info = {
                "available": True,
                "device_name": device_info.get("device_name", "Unknown"),
                "max_recommended_working_set_size": device_info.get("max_recommended_working_set_size", 0)
            }
        else:
            metal_info = {"available": False}
    except Exception:
        metal_info = {"available": False}

    from heylook_llm.audio_models import audio_runtime_available
    from heylook_llm.coreai_router import coreai_runtime_available

    endpoints: dict = {
        # ONE inference wire (v1.79.66). Images ride it as content blocks;
        # there is no server-side resize anywhere any more.
        "messages": {
            "endpoint": "/v1/messages",
            "description": "Anthropic Messages-conformant wire: top-level system "
                           "(string or text+image blocks on models with system_media), "
                           "typed content blocks with nested `source`, Anthropic "
                           "stop_reason vocabulary. No server-side resize -- "
                           "clients downscale before sending.",
            "supports_base64": True,
            "supports_system_media": True,
            "supports_video": True,
            "server_side_image_resize": False,
        },
        "cache_warm": {
            "endpoint": "/v1/cache/warm",
            "description": "Prefill-only prefix cache warm supporting system-only "
                           "warm (`messages: []`), open trailing user turns "
                           "(`open_final_user_turn: true`), and `DELETE /v1/requests/{id}` cancellation.",
            "supports_open_final_user_turn": True,
            "supports_system_only": True,
        },
        "messages_branches": {
            "endpoint": "/v1/messages/branches",
            "description": "Single-prefill shared-prefix multi-branch generation "
                           "(2..8 arms) on MLX models carrying `shared_prefix_batch`. "
                           "Supports non-streaming JSON and multiplexed SSE (`branch_index` "
                           "+ terminal `branches_stop`).",
            "min_branches": 2,
            "max_branches": 8,
            "supports_streaming": True,
        },
    }
    has_mlx_audio = audio_runtime_available()
    has_coreai = coreai_runtime_available()
    endpoints["embeddings"] = {
        "endpoint": "/v1/embeddings",
        "description": "Multimodal embeddings over MLX, GGUF, or an isolated non-evicting CoreAI ANE worker.",
        "supports_coreai_ane": has_coreai,
    }
    if has_mlx_audio or has_coreai:
        endpoints["audio_transcriptions"] = {
            "endpoint": "/v1/audio/transcriptions",
            "description": "Multipart WAV speech-to-text in an isolated non-evicting MLX or CoreAI ANE worker.",
            "supported_formats": ["wav"],
        }
    if has_mlx_audio:
        endpoints["audio_speech"] = {
            "endpoint": "/v1/audio/speech",
            "description": "Streaming containerless PCM16 and WAV text-to-speech in an isolated non-evicting MLX worker.",
            "supported_formats": ["pcm", "wav"],
            "supports_streaming_pcm": True,
        }

    capabilities = {
        "server_version": server_version,
        "metal": metal_info,
        "endpoints": endpoints,
        "features": {
            "streaming": True,
            "model_caching": {
                "enabled": True,
                "eviction_policy": "LRU",
            },
            "vision_models": True,
            "max_image_size": "No hard limit; clients downscale before sending",
            "supported_image_formats": ["JPEG", "PNG", "WEBP", "BMP", "GIF"]
        },
        "recommendations": {
            "image_format": {
                "preferred": "JPEG",
                "quality": 85,
                "note": "JPEG with quality 85 provides best size/quality tradeoff"
            },
            "request_pattern": {
                "use_streaming": "For responses > 100 tokens",
                "reuse_connection": "Keep-alive recommended",
            }
        },
    }

    return capabilities


@monitoring_router.post("/v1/cache/clear",
    summary="Clear Prompt Caches",
    dependencies=[Depends(require_admin_token)],
    description="""
Clear prompt caches for a specific model or all models.

**Use Cases:**
- Free memory by clearing unused caches
- Reset cache state when switching contexts
- Troubleshooting cache-related issues

**Note:** This clears in-memory caches. The next request will rebuild the cache.
A gguf model is unloaded, because llama-server cannot empty its prompt cache
while it runs; the next request loads it again.

**Busy:** a model that is generating, or whose generation gate is still held
after a short wait (`CLEAR_CACHE_WAIT_S`), is not cleared; the route then
answers 503 with `error.code: "model_overloaded"`, `Retry-After`, and the
reason in `error.message`. A 200 with `deleted_count: 0` means no loaded model
had a cache to clear.
    """,
    response_model=CacheClearResponse,
    response_description="Number of caches cleared",
)
async def clear_caches(request: Request, body: CacheClearRequest | None = Body(default=None)):
    """Clear the prefix cache of one loaded model, or of every loaded model.
    Each provider owns its cache (MLX: Heylook's CoW prefix cache per model), so
    this asks the providers; a model that is not loaded has no cache."""
    router: ModelRouter = request.app.state.router_instance
    loaded = router.get_loaded_models()
    target_model = body.model if body is not None else None
    targets = [target_model] if target_model else list(loaded)
    count = 0
    busy: list[str] = []  # each busy model's own reason
    for model_id in targets:
        provider = loaded.get(model_id)
        clear = getattr(provider, "clear_cache", None)
        if clear is None:
            continue
        try:
            if getattr(provider, "CACHE_CLEARED_BY_UNLOAD", False) is True:
                try:
                    cleared = await asyncio.to_thread(router.unload_model, model_id)
                except RuntimeError as exc:  # generating
                    raise ModelBusyError(str(exc)) from exc
            elif hasattr(provider, "_apc"):
                cleared = await run_on_pinned_worker(clear)
            else:
                cleared = await asyncio.to_thread(clear)
        except ModelBusyError as exc:
            busy.append(str(exc).removeprefix("MODEL_BUSY:").strip())
            continue
        if cleared:
            count += 1
    if busy:
        cleared_note = f" {count} other cache(s) were cleared." if count else ""
        raise ModelBusyError("MODEL_BUSY: " + " ".join(busy) + cleared_note)
    return CacheClearResponse(deleted_count=count)
