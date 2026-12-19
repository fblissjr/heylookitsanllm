# src/heylook_llm/api.py
"""App assembly (v1.79.67): the FastAPI app, its lifespan, the MODEL_BUSY
handler, router mounting and the static frontend mount.
Every route lives in a ``*_api.py`` router except ``/v1/data/clear`` below
and the asset routes ``frontend_static.py`` registers;
the OpenAPI narrative is
``openapi_doc.py``. (``request_guards.py`` held the guards the inference routes
shared until v2.0.30 removed it with the named-sampler system; what remains of
that concern is a validator on the wire model.) This module used to carry the
OpenAI-compatible chat route and several others; a new endpoint is a router
module plus one ``include_router`` line here and its tag below.
"""
import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from heylook_llm import __version__
from heylook_llm.busy_response import model_busy_response
from heylook_llm.model_registry import ModelConfigReadOnly
from heylook_llm.monitoring_api import get_metrics_collector
from heylook_llm.openapi_doc import build_openapi
from heylook_llm.perf_collector import ResourceSnapshot, get_perf_collector
from heylook_llm.providers.common.generation_gate import ModelBusyError
# Import order invariant: api.py (and router.py) must NOT import mlx.core at
# module import time so direct `uvicorn heylook_llm.api:app` invocations can
# activate local MLX overlays before Metal initialization (matching server.py).
from heylook_llm.router import ModelRouter


async def _resource_snapshot_loop(app: FastAPI) -> None:
    """Background task: record a ResourceSnapshot every 60 seconds."""
    collector = get_perf_collector()
    while True:
        await asyncio.sleep(60)
        try:
            router: ModelRouter = app.state.router_instance
            metrics_collector = get_metrics_collector(router)
            metrics = await asyncio.to_thread(metrics_collector.collect, force_refresh=True)

            # Compute rolling TPS from events in the last 60s. Success-only:
            # failed/503 events carry 0.0 tok/s and would drag the average
            # toward zero (same defect class as the trends aggregation).
            now = time.time()
            recent = collector.recent_events(now - 60)
            recent_ok = [e for e in recent if e.success]
            avg_tps = (sum(e.tokens_per_second for e in recent_ok) / len(recent_ok)) if recent_ok else 0.0

            collector.record_resource_snapshot(ResourceSnapshot(
                timestamp=now,
                memory_gb=metrics.system.ram_used_gb,
                gpu_percent=0.0,
                tokens_per_second=avg_tps,
                requests=len(recent),
            ))
        except Exception:
            logging.debug("Resource snapshot collection failed", exc_info=True)

        from heylook_llm.memory import safe_mm_call
        safe_mm_call(getattr(app.state, "memory_manager", None), "maybe_log_baseline")
        safe_mm_call(getattr(app.state, "memory_manager", None), "tick")

        # Throttled (~hourly) rotation of the JSONL telemetry streams (size + age).
        from heylook_llm import observability
        observability.maybe_rotate()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The router is now initialized in server.py and passed in app.state.
    # Attach the MemoryManager here so it shares the router's lifetime.
    router: ModelRouter = app.state.router_instance
    from heylook_llm.audio_router import AudioRouter
    if getattr(app.state, "audio_router", None) is None:
        app.state.audio_router = AudioRouter(
            log_config=getattr(app.state, "audio_log_config", None),
        )
    router.audio_router = app.state.audio_router

    from heylook_llm.coreai_router import CoreAIRouter, collect_coreai_models_from_config
    if getattr(app.state, "coreai_router", None) is None:
        app.state.coreai_router = CoreAIRouter()
    router.coreai_router = app.state.coreai_router
    router.coreai_router.sync_registered_models(collect_coreai_models_from_config(router.app_config))

    from heylook_llm.memory import MemoryManager
    memory_manager = MemoryManager(router=router, app_config=router.app_config)
    app.state.memory_manager = memory_manager
    router.memory_manager = memory_manager

    task = asyncio.create_task(_resource_snapshot_loop(app))

    # Initialize conversation database and managed voice registry snapshot
    from heylook_llm.db import get_connection, get_storage_table_counts
    from heylook_llm.voice_store import VoiceRegistry
    app.state.db = await get_connection()
    voice_registry = VoiceRegistry()
    await voice_registry.sync_from_db(app.state.db)
    app.state.voice_registry = voice_registry
    router.voice_registry = voice_registry

    # Wire the observability spine from the settings layer (the config file's
    # [settings] > default -- no env-var override layer, by design) and
    # disclose what's being written (open-source: user must see it's local).
    from heylook_llm.config_api import apply_runtime_settings, observability_log_dir
    from heylook_llm.storage_api import (
        check_js_security_watch_reminder,
        format_storage_startup_summary,
    )
    _obs = apply_runtime_settings(app)
    try:
        vac = await app.state.db.maybe_vacuum(_obs.maintenance_interval_days)
        if vac.get("ran"):
            logging.info(
                "SQLite startup vacuum reclaimed %.2f MB (%d -> %d bytes, freelist=%d pages, interval=%dd)",
                vac["reclaimed_bytes"] / 1_000_000.0,
                vac["bytes_before"],
                vac["bytes_after"],
                vac["freelist_before"],
                _obs.maintenance_interval_days,
            )
    except Exception:
        logging.debug("SQLite startup vacuum skipped", exc_info=True)
    try:
        js_reminder = check_js_security_watch_reminder(_obs.maintenance_interval_days)
        if js_reminder:
            logging.warning("%s", js_reminder)
    except Exception:
        logging.debug("JS security check reminder skipped", exc_info=True)
    logging.info(
        "Observability: level=%s · %s (JSONL) · %dd retention · nothing transmitted "
        "· configure/disable: /v1/admin/config",
        _obs.observability_level, observability_log_dir(), _obs.observability_retention_days,
    )
    try:
        db_counts = await get_storage_table_counts(app.state.db)
        logging.info(
            format_storage_startup_summary(
                db_path=app.state.db.path,
                log_dir=observability_log_dir(),
                observability_level=_obs.observability_level,
                db_counts=db_counts,
            )
        )
    except Exception:
        logging.debug("Storage startup summary skipped", exc_info=True)
    # AFTER the level is resolved from settings: log_startup_info honors the
    # kill switch, so calling it earlier would read the pre-configure default
    # and skip the record even when telemetry is enabled.
    memory_manager.log_startup_info()

    # The `--model-id` pre-warm, now that telemetry is wired: its load is
    # recorded like every later one. Off the event loop; startup waits for it
    # as it always did (the load used to run before uvicorn started).
    await asyncio.to_thread(router.prewarm_startup_model)

    # Warm the model-list derivation off the request path (router.py,
    # warm_model_facts), now and after every config reload.
    router.warm_model_facts_on_load = True
    router.warm_model_facts()

    yield

    # Abort and drain active conversation generation tasks BEFORE unloading
    # models or closing SQLite so in-flight partials persist cleanly and no
    # task touches a closed DB connection.
    try:
        from heylook_llm.conversation_generate_api import shutdown_active_runs
        await shutdown_active_runs(timeout=5.0)
    except Exception:
        logging.error("Error draining active conversation runs at shutdown", exc_info=True)

    # Reap child processes FIRST and in its own try: the gguf provider's
    # "loaded model" is a running llama-server subprocess in its own process
    # group, which the terminal's Ctrl-C never reaches. Anything still loaded
    # when we exit becomes a multi-GB orphan (PPID 1). Ordered ahead of the DB
    # close, and guarded, so no later teardown failure can strand it.
    try:
        audio_router = getattr(app.state, "audio_router", None)
        if audio_router is not None:
            await asyncio.to_thread(audio_router.shutdown)
    except Exception:
        logging.error("Error shutting down audio worker at shutdown", exc_info=True)

    try:
        coreai_router = getattr(app.state, "coreai_router", None)
        if coreai_router is not None:
            await asyncio.to_thread(coreai_router.shutdown)
    except Exception:
        logging.error("Error shutting down CoreAI worker at shutdown", exc_info=True)

    try:
        router.unload_all()
    except Exception:
        logging.error("Error unloading models at shutdown", exc_info=True)

    # Cancel background tasks BEFORE closing the database so no task can
    # touch a closed connection during shutdown.
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    # Close database connection (runs PRAGMA optimize + WAL checkpoint)
    try:
        if hasattr(app.state, "db") and app.state.db:
            await app.state.db.close()
    except Exception:
        logging.error("Error closing the database at shutdown", exc_info=True)

    logging.info("Server shut down.")

app = FastAPI(
    title="HeylookLLM - High-Performance Local LLM Server",
    # DERIVED, never hand-written: this sat at 1.20.0 for ~60 releases and is
    # the first thing an integrating client reads off /openapi.json.
    version=__version__,
    # The real description is the narrative in custom_openapi() below, which
    # replaces this wholesale. Left as one line so the two cannot drift:
    # editing THIS string changes nothing a client ever reads.
    description="See the generated description in custom_openapi().",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    openapi_tags=[
        {"name": "Audio", "description": "Native MLX speech-to-text (/v1/audio/transcriptions) and streaming text-to-speech (/v1/audio/speech) in an isolated non-evicting child worker"},
        {"name": "Embeddings", "description": "Multimodal embeddings through MLX and llama-server"},
        {
            "name": "Models",
            "description": "Model lifecycle an INFERENCE client may drive: load (and optionally warm) a model before generating, so a cold multi-GB load happens in a request the client can show progress against rather than inside an opaque generate call. Gated like inference, not like admin -- a generate request already loads and can evict"
        },
        {
            "name": "Messages API",
            "description": "THE inference wire (v1.79.66: the OpenAI-compatible chat route was removed). Anthropic Messages-conformant: top-level system prompt, typed content blocks, block-structured SSE, plus documented heylook extensions. The wire this project's own frontend speaks."
        },
        {
            "name": "Requests",
            "description": "Cancel an in-flight generation by the X-Request-ID the client sent -- the only way to stop a NON-streaming run, which writes nothing until it finishes and so never notices an abandoned client"
        },
        {
            "name": "Admin",
            "description": "Model management endpoints for CRUD, scanning, importing, and monitoring models"
        },
        {
            "name": "Config",
            "description": "Operational settings (observability level/retention, ...) -- runtime CRUD, stored in heylook.toml's [settings], resolved file > default. There is deliberately no env-var override layer: an env var silently beating a value set here would be invisible in the UI that set it"
        },
        {
            "name": "Telemetry",
            "description": "Frontend client telemetry ingestion (v3 -> observability events stream)"
        },
        {
            "name": "Monitoring",
            "description": "Performance monitoring and server status endpoints"
        },
        {
            "name": "Conversations",
            "description": "Conversation storage and message management"
        },
        {
            "name": "Presets",
            "description": "Saved presets: named system prompt + sampler parameter bundles"
        },
        {
            "name": "Frontend",
            "description": "Frontend applet manifest discovery",
        },
        {
            "name": "Auth",
            "description": "Browser session sign-in and logout when the server-wide access gate is enabled"
        },
    ]
)

# MODEL_BUSY -> 503, for every route that does not swallow it (v1.79.57).
#
# THE POINT IS THE DEFAULT. `busy_response.py` has been the one speller since
# v1.79.53, but a helper cannot make anyone call it: v1.79.48 added a fourth
# route that never did, and its `except Exception` turned backpressure into a
# 500 for five releases. Six MORE routes were doing the same when this handler
# was written -- answering 500, 400, and in one case 200 with the busy
# sentence stringified into a data field.
#
# A helper you must remember to call has a census. A handler registered here
# has a POPULATION: every route that lets the exception out. That inverts the
# failure mode -- a new route now has to actively swallow to get this wrong,
# instead of having to actively remember to get it right. The remaining hole
# is exactly that swallow, and it is what tests/unit/test_model_busy_reaches_
# the_handler.py asserts against.
@app.exception_handler(ModelBusyError)
async def _model_busy_handler(request: Request, exc: ModelBusyError):
    return model_busy_response(exc)


# Same shape for a model-config write on a read-only instance: every writer
# raises it (model_registry.refuse_if_readonly), so every route that lets it
# out answers 409 without remembering to.
@app.exception_handler(ModelConfigReadOnly)
async def _model_config_readonly_handler(request: Request, exc: ModelConfigReadOnly):
    return JSONResponse(status_code=409, content={"detail": str(exc)})


# A message write while a generation streams into the conversation: the same
# envelope a second generate gets, so `error.code` covers both.
from heylook_llm.conversation_generate_api import install_generation_in_progress_handler
install_generation_in_progress_handler(app)


# No CORS middleware (v2.0.123): the UI is served from this origin and the
# other clients are not browsers, so a cross-origin grant only let any web page
# the owner opened drive this unauthenticated API. Without it, a browser
# refuses a cross-origin JSON request at the preflight.
#
# The same page could still reach it as ITS OWN origin by DNS rebinding;
# the Host check refuses that (host_check.py, v2.0.137).
# AccessGateMiddleware sits directly inside HostCheckMiddleware so every route,
# static asset, and streaming response shares one gate when a key is configured,
# while rebound Host headers still answer 403 first.
from heylook_llm.auth import AccessGateMiddleware
from heylook_llm.host_check import HostCheckMiddleware
app.add_middleware(AccessGateMiddleware)
app.add_middleware(HostCheckMiddleware)

# Every response echoes the client's X-Request-ID when it has none of its own
# (the busy 503 and error responses used to drop it).
from heylook_llm.request_registry import RequestIdEchoMiddleware
app.add_middleware(RequestIdEchoMiddleware)

# Treat stalled half-open streaming clients that stop reading TCP as
# disconnected so pinned MLX worker threads are released promptly (omlx#6585).
from heylook_llm.streaming_utils import ClientWriteStallMiddleware
app.add_middleware(ClientWriteStallMiddleware)

from heylook_llm.auth_api import auth_router
app.include_router(auth_router)

# Import and include Messages API router
from heylook_llm.messages_api import messages_router
app.include_router(messages_router)
from heylook_llm.embeddings_api import embeddings_router
app.include_router(embeddings_router)
from heylook_llm.audio_api import audio_api_router
app.include_router(audio_api_router)

# Model load for inference clients (NOT admin: a generate request already
# loads and can evict, so the admin token was gating nothing)
from heylook_llm.model_ops_api import model_ops_router, models_router
app.include_router(models_router)
app.include_router(model_ops_router)

# Request cancellation (top-level resource: the conversation-scoped
# DELETE /v1/conversations/{id}/generate cannot name a plain /v1/messages call)
from heylook_llm.requests_api import requests_router
app.include_router(requests_router)

# Import and include Admin API routers (order matters: fixed paths before catch-all)
from heylook_llm.admin_api import scan_import_router, admin_router, admin_ops_router
from heylook_llm.storage_api import storage_router
app.include_router(scan_import_router)
app.include_router(admin_router)
app.include_router(admin_ops_router)
app.include_router(storage_router)

# Import and include Conversation API router
from heylook_llm.conversation_api import conversation_router
app.include_router(conversation_router)

# Conversation-scoped generation (the server-side saga; same tag)
from heylook_llm.conversation_generate_api import generate_router
app.include_router(generate_router)

# Import and include Preset API router
from heylook_llm.preset_api import preset_router
app.include_router(preset_router)

# Operational settings admin (heylook.toml [settings]; file > default, no env layer)
from heylook_llm.config_api import config_router
app.include_router(config_router)

# Frontend telemetry ingestion (v3 client events -> observability events stream)
from heylook_llm.telemetry_api import telemetry_router
app.include_router(telemetry_router)

# Monitoring (in api.py itself until v1.79.67). The embeddings and
# hidden-states routers that used to mount beside it were removed in v2.0.40.
from heylook_llm.monitoring_api import monitoring_router
app.include_router(monitoring_router)

# Data management.
#
# THE ONE ROUTE DECLARED INLINE HERE, deliberately -- the module docstring's
# rule has this as its named exception. It fits no existing router and making
# one for a single handler was judged more ceremony than it buys: it is a
# store-wide destructive wipe rather than single-conversation CRUD, admin model
# management, or config.
#
# Two things follow, both worth knowing before "tidying" this away:
#   - test_startup_banner.py PINS the placement ("mounted on the app itself,
#     not via a router"), so moving it is a test change, not a pure refactor.
#   - presets and settings deliberately SURVIVE it (db.clear_all_data) -- they
#     are configuration, not data, the same split the schema-bump drop list
#     makes. The frontend's Danger zone and the E2E harness both call it.
from heylook_llm.auth import require_admin_token

@app.post("/v1/data/clear",
    summary="Clear All Data",
    description="Delete all conversations and messages from the database.",
    tags=["Conversations"],
    dependencies=[Depends(require_admin_token)],
)
async def clear_all_data(request: Request):
    from heylook_llm.db import get_db as _get_db, clear_all_data as _clear
    conn = _get_db(request)
    result = await _clear(conn)
    return result

# Optional applet backend routers under /api/applets/<id>/* (automatically
# gated by AccessGateMiddleware and CSRF checks).
from heylook_llm.applets.anatomy_api import anatomy_router
app.include_router(anatomy_router)
from heylook_llm.applets.loom_api import loom_router
app.include_router(loom_router)

# The frontend at `/`. Registration order is NOT load-bearing: there is no
# catch-all, and the two path params are scoped under /js/ and /css/, so no
# asset route can shadow the API. Mechanics + invariants: frontend_static.py.
from heylook_llm.frontend_static import mount_frontend
mount_frontend(app)


# The generated document lives in openapi_doc.py; FastAPI caches it on the
# app, so the first /openapi.json (or the startup banner) pays the build once.
def _openapi():
    return build_openapi(app)


app.openapi = _openapi
