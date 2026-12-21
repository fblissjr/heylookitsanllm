# src/heylook_llm/admin_api.py
"""Admin API endpoints for model management.

All endpoints under /v1/admin/models/ -- separated from the /v1/models list
(OpenAI list shape) that inference clients read.

``load`` is the one lifecycle op that is NOT here: it moved to
``POST /v1/models/{id}/load`` (model_ops_api.py) because the admin gate
protected nothing an inference request could not already do. ``unload`` and
``reload`` stay, because they stop a model out from under other clients.
"""

import asyncio
import logging
from dataclasses import asdict

from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request

from heylook_llm import chat_template_files, model_registry
from heylook_llm.auth import require_admin_token
from heylook_llm.capabilities import config_dict, derived_model_facts
from heylook_llm.config import (
    PROVIDER_CONFIG_CLASSES,
    AdminModelListResponse,
    AdminModelResponse,
    AdminValidationResult,
    ChatTemplatePreviewRequest,
    ChatTemplatePreviewResponse,
    ChatTemplateResponse,
    ChatTemplateUpdateRequest,
    PrefixSnapshotExportRequest,
    PrefixSnapshotExportResponse,
    configurable_fields,
    load_setting_fields,
    FitRequest,
    FitResponse,
    ModelCreateRequest,
    ModelStatusResponse,
    ModelUpdateRequest,
    ModelValidateRequest,
    ScanConfigRequest,
    ScanConfigResponse,
)
from heylook_llm.model_ops_api import load_and_warm
from heylook_llm.model_service import ModelService

logger = logging.getLogger(__name__)

admin_router = APIRouter(
    prefix="/v1/admin/models",
    tags=["Admin"],
    dependencies=[Depends(require_admin_token)],
)


def _get_service(request: Request) -> ModelService:
    """Get the ModelService instance from app state."""
    if not hasattr(request.app.state, 'model_service'):
        router = request.app.state.router_instance
        request.app.state.model_service = ModelService(router.config_path)
    return request.app.state.model_service


def _iter_worker_routers(request: Request):
    router = request.app.state.router_instance
    for attr in ("audio_router", "coreai_router"):
        worker = getattr(request.app.state, attr, None) or getattr(router, attr, None)
        if worker is not None:
            yield worker


def _get_loaded_model_ids(request: Request) -> set[str]:
    """Get the set of currently loaded model IDs (LLM + isolated audio/CoreAI workers)."""
    router = request.app.state.router_instance
    loaded = set(router.get_loaded_models().keys())
    for worker in _iter_worker_routers(request):
        try:
            loaded |= set(worker.get_loaded_model_ids())
        except Exception:
            pass
    return loaded


def _served_configs(request: Request) -> list:
    """Every model the ROUTER can serve -- heylook.toml plus discovery.

    The router's ``app_config`` is the merged snapshot built at startup and
    refreshed on reload, so it already contains discovered models. Reading it
    (rather than rescanning per request) is what keeps this surface honest:
    everything listed here resolves in ``router.get_provider``, so the v3
    Load button cannot 404 on a row the page just drew. It also keeps the
    recursive filesystem walk off the event loop -- these routes are async and
    never await, so a seconds-scale scan here freezes in-flight SSE streams.
    """
    return list(request.app.state.router_instance.app_config.models)


def _resolve_config(request: Request, model_id: str):
    """A model's config whether it is written down or only discovered."""
    written = _get_service(request).get_config(model_id)
    if written is not None:
        return written
    return next((m for m in _served_configs(request) if m.id == model_id), None)


def _safe_reload_config(request: Request) -> str | None:
    """Reload router config, returning a warning string on failure instead of raising.

    BLOCKING, and by more than a file read: reload_config re-runs discovery
    (model_registry.discover) as well as re-parsing heylook.toml. Every caller
    must already be off the event loop -- see the threadpool banner below.
    """
    try:
        request.app.state.router_instance.reload_config()
        return None
    except Exception as e:
        logger.error(f"Config reload failed after update: {e}")
        return f"Config saved but runtime reload failed: {e}. Changes will apply on next restart."


def _written_down_ids(request: Request) -> set[str]:
    """Ids with an actual heylook.toml entry (as opposed to discovered ones).

    One cheap TOML read, shared across a whole list render rather than paid
    per row.
    """
    return {c.id for c in _get_service(request).list_configs()}


def _model_config_to_response(mc, loaded_ids: set[str], router=None,
                              written_ids: set[str] | None = None) -> AdminModelResponse:
    """Convert a ModelConfig to an AdminModelResponse.

    ``source`` distinguishes a heylook.toml entry from a model discovery
    serves with no entry at all, and it is NOT derivable from ``config``.
    Checked live rather than assumed: a discovered model's ``config`` is not
    empty, it carries whatever the SCANNER set (model_path, mmproj_path,
    modalities, supports_thinking) because those fields really were assigned
    on the entry the merge built. So a discovered model reads on the wire
    exactly like a hand-written one with those keys stored -- which is the
    argument for this field, not against it. The UI needs the difference
    because editing a discovered model WRITES an entry for it, and because
    those values are re-derived every load rather than stored.
    ``written_ids=None`` means "caller did not compute it", which reports
    every model as configured -- the pre-v1.69.0 answer, and the safe one for
    callers that never see discovered models.

    ``capabilities`` is DERIVED through the same shared helper /v1/models
    uses. Reading ``mc.capabilities`` directly meant reporting the stored
    override, which is empty on every entry that never hand-wrote one -- so
    the Models page listed no capabilities at all while the chat page, one
    endpoint over, gated its whole UI on them.

    ``config`` is the STORED keys only (exclude_unset), not the resolved
    model. Absent IS how a default is spelled in heylook.toml, and the config
    editor renders exactly that distinction: a stored key is a set value, a
    missing one shows the schema default as a placeholder, and the row's
    non-default summary chip only exists because this response can tell the
    two apart. A resolved dump made every default look deliberately chosen
    (chip on every row, ``n_gpu_layers 999`` rendered as an explicit choice).

    ``engine`` is the engine contract (providers/contract.py), the same
    object /v1/models carries. Its ``runtime`` names the library that runs the
    model (mlx or llama.cpp) and is derived from the config, so it
    answers for UNLOADED models: a harness choosing arms needs the answer
    before loading. The
    router is passed for every row, loaded or not, because the contract reads
    which models have an entry from it.
    """
    loaded = mc.id in loaded_ids
    # Every DERIVED value on the row comes from the ONE derivation /v1/models
    # also reads (capabilities.derived_model_facts), so the two lists cannot
    # disagree. They land top-level beside `provider`, never inside `config`:
    # this repo derives the config editor's field list from the provider
    # classes, and a read-only value living in a config class would show up
    # on the models page as an editable option. The per-row filesystem cost
    # (config.json, GGUF header, template probes -- all cached after the first
    # read) is why this route runs on the threadpool.
    facts = derived_model_facts(mc, router)
    return AdminModelResponse(
        id=mc.id,
        provider=mc.provider,
        description=mc.description,
        tags=mc.tags,
        capabilities=facts.capabilities,
        config=config_dict(mc.config, exclude_unset=True),
        loaded=loaded,
        source=("config" if written_ids is None or mc.id in written_ids
                else "discovered"),
        stale_reload_fields=(
            router.stale_reload_fields(mc.id) if router is not None and loaded else []
        ),
        engine=facts.engine.model_dump(),
        thinking_default=facts.thinking_default,
        sampler_defaults=facts.sampler_defaults,
        sampler_sources=facts.sampler_sources,
    )


# =============================================================================
# Route registration order within admin_router matters!
#
# FastAPI matches routes in registration order. Because {model_id:path} uses
# Starlette's :path converter (greedy, matches slashes), a request like
# GET /v1/admin/models/my-model/status would be swallowed by a catch-all
# GET /{model_id:path} if the catch-all is registered first.
#
# Order: fixed paths -> sub-resource paths -> catch-all paths
# =============================================================================

# =============================================================================
# Why the mutating handlers below are `def`, not `async def`
#
# Each one does blocking work: a heylook.toml read/modify/write, and discovery
# (model_registry.discover -- a recursive walk of the [scan] folders plus GGUF
# header reads, unbounded in principle). An `async def` that never awaits runs
# that work ON the event loop, which freezes every in-flight SSE generation
# stream for its whole duration. A plain `def` hands the handler to FastAPI's
# threadpool instead; a handler that genuinely must await (remove_model_config)
# wraps the blocking calls in asyncio.to_thread.
#
# Note a single mutation runs the walk TWICE -- once in ModelService (to find
# the model whose own file an edit writes, or for the delete guard), once in
# the reload -- so this is not a theoretical stall. Kept as two scans on
# purpose: sharing one snapshot across the write and the reload would mean
# writing from a scan the reload no longer agrees with. Both are off the loop,
# so the cost is admin-request latency, not stalled streams.
#
# Read routes are heylook.toml-only or read the router's already-merged snapshot,
# and never scan (see _served_configs) -- but the two that build an
# AdminModelResponse (list, get) are `def` all the same: served vision is
# derived per row from the model dir's config.json, so a list response is one
# mtime-stat per served model. Small, and still disk, still per request, still
# the event loop if it were `async`.
# =============================================================================

# --- List (fixed path, no conflict) ---

@admin_router.get(
    "",
    summary="List All Model Configs",
    description="List all model configurations including disabled models, with full config details.",
    response_model=AdminModelListResponse,
)
def list_model_configs(request: Request):
    router = request.app.state.router_instance
    loaded_ids = _get_loaded_model_ids(request)
    configs = _served_configs(request)
    written = _written_down_ids(request)
    models = [_model_config_to_response(c, loaded_ids, router, written)
              for c in configs]
    return AdminModelListResponse(models=models, total=len(models))


# --- Create (fixed path, no conflict) ---

@admin_router.post(
    "",
    summary="Add Model Config",
    description="Add a new model configuration to heylook.toml.",
    response_model=AdminModelResponse,
    status_code=201,
)
def add_model_config(request: Request, body: ModelCreateRequest):
    service = _get_service(request)
    router = request.app.state.router_instance
    try:
        config = service.add_config(body.model_dump(exclude_none=True))
        warning = _safe_reload_config(request)
        loaded_ids = _get_loaded_model_ids(request)
        response = _model_config_to_response(
            config, loaded_ids, router, written_ids=_written_down_ids(request))
        result = response.model_dump()
        if warning:
            result["warning"] = warning
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# --- Sub-resource routes (must register BEFORE catch-all) ---

@admin_router.get(
    "/{model_id:path}/status",
    summary="Get Model Status",
    description="Get runtime status of a model (loaded state, memory, metrics).",
    response_model=ModelStatusResponse,
)
async def get_model_status(model_id: str, request: Request):
    router = request.app.state.router_instance
    for worker in _iter_worker_routers(request):
        if model_id in worker.get_loaded_model_ids():
            metrics = (await asyncio.to_thread(worker.collect_metrics_sync) or {}).get(model_id) or {}
            return ModelStatusResponse(
                loaded=True,
                memory_mb=metrics.get("memory_mb"),
                memory_source=metrics.get("memory_source"),
                requests_active=int(metrics.get("requests_active", 0)),
                requests_queued=int(metrics.get("requests_queued", 0)),
            )
    status = router.get_model_status(model_id)
    return ModelStatusResponse(**status)


@admin_router.post(
    "/{model_id:path}/fit",
    summary="Evaluate Memory Fit",
    description=(
        "Will this model (with optional candidate config edits) fit memory? "
        "Server-computed via heylook_llm.ram_fit -- clients must render this, "
        "never re-derive it. hard_working_set carries the engine asymmetry: "
        "over the Metal working set is FAIL for MLX, WARN for gguf."
    ),
    response_model=FitResponse,
)
def evaluate_model_fit(model_id: str, request: Request, body: FitRequest):
    # Sync on purpose: FastAPI runs it on a worker thread, keeping the file
    # stats + vm_stat/sysctl subprocess calls off the event loop. The only
    # MLX touched is mx.device_info() (a device query, no stream work) and
    # ram_fit caches it after the first call.
    from heylook_llm.ram_fit import fit_for_config, unsizeable_reason

    mc = _resolve_config(request, model_id)
    if mc is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    # exclude_none: absent and None both mean "use the provider default";
    # sizing only reads the path fields anyway.
    from heylook_llm.config import FILE_ONLY_FIELDS

    config = mc.config.model_dump(exclude_none=True)
    for key, value in body.config_overrides.items():
        if key in FILE_ONLY_FIELDS:
            logger.debug("fit(%s): ignoring file-only override key %r", model_id, key)
            continue
        if key == "model_path" or (key.endswith("_path") and value is not None):
            logger.debug("fit(%s): ignoring path override key %r", model_id, key)
            continue
        if value is None:
            # null = reset-to-default, same spelling as the PATCH contract
            config.pop(key, None)
        else:
            config[key] = value

    # Provider-derived, not layout-guessed: gguf is the one engine that
    # treats the working set as advisory.
    hard_working_set = mc.provider != "gguf"
    report = fit_for_config(config, body.headroom_gb, hard_working_set=hard_working_set)
    # A report that sizes to zero is a NON-ANSWER, not a pass -- 0 GiB clears
    # every ceiling, so returning it would be this gate waving through the
    # exact case it exists to refuse. Asked through the shared predicate
    # rather than re-derived: the hand-written form here required both a zero
    # AND the exact note "model_path does not exist", which `size_config_gb`
    # emits only when the path is missing entirely -- so an existing directory
    # holding no weight files answered "pass" (v1.79.56).
    if (why := unsizeable_reason(report)) is not None:
        raise HTTPException(
            status_code=422,
            detail={"field": "model_path", "error": why},
        )
    return FitResponse(**asdict(report))


@admin_router.post(
    "/{model_id:path}/reload",
    summary="Reload Model",
    description=(
        "Unload then load(+warm) as ONE server-owned operation -- the "
        "browser-driven unload-then-load pair could strand a model unloaded "
        "if the client died between the calls. Same response shape as /load. "
        "The optional JSON body sets the model's load settings for THIS load "
        "and persists them as its config (the same model.heylook.toml write a "
        "PATCH makes, so there is one place each value lives): an object of "
        "`load_setting` fields from /v1/admin/model-options (gguf: `ctx_size`, "
        "`flash_attn`). `null` means the default: the stored value is "
        "dropped and the model's derived default applies (the training "
        "context; flash attention on). A key that is not a load setting of the "
        "model's provider is a 400 that names the ones it has. When every "
        "value is unchanged and the model is already resident with nothing "
        "stale, this is a plain load (no restart) -- pressing Load with the "
        "same choices must not throw away a warm process."
    ),
)
async def reload_model(
    model_id: str,
    request: Request,
    warm: bool = False,
    settings: dict[str, Any] | None = Body(
        default=None,
        description="Load settings to load with, persisted as the model's "
                    "config; null = the default (unset).",
        examples=[{"ctx_size": 65536, "flash_attn": None}],
    ),
):
    import asyncio

    router = request.app.state.router_instance
    if settings:
        # Persist FIRST, through the one config writer, so the reload below
        # builds the provider from the saved values -- and so a later PATCH,
        # the models page, and this route can never disagree about what the
        # model is configured with. The provider check reads the merged view;
        # the stored values read the service, which is the file's truth
        # rather than the router's last-loaded snapshot.
        mc = router.app_config.get_model_config(model_id)
        if mc is None:
            raise HTTPException(status_code=400,
                                detail=f"Model '{model_id}' not found or not enabled")
        offered = load_setting_fields(PROVIDER_CONFIG_CLASSES[mc.provider])
        unknown = sorted(set(settings) - offered)
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"{', '.join(unknown)}: not a load setting of '{model_id}' "
                       f"(provider '{mc.provider}'); its load settings are "
                       f"{', '.join(sorted(offered)) or 'none'}",
            )
        service = _get_service(request)
        written = await asyncio.to_thread(service.get_config, model_id) or mc
        stored = written.config.model_dump(exclude_unset=True)
        changes = {k: v for k, v in settings.items() if v != stored.get(k)}
        if changes:
            try:
                await asyncio.to_thread(service.update_config, model_id, {"config": changes})
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        elif (model_id in router.get_loaded_models()
              and not await asyncio.to_thread(router.stale_reload_fields, model_id)):
            # Same values, resident, nothing else pending: a restart would
            # only pay the load again for an identical process. Off the loop:
            # the staleness check reads the template file (a GGUF header for
            # an embedded one).
            return await load_and_warm(router, model_id, warm)
    # Re-read heylook.toml first: the v3 editor flow has already
    # reload_config'd after its PATCH, but a hand-edit of the file has not --
    # without this, "reload" would rebuild the provider from stale config.
    try:
        await asyncio.to_thread(router.reload_config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Config reload failed: {e}")
    # A load already in flight would be silently JOINED by load_and_warm
    # (built from the pre-save config snapshot) while this route reports a
    # reload that never happened -- refuse honestly instead. Best-effort:
    # a load STARTING between this check and the load below still joins;
    # closing that fully would mean holding the per-model load lock across
    # the async boundary, which is not worth the machinery for an admin op.
    if router.is_loading(model_id):
        raise HTTPException(
            status_code=409,
            detail=f"A load of '{model_id}' is already in flight; "
                   f"reload after it completes.",
        )
    for worker in _iter_worker_routers(request):
        if model_id in worker.get_loaded_model_ids():
            await worker.unload_model(model_id)
            return await load_and_warm(router, model_id, warm)

    try:
        # to_thread: the unload drain can wait up to 30s, and running it on
        # the event loop would freeze the very SSE streams it is waiting to
        # drain (guaranteed timeout + force-unload under an active Metal
        # command buffer). The drain is NOT what covers an active generation
        # any more -- unload_model refuses that outright, below -- it covers
        # the cases the refusal does not: requests WAITING at the generation
        # gate (not "generating", but about to be), and force=True, which
        # skips the refusal and lands on the drain, which is when the 30s
        # matters most.
        # A reload of an unloaded model is just a load -- unload_model
        # returning False (not loaded) is not an error here.
        await asyncio.to_thread(router.unload_model, model_id)
    except RuntimeError as e:
        # A conflict the caller can act on rather than a server fault: the
        # model is GENERATING. This changes what this endpoint does:
        # a reload issued during any generation now refuses rather than waiting
        # the model out -- including a detached run the requester never started
        # and cannot see, since a run outlives the response that began it. The
        # raised message names the remedy (stop it, or force).
        raise HTTPException(status_code=409, detail=str(e))
    return await load_and_warm(router, model_id, warm)


@admin_router.post(
    "/{model_id:path}/unload",
    summary="Unload Model",
    description="Explicitly unload a model from the LRU cache.",
)
async def unload_model(model_id: str, request: Request):
    router = request.app.state.router_instance
    for worker in _iter_worker_routers(request):
        if model_id in worker.get_loaded_model_ids():
            unloaded_worker = await worker.unload_model(model_id)
            if unloaded_worker:
                return {"status": "unloaded", "model_id": model_id}
            return {"status": "not_loaded", "model_id": model_id}

    # Same two mechanisms as /reload (ride-along fixes, same review): the
    # unload drain must not run ON the event loop (it waits on gate waiters
    # whose SSE delivery the loop drives), and a refusal is a 409 the caller
    # can act on, not a raw 500. The refusal: generating.
    try:
        unloaded = await asyncio.to_thread(router.unload_model, model_id)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if unloaded:
        return {"status": "unloaded", "model_id": model_id}
    return {"status": "not_loaded", "model_id": model_id}


# --- Catch-all routes (LAST -- {model_id:path} is greedy) ---

# ---------------------------------------------------------------------------
# Chat template
#
# The template is the single biggest determinant of what a model actually
# sees, and until now nothing on any surface showed it: the ladder that picks
# it is documented, logged at load, and completely invisible from outside.
# These three routes are that surface. They read FILES, never a running
# process, so they answer for models that are not resident -- which is the
# case that matters, since the prompt format a model will load with is the
# thing worth seeing BEFORE loading it.
#
# Writing goes to one file beside the weights and touches no config at all
# (see chat_template_files for why the filename differs from the vendor's).
# Nothing here calls update_config, so editing a template cannot materialize
# a discovered entry, and revert is deleting our own file.
# ---------------------------------------------------------------------------

def _loaded_provider(request: Request, model_id: str):
    """The live provider for a model, or None when it is not resident."""
    router = request.app.state.router_instance
    return router.get_loaded_models().get(model_id)


def _template_view(request: Request, model_id: str):
    """Shared GET body -- also the response a write returns, so a client never
    has to re-fetch to learn what its write resolved to."""
    model = _resolve_config(request, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    provider = _loaded_provider(request, model_id)
    view = chat_template_files.view(
        model_id, model.provider, config_dict(model.config),
        loaded_template=getattr(provider, "loaded_chat_template", None),
    )
    stable, note = chat_template_files.prefix_stability(view.template)
    replay, replay_note = chat_template_files.thinking_replay_stability(view.template)
    sources = chat_template_files.template_sources(
        model_id, model.provider, config_dict(model.config), view.template)
    gaps = (chat_template_files.llama_engine_gaps(view.template)
            if model.provider == "gguf" else None)
    return ChatTemplateResponse(**asdict(view), prefix_stable=stable, prefix_note=note,
                                replay_stable=replay, replay_note=replay_note,
                                engine_gaps=None if gaps is None else list(gaps),
                                sources=sources)


_NON_BASELINE_PROVENANCES = frozenset({
    "heylook override",
    "heylook variant",
    "bundled variant",
})


def _resolve_preview_baseline(sources: list[dict]) -> tuple[str | None, str | None]:
    """Pick the shipped vendor/embedded template as preview baseline, if present."""
    for src in sources:
        if src.get("provenance") not in _NON_BASELINE_PROVENANCES and src.get("provenance") != "explicit path":
            return src.get("template"), src.get("source")
    for src in sources:
        if src.get("provenance") not in _NON_BASELINE_PROVENANCES:
            return src.get("template"), src.get("source")
    return None, None


@admin_router.post(
    "/{model_id:path}/chat-template/preview",
    summary="Preview Chat Template",
    description=(
        "CPU-render a fixed multi-turn sample conversation through a candidate "
        "or in-force chat template inside the engine-mirroring Jinja environment. "
        "Returns off/on rendered prompts, char/token deltas and unified diffs "
        "against the model's shipped template, and derived behavior badges."
    ),
    response_model=ChatTemplatePreviewResponse,
)
def preview_chat_template(
    model_id: str,
    request: Request,
    body: ChatTemplatePreviewRequest = Body(default_factory=ChatTemplatePreviewRequest),
):
    model = _resolve_config(request, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    cfg = config_dict(model.config)
    provider = _loaded_provider(request, model_id)
    view = chat_template_files.view(
        model_id, model.provider, cfg,
        loaded_template=getattr(provider, "loaded_chat_template", None),
    )
    sources = chat_template_files.template_sources(model_id, model.provider, cfg, view.template)
    baseline, baseline_source = _resolve_preview_baseline(sources)
    candidate = body.template if body.template is not None else view.template
    result = chat_template_files.preview_template(
        candidate,
        baseline=baseline,
        baseline_source=baseline_source,
        model_path=str(cfg.get("model_path") or ""),
        provider=model.provider,
        preserve_thinking=body.preserve_thinking,
        reasoning_effort=body.reasoning_effort,
    )
    return ChatTemplatePreviewResponse(**result)


@admin_router.get(
    "/{model_id:path}/chat-template",
    summary="Get Chat Template",
    description=(
        "The chat template this model resolves to, which rung of the ladder "
        "produced it, and whether an override is in force. Reads files only -- "
        "it never loads a model and never queries a running one, so it answers "
        "for models that are not resident."
    ),
    response_model=ChatTemplateResponse,
)
def get_chat_template(model_id: str, request: Request):
    # Sync on purpose (threadpool): reads a model directory and, for gguf, the
    # GGUF header. Async here would put file I/O on the event loop and stall
    # in-flight SSE streams.
    return _template_view(request, model_id)


@admin_router.put(
    "/{model_id:path}/chat-template",
    summary="Set Chat Template",
    description=(
        "Write this model's chat-template override, beside its weights. "
        "Validated BEFORE anything touches disk -- llama-server turns a raised "
        "jinja exception into a 500, so an unparseable template would make "
        "every request to the model fail with nothing naming the cause. "
        "Takes effect on the model's next load: both engines bind the template "
        "at load, so the response's `stale` says whether a reload is owed."
    ),
    response_model=ChatTemplateResponse,
)
def set_chat_template(model_id: str, request: Request,
                      body: ChatTemplateUpdateRequest):
    model = _resolve_config(request, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    config = config_dict(model.config)
    try:
        _path, refused_shapes = chat_template_files.write_override(
            str(config.get("model_path") or ""), body.template,
            provider=model.provider, config=config,
        )
    except chat_template_files.TemplateWriteRefused as e:
        # 400, not 500: every refusal here is about the SUBMITTED template, and
        # the message is the whole point -- it names what would have broken.
        raise HTTPException(status_code=400, detail=str(e))
    # Disclosed on the WRITE response only, because only a write validates.
    # The write succeeded -- a template may legally decline a shape -- but a
    # shape the server actually sends will fail at generation instead of here,
    # and this is the one moment the operator can act on that.
    view = _template_view(request, model_id)
    view.refused_shapes = refused_shapes
    return view


@admin_router.delete(
    "/{model_id:path}/chat-template",
    summary="Remove Chat Template Override",
    description=(
        "Delete this model's override so it falls back to its own template. "
        "Safe because the override is a SEPARATE file: nothing the vendor "
        "shipped was ever modified, so there is no backup to restore and "
        "nothing to lose. 404 if no override exists."
    ),
    response_model=ChatTemplateResponse,
)
def delete_chat_template(model_id: str, request: Request):
    model = _resolve_config(request, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    config = config_dict(model.config)
    try:
        removed = chat_template_files.remove_override(
            str(config.get("model_path") or ""))
    except chat_template_files.TemplateWriteRefused as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not removed:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' has no chat template override to remove",
        )
    return _template_view(request, model_id)


@admin_router.post(
    "/{model_id:path}/prefix-snapshot",
    summary="Export Prefix Snapshot",
    description=(
        "Export the most recently cached prefix from a loaded MLX model to a "
        "`heylook_prefix_snapshot_v1` `.safetensors` file under the managed "
        "`data/prefix_snapshots/models/<slug>/` directory (keeping model weight "
        "directories read-only), optionally pinning `prefix_snapshot_path` in "
        "`model.heylook.toml` so it preloads on subsequent model loads. Never "
        "loads an idle model (409)."
    ),
    response_model=PrefixSnapshotExportResponse,
)
async def export_prefix_snapshot(
    model_id: str,
    request: Request,
    body: PrefixSnapshotExportRequest = Body(default_factory=PrefixSnapshotExportRequest),
):
    model = _resolve_config(request, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    if model.provider != "mlx":
        raise HTTPException(
            status_code=400,
            detail="Prefix snapshots are only supported on MLX models",
        )

    router = request.app.state.router_instance
    provider = router.get_loaded_models().get(model_id)
    if provider is None:
        raise HTTPException(
            status_code=409,
            detail=f"Model '{model_id}' is not loaded; load it and run a prompt first",
        )
    from .busy_response import model_busy_response
    from .providers.base import GenerationFailed
    from .providers.common.generation_gate import ModelBusyError
    from .streaming_utils import run_on_pinned_worker

    try:
        if hasattr(provider, "check_capacity"):
            provider.check_capacity()
    except ModelBusyError as e:
        return model_busy_response(e, provider)

    filename = body.filename.strip()
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or not filename.endswith(".safetensors")
    ):
        raise HTTPException(
            status_code=400,
            detail="filename must be a safe basename ending in '.safetensors'",
        )

    model_registry.refuse_if_readonly("prefix_snapshot")

    from .preset_snapshots import (
        PREFIX_SNAPSHOT_FORMAT,
        model_snapshot_dir,
        read_safetensors_header_metadata,
    )

    snap_dir = model_snapshot_dir(model_id)
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_dir_resolved = snap_dir.resolve()
    out_path = (snap_dir_resolved / filename).resolve()
    if out_path.parent != snap_dir_resolved:
        raise HTTPException(status_code=400, detail="Invalid snapshot filename")
    if out_path.exists():
        meta = read_safetensors_header_metadata(out_path)
        if not meta or meta.get("format") != PREFIX_SNAPSHOT_FORMAT:
            raise HTTPException(
                status_code=409,
                detail=f"Refusing to overwrite non-snapshot file '{filename}'",
            )

    try:
        exported = await run_on_pinned_worker(lambda: provider.export_prefix_snapshot(out_path))
    except ModelBusyError as e:
        return model_busy_response(e, provider)
    except GenerationFailed as e:
        raise HTTPException(status_code=409, detail=str(e))
    except KeyError:
        raise HTTPException(
            status_code=409,
            detail="No cached prefix to export yet — run a prompt on this loaded model first.",
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    pinned = False
    updated_model = None
    warning = None
    if body.pin:
        service = _get_service(request)
        try:
            updated_cfg, _ = service.update_config(
                model_id, {"config": {"prefix_snapshot_path": filename}}
            )
            warning = _safe_reload_config(request)
            loaded_ids = _get_loaded_model_ids(request)
            updated_model = _model_config_to_response(
                updated_cfg,
                loaded_ids,
                router,
                written_ids=_written_down_ids(request),
            )
            pinned = True
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    return PrefixSnapshotExportResponse(
        filename=exported["filename"],
        tokens=int(exported["tokens"]),
        layers=int(exported["layers"]),
        has_drafter=bool(exported.get("has_drafter", False)),
        file_bytes=int(exported["file_bytes"]),
        backend=str(exported.get("backend", "cow_prefix")),
        pinned=pinned,
        model=updated_model,
        warning=warning,
    )


# NOTE: these MUST stay above the bare `/{model_id:path}` routes below.
# That converter is greedy -- it matches slashes -- so a route declared
# after it never sees `<id>/chat-template`: the catch-all claims the whole
# tail as the model id and the handler 404s on a model that does exist.
# Every other sub-path route here (/status, /fit, /reload, ...) is above it
# for the same reason.
@admin_router.get(
    "/{model_id:path}",
    summary="Get Model Config",
    description="Get full configuration for a single model.",
    response_model=AdminModelResponse,
)
def get_model_config(model_id: str, request: Request):
    router = request.app.state.router_instance
    config = _resolve_config(request, model_id)
    if not config:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    loaded_ids = _get_loaded_model_ids(request)
    return _model_config_to_response(
        config, loaded_ids, router, written_ids=_written_down_ids(request)
    )


@admin_router.patch(
    "/{model_id:path}",
    summary="Update Model Config",
    description="Update specific fields of a model's configuration. Returns which fields require reload.",
)
def update_model_config(model_id: str, request: Request, updates: ModelUpdateRequest):
    service = _get_service(request)
    router = request.app.state.router_instance
    try:
        update_dict = updates.model_dump(exclude_none=True)
        cfg_updates = update_dict.get("config")
        cleared_snapshot = (
            isinstance(cfg_updates, dict)
            and "prefix_snapshot_path" in cfg_updates
            and cfg_updates["prefix_snapshot_path"] is None
        )
        config, reload_fields = service.update_config(model_id, update_dict)
        if cleared_snapshot and config.provider == "mlx":
            from heylook_llm.preset_snapshots import delete_model_snapshots

            delete_model_snapshots(model_id)
        warning = _safe_reload_config(request)
        loaded_ids = _get_loaded_model_ids(request)
        response = _model_config_to_response(
            config, loaded_ids, router, written_ids=_written_down_ids(request))
        result = {
            "model": response.model_dump(),
            "reload_required_fields": reload_fields,
        }
        if warning:
            result["warning"] = warning
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except TypeError as e:
        # A value pydantic accepts but TOML cannot serialize reaches the writer
        # and raises AFTER validation passed. That is a bad request, not a
        # server fault -- as a 500 it tells the caller nothing about which
        # value was rejected. (Nulls, the common case, are handled upstream as
        # "unset this field" and never get here.)
        raise HTTPException(
            status_code=400,
            detail=f"Config value is not storable in heylook.toml: {e}",
        )


@admin_router.delete(
    "/{model_id:path}",
    summary="Remove Model Config",
    description=(
        "Remove a model's heylook.toml entry. Model files stay on disk; a model "
        "under a scan folder is served again from discovery."
    ),
)
async def remove_model_config(model_id: str, request: Request):
    service = _get_service(request)
    router = request.app.state.router_instance

    # Refuse read-only mode and missing/discovered-only models BEFORE unloading
    # anything resident in memory.
    model_registry.refuse_if_readonly(service.config_path.name)
    if not await asyncio.to_thread(service.has_explicit_config, model_id):
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    # Unload if currently loaded -- off the event loop, and a refusal (the
    # model is generating) is a 409 BEFORE the config row is deleted: removing
    # a model mid-generation would be the worse half of the failure.
    for worker in _iter_worker_routers(request):
        if model_id in worker.get_loaded_model_ids():
            await worker.unload_model(model_id)
    try:
        await asyncio.to_thread(router.unload_model, model_id)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))

    # to_thread, not a sync handler: this route has to await the unload above,
    # so the blocking tail (the reload re-runs discovery) goes to a thread by hand.
    removed = await asyncio.to_thread(service.remove_config, model_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    from heylook_llm.preset_snapshots import delete_model_snapshots

    await asyncio.to_thread(delete_model_snapshots, model_id)
    warning = await asyncio.to_thread(_safe_reload_config, request)
    result: dict = {"status": "removed", "model_id": model_id}
    if warning:
        result["warning"] = warning
    return result


# --- Discovery cache ---

# NOTE: These are POST endpoints at fixed paths -- they must be registered
# BEFORE the catch-all {model_id:path} GET/PATCH/DELETE routes. FastAPI
# resolves routes in registration order, so we use the router's add_api_route
# to control order. The final registration order is handled at the bottom.

# --- Validate ---

def _validate_config(request: Request, validate_request: ModelValidateRequest):
    """Validate a model config without saving."""
    service = _get_service(request)
    result = service.validate_config(validate_request.model_dump())
    return AdminValidationResult(
        valid=result.valid,
        errors=result.errors,
        warnings=result.warnings,
    )


def _get_scan_config(request: Request):
    """The [scan] watch folders -- what the server discovers models from.

    models_served is filled here as well as on PUT: the same field reading a
    real count after a write and a hardcoded 0 on read would be a worse lie
    than omitting it.
    """
    saved = _get_service(request).get_scan_config()
    return {**saved, "models_served": len(_served_configs(request))}


def _put_scan_config(request: Request, body: ScanConfigRequest):
    """Update [scan]; a folder added here becomes servable models.

    `def`, not `async def`: this writes heylook.toml and then reloads the
    router, which re-runs discovery -- see the threadpool banner above.

    The reload is NOT optional here the way it is for a sampler tweak. Adding
    a folder changes WHAT EXISTS, and leaving the router on its old snapshot
    would show the caller a saved config whose models it cannot serve until
    something else happens to reload. The warning field carries a reload that
    failed, same contract as every other write route.
    """
    service = _get_service(request)
    try:
        saved = service.set_scan_config(
            folders=body.folders,
            scan_interval_seconds=body.scan_interval_seconds,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    warning = _safe_reload_config(request)
    served = len(_served_configs(request))
    result = {**saved, "models_served": served}
    if warning:
        result["warning"] = warning
    return result


# =============================================================================
# Route registration order matters for {model_id:path} catch-all.
# Fixed-path POST routes must come first.
# =============================================================================

# Create a separate router for the fixed-path endpoints that need priority
scan_import_router = APIRouter(
    prefix="/v1/admin/models",
    tags=["Admin"],
    dependencies=[Depends(require_admin_token)],
)

scan_import_router.add_api_route(
    "/scan-config",
    _get_scan_config,
    methods=["GET"],
    summary="Get Watch Folders",
    description=(
        "The [scan] table from heylook.toml: which folders the server "
        "discovers models from. Since v1.69.0 a model found here is SERVED "
        "with no [[models]] entry -- heylook.toml is override-only."
    ),
    response_model=ScanConfigResponse,
)

scan_import_router.add_api_route(
    "/scan-config",
    _put_scan_config,
    methods=["PUT"],
    summary="Set Watch Folders",
    description=(
        "Update [scan] and reload the router. Absent fields are left alone. "
        "Adding a folder makes every model under it servable; "
        "scan_interval_seconds=0 turns discovery off entirely. Comments in "
        "heylook.toml survive the write."
    ),
    response_model=ScanConfigResponse,
)

scan_import_router.add_api_route(
    "/validate",
    _validate_config,
    methods=["POST"],
    summary="Validate Config",
    description="Validate a model config without saving.",
)

# =============================================================================
# Server-level admin operations (prefix: /v1/admin, NOT /v1/admin/models)
# =============================================================================

admin_ops_router = APIRouter(
    prefix="/v1/admin",
    tags=["Admin"],
    dependencies=[Depends(require_admin_token)],
)


def _flatten_optional(schema: dict) -> dict:
    """Pull the real type out of pydantic's `anyOf: [T, null]` for Optional[T].

    Every optional field arrives wrapped, and a client should not have to
    understand that encoding to render a number input.
    """
    branches = schema.get("anyOf")
    if not branches:
        return schema
    real = [b for b in branches if b.get("type") != "null"]
    return real[0] if len(real) == 1 else schema


def _field_options(cls) -> list[dict]:
    """The editable options for one provider config class.

    Built from ``model_json_schema()`` rather than by introspecting
    annotations: pydantic already emits type, bounds, enum choices and the
    default, AND merges ``json_schema_extra``, so `effect`/`arg`/`ui` ride
    along for free. Hand-rolled introspection here would be a fourth thing to
    keep in step with the field declarations.
    """
    schema = cls.model_json_schema()
    properties = schema.get("properties", {})
    out = []
    for name in sorted(configurable_fields(cls)):
        prop = dict(properties.get(name, {}))
        inner = _flatten_optional(prop)
        entry = {
            "name": name,
            "effect": prop.get("effect"),
            "type": inner.get("type"),
            "default": prop.get("default"),
            "required": name in schema.get("required", []),
        }
        for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "enum", "items"):
            if key in inner:
                entry[key] = inner[key]
            elif key in prop:
                entry[key] = prop[key]
        # Pass-through hints declared on the field: `description` (what it
        # does and why you would reach for it), `arg` (the flag
        # actually emitted -- pinned to the argv builder by a test), `ui`,
        # `shape` ("flag" = a bare flag, no value), `reason` (why a
        # load_time_only field is not editable, which the class cannot imply),
        # and `load_setting` (offered by the load panel and taken by
        # /reload's body, plan W1).
        #
        # These ride the SAME derivation as `effect` on purpose: THIS
        # ENDPOINT IS THE ONLY PLACE THEY ARE PUBLISHED, and docs link here
        # rather than restating them. A hand-maintained table of field
        # applicability is this repo's named defect class.
        #
        # Not /openapi.json: no route binds a provider config class as a
        # typed body -- `ModelUpdateRequest.config` is deliberately a loose
        # dict, because which class validates it depends on a model lookup --
        # so the classes never appear in the served spec and their field
        # descriptions never reach it. The classes' own
        # `model_json_schema()` does carry both, which is exactly the trap:
        # checking the model and concluding the WIRE has it.
        for key in ("description", "arg", "ui", "shape", "reason", "file_only",
                    "load_setting"):
            if key in prop:
                entry[key] = prop[key]
        out.append(entry)
    return out


@admin_ops_router.get(
    "/model-options",
    summary="Model Option Schema",
    description=(
        "Every settable config option per provider, with the effect class that "
        "says WHEN a change takes effect: per_request (live), applies_live "
        "(re-read while loaded), requires_reload (needs a respawn -- confirm "
        "and name the cost), load_time_only (cannot be changed, not even by "
        "reloading), descriptive (changes what we advertise, not the process). "
        "Each field also carries `description` -- what it does and why you "
        "would reach for it. The provider key is the engine a field reaches "
        "(one engine per provider), with one exception its `description` "
        "names: `max_queue_depth` governs the process-global generation gate. "
        "Where a field is inert on some architectures of its engine, the "
        "field\'s own `description` says so. "
        "Derived from the provider config classes, so a new field appears here "
        "without touching this route, and cannot be added without declaring "
        "both its effect and its description."
    ),
)
async def get_model_options():
    """The schema a UI needs to render per-model defaults generically.

    This is deliberately NOT under /v1/admin/models: that router owns
    `/{model_id:path}`, which would capture this path as a model id.

    It is also the first consumer that can distinguish all the effect classes.
    Both in-process consumers collapse them -- the reload set to a binary, the
    import allowlist to "not identity" -- so until something reads `effect`
    per field, a misclassification is invisible.
    """
    return {
        "providers": {
            name: {"fields": _field_options(cls)}
            for name, cls in PROVIDER_CONFIG_CLASSES.items()
        }
    }


@admin_ops_router.post(
    "/reload",
    summary="Reload Models",
    description=(
        "Reload model configuration and clear model cache without restarting "
        "the server. Clears loaded models, re-reads heylook.toml, and returns "
        "the new model list."
    ),
)
async def reload_models(request: Request):
    """Reload model configuration without restarting.

    Off the event loop: worker unloads, clear_cache, and reload_config
    (which re-runs discovery) would otherwise freeze in-flight streams.
    """
    router = request.app.state.router_instance
    try:
        for worker in _iter_worker_routers(request):
            if worker.get_loaded_model_ids():
                await worker.unload_model(None)
        await asyncio.to_thread(router.clear_cache)
        await asyncio.to_thread(router.reload_config)
        return {
            "status": "success",
            "message": "Model configuration reloaded",
            "cache_cleared": True,
            "models_available": router.list_available_models(),
        }
    except Exception as e:
        logger.error(f"Failed to reload models: {e}")
        raise HTTPException(status_code=500, detail=str(e))
