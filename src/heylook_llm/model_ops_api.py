# src/heylook_llm/model_ops_api.py
"""Model lifecycle operations available to INFERENCE clients.

``POST /v1/models/{id}/load`` is here, not under ``/v1/admin``, because
gating it on the admin token protected nothing. Loading is exactly what an
inference request already does: ``/v1/messages`` calls
``router.get_provider(model_id)`` on the way in, so any client that can
generate can already trigger a multi-GB load and
(at ``max_loaded_models=1``) an eviction, just by naming a model in the
body. The admin gate only stopped a client from doing EXPLICITLY and
OBSERVABLY what it could already do implicitly. Whoever may generate may
load, while ``unload`` and ``reload`` stay admin, because those stop a model out from under other
clients, and ``GET /v1/admin/models`` stays admin because it discloses
``model_path`` and the full per-model config.

WHY A CLIENT WANTS THIS. The load happens BEFORE the response begins: the
route resolves the provider and only then returns a ``StreamingResponse`` or
starts the blocking consume. So during a cold load there is nothing on the
wire at all -- no headers, no ``message_start``, no keepalive -- on either
wire, streaming or not. A non-streaming client sees one long opaque POST and
cannot tell a loading model from a hung server. Calling this first moves
that wait into a request the client can label, and costs nothing it was not
already going to pay: without ``warm`` this IS ``get_provider``, the same
call, so a resident model answers in a round trip.

``warm=true`` additionally runs a 1-token generation through the normal
generation path, which pays the first-forward-pass (Metal kernel JIT) cost.
That takes the process-global FIFO generation gate, so it can QUEUE behind
another request's long run -- fine for a startup or model-switch readiness
call (which is what the harnesses use it for), wrong for a per-request
pre-flight. Bare ``/load`` never touches the gate.
"""

import logging
import time

from typing import Annotated, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from heylook_llm.busy_response import model_busy_response
from heylook_llm.capabilities import derived_model_facts
from heylook_llm.providers.common.generation_gate import ModelBusyError
from heylook_llm.router import ModelNotFound

logger = logging.getLogger(__name__)

model_ops_router = APIRouter(
    prefix="/v1/models",
    tags=["Models"],
)


class ImagePlanRequest(BaseModel):
    sizes: List[List[int]] = Field(
        description="Image sizes as [width, height] pixel pairs, the size each image "
                    "will be SENT at (after any client-side resize).")
    max_tokens: Optional[int] = Field(
        default=None,
        ge=16,
        le=16384,
        description="Optional per-image vision token budget. When set, each planned row "
                    "adds `recommended` ([width, height], snapped to the model's patch "
                    "grid) and `recommended_tokens` verified through the loaded engine.")
    budgets: Optional[List[Optional[Annotated[int, Field(ge=16, le=16384)]]]] = Field(
        default=None,
        description="The `max_tokens` each image block will carry, one per size (null for "
                    "none): `tokens` and `target` are then what that image costs with it. "
                    "MLX only.")


@model_ops_router.post(
    "/{model_id:path}/image-plan",
    summary="Plan Image Cost",
    description=(
        "What an image of each size costs this model (plan W4): `tokens` it adds "
        "to the prompt and, where the engine says, the `target` size it is "
        "resized to. Uses the resident engine's own processor / llama-server "
        "token counter when loaded, or falls back to static checkpoint vision "
        "geometry (`estimated: true`) when unloaded without ever loading weights. "
        "Returns 409 when unloaded and static geometry is unavailable, or 400 "
        "for a model served without images."
    ),
)
def image_plan(model_id: str, request: Request, body: ImagePlanRequest):
    # Sync on purpose (threadpool): the MLX half waits on a pinned MLX
    # thread and the gguf half on llama-server; neither belongs on the loop.
    from heylook_llm import image_plan as planner
    from heylook_llm.providers.base import InvalidGenerationRequest

    router = request.app.state.router_instance
    provider = router.get_loaded_models().get(model_id)
    if provider is None:
        mc = router.app_config.get_model_config(model_id) if hasattr(router, "app_config") else None
        if mc is None:
            raise HTTPException(status_code=409, detail=(
                f"{model_id} is not loaded -- load it to plan image sizes; planning "
                "never loads a model"))
        cfg_dict = mc.config.model_dump() if hasattr(mc.config, "model_dump") else dict(mc.config or {})
        cfg_dict.setdefault("provider", mc.provider)
        try:
            return {
                "model_id": model_id,
                **planner.plan_unloaded(model_id, cfg_dict, body.sizes, max_tokens=body.max_tokens,
                                         budgets=body.budgets),
            }
        except planner.UnloadedPlanUnavailable as e:
            raise HTTPException(status_code=409, detail=str(e))
        except InvalidGenerationRequest as e:
            raise HTTPException(status_code=400, detail=str(e))
    try:
        return {
            "model_id": model_id,
            **planner.plan(provider, body.sizes, max_tokens=body.max_tokens, budgets=body.budgets),
        }
    except InvalidGenerationRequest as e:
        raise HTTPException(status_code=400, detail=str(e))


@model_ops_router.post(
    "/{model_id:path}/load",
    summary="Load Model",
    description=(
        "Load a model into the LRU cache, optionally warming it. This is the "
        "same `router.get_provider` an inference request performs on its way "
        "in, so calling it first does not add work -- it MOVES the load out "
        "of an opaque generate call, which writes nothing to the connection "
        "while a multi-GB load runs, into a request a client can show "
        "progress against. A resident model answers in a round trip. "
        "`warm=true` also runs a 1-token generation (pays Metal kernel JIT) "
        "and therefore takes the FIFO generation gate, so it can queue behind "
        "another request's long run: use it for startup/model-switch "
        "readiness, not as a per-request pre-flight. Returns 200 with "
        "`warmed: false` + `warm_error` if only the warm generation failed -- "
        "the model is loaded and usable either way. 400 for an unknown or "
        "disabled id, the same answer the generate call would give. **503** "
        "with `Retry-After` when the model cannot be made room for because "
        "another is generating -- the same backpressure envelope the "
        "inference routes return, so a client classifies it the same way. A "
        "500 here is a genuine load failure and nothing else."
    ),
)
async def load_model(
    model_id: str,
    request: Request,
    warm: bool = False,
    warm_vision: bool = False,
):
    router = request.app.state.router_instance
    return await load_and_warm(router, model_id, warm, warm_vision=warm_vision, request=request)


def _synthetic_vision_data_url() -> str:
    """Build a tiny 64x64 solid-gray PNG data URL for VLM vision-tower JIT warmup."""
    import base64
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (128, 128, 128)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


async def load_and_warm(
    router,
    model_id: str,
    warm: bool,
    warm_vision: bool = False,
    *,
    request: Optional[Request] = None,
):
    """Returns the load result dict, or a 503 JSONResponse when the model
    is busy -- FastAPI passes a returned Response straight through, and
    both callers (`/v1/models/{id}/load`, admin `/reload`) return this
    verbatim, so both inherit the shared backpressure envelope."""
    # Audio models live in the isolated, non-evicting AudioRouter pool so
    # pre-loading/warming STT or TTS never evicts the resident LLM or waits
    # behind the LLM FIFO gate.
    mc = router.app_config.get_model_config(model_id) if hasattr(router, "app_config") else None
    if mc is not None:
        from pathlib import Path
        from heylook_llm.audio_api import get_audio_router, get_coreai_router
        from heylook_llm.audio_models import audio_info, is_coreai_audio
        from heylook_llm.audio_router import AudioWorkerError
        from heylook_llm.capabilities import config_dict
        from heylook_llm.embedding_models import embedding_info, is_coreai_embedding

        cfg = config_dict(mc.config)
        ainfo = audio_info(mc.provider, cfg)
        if ainfo is not None:
            worker_router = (
                get_coreai_router(request, router=router)
                if is_coreai_audio(ainfo)
                else get_audio_router(request, router=router)
            )
            try:
                return await worker_router.load_model(
                    model_id=model_id,
                    model_path=str(Path(str(cfg["model_path"])).expanduser()),
                    kind=ainfo["kind"],
                    warm=warm,
                )
            except AudioWorkerError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

        einfo = embedding_info(mc.provider, cfg)
        if is_coreai_embedding(einfo):
            worker_router = get_coreai_router(request, router=router)
            try:
                return await worker_router.load_model(
                    model_id=model_id,
                    model_path=str(Path(str(cfg["model_path"])).expanduser()),
                    kind="embedding",
                    warm=warm,
                )
            except AudioWorkerError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    # The one load(+warm) body -- shared by this route and admin's /reload,
    # so neither the warm contract nor the busy answer can fork between them.
    try:
        import asyncio
        provider = await asyncio.to_thread(router.get_provider, model_id)
    except ModelNotFound as e:
        # Only an unresolvable id is the caller's 400. A bare ValueError is a
        # failed load (corrupt weights, unsupported model_type) and falls to
        # the 500 below, the same split /v1/messages makes.
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        # MODEL_BUSY is BACKPRESSURE, not a broken model. It reached the
        # generic handler below and came back as a 500 carrying the same
        # sentence /v1/messages returns as a 503 -- so the same transient,
        # self-clearing condition had two status codes across two routes, and
        # the only thing separating this 500 from the genuine "that model
        # exists and failed to load" was a substring. A consuming client
        # classified on status, sent a wait down its unknown-model branch and
        # told the user to refresh the roster (measured against 1.79.52 and
        # reported 2026-08-31).
        #
        # busy_response.py exists precisely so this answer has ONE speller;
        # its own docstring names the three endpoints that use it, and .48
        # added a fourth route that did not. `provider` is deliberately not
        # passed: get_provider is what raised, so there is none to ask for a
        # queue capacity -- the helper's None branch covers exactly that.
        if isinstance(e, ModelBusyError):
            return model_busy_response(e)
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

    result: dict = {"status": "loaded", "model_id": model_id}
    if warm:
        from heylook_llm.config import ChatMessage, ChatRequest

        warm_request = ChatRequest(
            model=model_id,
            messages=[ChatMessage(role="user", content="hi")],
            max_tokens=1,
            stream=False,
        )

        def _consume() -> None:
            if provider.embedding:
                from heylook_llm.schema.embeddings import EmbeddingRequest
                provider.embed(EmbeddingRequest(model=model_id, input="hi"))
                return
            # A warm that yields NOTHING is not a warm. An engine that fails
            # in its first decode without raising (the shape an unhandled
            # engine error frame had until v2.0.13) would otherwise report
            # "warmed" and hand a dead model to whoever polled for readiness.
            gen = provider.create_chat_completion(warm_request)
            produced = 0
            try:
                for chunk in gen:
                    if getattr(chunk, "text", None) or getattr(chunk, "thinking", None) \
                            or getattr(chunk, "generation_tokens", 0):
                        produced += 1
            finally:
                gen.close()
            if not produced:
                raise RuntimeError(
                    "warm generation produced no tokens -- the engine answered "
                    "without generating; check the model's memory headroom "
                    "(Configure panel) and the server log")

        start = time.time()
        try:
            _mc = router.app_config.get_model_config(model_id)
            _is_mlx = (getattr(_mc, "provider", None) == "mlx") or hasattr(provider, "_apc")
            if provider.embedding:
                from heylook_llm.streaming_utils import _executor_pool
                executor = _executor_pool.acquire()
                future = asyncio.get_running_loop().run_in_executor(executor, _consume)
                future.add_done_callback(lambda done: _executor_pool.release(executor))
                await asyncio.shield(future)
            elif _is_mlx:
                from heylook_llm.streaming_utils import run_on_pinned_worker
                await run_on_pinned_worker(_consume)
            else:
                await asyncio.to_thread(_consume)
            result["warmed"] = True
            result["warm_ms"] = int((time.time() - start) * 1000)
        except Exception as e:
            result["warmed"] = False
            result["warm_error"] = str(e)[:500]

    if (
        warm_vision
        and bool(getattr(provider, "is_vlm", False))
        and not getattr(provider, "embedding", False)
    ):
        from heylook_llm.config import ChatMessage, ChatRequest, ImageUrl, ImageContentPart, TextContentPart

        vision_req = ChatRequest(
            model=model_id,
            messages=[
                ChatMessage(
                    role="user",
                    content=[
                        ImageContentPart(
                            type="image_url",
                            image_url=ImageUrl(url=_synthetic_vision_data_url()),
                        ),
                        TextContentPart(type="text", text="hi"),
                    ],
                )
            ],
            max_tokens=1,
            stream=False,
        )

        def _consume_vision() -> None:
            gen = provider.create_chat_completion(vision_req)
            produced = 0
            try:
                for chunk in gen:
                    if getattr(chunk, "text", None) or getattr(chunk, "thinking", None) \
                            or getattr(chunk, "generation_tokens", 0):
                        produced += 1
            finally:
                gen.close()
            if not produced:
                raise RuntimeError("warm_vision generation produced no tokens")

        v_start = time.time()
        try:
            _mc_v = router.app_config.get_model_config(model_id)
            _is_mlx_v = (getattr(_mc_v, "provider", None) == "mlx") or hasattr(provider, "_apc")
            if _is_mlx_v:
                from heylook_llm.streaming_utils import run_on_pinned_worker
                await run_on_pinned_worker(_consume_vision)
            else:
                await asyncio.to_thread(_consume_vision)
            result["warmed_vision"] = True
            result["warm_vision_ms"] = int((time.time() - v_start) * 1000)
        except Exception as e:
            logger.warning("warm_vision failed for %s: %s", model_id, e)
            result["warmed_vision"] = False
            result["warm_vision_error"] = str(e)[:500]
    return result


# GET /v1/models is DISCOVERY, not an operation: it was mounted on the app with
# no auth dependency (clients resolve ids from it before they do anything
# else), so it keeps its own router.
models_router = APIRouter(tags=["Models"])


@models_router.get("/v1/models",
    summary="List Available Models",
    description="""
List all models currently served by this server across chat LLMs, multimodal
embedding models (`engine.embedding`), and isolated STT/TTS audio models
(`engine.audio`, `mlx-audio` / `coreai-ane`).

**Use this endpoint to:**
- Discover install-local model IDs and which pool/runtime serves each model
- Gate client features on `capabilities` and inspect `engine` (`thinking`,
  `vision`, `decoding`, `embedding`, `audio`)
- Read resolved `sampler_defaults` and `sampler_sources` per chat model

**Returns:**
- Model IDs. These are INSTALL-LOCAL -- the registry is override-only, so the
  roster is whatever sits under the scanned folders on this machine. Resolve
  them here at runtime rather than hardcoding one (this description named a
  concrete id for years after that model was gone).
- `provider`, `modalities`, `capabilities`, and `engine` per row. Gate features
  on `capabilities` (what this server will SERVE) rather than `modalities`
  (what the checkpoint author declared) -- they differ on purpose. Filter chat
  selectors on `chat` (embedding and audio models never advertise `chat`).
- The OpenAI list shape (`object: "list"`, `data: [...]`), which is what the bundled frontend and external clients read
- Every served model: discovered under the scan folders, plus any heylook.toml entry
    """,
    response_description="List of available models (OpenAI list shape, heylook fields per row)",
)
def list_models(request: Request):
    """Get the list of available models (OpenAI list shape) with capabilities.

    Plain ``def`` (FastAPI threadpool), NOT ``async def``: deriving
    capabilities reads each model dir's ``config.json`` -- the template probes
    have always done so, and since v1.79.43 the vision capability resolves
    through the loader router, which stats the dir too. That is the same
    per-row filesystem cost that moved the two admin read routes off the event
    loop; the reads are mtime/lru cached and cheap on a warm local disk, and
    unbounded on a slow or network-mounted one.
    """
    router = request.app.state.router_instance
    models_data = []

    for model_id in router.list_available_models():
        model_entry = {
            "id": model_id,
            "object": "model",
            "owned_by": "user",
        }

        # Add capabilities and provider if available from config
        model_config = router.app_config.get_model_config(model_id)
        if model_config:
            model_entry["provider"] = model_config.provider

            # modalities = full author-declared DESCRIPTION (text/vision/audio/
            # video); capabilities below stays gated to what the server actually
            # SERVES (image input today) -- description != served.
            modalities = getattr(model_config.config, "modalities", None)
            if modalities:
                model_entry["modalities"] = modalities

            # Capabilities, the thinking default and the context window come
            # from the ONE derivation the admin row also reads
            # (capabilities.derived_model_facts), so a page reading either
            # list gates on the same capabilities, labels its "model default"
            # thinking choice with the value generation will use, and can
            # size a prompt against the ceiling the provider enforces instead
            # of learning it from a 400 (`engine.context.length`).
            facts = derived_model_facts(model_config, router)
            if facts.capabilities:
                model_entry["capabilities"] = facts.capabilities
            model_entry["thinking_default"] = facts.thinking_default
            model_entry["sampler_defaults"] = facts.sampler_defaults
            model_entry["sampler_sources"] = facts.sampler_sources
            # The engine contract: the same object the admin row carries.
            model_entry["engine"] = facts.engine.model_dump()

        models_data.append(model_entry)

    return {"object": "list", "data": models_data}
