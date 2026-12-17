# src/heylook_llm/openapi_doc.py
"""The generated OpenAPI document: the narrative description, servers,
external docs and request examples that FastAPI cannot derive. Split out of
api.py in v1.79.67; api.py installs build_openapi as app.openapi."""
from fastapi.openapi.utils import get_openapi

from heylook_llm import __version__
from heylook_llm.config import DEFAULT_PORT


def build_openapi(app):
    """Build (once) and cache the schema on ``app``, as FastAPI's own does."""
    if app.openapi_schema:
        return app.openapi_schema

    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=f"""
# HeylookLLM API

Local multimodal LLM inference on Apple Silicon. One inference wire, one
model registry, per-model engine choice.

Server version **{__version__}**. Default base URL `http://localhost:{DEFAULT_PORT}`.

> **Integrating an external app?** Read
> [docs/api_integration.md](https://github.com/fblissjr/heylookitsanllm/blob/main/docs/api_integration.md)
> first. This schema is generated from the code and is authoritative for
> field names, types and bounds; that document covers which endpoint to pick
> and what will bite you, which a schema cannot express.

## Providers

- **mlx** (`mlx-vlm`) -- text, vision, video, and embeddings on Apple Silicon
  Metal.
- **gguf** (`llama.cpp`) -- one `llama-server` subprocess per loaded model.
  Adds audio input on `/v1/messages`; MLX rejects audio blocks (400), because
  audio towers are stripped at load.
- **mlx-audio** (`AudioRouter`) -- isolated, non-evicting child worker for MLX
  STT (`/v1/audio/transcriptions`) and streaming PCM16 / WAV TTS
  (`/v1/audio/speech`, `/v1/audio/voices`). Streams concurrently with LLM
  generation without entering the LLM LRU or FIFO gate.
- **coreai-ane** (`CoreAIRouter`) -- isolated, non-evicting Apple Neural Engine
  worker for compiled CoreAI/CoreML STT bundles and standalone ANE
  `EmbeddingGemma 2` bundles (`compute: "ane"`). Keeps both off Metal while an
  LLM is streaming.

## The inference wire

**`POST /v1/messages`** (Messages API) -- Anthropic Messages-conformant:
top-level `system` (string, or ordered text/image blocks on `"system_media"`
models), typed content blocks (including user-turn `video` frame bursts/clips
on `"video"` MLX models and engine-neutral Anthropic `tools` / `tool_choice`),
block-structured SSE ending at `message_stop` with no `[DONE]`, plus
documented heylook extensions (`heylook_progress`, `POST /v1/cache/warm`,
`X-Request-ID` cancellation). This
is the wire the bundled frontend speaks. Media blocks use Anthropic's
nested `source`
(`{{"type":"image","source":{{"type":"base64","media_type":...,"data":...}}}}`);
heylook's older flat spelling is still accepted. There is no server-side
resize -- clients downscale before sending (snapping to
`engine.vision.patch_align_px` when available). The OpenAI-compatible
`/v1/chat/completions` route was removed in v1.79.66: nothing the project
cares about spoke it, and one generation now has one grammar.

Every sampler knob is optional: **absent means the server-side sampler
cascade decides**. Sending a client-side default for `max_tokens` silently
overrides the model's configured floor.

## Quick start

```bash
curl http://localhost:{DEFAULT_PORT}/v1/models        # what is served right now
curl http://localhost:{DEFAULT_PORT}/v1/capabilities  # server version, Metal, features
```

Model ids are **not stable across installs** -- the registry is
override-only, so any model under a scanned folder is served with derived
defaults. Resolve ids from `/v1/models` at runtime and gate features on each
row's `capabilities` (what this server will actually serve) rather than its
`modalities` (what the checkpoint author declared).

```bash
curl http://localhost:{DEFAULT_PORT}/v1/messages \\
  -H "Content-Type: application/json" \\
  -d '{{
    "model": "<id from /v1/models>",
    "system": "You are concise.",
    "messages": [{{"role": "user", "content": "Hello!"}}],
    "max_tokens": 256
  }}'
```

Vision: an image block with Anthropic's nested `source` (downscale it
yourself first; the server does not resize):

```bash
curl http://localhost:{DEFAULT_PORT}/v1/messages \\
  -H "Content-Type: application/json" \\
  -d '{{
    "model": "<a model whose capabilities include \\"vision\\">",
    "messages": [{{"role": "user", "content": [
      {{"type": "text", "text": "What is in this image?"}},
      {{"type": "image", "source": {{"type": "base64", "media_type": "image/jpeg", "data": "..."}}}}
    ]}}],
    "max_tokens": 512
  }}'
```

## Client libraries

The Anthropic SDKs reach this server with `base_url` set to its origin (the
SDK appends `/v1/messages` itself); the deliberate differences from
Anthropic's own service are listed in `docs/api_integration.md`.

```python
from anthropic import Anthropic
client = Anthropic(base_url="http://localhost:{DEFAULT_PORT}", api_key="not-needed")
response = client.messages.create(
    model="<id from /v1/models>",
    max_tokens=256,
    messages=[{{"role": "user", "content": "Hello!"}}],
)
```

## Errors

- **400** -- unknown or disabled `model`, or none given (there is no default
  model). The reason and the available ids are in `detail`. Also the model
  refusing the input: media it does not serve, a prompt over its context, a
  `reasoning_effort` it does not offer, generation sent to an embedding
  model. Pick another model or input.
- **401** -- the server-wide access gate is enabled (`HEYLOOK_API_KEY` or
  `~/.heylook/api_key`) and the request lacks a valid `x-api-key`,
  `Authorization: Bearer`, or browser session cookie (`error.code =
  "auth_required"`), or an admin route additionally requires
  `X-Heylook-Admin-Token`.
- **403** -- the `Host` header names a host the server does not recognise
  (DNS-rebinding guard; `detail` names the fix, and an IP address always
  works), or a state-changing request (`POST`/`PUT`/`PATCH`/`DELETE`) arrived
  with a mismatched `Origin` or `Sec-Fetch-Site` (`cross-site`/`same-site`)
  (`error.code = "csrf_rejected"`).
- **404** -- unknown model on `/v1/embeddings` or `/v1/audio/*`, unknown
  conversation/preset/voice, or nothing running under that id on
  `DELETE /v1/requests/{{id}}` / `reasoning-end`.
- **409** -- busy conversation (`generation_in_progress`), unloaded model on
  `/image-plan` / `/prompt` / snapshot routes, unload while generating,
  cancelled embedding/audio request, or existing voice with `overwrite=false`.
- **422** -- the request body failed validation, including a removed or
  misspelt field, or extra fields on strict `/v1/embeddings` and
  `/v1/audio/speech`. The offending field and reason are in `detail`. Any
  other unknown field on `/v1/messages` is ignored, not refused.
- **429** -- too many failed `POST /login` attempts (per-peer rate limit with
  `Retry-After`).
- **500** -- the model exists but failed to load, or a backend decode failed.
- **503** -- generation queue full or no room to load another model while one
  is generating: `{{"error":{{"code":"model_overloaded"}}}}` plus `Retry-After`
  (back off and retry; the server serialises LLM generation), **or**
  `{{"error":{{"code":"auth_misconfigured"}}}}` when the API key file has bad
  permissions or is empty (fail fast, do not retry).
- **In-band SSE `error`** -- a failure after the response headers flushed,
  so the status is already 200. Treat `invalid_request_error` as a 400 and
  `api_error` as a 500, and never render its message as model output.

## Operational notes

- **Startup loads nothing**, and the load runs BEFORE the response begins --
  nothing is written to the connection while it does, on `/v1/messages` and
  the conversation generate route alike. A cold
  model therefore looks like a hang. `POST /v1/models/{{id}}/load` pays it up
  front in a call you can show progress against; it is the same
  `get_provider` the generate call makes, so it adds no work. Add
  `?warm=true` (and `&warm_vision=true` on VLMs) for a readiness call that also
  pays the first forward pass -- it takes the generation gate, so keep it out
  of a per-request pre-flight. Calling `/load` on an `mlx-audio` or
  `coreai-ane` model warms its isolated worker without evicting the active LLM.
- **Three independent residency pools**: one GPU LLM / GPU embedding model is
  resident in `ModelRouter` by default (LRU; group GPU requests by model),
  while `AudioRouter` (`mlx-audio`) and `CoreAIRouter` (`coreai-ane` ANE STT
  and ANE `EmbeddingGemma 2`) run in isolated non-evicting pools concurrently
  with LLM streaming.
- Browser origin & framing guards are **always on** (independent of any key):
  every HTTP response carries `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' data: blob:; connect-src 'self' blob: data:; object-src 'none'; base-uri 'self'; frame-ancestors 'self'; form-action 'self'`
  (`/docs`, `/docs/oauth2-redirect`, and `/redoc` use `frame-ancestors 'self'`),
  and state-changing requests (`POST`/`PUT`/`PATCH`/`DELETE`) with a mismatched
  `Origin` or `Sec-Fetch-Site` (`cross-site`/`same-site`) are refused with `403`
  (non-browser clients omit both headers and pass).
- Auth is opt-in and off by default: setting `HEYLOOK_API_KEY` or creating a
  mode-600 `~/.heylook/api_key` enables a single server-wide ASGI gate across
  every route and static asset (accepting `x-api-key: <key>`,
  `Authorization: Bearer <key>`, or a `/login` browser session cookie, with
  only `/health` and `/login` assets exempt; `/v1/*` and `/api/*` always return
  JSON `401`, never an HTML redirect). `HEYLOOK_ADMIN_TOKEN`
  (`X-Heylook-Admin-Token`) stays as an optional extra factor on admin routes
  (note: the bundled web UI never sends `X-Heylook-Admin-Token`).
- Send `X-Request-ID`. Every response echoes a valid one (the busy 503 included), it correlates the
  server-side logs, and it is the handle `DELETE /v1/requests/{{id}}` cancels
  by across `/v1/messages`, `/v1/cache/warm`, `/v1/embeddings` (including
  `coreai-ane`), and `/v1/audio/*` -- the only way to stop a NON-streaming run,
  which writes nothing until it finishes and so never notices an abandoned
  client. Make it unique per request: a cancel reaches every request sharing
  the id. The same id closes an open thinking block early without stopping the
  run: `POST /v1/requests/{{id}}/reasoning-end`.
- Pre-warm prompt prefixes off the critical path via `POST /v1/cache/warm`
  (`messages: []` for `[system + system_media]`, or `open_final_user_turn:
  true` to checkpoint trailing user media before speech finishes), and inspect
  patch-aligned vision resize targets on resident models via
  `POST /v1/models/{{id}}/image-plan`.
- Embedding models are served on `POST /v1/embeddings` (MLX, gguf, or
  non-evicting `coreai-ane`), and speech models on `POST /v1/audio/transcriptions`,
  `POST /v1/audio/speech`, and `/v1/audio/voices` -- never `/v1/messages`.
  Their `/v1/models` rows carry `engine.embedding` or `engine.audio` and no
  `chat` capability; offer chat models by `chat`.
- Models are configured in `heylook.toml` / per-model `model.heylook.toml`,
  and entries are overrides only -- a new download needs no edit.
        """,
        routes=app.routes,
        tags=app.openapi_tags,
    )

    # Add server information
    openapi_schema["servers"] = [
        {
            "url": f"http://localhost:{DEFAULT_PORT}",
            "description": "Default server"
        }
    ]

    # Add external documentation
    openapi_schema["externalDocs"] = {
        "description": "GitHub Repository",
        "url": "https://github.com/fblissjr/heylookitsanllm"
    }

    # Enhanced component schemas
    if "components" not in openapi_schema:
        openapi_schema["components"] = {}

    if "schemas" not in openapi_schema["components"]:
        openapi_schema["components"]["schemas"] = {}

    # (The OpenAI SSE chunk schemas that used to be appended here left with
    # that route in v1.79.66; the Messages events are declared in schema/.)

    # Add example schemas.
    #
    # Model ids here are PLACEHOLDERS on purpose. A real id is install-local
    # (the registry serves whatever is under the scanned folders), and the
    # concrete ids that used to sit here outlived the models by years --
    # a copy-pasteable example that 400s is worse than an obvious blank.
    _MODEL_PLACEHOLDER = "<id from GET /v1/models>"
    openapi_schema["components"]["examples"] = {
        "messages_text_request": {
            "summary": "Messages wire: top-level system, string content",
            "value": {
                "model": _MODEL_PLACEHOLDER,
                "system": "You are concise.",
                "messages": [{"role": "user", "content": "Tell me a story"}],
                "stream": True,
                "max_tokens": 1024
            }
        },
        "messages_vision_request": {
            "summary": "Messages wire: image block (Anthropic's nested source)",
            "value": {
                "model": "<a model whose capabilities include \"vision\">",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What's in this image?"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": "<raw base64, no data: prefix>"
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 512
            }
        }
    }

    app.openapi_schema = openapi_schema
    return app.openapi_schema
