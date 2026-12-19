---
paths:
  - "src/heylook_llm/*_api.py"
  - "src/heylook_llm/{api,auth,host_check,db,request_registry,observability,diagnostic_logger,settings,openapi_doc,frontend_static,busy_response,model_service,server,audio_router,coreai_router}.py"
  - "src/heylook_llm/schema/**"
---

# API routes, the inference wire, the store

## App, security & routers

- `api.py` is app assembly only (lifespan, `MODEL_BUSY` handler, middleware, router mounting); zero inline `@app.<verb>` routes live in `api.py` (enforced by `tests/unit/test_arch_invariants.py`; `/v1/data/clear` lives on `data_router` in `conversation_api.py`). OpenAPI narrative is `openapi_doc.py`; static frontend is `frontend_static.py`.
- **No CORS middleware** (same-origin UI, non-browser API clients). `HostCheckMiddleware` (`host_check.py`) allows only IP, `localhost`, own hostnames, and `heylook.toml` `allowed_hosts` (never writable via HTTP).
- **`AccessGateMiddleware` (`auth.py`):** Always-on CSP (`_CSP_APP`, one policy for every route, no path exemptions) + `X-Frame-Options: SAMEORIGIN`, plus `403` CSRF check on state-changing requests (`Sec-Fetch-Site` / `Origin` vs `Host` or recognized `X-Forwarded-Host`). When `HEYLOOK_API_KEY` or mode-600 `~/.heylook/api_key` is set (never in `heylook.toml`), every route except `auth.EXEMPT_ROUTES` requires `x-api-key`, `Authorization: Bearer`, or `heylook_session` cookie (zero IP exemptions; enforced by `test_access_gate.py`). `HEYLOOK_ADMIN_TOKEN` is headless-only (the UI never sends it).
- Admin writes refuse `config.FILE_ONLY_FIELDS` (`422`) and filesystem `chat_template_source` paths (keywords only over HTTP); edit those in `heylook.toml` only (they are stripped from untrusted `model.heylook.toml` sidecars at discovery per OD-2).
- **Worker routers (`audio_router.py`, `coreai_router.py`):** Never hold `_lock` across worker waits; hold `_spawn_lock` only off the event loop and publish socket/port only once ready. Count active requests via `_start_counted`; detach under `_lock` and reap outside.
- **SSRF guard:** Fetch client-supplied URLs only through `utils._download_remote_media` (single DNS resolve, public-IP check, pinned dial with SNI/`Host`, no env proxies, redirect re-checks, `REMOTE_MEDIA_DEADLINE_S`).
- **Auth throttles:** `POST /login` and invalid `x-api-key` / `Authorization: Bearer` credentials are counted separately (`LOGIN_RATE_LIMIT_MAX_FAILURES`, `API_KEY_RATE_LIMIT_MAX_FAILURES`; the second is consulted only when a request carries one of those headers, and before the key is verified). Both key on `auth.login_throttle_key`: the peer IP, or the rightmost `X-Forwarded-For` hop only when the peer is loopback or listed in heylook.toml's top-level `trusted_proxies` (`proxy_headers` stays off). A non-empty `trusted_proxies` also stops the private-range default trust for `X-Forwarded-Proto`/`-Host` (`_is_trusted_proxy_peer`).
- **No script from another origin:** FastAPI's built-in docs pages stay off (`docs_url=None`, `redoc_url=None`; both load a CDN script). `/docs` is `frontend/docs.html` over vendored Swagger UI, mounted in `frontend_static.py` and held by `test_api_docs_page_loads_nothing_from_another_origin`.
- New route/response model: `APIRouter(tags=...)` + `openapi_tags` + `app.include_router()` + update [docs/api_contract.md](../../docs/api_contract.md) in the same commit. Custom headers on Pydantic models use `Response(content=model.model_dump_json(), ...)`.

## Inference wire & cancellation

- `/v1/messages` (Anthropic Messages-conformant + `tools`/`tool_choice`) and `/v1/conversations/{id}/generate` share one SSE grammar (do not re-add `/v1/chat/completions`). `/v1/embeddings` is a strict non-streaming schema rejecting generation knobs.
- `ChatRequest` is the internal OpenAI-shaped provider contract; rename happens once in `converters.py`. Refused/renamed field guards belong on `MessageCreateRequest` and must be tested through the route.
- Keep both `thinking` and `text` on thinking blocks/`thinking_delta`, and both nested `source` and flat `source_type` on `/v1/messages` (store accepts nested `source` only). `stop_reason` comes solely from `converters.STOP_REASON_FROM_FINISH_REASON` (`TestStopReasonHasOneMapper`).
- Cancellation (`request_registry.py`): `DELETE /v1/requests/{request_id}` sets `AbortEvent` (bounded `resolve_request_id`; no disconnect polling on non-streaming). Wrap streaming generators with `tracked_stream`.

## SQLite (WAL) store & observability

- `db.py` holds `conversations`, `messages`, `media_blobs`, `presets`, `message_stats`, `system_media`, `voices`, and `schema_meta` in stdlib `sqlite3` (WAL, `foreign_keys=ON`, single serialized worker, `data/conversations.db` / `HEYLOOK_DB_PATH`). Loom weaves live separately in lazy `data/loom.db`.
- Dynamic SQL fields are gated by `_UPDATABLE_*_FIELDS` / `UPDATABLE_CONVERSATION_FIELDS`. Schema lifecycle uses `PRAGMA user_version` (`_SCHEMA_VERSION`) clean recreate (zero `ALTER TABLE` migration statements, enforced by `tests/unit/test_arch_invariants.py`; `presets`/`voices` survive bumps when their schema matches).
- Stored `params` uses `schema.sampler_params.SamplerParams` (derived from `ChatRequest`, `422` on unknown/invalid). `applied_preset_ids` is written only on explicit Apply/Update/Save-as-new.
- **Observability:** Single path `record_event(type, *, tier, min_level, source, fields=<dict>)` in `observability.py` (never raises; `metrics.jsonl` is content-free). Controlled by `heylook.toml` `[settings]` `observability_level` (default `off`; env is bootstrap-only). `HEYLOOK_READONLY_MODEL_CONFIG` holds config writes in memory only.

Why and history: [sharp_edges.md](../../docs/architecture/sharp_edges.md) "API and store".
