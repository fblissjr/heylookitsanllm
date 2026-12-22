# API routes, the inference wire, the store

## App, security & routers

- `api.py` is app assembly only (lifespan, `MODEL_BUSY` handler, middleware, router mounting); zero inline `@app.<verb>` routes (`/v1/data/clear` lives on `data_router` in `conversation_api.py`). OpenAPI narrative: `openapi_doc.py`; static frontend: `frontend_static.py`.
- **No CORS middleware.** `HostCheckMiddleware` (`host_check.py`) allows IP, `localhost`, own hostnames, and `heylook.toml` `allowed_hosts` (not HTTP-writable).
- **`AccessGateMiddleware` (`auth.py`):** Always-on CSP (`_CSP_APP`, no path exemptions) + `X-Frame-Options: SAMEORIGIN` + `403` CSRF check (`Sec-Fetch-Site` / `Origin` vs `Host` or trusted `X-Forwarded-Host`). When `HEYLOOK_API_KEY` or mode-600 `~/.heylook/api_key` is set (never in `heylook.toml`), every route outside `auth.EXEMPT_ROUTES` requires `x-api-key`, `Authorization: Bearer`, or `heylook_session` cookie (no IP exemptions). `HEYLOOK_ADMIN_TOKEN` is headless-only.
- Admin writes refuse `config.FILE_ONLY_FIELDS` (`422`) and filesystem `chat_template_source` paths (keywords only over HTTP); edit those in `heylook.toml` only (stripped from untrusted `model.heylook.toml` sidecars per OD-2).
- **Worker routers (`audio_router.py`, `coreai_router.py`):** Never hold `_lock` across worker waits; hold `_spawn_lock` only off the event loop and publish socket/port once ready. Count active requests via `_start_counted`; detach under `_lock`, reap outside.
- **SSRF guard:** Fetch client URLs only via `utils._download_remote_media` (single DNS resolve, public-IP check, pinned dial with SNI/`Host`, no env proxies, redirect re-checks, `REMOTE_MEDIA_DEADLINE_S`).
- **Auth throttles:** `POST /login` and invalid `x-api-key`/`Authorization: Bearer` count separately (checked before key verification). Both key on `auth.login_throttle_key`: peer IP, or rightmost `X-Forwarded-For` hop only when peer is loopback or in top-level `trusted_proxies` (`proxy_headers` stays off). Non-empty `trusted_proxies` also disables private-range default trust for `X-Forwarded-Proto`/`-Host`.
- **No external scripts:** Keep FastAPI `docs_url=None`, `redoc_url=None` (CDN). `/docs` is `frontend/docs.html` over vendored Swagger UI.
- New route/response model: `APIRouter(tags=...)` + `openapi_tags` + `app.include_router()` + update [docs/api_contract.md](../api_contract.md) in the same commit. Custom headers on Pydantic models use `Response(content=model.model_dump_json(), ...)`.
- **Preset canonical homes & schema check:** Compilation/fitting: `preset_api.py` (`compose_preset_layers` -> `fit_composed_to_model` -> `to_messages_payload`); JSON/Markdown/ZIP codec & diff: `preset_io.py` (never duplicate in JS); sync/conflict: `preset_sync.py` + `preset_api._run_preset_sync`. Verify schema-neutral changes by byte-comparing `app.openapi()` against `HEAD~1`.

## Inference wire & cancellation

- `/v1/messages` (Anthropic Messages + `tools`/`tool_choice`) and `/v1/conversations/{id}/generate` share one SSE grammar (do not re-add `/v1/chat/completions`). `/v1/embeddings` is strictly non-streaming and rejects generation knobs.
- `ChatRequest` is the internal provider contract; rename happens once in `converters.py`. Put refused/renamed field guards on `MessageCreateRequest` and test through the route.
- Keep both `thinking` and `text` on thinking blocks/`thinking_delta`, and both nested `source` and flat `source_type` on `/v1/messages` (store accepts nested `source` only). `stop_reason` comes solely from `converters.STOP_REASON_FROM_FINISH_REASON`.
- Cancellation (`request_registry.py`): `DELETE /v1/requests/{request_id}` sets `AbortEvent` (bounded `resolve_request_id`; no disconnect polling on non-streaming). Wrap streaming generators with `tracked_stream`.

## SQLite (WAL) store & observability

- `db.py` holds `conversations`, `messages`, `media_blobs`, `presets`, `message_stats`, `system_media`, `voices`, `schema_meta` (stdlib `sqlite3`, WAL, `foreign_keys=ON`, single serialized worker, `data/conversations.db` / `HEYLOOK_DB_PATH`). Loom weaves live separately in lazy `data/loom.db`.
- Gate dynamic SQL fields with `_UPDATABLE_*_FIELDS` / `UPDATABLE_CONVERSATION_FIELDS`. Schema lifecycle uses `PRAGMA user_version` (`_SCHEMA_VERSION`) clean recreate (zero `ALTER TABLE`; `presets`/`voices` survive bumps when matching). Creating the default store seeds the bundled starter presets (`_seed_bundled_presets`); an existing store or an explicit `path` is never seeded.
- Stored `params` uses `schema.sampler_params.SamplerParams` (`422` on unknown/invalid). Write `applied_preset_ids` only on explicit Apply/Update/Save-as-new.
- **Observability:** Single path `record_event(type, *, tier, min_level, source, fields=<dict>)` in `observability.py` (never raises; `metrics.jsonl` is content-free). Controlled by `heylook.toml` `[settings]` `observability_level` (default `off`). `HEYLOOK_READONLY_MODEL_CONFIG` holds config writes in memory only.

Why and history: [sharp_edges/api-and-store.md](../architecture/sharp_edges/api-and-store.md).
