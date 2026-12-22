# Core Backend Architecture

The backend of `heylookitsanllm` is built with **FastAPI** and **Starlette**, packaged under [`src/heylook_llm/`](../../src/heylook_llm). It is designed around modular routers, a unified inference grammar, SQLite (WAL) persistence, and an override-only configuration engine.

---

## 1. Application Assembly & Router Topology

The entry point [`api.py`](../../src/heylook_llm/api.py) is intended as the **application assembly hub**: business logic, route handlers and data structures live in modular route modules, and a new route belongs in one of them rather than here.

**The codebase has one live exception**, worth knowing before you trust the rule: `api.py` declares `POST /v1/data/clear` inline on the app -- a destructive route that deletes all conversations and messages. It is the only inline route in the file. `api.py`'s module docstring names this exception, along with the asset routes `frontend_static.py` registers, so the docstring and the file agree.

**Three ASGI middlewares, and no CORS.** Every request, the static frontend included, first passes the Host check ([`host_check.py`](../../src/heylook_llm/host_check.py)), the guard against DNS rebinding. It answers a Host that is an IP address, `localhost`, one of the machine's own names, or a name in heylook.toml's top-level `allowed_hosts`; anything else gets a 403 whose body names the fix. The list is read through the router's config, so a config reload changes it, and no route writes it. Immediately inside `HostCheckMiddleware` sits [`AccessGateMiddleware`](../../src/heylook_llm/auth.py): always-on (independent of any key), it attaches one `Content-Security-Policy` (`_CSP_APP`: `default-src 'self'`, `script-src 'self'`, `frame-ancestors 'self'`; no route is exempt, `/docs` included) and `X-Frame-Options: SAMEORIGIN` to every HTTP response and refuses state-changing requests (`POST`, `PUT`, `PATCH`, `DELETE`, WebSockets) with `403` whenever `Sec-Fetch-Site` is `cross-site`/`same-site` or `Origin` does not match `Host` (or a recognized `X-Forwarded-Host` in `own_names`/`allowed_hosts` for `tailscale serve`); when `HEYLOOK_API_KEY` or a mode-600 `~/.heylook/api_key` (`$HEYLOOK_API_KEY_FILE`) is present (never in `heylook.toml`; managed as a plain mode-600 file via `heylookllm key [status|create|clear]`, with `create --rotate` to replace the key before re-copying it over SSH to any remote client host), it also gates every route, static asset, and SSE stream behind `x-api-key`, `Authorization: Bearer`, or a `/login` browser session cookie (`HttpOnly; SameSite=Strict`, `Secure` over HTTPS) with zero source-IP exemptions and only `EXEMPT_ROUTES` (`/health`, `/login`, and `/login`'s four static assets) unauthenticated. Inside `AccessGateMiddleware`, [`ClientWriteStallMiddleware`](../../src/heylook_llm/streaming_utils.py) wraps HTTP `send`/`receive` channels so a half-open or stalled TCP reader times out (`HEYLOOK_CLIENT_WRITE_STALL_SECONDS`, default `60.0s`) and flips `Request.is_disconnected()` synchronously instead of pinning the process FIFO gate.

```
Route modules in src/heylook_llm/:
├── auth_api.py                  # Browser session sign-in & logout: GET/POST /login, POST /logout
├── audio_api.py                 # Isolated MLX + CoreAI ANE STT (with stateless WAV acoustics via audio_acoustics.py), streaming PCM16 TTS, and model-agnostic named voices (`voice_store.py`): /v1/audio/{transcriptions,speech,voices}
├── embeddings_api.py            # Multimodal embeddings: POST /v1/embeddings
├── cache_warm.py                # Runs one prefill-only warm for /v1/cache/warm and /v1/conversations/{id}/warm
├── messages_api.py              # THE inference wire: POST /v1/messages, POST /v1/cache/warm
├── conversation_generate_api.py # Server-owned generation: POST /v1/conversations/{id}/generate, DELETE .../generate, POST .../generate/reasoning-end
├── conversation_api.py          # Conversation & message CRUD: /v1/conversations/*
├── preset_api.py                # Preset management, 3-way sync & static model resolution: /v1/presets/* (incl. /sync, /resolve, /{id_or_key})
├── model_ops_api.py             # models_router (/v1/models list) + model_ops_router (load)
├── admin_api.py                 # THREE routers, all defined here:
│                                #   admin_router        -> /v1/admin/models  (CRUD, status, fit,
│                                #                          reload, unload,
│                                #                          chat-template)
│                                #   scan_import_router  -> /v1/admin/models  (scan, import,
│                                #                          discovered, validate, samplers,
│                                #                          scan-config)
│                                #   admin_ops_router    -> /v1/admin         (model-options, ops)
├── config_api.py                # Operational settings & JSONL log reader: /v1/admin/config, /v1/admin/config/logs
├── storage_api.py               # Managed storage inventory & dry-run-default pruning: /v1/admin/storage, /v1/admin/storage/prune
├── monitoring_api.py            # /health, /v1/capabilities, /v1/system/metrics,
│                                # /v1/performance/profile/{time_range}, /v1/cache/clear
├── requests_api.py              # Execution cancellation & mid-stream thinking end: DELETE /v1/requests/{id}, POST /v1/requests/{id}/reasoning-end
├── telemetry_api.py             # Frontend ingestion: /v1/telemetry/events
├── frontend_static.py           # Static assets & applet discovery: /, /index.html, /loom (307 -> /#/loom), /v1/ui/applets, /core/*, /applets/*, /js/*, /css/*, /icon.svg (+ /favicon.ico), /manifest.json, /apple-touch-icon.png
├── applets/anatomy_api.py       # Internal applet API (include_in_schema=False): /api/applets/anatomy/{runs*,status,capture} (backed by anatomy_capture.py, data/anatomy/)
├── applets/loom_api.py          # Internal applet API (include_in_schema=False): /api/applets/loom/weaves[/{id}] (lazy WAL data/loom.db)
└── openapi_doc.py               # Custom OpenAPI schema & documentation narrative

Not every route comes from a *_api.py router: `frontend_static.py`
registers the asset routes, and `api.py` declares one inline route (see above).
```

Five routers sit under a `/v1/admin*` prefix -- the three in `admin_api.py`, the settings router in `config_api.py`, and the managed storage router in `storage_api.py` -- and all five carry the optional `require_admin_token` second factor, as do the data-clear and cache-clear routes outside that prefix. That second factor is a **no-op unless `HEYLOOK_ADMIN_TOKEN` is set to a non-empty value**; when it is, a request must also present a matching `X-Heylook-Admin-Token` header or get a 401.

Model *load* is deliberately not behind it -- a generate request already loads and can evict, so the token would be gating nothing.

### Application Lifespan
The FastAPI `lifespan` handler coordinates subsystem lifecycle. Note that the `ModelRouter` is **not** built here -- `server.py` constructs it and passes it in on `app.state`. Nothing is warmed *by the lifespan*; a model named with `--model-id` is pre-warmed inside the router's own construction, before the lifespan runs.

1. **Startup**: attaches an [`AudioRouter`](../../src/heylook_llm/audio_router.py) (non-evicting child-worker supervisor for MLX STT/TTS models via `audio_worker.py` + `audio_runtime.py`, promoting `bfloat16` waveforms to `float32` via `as_float32_audio_array()` before NumPy conversion without importing MLX eagerly), a [`CoreAIRouter`](../../src/heylook_llm/coreai_router.py) (non-evicting child-worker supervisor for co-resident Apple Neural Engine `.aimodel`/`.mlmodelc` speech bundles and standalone CoreML ANE `EmbeddingGemma 2` embedding bundles via `heylook-coreai-worker`), and a `MemoryManager` sharing the router's lifetime, starts the resource-snapshot loop task, opens the SQLite (WAL) connection, hydrates the thread-safe in-memory [`VoiceRegistry`](../../src/heylook_llm/voice_store.py) snapshot from SQLite `voices`, resolves operational settings and configures the observability spine from them (`apply_runtime_settings`), runs periodic startup maintenance governed by `maintenance_interval_days` (default 7 days, `0` disables: `Store.maybe_vacuum()` when SQLite freelist pages exist, tracked via `schema_meta.last_vacuum_at`, plus `check_js_security_watch_reminder()` warning when the local JS dependency security check is overdue), and logs a one-line startup storage disclosure (`format_storage_startup_summary`) covering the database, managed voices, prefix snapshots, and logs. The startup telemetry record is written *after* `apply_runtime_settings`, so it honours the level it just resolved rather than the pre-configure default.
2. **Shutdown**: `audio_router.shutdown()`, `coreai_router.shutdown()`, and `router.unload_all()` run **first and in their own `try` blocks**. The isolated MLX audio worker (`audio_worker.py`), the Swift `heylook-coreai-worker`, and any gguf `llama-server` subprocess all live in their own process groups (`start_new_session=True`, with parent-death `stdin` EOF guards on the audio/CoreAI workers), which the terminal's Ctrl-C never reaches; ordering teardown ahead of the DB close prevents multi-GB orphans reparented to PID 1. The database connection is closed next (running `PRAGMA wal_checkpoint(TRUNCATE)` outside any transaction and logging a warning if `busy != 0`), then the snapshot task is cancelled.

---

## 2. The One Inference Wire: Anthropic Messages Standard

In v1.79.66, legacy OpenAI-compatible endpoints (`/v1/chat/completions`, batch completions) were completely removed. All inference in `heylookitsanllm` speaks an **Anthropic Messages-conformant wire**.

### 2.1. Dual-Route Architecture
Inference is served by two distinct routes sharing a single wire grammar:
- **`POST /v1/messages`** ([`messages_api.py`](../../src/heylook_llm/messages_api.py)): Stateless inference route conforming to Anthropic's Messages specification (including engine-neutral Anthropic `tools`, `tool_choice`, `tool_use` / `tool_result`, SSE `input_json_delta`, and `stop_reason: "tool_use"` across MLX and GGUF via [`tool_calling.py`](../../src/heylook_llm/tool_calling.py)). Used by programmatic external clients, `#/loom`, and `#/presets` **Assist with AI**.
- **`POST /v1/conversations/{id}/generate`** ([`conversation_generate_api.py`](../../src/heylook_llm/conversation_generate_api.py)): State-managed generation route used by the Chat frontend. The server reads conversation history directly from SQLite, manages database persistence during generation, and terminates the SSE stream with an authoritative `heylook_saved` event containing persisted message metadata.

### 2.2. Internal `ChatRequest` Contract
Although external requests use the Messages format (`MessageCreateRequest`), internal providers (`MLXProvider`, `LlamaServerProvider`) accept the internal [`ChatRequest`](../../src/heylook_llm/config.py):
- **Conversion Boundary**: converters translate Anthropic content blocks, media sources, and the top-level system prompt into `ChatRequest.messages`.
- **One stop-reason mapper**: providers speak OpenAI's `finish_reason` because the internal `ChatRequest` does; the rename to Anthropic's vocabulary happens in exactly one table, `converters.STOP_REASON_FROM_FINISH_REASON`. Both routes on this grammar share `StreamingEventTranslator`, so block payloads agree by construction -- but each once assigned `stop_reason` itself, and fixing one left the other emitting `"length"` for a commit. Per-path behavioral tests are structurally blind to cross-path divergence, which is why the guard asserts the shared mapper is the *only* writer rather than checking either path's output.
- **Validation Invariant**: Because external clients never directly bind `ChatRequest` as an HTTP body, **input validation and field deprecation guards must live on `MessageCreateRequest`**. A validator placed on `ChatRequest` is invisible to HTTP clients because Pydantic ignores undeclared extra fields on wire models.

```mermaid
sequenceDiagram
    participant Client as Client Browser / API
    participant Wire as messages_api / conv_generate_api
    participant Conv as Converters (Messages -> ChatRequest)
    participant Gate as Process FIFO Gate
    participant Provider as Provider (MLX / LlamaServer)

    Client->>Wire: POST /v1/messages (MessageCreateRequest)
    Note over Wire: Validates fields on wire model
    Wire->>Conv: Convert messages & content blocks
    Conv-->>Wire: Internal ChatRequest
    Wire->>Gate: check_capacity() -- 503 if the queue is full
    Wire->>Provider: create_chat_completion(ChatRequest)
    Note over Provider,Gate: the provider generator acquires on first next()<br/>and releases when it finishes
    Provider-->>Wire: yield GenerationChunk (slotted)
    Wire-->>Client: SSE Event (message_start, content_block_delta, etc.)
```

---

## 3. Persistence: The SQLite (WAL) Store

Database interactions are managed by [`db.py`](../../src/heylook_llm/db.py) using Python's stdlib `sqlite3`. The database file is `data/conversations.db`, resolved **relative to the working directory** and overridable with `$HEYLOOK_DB_PATH`.

### 3.1. One Connection, One Thread, WAL Mode
`Store` holds a **single** SQLite connection (`isolation_level=None`, `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, `PRAGMA busy_timeout=10000`) and runs **every** operation -- reads included, not just writes -- on a `ThreadPoolExecutor(max_workers=1)`:
- `max_workers=1` gives strict serialization, which is stronger than a lock: queued operations do not pile up blocking pooled threads.
- It also keeps DB work off asyncio's shared default executor, where long-running model loads and generation consumption would otherwise contend with trivial reads.
- Every *store operation* runs inside an **explicit transaction (`BEGIN` / `COMMIT` / `ROLLBACK`)**.
- WAL mode allows concurrent read-only processes (such as `uv run heylook`) to inspect the database while the server is running.
- **Schema work is the exception**: table creation and the version-bump drop/recreate run directly on the connection during construction, off the executor and outside that transaction wrapper. That is before any concurrency exists, but it is also the most destructive write in the file, so it is worth knowing it is unscoped.
- **Periodic startup `VACUUM` (`Store.maybe_vacuum`)**: configured by `[settings].maintenance_interval_days` (default `7`, `0` disables; also governs the startup JS dependency security-check reminder). On startup (before serving requests), if `last_vacuum_at` in `schema_meta` is missing or older than the interval and `PRAGMA freelist_count > 0`, `Store.maybe_vacuum()` runs `VACUUM` + `PRAGMA wal_checkpoint(TRUNCATE)` on the store thread outside any transaction and records `last_vacuum_at`. Clean DBs (`freelist_count == 0`) stamp `last_vacuum_at` without rewriting the file, and lock/OS errors log a warning without blocking startup.

### 3.2. Allowlist-Gated Dynamic SQL
Dynamic updates are validated against immutable frozensets declared in [`db.py`](../../src/heylook_llm/db.py) -- one per updatable row type. Any field outside its allowlist is rejected before SQL is constructed, which is how dynamic column names avoid being an injection surface without an ORM.

The conversation and message sets (`UPDATABLE_CONVERSATION_FIELDS`, `UPDATABLE_MESSAGE_FIELDS`) are deliberately **public** while the others are private: the update routes pre-filter with the same sets, and until they imported the real ones they carried hand-written copies.

### 3.3. Schema Policy: No Migrations
To maintain simplicity and prevent migration drift in a local workstation context:
- Adding a new table uses `CREATE TABLE IF NOT EXISTS`.
- Modifying existing table structures increments `_SCHEMA_VERSION`, which **drops and recreates** the versioned tables: `message_stats`, `media_blobs`, `messages`, `conversations`, `schema_meta`.
- `presets` and `voices` are deliberately **not** in that drop list. They are versionless config/asset registries -- additive `CREATE TABLE`, no foreign key into versioned tables -- and are promised to survive destructive schema resets and `POST /v1/data/clear` (opt-in Loom weaves live separately in lazy WAL `data/loom.db` via `applets/loom_api.py`). Additive preset columns (`external_key`, `seeded_sha256`, `prompt_mode`, `composition`, `tags`, plus the partial unique index `idx_presets_external_key`) are applied idempotently at startup via `Store._ensure_preset_columns()` inspecting `PRAGMA table_info(presets)` so existing user presets are never dropped.
- **Managed voice & cache disk stores (`voice_store.py`, `storage_api.py`):** named TTS voices live in a model-agnostic, content-addressed store under `data/voices/<sha[:2]>/<sha>.wav` (`HEYLOOK_VOICES_DIR`) indexed by SQLite `voices` (`COLLATE NOCASE`, attributed by `owner_app` with stateless upload `acoustics`, bounded by env-overridable `HEYLOOK_MAX_VOICES` and `HEYLOOK_MAX_VOICES_BYTES`), keeping model weight directories read-only. Voice writes, deletes, and live `POST /v1/admin/storage/prune` runs serialize through a per-app `get_voice_io_lock`, and orphan voice pruning enforces a default `orphan_min_age_seconds` grace window plus symlink/containment checks so active uploads and `.tmp` files are never raced. `GET /v1/admin/storage` exposes byte sizes, table counts, voice attribution, and prefix snapshot staleness with zero absolute filesystem paths.

---

## 4. Configuration Engine & TOML Comment Preservation

System and model configurations are defined in [`src/heylook_llm/config.py`](../../src/heylook_llm/config.py) and stored on disk in `heylook.toml`.

### 4.1. Effect Classes
Every field of the **provider config classes** -- the ones in `PROVIDER_CONFIG_CLASSES` -- declares an **effect class** in its Pydantic `json_schema_extra`. The enforcing test iterates exactly that mapping, so the covered set is the MLX and GGUF config classes. **`AppConfig` is not covered and declares no effect metadata on any field.**

The classes themselves, and which field declares which, are in [`config.py`](../../src/heylook_llm/config.py) -- read them there. A roster copied into prose is the drift this repo already names: a hand-copied constant list is a defect with a delay.

What is worth carrying here is the shape and the two traps:
- **Classification is provider-aware, deliberately.** The same field name can hold a different class on different providers -- `modalities` is merely descriptive for GGUF but forces a reload on MLX, because there it decides at load whether the model is served with vision (the template path and the image guard).
- **A model's `id` and `kind` live on `ModelConfig`.** `id` is a bare annotation on `ModelConfig` (`model_path` declares identity); `kind` (`"chat" | "embedding"`) derives automatically via `embedding_models.embedding_info` when omitted without marking `"kind"` in `__pydantic_fields_set__`. Similarly, both `MLXModelConfig._resolve_modalities` and `GGUFModelConfig._resolve_modalities_and_thinking` derive `modalities` (and `supports_thinking` on GGUF) at validation time without marking them in `__pydantic_fields_set__`.
- **When `AbortEvent.is_set()` or `end_reasoning()` fires**:
  - For cancellation (`DELETE /v1/requests/{request_id}` or `DELETE /v1/conversations/{id}/generate`): `MLXProvider` stops at the next token boundary, and `LlamaServerProvider` immediately closes the HTTP stream to `llama-server` (freeing the slot).
  - For mid-stream thinking termination (`POST /v1/requests/{request_id}/reasoning-end` or `POST /v1/conversations/{id}/generate/reasoning-end`): `AbortEvent.end_reasoning()` triggers `LlamaServerProvider`'s registered callback to POST `{"id": cmpl_id, "action": "reasoning_end"}` to `llama-server` `/v1/chat/completions/control`, or signals `vlm_engine` on MLX (`AbortEvent.pop_end_reasoning()`) to arm its standby `ThinkingBudgetCriteria` (`budget_exceeded = True`) and force the closing `\n` + `</think>` sequence on the next decode steps.

A sibling annotation rides the same derivation and is required on every field for the same reason: **`description`** (what the field does and why you would reach for it, which `/v1/admin/model-options` is the only surface to publish -- these classes are never bound as a typed request body, so they do not appear in `/openapi.json`). Which engine a field reaches is its config class; see [providers/contract_and_providers.md §3.5](./providers/contract_and_providers.md#35-which-config-fields-apply-to-which-engine) for the one exception.

The reload check set and the admin options API (`/v1/admin/model-options`) derive from these annotations rather than from a second hand-written list.

### 4.2. Lossless TOML Comment Preservation
`heylook.toml` is frequently hand-edited with developer notes and performance findings. When the backend or UI writes to `heylook.toml` (e.g. updating a setting via admin API), [`toml_comments.py`](../../src/heylook_llm/toml_comments.py) preserves existing comments:
- **Strict Read-Only tomlkit**: `tomlkit` is used *only* to extract comment AST positions; it is never used for serializing changes (mutating parsed tables in `tomlkit` corrupts array-of-table structures into inline arrays).
- **Authoritative `tomli_w`**: `tomli_w` writes the clean, normalized TOML values.
- **Line-Injection Merge**: comments are re-injected as lines into the fresh render, each carried only while its **anchor** is unchanged, so a note can never outlive what it describes. The rule is stricter than "the comment on the changed key is dropped":
  - an inline comment on a top-level key, or a full-line block above one, carries only if that key's *rendered value* is identical;
  - **every** comment inside a `[[models]]` entry carries only if that whole model renders byte-identically through `tomli_w` (normalized, so the old file's hand-formatting pins nothing) -- change one field and that entry's comments all go;
  - a block at the end of a model's section sits visually above the *next* model's header, so it additionally requires that following model to be unchanged and still immediately next.
- **Fails safe, never blocks**: on any parse failure, missing anchor, or merged text that no longer parses to exactly the fresh render's values, the comment-less render is written instead. Doubt degrades to a plain write, never to a refusal.
- **The consequence worth holding**: a comment on the value you are *patching* is deliberately dropped. Provenance for a value you are changing belongs in the agent rules (`docs/rules/registry-config.md`), `docs/architecture/sharp_edges/` or `internal/`, not next to the value.

---

## 5. Model Registry & Load-Time Discovery

Model availability is governed by [`model_registry.py`](../../src/heylook_llm/model_registry.py).

### 5.1. The Override-Only Philosophy
`heylook.toml` is strictly an override file:
- Scanning happens at **load time**: startup and every config reload. There is no periodic rescan (retired with the unused discovered-models cache it fed); a new download is served after the next reload. `[scan].scan_interval_seconds = 0` in [`config.py`](../../src/heylook_llm/config.py) switches discovery off, so nothing under the folders is served; its other values schedule nothing.
- Discovered models not listed in `heylook.toml` are served with automatically derived parameters. A new download needs no import, no symlink and no edit.
- The merge **never writes `heylook.toml`**. A `[[models]]` entry is served exactly as written and always wins; discovery can only ADD.
- Discovery is **best-effort**: a failing scan is logged and dropped, never fatal. An empty result is the correct answer for "no `[scan]` section", "scanning is off" and "the scan failed" alike -- all three mean `heylook.toml` stands alone. `scan()` tells the last apart: it returns the entries plus the sources that failed, where a missing or unmounted folder counts as failed (not as "no models here"), and one model the importer rejects is dropped alone and named, rather than failing its whole folder.
- **A model's own settings** live in `model.heylook.toml` in the model's folder. The scan that finds the model reads it and layers it over the derived config, so derivation keeps reaching every field the file does not set, which is the reason it exists: a heylook.toml entry replaces the derived config wholesale and freezes it. `unset = ["draft_model_path"]` drops a derived field (TOML has no null); relative `*_path` values are relative to the folder; the folder is the model's identity and its name the id. The engine contract names the file as the source of each value it sets.
- The router builds its `AppConfig` through `model_registry.served` (merge, then validate on a copy), and nothing else does, so any "what would be served" question asked through it cannot disagree with the server.
- An admin edit to a discovered model writes its **`model.heylook.toml`**, holding only what was set; null drops a field back to derived (or to the provider's code default, such as `flash_attn` or the auto-sized prompt-cache and checkpoint settings), and a file left empty is deleted (reverting is deleting a file). This replaced materialization, which copied the whole derived config into a heylook.toml entry and so froze every derived value at the moment of the first edit. There is no enable toggle: a model in a scan folder is served, and to stop serving one you move it out.

### 5.2. Resolved Path Matching (`path_identity`)
Models are deduplicated and merged based on **`path_identity(path)`**, which executes `Path(path).expanduser().resolve()`.
- Matching on model IDs is strictly forbidden: IDs derive from directory names, which break when directories are symlinked across vendor aliases in a model folder.
- **The Explicit Entry Gotcha**: if an entry already names a model's resolved path, `merge_discovered()` **skips** that discovered model, so nothing re-derives for it ever again. **An explicit entry receives NONE of discovery's derived fields.** Adding one field means hand-writing every *other* field that model needs -- `mmproj_path`, `draft_model_path` and the rest. This has bitten in both directions: a thin materialized entry once cost a vision model its `mmproj_path`, so the next spawn had no `--mmproj` with the projector sitting unreferenced beside the weights; and enabling `spec_type` on a text model required writing `draft_model_path` longhand, because the drafter the importer would have auto-paired is not contributed to an entry that already exists.

  Before adding a field to an entry, check what discovery *was* giving that model and carry it forward, or the edit is a silent capability removal. Ask the merge, not the rule: `scripts/served_diff.py --against <candidate.toml>` runs `served_diff` over the current config and a candidate and names every id gained, lost or renamed and every field that changes; `--prune` does it for each entry deleted alone. A scan that failed on either side is reported as unreliable rather than as a mass loss.

---

## 6. Request Registry & Cooperative Cancellation

Generation requests are tracked by [`request_registry.py`](../../src/heylook_llm/request_registry.py).

### 6.1. Request ID Tracking
Every request receives an ID, either from the client via the `X-Request-ID` header or generated by the server. A client-supplied id is honoured **verbatim** -- that is the whole point, since the client must be able to name the request in a later `DELETE`, and a server-rewritten id would not match.

Ids are **validated, not sanitized**: a header value is accepted only if it matches the id pattern in [`request_registry.py`](../../src/heylook_llm/request_registry.py), and is otherwise discarded in favour of a generated one. A charset and a length bound exist because these values reach logs and JSONL, where a newline would forge a log line -- and the match is a `fullmatch` for that reason. The cancel route imports the same validator, so the two ends cannot disagree about what a valid id is.

The registry maps one id to a **set** of abort events, not a single one: two live requests may legitimately share a client-supplied id, and a single-slot map would let the second orphan the first.

### 6.2. Cooperative `AbortEvent`
Each running generation is associated with an `AbortEvent`:
- **Streaming requests do get disconnect polling**, and it is on by default: the streaming wrapper in [`streaming_utils.py`](../../src/heylook_llm/streaming_utils.py) checks whether the peer has gone while awaiting the next chunk (and once after fast chunks that complete without hitting the wait loop), paired with `ClientWriteStallMiddleware` (`HEYLOOK_CLIENT_WRITE_STALL_SECONDS`, default `60.0s`) so a half-open stalled client synchronously triggers `is_disconnected()` and sets the abort event.
- **The conversation-generate route deliberately opts out** of that (`abort_on_disconnect=False`). Its response is a *subscriber* to a server-owned run: the generation finishes and commits whether or not the browser is still listening, which is what makes a dropped phone connection lose the view rather than the answer.
- **Non-streaming requests cannot notice a departed client at all** -- nothing is written until the run finishes. An abandoned one used to run to completion and block everything queued behind it.
- `DELETE /v1/requests/{request_id}` sets that run's `AbortEvent` from outside it. The plumbing already existed; what was missing was a way to *name* a running request. It makes a run **stoppable, not self-stopping** -- a client that hangs up without calling it still leaves it running. The explicit endpoint is the deliberate half: it cannot mistake a proxy hiccup for a departed client and kill a live generation.
- A streaming body outlives its route function, so a request is registered by **wrapping the generator**, never by a `with` block around the return.
- When `AbortEvent.is_set()` fires:
  - In `MLXProvider`: Generation stops at the next token boundary.
  - In `LlamaServerProvider`: The HTTP response stream to `llama-server` is immediately closed, freeing the slot in `llama-server`.

---

## 7. Security, Trust Boundaries & Media Isolation

- **Proxy & auth boundaries ([`auth.py`](../../src/heylook_llm/auth.py), [`host_check.py`](../../src/heylook_llm/host_check.py))**: `AccessGateMiddleware` reads rightmost `X-Forwarded-*` / `Forwarded` headers only when the direct socket peer (with IPv4-mapped IPv6 unwrapped) is loopback or matches `AppConfig.trusted_proxies` (with RFC1918/CGNAT/ULA LAN proxies trusted by default for scheme/host reconstruction, and loopback-only by default for rate-limit keys). Repeated invalid `x-api-key` or `Authorization: Bearer` credentials are independently tracked and rate-limited (`429` + `Retry-After`) even when paired with an unsupported `Authorization` scheme. Bracketed IPv6 `Host` headers reject trailing non-ASCII/non-digit port suffixes.
- **Config, sidecar & `/fit` boundaries ([`config.py`](../../src/heylook_llm/config.py), [`model_importer.py`](../../src/heylook_llm/model_importer.py), [`admin_api.py`](../../src/heylook_llm/admin_api.py))**: HTTP `POST`/`PATCH` restricts `MLXModelConfig.chat_template_source` to `CHAT_TEMPLATE_SOURCE_KEYWORDS` (filesystem paths stay valid in `heylook.toml` only). `ModelImporter._apply_sidecar` strips `FILE_ONLY_FIELDS` and non-keyword `chat_template_source` values with warnings, and `POST /v1/admin/models/{id}/fit` strips `FILE_ONLY_FIELDS` and non-`None` `*_path`/`model_path` overrides.
- **API-boundary media SSRF isolation & resource ceilings ([`utils.py`](../../src/heylook_llm/utils.py), [`preset_api.py`](../../src/heylook_llm/preset_api.py))**: External `http(s)` image and audio URLs are SSRF-validated and inlined at the Python API boundary (`resolve_remote_media_to_base64` / `inline_remote_media_data_url`) before reaching `llama-server` or the CoreAI worker, while proxy and remote-media env vars are stripped from `llama-server` child environments. Image and video-frame decoding enforces a thread-safe lazy `PixelBudget` right after `Image.open()` before RGB buffer allocation; `POST /v1/presets/import` enforces `Content-Length`, streaming byte limits, cumulative multi-ZIP uncompressed ceilings, and offloads ZIP parsing via `asyncio.to_thread`.
- **Atomic SQLite & preset sync ([`db.py`](../../src/heylook_llm/db.py), [`preset_api.py`](../../src/heylook_llm/preset_api.py), [`preset_snapshots.py`](../../src/heylook_llm/preset_snapshots.py))**: Write paths run inside explicit SQLite transactions, `create_preset_snapshot` writes to a server-generated short-UUID dotfile and atomically `os.replace`s synchronously only when the preset epoch and prompt hash still match, and `list_preset_snapshots` ignores dotfiles.
