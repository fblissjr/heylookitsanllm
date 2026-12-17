# Open Issues — v2.0.481 Audit & Holistic Remediation

**Status:** Active
**Started:** 2026-12-16
**Baseline:** `v2.0.482` (`b9e7627d` / `d0d7cc5c`) — `HEYLOOK_OVERLAYS=0` Metal pytest `2,466/2,466 passed, 0 skipped` *(original 41-finding six-area audit ran against `v2.0.481` `ff11ed81`; OD-3 / SQLite vacuum landed in `v2.0.482`)*

## Goal & Done Criteria

Eliminate all 41 verified findings (9 P0, 22 P1, 10 P2) from the `v2.0.481` six-area audit by landing **4 core structural primitives** across **7 systemic root causes** (RC-1 through RC-7), executed in **7 risk-ordered tracks** with invariant-enforcing regression tests and `AGENTS.md` live verification gates.

**Done means:**
- Tracks 1–6 are complete (and Track 7 is either completed with its mock-ring harness or consciously deferred to [../BACKLOG.md](../BACKLOG.md)).
- `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q` passes with Metal active (0 skips on Metal-gated tests).
- `.venv/bin/python scripts/syntax_check.py`, `ruff check --select F821 src/ tests/ scripts/`, and `.venv/bin/pytest tests/unit/test_docs_hygiene.py tests/unit/test_status_doc_size.py -v` are green.
- Required live gates from `AGENTS.md` pass for touched subsystems: 4-arm `tests/smoke/` (`mlx-text`, `mlx-vision`, `gguf`, `audio`), `scripts/chain_probe.py`, `scripts/vlm_parity_probe.py`, and `tests/eval/run.py`.
- Matching `docs/wiki/`, `docs/api_contract.md`, and `docs/architecture/sharp_edges.md` entries are updated for every invariant change.

## Owned Scope & Coordination

- **Security & Config:** `src/heylook_llm/auth.py`, `src/heylook_llm/host_check.py`, `src/heylook_llm/config.py`, `src/heylook_llm/admin_api.py`, `src/heylook_llm/model_service.py`, `src/heylook_llm/model_importer.py`, `src/heylook_llm/utils.py`, `src/heylook_llm/embeddings_api.py`, `src/heylook_llm/providers/common/batch_vision.py`, `src/heylook_llm/providers/common/video_input.py`, `model.heylook.example.toml`.
- **DB & HTTP/SSE APIs:** `src/heylook_llm/db.py`, `src/heylook_llm/busy_response.py`, `src/heylook_llm/messages_api.py`, `src/heylook_llm/conversation_generate_api.py`, `src/heylook_llm/preset_api.py`, `src/heylook_llm/preset_snapshots.py`, `src/heylook_llm/storage_api.py`, `src/heylook_llm/api.py`, `src/heylook_llm/request_registry.py`, `src/heylook_llm/streaming_utils.py`, `src/heylook_llm/cli.py`.
- **Providers, Concurrency, Memory & Overlays:** `src/heylook_llm/router.py`, `src/heylook_llm/subprocess_lifecycle.py` (new composable helpers), `src/heylook_llm/mlx_overlay.py`, `src/heylook_llm/capabilities.py`, `src/heylook_llm/samplers.py`, `src/heylook_llm/audio_worker.py`, `src/heylook_llm/audio_router.py`, `src/heylook_llm/coreai_router.py`, `src/heylook_llm/providers/mlx_provider.py`, `src/heylook_llm/providers/mlx_describe.py`, `src/heylook_llm/providers/llama_server_provider.py`, `src/heylook_llm/providers/gguf_embeddings.py`, and `src/heylook_llm/providers/common/{b1_runner,vlm_engine,prefix_cache,vision_feature_cache,mlx_pipeline,gemma4_runtime,gemma4_vision,qwen3_5_runtime,dflash_runtime,speculative_session,thinking_budget,layer_cd,template_info}.py`.
- **Tests:** `tests/unit/` and `tests/contract/`.
- **Cross-repo coordination:** Defense-in-depth SSRF + streaming byte cap on CoreAI ANE URL fetching in `heylook-coreai-worker` (`WorkbenchService.swift` in the companion macOS repo), paired with pre-fetch inlining in `src/heylook_llm/embeddings_api.py`.

## Core Structural Primitives (P-1 through P-4)

Rather than point-patching 41 symptoms, every track reinforces four reusable architectural primitives:

| ID | Primitive | What It Permanently Eliminates |
| :--- | :--- | :--- |
| **P-1** | **Single Media Ingress Boundary & Default-Deny `FILE_ONLY_FIELDS` Guard** | Canonical API-boundary media pre-resolver in `utils.py` resolves all `http(s)` URLs and base64 payloads into validated bytes (preserving content hashes/IDs for `VisionFeatureCache` and `PrefixMediaSalt`) before any subprocess (`llama-server`, `heylook-coreai-worker`) sees them; a unit test over `PROVIDER_CONFIG_CLASSES` fails if any path/binary/host/port/argv field lacks `file_only=True` or an explicit safe-enum HTTP validator. |
| **P-2** | **Unified Lifecycle Ownership & Composable Subprocess Plumbing** | Additive `ProviderLease` (`READY -> DRAINING -> UNLOADED` on provider/router, keeping `get_provider()` backwards-compatible for read-only callers); single-owner `Run` task in `conversation_generate_api.py` (deleting `_watchdog` and `_release_if_never_started`); small shared `subprocess_lifecycle.py` helpers (process-group kill/reap, locked shutdown, cooperative socket abort) across all 3 subprocess engines (sharing persistent-worker plumbing *only* between `AudioRouter` and `CoreAIRouter`, never forcing `LlamaServerProvider` into a monolithic base class). |
| **P-3** | **Canonical Error Mapper & Explicit Thinking FSM** | Shared `map_provider_error(exc, provider)` in `busy_response.py` across `/v1/messages`, `/v1/cache/warm`, and `/v1/conversations/{id}/generate` so `InvalidGenerationRequest` is never shadowed by `RuntimeError`; explicit 4-state `GracefulThinkingBudgetCriteria` FSM (`BEFORE_THINK -> IN_THINK -> CLOSING -> DONE`, strictly terminal once `DONE`, plus explicit `AWAITING_CHANNEL` for Gemma 4's two-token `<|channel>` -> `thought\n` and a single-token marker constructor invariant). |
| **P-4** | **Invariant-Enforcing Regression Tests** | `gc.disable()` weakref unload tests proving refcount-0 teardown on patched Gemma 4 / Qwen 3.5 / pipeline `PrefixCacheStore` without waiting for Gen-2 GC; AST-generated surface pins in `test_mlxvlm_surface.py` for **required** `mlx_vlm` imports (separating out intentional `getattr`/fallback capability probes like `gated_delta_update(..., intermediate_states=True)`); and an in-process 2-rank mock-ring protocol test harness for Track 7. |

## Holistic Root-Cause Map (RC-1 through RC-7)

| ID | Systemic Root Cause | Unified Invariant / Architectural Fix | Findings Covered |
| :--- | :--- | :--- | :--- |
| **RC-1** | **Security & Trust Chokepoint Bypasses** | **P-1:** Pre-resolve all remote/base64 media through `utils.py` before subprocesses; enforce `FILE_ONLY_FIELDS` + default-deny schema test + sidecar stripping + `/fit` override stripping; route HTTP `prefix-snapshot` into managed `data/prefix_snapshots/models/<slug>/`; bound multi-file uploads and forwarded headers. | P0 #1, #2, #8, #9; P1 #17, #18, #19; P2 #1, #2 |
| **RC-2** | **Split-Brain Concurrency & Teardown Ownership** | **P-2:** Additive `ProviderLease` + `_gen_gate` barrier across generation/warmup/export/unload; single-owner `Run` task + lifespan drain; `subprocess_lifecycle.py` cooperative socket cancel, zombie reaping, locked shutdown; pinned MLX thread in `audio_worker.py` (keeping UDS multi-threaded for `/cancel`); `aclosing()` + shielded `aclose()`. | P0 #5, #6; P1 #15, #16, #24, #25, #26, #27; P2 #8 |
| **RC-3** | **Distributed Ring Protocol Symmetry** | Send `CMD_START_SPEC` before `CMD_FORWARD`; anchor `_FinalStageRecvWrapper` on an owned-rank eval target during chunked prefill; send `CMD_UNLOAD_MODEL` / fence worker on post-load failure; bound ring/control timeouts and lock `mx.load` patching. | P0 #4; P1 #26 |
| **RC-4** | **Physical-vs-Logical Memory & Disk Lifecycle** | Account physical `backing_len` slabs deduplicated by `backing_token` in `PrefixCacheStore` and re-arm compaction on widest-sibling eviction/rejection; eliminate `MethodType`/`_heylook_upstream` self-reference cycles; bound `VisionFeatureCache` with recursive `nbytes`; atomic `.safetensors` writes + corrupt orphan cleanup (SQLite vacuum already solved in `v2.0.482`). | P0 #7; P1 #20, #21, #22, #23; P2 #6, #9 |
| **RC-5** | **Transactional Atomicity & Validate-Before-Mutate** | Wrap `COMMIT` inside `Store.run`'s rollback `try/except` and wrap `Store.__init__` rebuilds in `BEGIN IMMEDIATE ... COMMIT`; validate/load/check capacity *before* committing `user_content` in `conversation_generate_api`; execute `_run_preset_sync` in one SQLite transaction; tighten `db.normalize_blocks` & `applied_preset_ids`. | P0 #3; P1 #11, #28; P2 #7 |
| **RC-6** | **Error Hierarchy, Fail-Loud Probes, & Derived Capabilities** | **P-3:** Shared `map_provider_error` before `RuntimeError`; fail-closed unique non-zero salt in `hash_image_payload` and `model_key_dependencies`; explicit `GracefulThinkingBudgetCriteria` FSM; gate extracted tool blocks on `not self.stopped`; align diffusion/`layer_contrast` capabilities & receipts; prune Wave 1 dead shims. | P1 #10, #12, #13, #14, #30; P2 #3, #4, #5, #6, #10 |
| **RC-7** | **Clean-PyPI Overlay Truthfulness & Surface Pinning** | Filter `importlib.metadata` to `.venv` site-packages; surface/strip `PYTHONPATH` shadows under `HEYLOOK_OVERLAYS=0`; fail loud on explicit override errors in `audio_worker`; **P-4** AST-generated required-import pins in `test_mlxvlm_surface.py` + extend boundary test to `apps/steering-lab/src/`. | P1 #29, #31; P2 #10 |

## Settled Decisions

- **OD-1 (`chat_template_source` HTTP contract):** Allow only the 4 keyword enum values (`"auto"`, `"jinja"`, `"tokenizer_config"`, `"chat_template_json"`) over HTTP PATCH; reject filesystem paths with `422` (paths remain valid in `model.heylook.toml` / `heylook.toml`). Preserves Models UI switcher while closing arbitrary file read.
- **OD-2 (`[scan].folders` & sidecars):** Always strip `FILE_ONLY_FIELDS` inside `ModelImporter._apply_sidecar()` (verified zero of the live `model.heylook.toml` files use them; update `model.heylook.example.toml` so it does not advertise `rpc`/`extra_args`/`pipeline_peers` in sidecars) AND strip path/`FILE_ONLY_FIELDS` overrides in `POST /v1/admin/models/{id}/fit`. Keeps UI scan-folder editing working and protects against untrusted HF checkpoint sidecars.
- **OD-3 (`conversations.db` disk reclamation) — Resolved (`v2.0.482`, `b9e7627d`):** Landed via `Store.maybe_vacuum(interval_days)` (`[settings].maintenance_interval_days`, default `7`) running `VACUUM` + `PRAGMA wal_checkpoint(TRUNCATE)` on startup when overdue and freelist pages exist (`tests/unit/test_db_vacuum.py` 8/8). Do **not** add `PRAGMA auto_vacuum = INCREMENTAL`; optionally add `vacuum: bool = False` on `POST /v1/admin/storage/prune`.
- **OD-4 (Distributed MLX `mlx_pipeline.py`):** Isolate the 3 ring deadlocks + in-process 2-rank mock-ring harness into Track 7 (final / deferrable to `BACKLOG.md` until next multi-Mac pass). Pull only the 5-line `selective_safetensors_load_scope` lock (P1 #26) into Track 3a (single-node MLX).
- **P0 #8 (`prefix-snapshot` destination):** Route HTTP `POST /v1/admin/models/{id}/prefix-snapshot` into managed `data/prefix_snapshots/models/<slug>/` (keeping checkpoint directories read-only) + atomic temp-file/`os.replace()` + safetensors header verification as defense-in-depth.

## Risk-Ordered Tracks

### Track 1 — Fast Wins & Data-Safety P0s (RC-5, RC-1, RC-6, RC-4)

- [x] `[P0]` `src/heylook_llm/db.py:731-759,803-818` — Move `COMMIT` inside `Store.run`'s `try/except BaseException` rollback block; pre-check `in_transaction` before `BEGIN`; wrap `Store.__init__` schema init/rebuild in `BEGIN IMMEDIATE ... COMMIT`.
- [x] `[P0]` `src/heylook_llm/admin_api.py:671-728`, `src/heylook_llm/preset_snapshots.py`, `src/heylook_llm/providers/common/prefix_cache.py:1884-1904`, `src/heylook_llm/providers/mlx_provider.py:1744-1759`, `src/heylook_llm/config.py:582-589` — Route HTTP `prefix-snapshot` exports into managed `data/prefix_snapshots/models/<slug>/` (keeping model weight dirs read-only); resolve relative `prefix_snapshot_path` against managed dir first then `model_dir`; write `.safetensors` atomically via sibling temp file + `os.replace()` (`[P1]` #22 partial); refuse overwriting any existing `.safetensors` file unless header metadata verifies `format == "heylook_prefix_snapshot_v1"`.
- [x] `[P1]` `src/heylook_llm/busy_response.py`, `src/heylook_llm/messages_api.py:478-486,603-617`, `src/heylook_llm/conversation_generate_api.py:744-762` — Introduce canonical `map_provider_error(exc, provider)` (**P-3**) so `(ModelNotFound, InvalidGenerationRequest)` map to `400` before `RuntimeError` across all 3 generation routes while keeping `ModelBusyError -> 503` and AST guard compliance.
- [x] `[P1]` `src/heylook_llm/messages_api.py:158-165,220-226` — Gate `if extracted and not self.stopped:` in `StreamingEventTranslator._emit_delta` and `.flush` so `stop_sequences` + `tools` never leak `tool_use` blocks or clobber `stop_reason`.
- [x] `[P1]` `src/heylook_llm/providers/common/vlm_engine.py:446-494` — Remove silent `return 0` in `hash_image_payload` (log warning and return a unique non-zero 64-bit salt on hash failure so failed images never collide on `0`) and fail closed with warning + unique salt in `model_key_dependencies`.

**Track 1 Verification Gate:**
- Targeted unit tests for `Store.run` failed `COMMIT` recovery & transactional rebuild, managed `prefix-snapshot` / atomic write / non-snapshot overwrite refusal, `map_provider_error` 400/503/500 precedence across all 3 routes + `test_model_busy_reaches_the_handler.py`, `stop_sequences` + `tools` ordering, and `hash_image_payload` / `model_key_dependencies` non-collision.
- `.venv/bin/python scripts/syntax_check.py` + `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q`.

### Track 2 — Conversation/API Concurrency & DB Atomicity (RC-2 API half, RC-5)

- [x] `[P0]` `src/heylook_llm/conversation_generate_api.py:166-191,786-821,1183-1196` & `src/heylook_llm/api.py:147-180` — Implement single-owner `Run` task (**P-2**): delete `_watchdog` and `_release_if_never_started`, tie `_ACTIVE[conv_id]` strictly to `run.task` through `_persist_after_disconnect` completion, call `await agen.aclose()` in `_pump` `finally:`, and cancel/drain `_ACTIVE` + `_BG_TASKS` before `router.unload_all()` / `db.close()` in lifespan shutdown.
- [x] `[P1]` `src/heylook_llm/conversation_generate_api.py:672-763` — Validate `user_content` (`normalize_blocks`), overrides, provider load (`router.get_provider`), and `provider.check_capacity()` *before* committing `user_content` to SQLite (fixing 503-retry duplicate user rows).
- [x] `[P1]` `src/heylook_llm/messages_api.py:978-980,1081-1154` & `src/heylook_llm/request_registry.py:233-265` — Wrap nested async generators in `contextlib.aclosing(...)`, shield `_TrackedAsyncStream.aclose()` with `anyio.CancelScope(shield=True)`, and record client disconnects in `_stream_messages` as `success=False` / cancelled instead of `0.0 tok/s` success (`[P2]` #10).
- [x] `[P1]` `src/heylook_llm/preset_api.py:1087-1187,1660-1748` — Execute `_run_preset_sync` / `import_presets` atomically in one SQLite transaction (pre-validate base64/media before commit, unlink disk snapshots post-commit, handle concurrently deleted update targets truthfully); guard `load_preset_snapshot` for MLX-only + `KeyError -> 409` and wire `check_capacity()` + `abort_event` into both snapshot routes (`[P2]` #6).
- [x] `[P2]` `src/heylook_llm/db.py:180-373,965-1138` — Validate `audio`/`video.frames` `media_type` and `media_id` strings in `normalize_blocks`; normalize/dedupe `applied_preset_ids` consistently across `create_conversation` and `update_conversation`.

**Track 2 Verification Gate:**
- Unit/contract tests for single-owner `Run` `_ACTIVE` lifecycle & shutdown drain, 503-retry non-duplication, `aclosing()` / shielded `aclose()` / disconnect telemetry, atomic preset sync rollback & snapshot guards, and `db.normalize_blocks` / `applied_preset_ids`.
- `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q`.

### Track 3 — Single-Node Provider Concurrency (RC-2 Provider half; split by engine)

#### Track 3a — MLX Provider & `b1_runner`
- [x] `[P0]` `src/heylook_llm/providers/mlx_provider.py:2026-2039,2195-2216,2436-2529,2616-2636,2895-2990`, `src/heylook_llm/router.py:419-459`, `src/heylook_llm/providers/common/b1_runner.py:1140-1188` — Add additive `ProviderLease` / `READY -> DRAINING -> UNLOADED` lifecycle (**P-2**, keeping `get_provider()` backwards-compatible for read-only callers); gate `unload(drain=True)`, `warmup()`, `export_prefix_snapshot()`, and `render_prompt()` (`[P2]` #8) on `_gen_gate` / drain barrier (verifying no `loading_lock` ↔ `_gen_gate` lock inversion); keep `_active_generations` held across `mx.clear_cache()`; call `mx.synchronize(_generation_stream())` on aborted chunked prefill.
- [x] `[P1]` `src/heylook_llm/providers/common/mlx_pipeline.py:1804-1836` — Guard `selective_safetensors_load_scope` (`mx.load` monkey-patch) with a module lock (pulled from OD-4 so single-node MLX is protected immediately).

#### Track 3b — GGUF (`LlamaServerProvider`) & `ModelRouter`
- [x] `[P1]` `src/heylook_llm/subprocess_lifecycle.py` (new composable helpers), `src/heylook_llm/providers/llama_server_provider.py:1616-1652,1799-1819,2281-2341,2368-2385,2436-2439`, `src/heylook_llm/providers/gguf_embeddings.py:48-52`, `src/heylook_llm/router.py:419-459,675-682,888-913` — Extract small shared `subprocess_lifecycle.py` helpers (process-group kill + `proc.wait()` zombie reaping on `ProcessLookupError`, readiness poll with `BaseException` cleanup, cooperative socket abort); wire `abort_event.set_abort_callback` to close active GGUF sockets (off the FastAPI event loop, `[P2]` #8); drain active/waiting GGUF requests on unload; auto-evict dead providers from `router.providers`; clean up `self._loading` on `BaseException` and drain on `unload_all()`.

#### Track 3c — Audio & CoreAI Subprocess Workers
- [x] `[P1]` `src/heylook_llm/audio_worker.py:280-305,1069-1176` — Keep `ThreadingUnixStreamServer` multi-threaded for UDS I/O and `/cancel`, and dispatch **only** MLX/Metal & `@mx.compile` work onto a single pinned immortal worker thread (`ThreadPoolExecutor(max_workers=1)`) to prevent pthread TLS teardown SIGTRAP; support multi-handle tracking per `X-Request-ID` (`[P2]` #8).
- [x] `[P1]` `src/heylook_llm/coreai_router.py:267-381,512-620,731-851` & `src/heylook_llm/audio_router.py:144-236,283-339` — Share `subprocess_lifecycle.py` (and optionally persistent-worker helpers between `AudioRouter` and `CoreAIRouter` only); synchronize cancel socket close in `CoreAIRouter` (prevent concurrent `HTTPConnection.close()` `AttributeError` 500 / post-cancel reconnect); update `_loaded_models` before `_uncount` and verify worker identity; lock `shutdown()` with `_spawn_lock`; offload synchronous abort callbacks off the event loop (`[P2]` #8).

**Track 3 Verification Gate:**
- Concurrency/lifecycle regression tests for `ProviderLease` / `MLXProvider` unload & warmup barrier, GGUF mid-prefill socket abort & dead-provider auto-eviction, `audio_worker` pinned MLX thread + concurrent `/cancel`, and `CoreAIRouter` cancel/shutdown races.
- `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q`.
- **Live gate (`AGENTS.md`):** 4-arm `tests/smoke/` (`mlx-text`, `mlx-vision`, `gguf`, `audio`).

### Track 4 — Metal Memory & Disk Leak Elimination (RC-4)

- [x] `[P0]` `src/heylook_llm/providers/common/prefix_cache.py:1126-1155,1255-1289,1593-1608,1676-1688` & `src/heylook_llm/providers/common/b1_runner.py:1673-1693` — Account physical `backing_len` slabs in `_compute_entries_bytes` **deduplicated by `backing_token`** (so shared prompt-end `P` and post-gen `G` slabs are never double-counted); re-arm `needs_compact = True` on surviving siblings when `_evict_key_locked` removes the widest entry or when oversized post-gen `G` is rejected; refuse insertion if headroom stays below `memory_reserve_bytes` after eviction (`[P2]` #9).
- [x] `[P1]` `src/heylook_llm/providers/common/prefix_cache.py:173-212,1213-1216,1517-1597` — Clear `_BackingTracker._by_cache` in `clear()`, and populate `_by_cache` inside `self._lock` *after* accepting `entry.nbytes <= memory_max_bytes`.
- [x] `[P1]` `src/heylook_llm/providers/common/gemma4_runtime.py:1049,1120-1183,1286-1340`, `src/heylook_llm/providers/common/gemma4_vision.py:324-388`, `src/heylook_llm/providers/common/qwen3_5_runtime.py:490-498`, `src/heylook_llm/providers/mlx_provider.py:2823-2835,2956-2987`, `src/heylook_llm/providers/common/mlx_pipeline.py:2201-2290` — Break `types.MethodType` / `_heylook_upstream` self-reference cycles; clear old `_apc`, break pipeline APC sync cycle, and call `mx.clear_cache()` in `MLXProvider.clear_cache()`; add **`gc.disable()` weakref unload tests (P-4)** proving refcount-0 teardown without Gen-2 GC.
- [x] `[P1]` `src/heylook_llm/preset_snapshots.py:236-271`, `src/heylook_llm/preset_api.py:1696-1759`, `src/heylook_llm/cli.py:207-230` — Allow `delete_preset_snapshots` to remove corrupt/unparseable files matching the preset prefix, guard warm-vs-delete TOCTOU, and hook `delete_preset_snapshots` into `SQLitePresetStore` (`[P2]` #6). *(Atomic `.safetensors` writes land in Track 1.)*
- [x] `[P1]` `src/heylook_llm/db.py`, `src/heylook_llm/api.py`, `src/heylook_llm/settings.py` — Reclaim freed `media_blobs`/`system_media` disk space via periodic startup `Store.maybe_vacuum(interval_days)` (`b9e7627d`, `v2.0.482`; resolves OD-3, covered by `tests/unit/test_db_vacuum.py` 8/8).
- [x] `[P1]` `src/heylook_llm/providers/common/vision_feature_cache.py:74-120` & `src/heylook_llm/providers/mlx_provider.py:1018` — Derive `max_bytes` from device RAM headroom and recursively sum nested `mx.array` containers instead of defaulting to `0` bytes.
- [x] `[P2]` `src/heylook_llm/providers/common/dflash_runtime.py:1190-1193` & `src/heylook_llm/providers/common/speculative_session.py:570-571` — Bound or remove unbounded `base_draft.accept_lens` / `draft_lens` accumulation.

**Track 4 Verification Gate:**
- Unit tests for deduplicated CoW `backing_token` slab accounting & widest-sibling eviction compaction re-arming, `_BackingTracker` clear/lock, `gc.disable()` weakref zero-cycle unload tests (Gemma 4 / Qwen 3.5 / pipeline APC), corrupt preset-snapshot cleanup, and nested `VisionFeatureCache` byte accounting.
- `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q`.
- **Live gates (`AGENTS.md`):** `scripts/chain_probe.py` + `scripts/vlm_parity_probe.py`.

### Track 5 — Security Trust Chokepoints (RC-1 / P-1)

- [x] `[P0]` `src/heylook_llm/config.py:747-762,1458-1471` — Enforce keyword-only HTTP validation (`"auto"`, `"jinja"`, `"tokenizer_config"`, `"chat_template_json"`; reject paths with `422` per OD-1) on `MLXModelConfig.chat_template_source`, mark `GGUFModelConfig.host` and `port` as `file_only: True` (`[P1]` #18), and add the **default-deny `FILE_ONLY_FIELDS` schema unit test (P-1)** over `PROVIDER_CONFIG_CLASSES`.
- [x] `[P0]` `src/heylook_llm/admin_api.py:329-340`, `src/heylook_llm/model_service.py:180-211`, `src/heylook_llm/model_importer.py:141-185`, `model.heylook.example.toml` — Strip `FILE_ONLY_FIELDS` inside `ModelImporter._apply_sidecar()` with warning log (per OD-2; update `model.heylook.example.toml`) and strip `FILE_ONLY_FIELDS` + path overrides (`model_path`, `mmproj_path`, `draft_model_path`) from `POST /v1/admin/models/{id}/fit`.
- [x] `[P0]` `src/heylook_llm/utils.py`, `src/heylook_llm/embeddings_api.py:94-109`, `src/heylook_llm/providers/llama_server_provider.py:1533-1548,1826-1848` — Implement canonical API-boundary media pre-resolver (**P-1**, preserving content hashes/IDs for `VisionFeatureCache` / `PrefixMediaSalt`) so all `http(s)` media URLs are fetched and validated via `utils._download_remote_media*` before crossing into `coreai_router.embed` (CoreAI ANE SSRF/OOM `[P0]` #2) or `llama-server` (`[P1]` #17); strip `HTTP_PROXY`/`HTTPS_PROXY`/`http_proxy`/`https_proxy`/`LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS`/`LLAMA_ARG_MEDIA_PATH` from `llama-server` `child_env`. Coordinate defense-in-depth SSRF + streaming byte cap in `heylook-coreai-worker` (`WorkbenchService.swift` in companion macOS repo).
- [x] `[P1]` `src/heylook_llm/preset_api.py:1303-1352` — Bound `len(files)`, stream-read uploads with cumulative compressed/uncompressed/entry budgets, cap single `.json`/`.md` size, and offload ZIP parsing via `asyncio.to_thread`.
- [x] `[P2]` `src/heylook_llm/utils.py:295-311`, `src/heylook_llm/providers/common/batch_vision.py:47-58`, `src/heylook_llm/providers/common/video_input.py:110-117` — Cap base64 image size and enforce a cumulative decoded pixel/RAM ceiling across multi-image and video-frame requests.
- [x] `[P2]` `src/heylook_llm/auth.py:438-525,613-639,888-907` & `src/heylook_llm/host_check.py:34-43` — Validate bracketed IPv6 suffix in `host_only` (reject `[::1]evil.example`); throttle failed API-key/Bearer attempts; **verify live reverse-proxy peer topology** for custom domain before tightening `X-Forwarded-Proto`/`Forwarded`/`X-Forwarded-Host` to rightmost + trusted-peer check.

**Track 5 Verification Gate:**
- Targeted security tests covering default-deny `FILE_ONLY_FIELDS` schema audit, `chat_template_source` enum-vs-path HTTP validation, sidecar stripping & `/fit` path stripping, CoreAI/GGUF URL SSRF inlining, multi-ZIP bomb rejection, `host_only` IPv6 validation, and base64/pixel caps.
- `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q`.

### Track 6 — Reasoning FSM, Capabilities, Dead-Code & Overlay Surface Pinning (RC-6 remainder, RC-7)

- [ ] `[P1]` `src/heylook_llm/providers/common/thinking_budget.py:341-348,411-463`, `src/heylook_llm/providers/common/template_info.py:218-237`, `src/heylook_llm/providers/common/b1_runner.py:1416-1431` — Replace ad-hoc booleans in `GracefulThinkingBudgetCriteria` with an explicit terminal FSM (**P-3**: `BEFORE_THINK -> IN_THINK -> CLOSING -> DONE`, plus explicit `AWAITING_CHANNEL` state for Gemma 4's two-token `<|channel>` -> `thought\n`), and enforce a single-token marker constructor invariant (gracefully disable instead of `[-1]` truncation).
- [ ] `[P1]` `src/heylook_llm/capabilities.py:137-190,322-326`, `src/heylook_llm/providers/mlx_provider.py:168-230,2091-2116,2315-2388`, `src/heylook_llm/samplers.py:288-340`, `src/heylook_llm/providers/common/layer_cd.py:72-79` — Exclude diffusion checkpoints from `thinking_budget`/`thinking_loop_guard` capabilities, eliminate duplicate `dropped` receipts, align `sampling` receipts for `thinking=False` & `resumes_thinking()` (`[P2]` #4), and fix `layer_contrast` thinking-span detection on `muse_glimmer`/`inkling2` (`[P2]` #3).
- [ ] `[P2]` Prune Wave 1 dead shims, stale contract copy, and silent `except Exception` traps (`src/heylook_llm/providers/common/b1_runner.py:69-160,1579-1580`, `src/heylook_llm/providers/common/vlm_engine.py:134-214,1039-1042`, `src/heylook_llm/providers/mlx_provider.py:1580-1591,1923-1934`, `src/heylook_llm/config.py:646-649,849-850,1698-1700,1847-1848`).
- [ ] `[P1]` `src/heylook_llm/mlx_overlay.py:215-278,479-549,630-663`, `src/heylook_llm/providers/mlx_describe.py:48-86`, `src/heylook_llm/audio_worker.py:1234-1239`, `src/heylook_llm/api.py:28` — Restrict `_installed_venv_*_version()` to `.venv` site-packages so `superseded_by_pypi` cannot be defeated by `sys.path`; detect/strip or warn loudly on `PYTHONPATH` shadows under `HEYLOOK_OVERLAYS=0`; surface explicit overlay override failures in `audio_worker.py` above `DEBUG` and document/defer `mlx.core` import order under direct `uvicorn` (`[P2]` #10).
- [ ] `[P1]` `tests/contract/test_mlxvlm_surface.py:46-48,567-591` & `tests/unit/test_mlx_decoupling_boundary.py:23-77` — Replace hand-maintained surface lists with **AST-generated pins (P-4)** covering all 33 `mlx_vlm_adapter.py` resolvers, all **required** direct private `mlx_vlm` imports across the 6 allowlisted runtime modules (separating optional `getattr`/feature-probed fast paths), and `mlx_vlm.speculative.mtp` helpers; extend decoupling boundary test to `apps/steering-lab/src/`.

**Track 6 Verification Gate:**
- Unit/contract tests for Thinking FSM (re-entry lockout, Gemma 4 `AWAITING_CHANNEL`, multi-token rejection), diffusion capability gating, `sampling` receipts, overlay `.venv` isolation, and AST-generated clean-PyPI surface pins.
- **Live gate (`AGENTS.md`):** `tests/eval/run.py` on thinking/tool models + `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q` + `scripts/syntax_check.py` + `tests/unit/test_docs_hygiene.py`.

### Track 7 — Distributed MLX Ring (`mlx_pipeline.py`) [Isolated / Deferrable per OD-4]

- [ ] `[P0]` `src/heylook_llm/providers/common/mlx_pipeline.py:1074-1106,1515-1530,1892,1940,2052-2098,2363-2494`, `src/heylook_llm/providers/mlx_provider.py:2946-2953`, `scripts/mlx_pipeline_worker.py:308-346` — Fix all 3 ring deadlocks (`CMD_START_SPEC` before `CMD_FORWARD`; anchor `_FinalStageRecvWrapper` recv during chunked prefill; unwind/reset Rank 1 on post-load failure; bound `init_pipeline_group` and control-socket timeouts) backed by an **in-process 2-rank mock-ring protocol test harness (P-4)**.

**Track 7 Verification Gate:**
- Deterministic 2-rank mock-ring protocol tests covering speculative start ordering, chunked prefill recv anchoring, and post-load failure Rank 1 reset; live 2-rank `mlx.launch -n 2` verification when multi-Mac hardware is active.

## Exit Rule

When Tracks 1–6 are complete (and Track 7 is either complete or moved to [../BACKLOG.md](../BACKLOG.md)), delete this file (`git rm docs/project/active/open-issues.md`) and remove its row from [../CURRENT.md](../CURRENT.md) in the closing commit.
