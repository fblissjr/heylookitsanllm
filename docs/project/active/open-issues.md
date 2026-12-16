# Open Issues — v2.0.481 Audit & Holistic Remediation

**Status:** Active
**Started:** 2026-12-16
**Baseline:** `v2.0.481` (`ff11ed81`) — `HEYLOOK_OVERLAYS=0` Metal pytest `2,456/2,456 passed, 0 skipped`

## Goal & Done Criteria

Eliminate all 41 verified findings (9 P0, 22 P1, 10 P2) from the `v2.0.481` six-area audit by enforcing 7 systemic architectural invariants rather than ad-hoc point patches, backed by regression tests that fail if any invariant regresses.

**Done means:**
- Waves 1–5 checklists are complete (or consciously deferred items are moved to [../BACKLOG.md](../BACKLOG.md)).
- `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q` passes with Metal active (0 skips on Metal-gated tests).
- `.venv/bin/python scripts/syntax_check.py` and `.venv/bin/pytest tests/unit/test_docs_hygiene.py -v` are green.
- Matching `docs/wiki/`, `docs/api_contract.md`, and `docs/architecture/sharp_edges.md` entries are updated for every invariant change.

## Owned Scope & Coordination

- **Security & Config:** `src/heylook_llm/auth.py`, `src/heylook_llm/host_check.py`, `src/heylook_llm/config.py`, `src/heylook_llm/admin_api.py`, `src/heylook_llm/model_service.py`, `src/heylook_llm/model_importer.py`, `src/heylook_llm/utils.py`, `src/heylook_llm/embeddings_api.py`, `src/heylook_llm/providers/common/batch_vision.py`, `src/heylook_llm/providers/common/video_input.py`.
- **DB & HTTP/SSE APIs:** `src/heylook_llm/db.py`, `src/heylook_llm/messages_api.py`, `src/heylook_llm/conversation_generate_api.py`, `src/heylook_llm/preset_api.py`, `src/heylook_llm/preset_snapshots.py`, `src/heylook_llm/storage_api.py`, `src/heylook_llm/api.py`, `src/heylook_llm/request_registry.py`, `src/heylook_llm/streaming_utils.py`, `src/heylook_llm/cli.py`.
- **Providers, Concurrency, Memory & Overlays:** `src/heylook_llm/router.py`, `src/heylook_llm/mlx_overlay.py`, `src/heylook_llm/capabilities.py`, `src/heylook_llm/samplers.py`, `src/heylook_llm/audio_worker.py`, `src/heylook_llm/audio_router.py`, `src/heylook_llm/coreai_router.py`, `src/heylook_llm/providers/mlx_provider.py`, `src/heylook_llm/providers/mlx_describe.py`, `src/heylook_llm/providers/llama_server_provider.py`, `src/heylook_llm/providers/gguf_embeddings.py`, and `src/heylook_llm/providers/common/{b1_runner,vlm_engine,prefix_cache,vision_feature_cache,mlx_pipeline,gemma4_runtime,gemma4_vision,qwen3_5_runtime,dflash_runtime,speculative_session,thinking_budget,layer_cd,template_info}.py`.
- **Tests:** `tests/unit/` and `tests/contract/`.
- **Cross-repo coordination:** Defense-in-depth SSRF + streaming byte cap on CoreAI ANE URL fetching in `heylook-coreai-worker` (`WorkbenchService.swift` in the companion macOS repo), paired with pre-fetch inlining in `src/heylook_llm/embeddings_api.py`.

## Holistic Architecture: 7 Systemic Root Causes

All 41 findings collapse into 7 recurring structural gaps. Fixing each invariant at its canonical chokepoint closes whole bug classes permanently:

| ID | Systemic Root Cause | Unified Invariant / Architectural Fix | Findings Covered |
| :--- | :--- | :--- | :--- |
| **RC-1** | **Security & Trust Chokepoint Bypasses** | Route *all* remote/base64 media through `utils.py` before any subprocess (`llama-server`, `heylook-coreai-worker`); enforce `FILE_ONLY_FIELDS` uniformly across MLX/GGUF/sidecars/`/fit`; refuse checkpoint overwrites on `prefix-snapshot`; bound multi-file uploads and forwarded headers. | P0 #1, #2, #8, #9; P1 #17, #18, #19; P2 #1, #2 |
| **RC-2** | **Split-Brain Concurrency & Teardown Ownership** | Gate *all* GPU work (including `warmup()`, snapshot export, and `unload(drain=True)`) on `_gen_gate`; wire `abort_event.set_abort_callback` for cooperative socket cancel; unify subprocess lifecycle & pinned Metal thread in `audio_worker`; tie `_ACTIVE` strictly to `run.task` + disconnect persistence; deterministic `aclosing()` + shutdown drain. | P0 #5, #6; P1 #15, #16, #24, #25, #26, #27; P2 #8 |
| **RC-3** | **Distributed Ring Protocol Symmetry** | Send `CMD_START_SPEC` before `CMD_FORWARD`; anchor `_FinalStageRecvWrapper` on an owned-rank eval target during chunked prefill; send `CMD_UNLOAD_MODEL` / fence worker on post-load failure; bound ring/control timeouts and lock `mx.load` patching. | P0 #4; P1 #26 |
| **RC-4** | **Physical-vs-Logical Memory & Disk Lifecycle** | Account physical `backing_len` slabs in `PrefixCacheStore` and re-arm compaction on widest-sibling eviction/rejection; eliminate `MethodType`/`_heylook_upstream` self-reference cycles; bound `VisionFeatureCache` with recursive `nbytes`; atomic `.safetensors` writes + periodic startup SQLite `VACUUM` (landed in `b9e7627d`). | P0 #7; P1 #20, #21, #22, #23; P2 #6, #9 |
| **RC-5** | **Transactional Atomicity & Validate-Before-Mutate** | Wrap `COMMIT` inside `Store.run`'s rollback `try/except`; validate/load/check capacity *before* committing `user_content` in `conversation_generate_api`; execute `_run_preset_sync` in one SQLite transaction; tighten `db.normalize_blocks` & `applied_preset_ids`. | P0 #3; P1 #11, #28; P2 #7 |
| **RC-6** | **Error Hierarchy, Fail-Loud Probes, & Derived Capabilities** | Catch `(ModelNotFound, InvalidGenerationRequest)` before `RuntimeError`; replace silent `except Exception: pass` in `hash_image_payload` (no `0` salt collision) and layout/config probes; lock thinking-budget re-entry & stop-sequence/tool ordering; align diffusion/`layer_contrast` capabilities & receipts; prune Wave 1 dead shims. | P1 #10, #12, #13, #14, #30; P2 #3, #4, #5, #6, #10 |
| **RC-7** | **Clean-PyPI Overlay Truthfulness & Surface Pinning** | Filter `importlib.metadata` to `.venv` site-packages; surface/strip `PYTHONPATH` shadows under `HEYLOOK_OVERLAYS=0`; fail loud on explicit override errors in `audio_worker`; pin all 33 adapter resolvers, allowlisted private `mlx_vlm` imports, `mtp` helpers, and `apps/steering-lab`. | P1 #29, #31; P2 #10 |

## Open Decisions

- **OD-1 (`chat_template_source` HTTP contract):** Mark `MLXModelConfig.chat_template_source` as `file_only: True` (matching GGUF `chat_template_path`), or allow only the 4 keyword values (`"auto"`, `"jinja"`, `"tokenizer_config"`, `"chat_template_json"`) over HTTP and reject filesystem paths?
- **OD-2 (`[scan].folders` sidecar trust boundary):** Strip `FILE_ONLY_FIELDS` (`server_binary`, `extra_args`, template paths) when `ModelImporter._apply_sidecar` loads from HTTP-added scan folders, or mark `[scan].folders` itself `file_only` / allowlist-restricted?
- **OD-3 (`conversations.db` disk reclamation) — Resolved (`v2.0.482`, `b9e7627d`):** Landed via `Store.maybe_vacuum(interval_days)` (`[settings].maintenance_interval_days`, default `7`) running `VACUUM` + `PRAGMA wal_checkpoint(TRUNCATE)` on startup when overdue and freelist pages exist (`tests/unit/test_db_vacuum.py` 8/8).
- **OD-4 (Distributed MLX `mlx_pipeline.py` priority):** Fix the 3 ring deadlocks in Wave 2 alongside single-node concurrency, or defer distributed pipeline work if multi-Mac ring mode is currently paused?

## Waves

### Wave 1 — Security Boundaries & SQLite Transaction Safety (RC-1, RC-5)

- [ ] `[P0]` `src/heylook_llm/db.py:803-818` — Move `COMMIT` inside `Store.run`'s `try/except BaseException` rollback block; pre-check `in_transaction` before `BEGIN`; wrap `Store.__init__` schema rebuild (`src/heylook_llm/db.py:731-759`) in `BEGIN IMMEDIATE ... COMMIT`.
- [ ] `[P0]` `src/heylook_llm/config.py:747-762,1458-1471` — Enforce `file_only: True` (or keyword-only HTTP validation per OD-1) on `MLXModelConfig.chat_template_source`, and mark `GGUFModelConfig.host` and `port` as `file_only: True` (`[P1]`).
- [ ] `[P0]` `src/heylook_llm/embeddings_api.py:94-109` & `src/heylook_llm/providers/llama_server_provider.py:1533-1548,1826-1848` — Pre-fetch and inline all `http(s)` media URLs through `utils._download_remote_media*` before sending to `coreai_router.embed` (CoreAI ANE SSRF/OOM `[P0]`) and `llama-server` (`[P1]`); strip `HTTP_PROXY`/`HTTPS_PROXY`/`http_proxy`/`https_proxy`/`LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS`/`LLAMA_ARG_MEDIA_PATH` from `llama-server` `child_env`. Coordinate defense-in-depth SSRF + streaming byte cap in `heylook-coreai-worker` (`WorkbenchService.swift` in the companion macOS repo).
- [ ] `[P0]` `src/heylook_llm/admin_api.py:671-698` — Refuse to overwrite existing `.safetensors` files in `POST /v1/admin/models/{id}/prefix-snapshot` unless safetensors header metadata verifies `format == "heylook_prefix_snapshot_v1"`.
- [ ] `[P0]` `src/heylook_llm/admin_api.py:329-340`, `src/heylook_llm/model_service.py:180-211`, `src/heylook_llm/model_importer.py:141-185` — Strip `FILE_ONLY_FIELDS` and path overrides (`model_path`, `mmproj_path`, `draft_model_path`) from `/fit` `config_overrides`, and close the `[scan].folders` sidecar `file_only` RCE bypass (per OD-2).
- [ ] `[P1]` `src/heylook_llm/preset_api.py:1303-1352` — Bound `len(files)`, stream-read uploads with cumulative compressed/uncompressed/entry budgets, cap single `.json`/`.md` size, and offload ZIP parsing via `asyncio.to_thread`.
- [ ] `[P2]` `src/heylook_llm/auth.py:438-525,613-639,888-907` & `src/heylook_llm/host_check.py:34-43` — Require loopback peer + rightmost entry for `X-Forwarded-Proto`/`Forwarded`/`X-Forwarded-Host`; throttle failed API-key/Bearer attempts; validate bracketed IPv6 suffix in `host_only` (reject `[::1]evil.example`).
- [ ] `[P2]` `src/heylook_llm/utils.py:295-311`, `src/heylook_llm/providers/common/batch_vision.py:47-58`, `src/heylook_llm/providers/common/video_input.py:110-117` — Cap base64 image size and enforce a cumulative decoded pixel/RAM ceiling across multi-image and video-frame requests.

**Wave 1 Verification Gate:**
- Targeted unit/security tests covering `Store.run` failed `COMMIT` recovery, `chat_template_source`/`host`/`port` HTTP rejection, CoreAI/GGUF URL SSRF inlining, `prefix-snapshot` weight overwrite refusal, `/fit` path-override stripping, multi-ZIP bomb rejection, `host_only` IPv6 validation, and base64/pixel caps.
- `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q`.

### Wave 2 — Concurrency, Cancellation, Unload & Distributed Ring Safety (RC-2, RC-3)

- [ ] `[P0]` `src/heylook_llm/providers/mlx_provider.py:2195-2216,2436-2529,2895-2990`, `src/heylook_llm/router.py:419-459`, `src/heylook_llm/providers/common/b1_runner.py:1140-1188` — Eliminate `MLXProvider.unload()` use-after-unload races (gate `unload(drain=True)` on `_gen_gate` / exclusive drain barrier, keep `_active_generations` held across `mx.clear_cache()`, gate `warmup()` on `_gen_gate`, and call `mx.synchronize(_generation_stream())` on aborted chunked prefill).
- [ ] `[P0]` `src/heylook_llm/conversation_generate_api.py:166-191,786-821,1183-1196` & `src/heylook_llm/api.py:147-180` — Cancel `run.task` and set `abort_event` if `_release_if_never_started` releases the claim; hold `_ACTIVE[conv_id]` until `_persist_after_disconnect` completes; call `await agen.aclose()` in `_pump` `finally:`; drain `_ACTIVE` and `_BG_TASKS` before `router.unload_all()` / `db.close()` in lifespan shutdown.
- [ ] `[P0]` `src/heylook_llm/providers/common/mlx_pipeline.py:1074-1106,1515-1530,1804-1836,1892,1940,2052-2098,2363-2494`, `src/heylook_llm/providers/mlx_provider.py:2946-2953`, `scripts/mlx_pipeline_worker.py:308-346` — Fix all 3 ring deadlocks (`CMD_START_SPEC` before `CMD_FORWARD`; anchor `_FinalStageRecvWrapper` recv during chunked prefill; unwind/reset Rank 1 on post-load failure; bound `init_pipeline_group` and control-socket timeouts) + lock `selective_safetensors_load_scope` (`[P1]`) (subject to OD-4).
- [ ] `[P1]` `src/heylook_llm/providers/llama_server_provider.py:1616-1652,1799-1819,2281-2341,2436-2439`, `src/heylook_llm/providers/gguf_embeddings.py:48-52`, `src/heylook_llm/router.py:419-459,675-682,888-913` — Wire `abort_event.set_abort_callback` to close active GGUF sockets (preventing 300s `_gen_gate` stalls & worker quarantine); drain active/waiting GGUF requests on unload; auto-evict dead providers from `router.providers`; reap zombies on `ProcessLookupError`; clean up `self._loading` on `BaseException` and drain on `unload_all()`.
- [ ] `[P1]` `src/heylook_llm/audio_worker.py:1069-1176` — Dispatch MLX/Metal and `@mx.compile` work onto a single pinned worker thread instead of ephemeral `ThreadingUnixStreamServer` threads (preventing pthread TLS teardown SIGTRAP).
- [ ] `[P1]` `src/heylook_llm/coreai_router.py:267-381,512-620,731-851` & `src/heylook_llm/audio_router.py:144-236,283-314` — Synchronize cancel socket close in `CoreAIRouter` (prevent concurrent `HTTPConnection.close()` `AttributeError` 500 / post-cancel reconnect); update `_loaded_models` before `_uncount` and verify worker identity; lock `shutdown()` with `_spawn_lock`; reap zombies on `ProcessLookupError`.
- [ ] `[P1]` `src/heylook_llm/messages_api.py:978-980,1081-1085` & `src/heylook_llm/request_registry.py:233-265` — Wrap nested async generators in `contextlib.aclosing(...)` and shield `_TrackedAsyncStream.aclose()` with `anyio.CancelScope(shield=True)`.
- [ ] `[P2]` Offload synchronous abort / reasoning-end HTTP & UDS callbacks off the FastAPI event loop (`src/heylook_llm/providers/llama_server_provider.py:2368-2385`, `src/heylook_llm/audio_router.py:315-339`, `src/heylook_llm/coreai_router.py:571-620`); support multi-handle tracking per `X-Request-ID` in `src/heylook_llm/audio_worker.py:280-305` and `src/heylook_llm/coreai_router.py:518`; synchronize `MLXProvider.export_prefix_snapshot()` and `render_prompt()` (`src/heylook_llm/providers/mlx_provider.py:2026-2039,2616-2636`).

**Wave 2 Verification Gate:**
- Concurrency/lifecycle regression tests for `MLXProvider` unload/warmup gate safety, `_release_if_never_started` & `_persist_after_disconnect` `_ACTIVE` ownership, GGUF mid-prefill socket abort & dead-provider auto-eviction, `CoreAIRouter` cancel race, `audio_worker` pinned-thread execution, and `mlx_pipeline` ring ordering.
- `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q`.

### Wave 3 — Metal Memory & Disk Leak Elimination (RC-4)

- [ ] `[P0]` `src/heylook_llm/providers/common/prefix_cache.py:1126-1155,1255-1289,1593-1608,1676-1688` & `src/heylook_llm/providers/common/b1_runner.py:1673-1693` — Account physical `backing_len` slabs in `_compute_entries_bytes`; re-arm `needs_compact = True` on surviving siblings when `_evict_key_locked` removes the widest entry or when oversized post-gen `G` is rejected; refuse insertion if headroom stays below `memory_reserve_bytes` after eviction (`[P2]`).
- [ ] `[P1]` `src/heylook_llm/providers/common/prefix_cache.py:173-212,1213-1216,1517-1597` — Clear `_BackingTracker._by_cache` in `clear()`, and populate `_by_cache` inside `self._lock` *after* accepting `entry.nbytes <= memory_max_bytes`.
- [ ] `[P1]` `src/heylook_llm/providers/common/gemma4_runtime.py:1049,1120-1183,1286-1340`, `src/heylook_llm/providers/common/gemma4_vision.py:324-388`, `src/heylook_llm/providers/common/qwen3_5_runtime.py:490-498`, `src/heylook_llm/providers/mlx_provider.py:2823-2835,2956-2987`, `src/heylook_llm/providers/common/mlx_pipeline.py:2201-2290` — Break `types.MethodType` / `_heylook_upstream` self-reference cycles (or replace with cycle-free subclasses); clear old `_apc`, break pipeline APC sync cycle, and call `mx.clear_cache()` in `MLXProvider.clear_cache()`.
- [ ] `[P1]` `src/heylook_llm/providers/common/prefix_cache.py:1884-1895`, `src/heylook_llm/preset_snapshots.py:236-271`, `src/heylook_llm/preset_api.py:1696-1759`, `src/heylook_llm/cli.py:207-230` — Write `.safetensors` snapshots atomically (temp file + `os.replace()`), allow `delete_preset_snapshots` to remove corrupt/unparseable files matching the preset prefix, guard warm-vs-delete TOCTOU, and hook `delete_preset_snapshots` into `SQLitePresetStore` (`[P2]`).
- [x] `[P1]` `src/heylook_llm/db.py`, `src/heylook_llm/api.py`, `src/heylook_llm/settings.py` — Reclaim freed `media_blobs`/`system_media` disk space via periodic startup `Store.maybe_vacuum(interval_days)` (`b9e7627d`, `v2.0.482`; resolves OD-3, covered by `tests/unit/test_db_vacuum.py` 8/8).
- [ ] `[P1]` `src/heylook_llm/providers/common/vision_feature_cache.py:74-120` & `src/heylook_llm/providers/mlx_provider.py:1018` — Derive `max_bytes` from device RAM headroom and recursively sum nested `mx.array` containers instead of defaulting to `0` bytes.
- [ ] `[P2]` `src/heylook_llm/providers/common/dflash_runtime.py:1190-1193` & `src/heylook_llm/providers/common/speculative_session.py:570-571` — Bound or remove unbounded `base_draft.accept_lens` / `draft_lens` accumulation.

**Wave 3 Verification Gate:**
- Unit tests for CoW backing-slab byte accounting & widest-sibling eviction compaction re-arming, `_BackingTracker` clear/lock behavior, weakref GC tests verifying zero cycles on patched Gemma 4 / Qwen 3.5 / pipeline `PrefixCacheStore`, atomic snapshot write/corrupt-file cleanup, and nested `VisionFeatureCache` byte accounting.
- `scripts/chain_probe.py` on an MLX model class + `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q`.

### Wave 4 — API Contracts, State Machines, DB Validation & Dead-Code Cleanup (RC-5, RC-6)

- [ ] `[P1]` `src/heylook_llm/messages_api.py:478-483,603-614` & `src/heylook_llm/conversation_generate_api.py:744-757` — Catch `(ModelNotFound, InvalidGenerationRequest)` *before* `RuntimeError` so client model-routing errors return 400 instead of 500.
- [ ] `[P1]` `src/heylook_llm/conversation_generate_api.py:672-763` — Validate overrides, resolve blobs, load provider, and check `provider.check_capacity()` *before* committing `user_content` to SQLite (fixing 503-retry duplicate user rows).
- [ ] `[P1]` `src/heylook_llm/preset_api.py:1087-1187` — Make `_run_preset_sync` / `import_presets` atomic in one SQLite transaction, pre-validate base64/media before commit, unlink disk snapshots post-commit, and handle concurrently deleted update targets truthfully.
- [ ] `[P1]` `src/heylook_llm/providers/common/vlm_engine.py:446-494` — Remove silent `return 0` in `hash_image_payload` (log warning and return an uncacheable sentinel / bypass prefix cache on hash failure) and log failures in `model_key_dependencies`.
- [ ] `[P1]` `src/heylook_llm/providers/common/thinking_budget.py:341-348,411-463`, `src/heylook_llm/providers/common/template_info.py:218-237`, `src/heylook_llm/providers/common/b1_runner.py:1416-1431` — Lock out post-close thinking re-entry, check `thought\n` on Gemma 4 `<|channel>`, and require single-token markers (gracefully disable instead of `[-1]` truncation).
- [ ] `[P1]` `src/heylook_llm/messages_api.py:158-165,220-226` — Gate `if extracted and not self.stopped:` in `StreamingEventTranslator._emit_delta` and `.flush`.
- [ ] `[P1]` `src/heylook_llm/capabilities.py:137-190,322-326`, `src/heylook_llm/providers/mlx_provider.py:168-230,2091-2116,2315-2388`, `src/heylook_llm/samplers.py:288-340`, `src/heylook_llm/providers/common/layer_cd.py:72-79` — Exclude diffusion checkpoints from `thinking_budget`/`thinking_loop_guard` capabilities, eliminate duplicate `dropped` receipts, align `sampling` receipts for `thinking=False` & `resumes_thinking()`, and fix `layer_contrast` thinking-span detection on `muse_glimmer`/`inkling2` (`[P2]`).
- [ ] `[P2]` `src/heylook_llm/preset_api.py:1660-1748` — Guard `load_preset_snapshot` for MLX-only + `KeyError -> 409`, and wire `check_capacity()` + `abort_event` into both snapshot routes.
- [ ] `[P2]` `src/heylook_llm/db.py:180-373,965-1138` — Validate `audio`/`video.frames` `media_type` and `media_id` strings in `normalize_blocks`; normalize/dedupe `applied_preset_ids` consistently across `create_conversation` and `update_conversation`.
- [ ] `[P2]` Prune Wave 1 dead shims & stale descriptions (`src/heylook_llm/providers/common/b1_runner.py:69-160,1579-1580`, `src/heylook_llm/providers/common/vlm_engine.py:134-214,1039-1042`, `src/heylook_llm/providers/mlx_provider.py:1580-1591,1923-1934`, `src/heylook_llm/config.py:646-649,849-850,1698-1700,1847-1848`), and record client disconnects in `_stream_messages` (`src/heylook_llm/messages_api.py:1081-1154`) as `success=False` / cancelled instead of `0.0 tok/s` success.

**Wave 4 Verification Gate:**
- Contract/unit tests for STT/TTS 400 mapping on all 3 generation routes, 503-retry non-duplication on `conversation_generate_api`, atomic preset sync rollback, `hash_image_payload` failure non-collision, `GracefulThinkingBudgetCriteria` re-entry / Gemma 4 `<|channel>` / multi-token markers, `stop_sequences` + `tools` ordering, diffusion capability gating, and `db.normalize_blocks` / `applied_preset_ids` edge cases.
- `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q`.

### Wave 5 — Clean-PyPI Overlay Hardening & Surface-Contract Pinning (RC-7)

- [ ] `[P1]` `src/heylook_llm/mlx_overlay.py:215-278,479-549,630-663` & `src/heylook_llm/providers/mlx_describe.py:48-86` — Restrict `_installed_venv_*_version()` to `.venv` site-packages so `superseded_by_pypi` cannot be defeated by `sys.path`; detect/strip or warn loudly on `PYTHONPATH` shadows when `HEYLOOK_OVERLAYS=0` or `~/.heylook/overlays` is empty (`[P2]`).
- [ ] `[P1]` `tests/contract/test_mlxvlm_surface.py:46-48,567-591` & `tests/unit/test_mlx_decoupling_boundary.py:23-77` — Pin all 33 `mlx_vlm_adapter.py` resolvers, all allowlisted direct private `mlx_vlm` imports across the 6 runtime modules (`gemma4_runtime`, `qwen3_5_runtime`, `qwen4_moe_kernels`, `dflash_runtime`, `cartridge`, `anatomy_capture`), and all 9 `mlx_vlm.speculative.mtp` helpers; extend decoupling boundary test to `apps/steering-lab/src/`.
- [ ] `[P2]` `src/heylook_llm/audio_worker.py:1234-1239` & `src/heylook_llm/api.py:28` — Surface explicit overlay override failures in `audio_worker.py` (warning/error instead of `DEBUG`), and document/defer `mlx.core` import order if invoked directly via `uvicorn heylook_llm.api:app`.

**Wave 5 Verification Gate:**
- `HEYLOOK_OVERLAYS=0 .venv/bin/pytest tests/unit/ tests/contract/ -q` (Metal active, 0 skips) + `.venv/bin/python scripts/syntax_check.py` + `tests/unit/test_docs_hygiene.py`.

## Exit Rule

When Waves 1–5 are complete (with any consciously deferred items moved to [../BACKLOG.md](../BACKLOG.md)), delete this file (`git rm docs/project/active/open-issues.md`) and remove its row from [../CURRENT.md](../CURRENT.md) in the closing commit.
