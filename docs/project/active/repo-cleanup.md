# Repo Cleanup & Complexity Reduction

- **Status:** Active (Waves 1–5 documented; Wave 1 next)
- **Started:** 2026-12-15
- **Baseline:** `v2.0.444` (`1f1f69a2`)

## Goal & Done Criteria

Reduce complexity and footguns across backend, providers, frontend, standalone apps, scripts, tests, and docs so extending and upgrading `heylookitsanllm` stays easy for one operator.

Done means:
- All confirmed security, correctness, and lifecycle bugs in Wave 1 are fixed with regression checks.
- Verified dead code, orphan assets, local clutter, and obsolete/contradicted docs in Wave 2 are removed or repaired.
- High-leverage duplication seams in Wave 3 are collapsed so bug classes cannot drift back.
- Owner calls in Wave 4 are resolved and executed.
- Test harness isolation leaks and monolith friction in Wave 5 are cleaned up, and `tests/unit/` + `tests/contract/` + `tests/e2e/` pass cleanly.

## Owned Scope & Coordination

- **Primary scope:** `src/heylook_llm/`, `scripts/`, `apps/`, `docs/`, `.claude/`, `tests/`, root configs (`pytest.ini`, `pyproject.toml`, `setup.sh`).
- **Frontend coordination (`[coord: frontend-refactor]`):** A parallel session is refactoring `frontend/`. Every `frontend/` item below is tagged `[coord: frontend-refactor]`. Check `git status -sb` and any `docs/project/active/frontend-*.md` before editing `frontend/` so we never collide.

## Open Decisions (Needed Before Wave 4)

1. **`apps/steering-lab` Anatomy half:** Retire its duplicate `/anatomy` UI/API (`apps/steering-lab/src/steering_lab/anatomy.py` + `ui/anatomy.*`, keeping the unique Mixer/SpanBank/ChainLens half), point `scripts/probe_qwen4_moe_anatomy.py` at `heylook_llm.applets.anatomy_{api,capture}`, and move default capture storage from `apps/steering-lab/data/anatomy/` to `data/anatomy/`?
2. **`scripts/benchmark.py`:** Retire in favor of `scripts/perf_ab.py` + `scripts/perf_dashboard.py` (which also lets us drop `rich` from dev deps), or repair its Messages arm + `--json` `NameError`?
3. **`apps/optloop-lib`:** Repair its 3 breaks (`heylook.toml` instead of `models.toml`, recursive `rglob("run_*.json")`, modern `mlx_vlm` + `torch`), or archive it?

---

## Wave 1 — Surgical Bug & Security Fixes

### 1A. Security & Boundary Bypasses
- [ ] **`POST /v1/admin/models` bypasses `FILE_ONLY_FIELDS`** (`src/heylook_llm/admin_api.py:256-278`, `model_service.py:257-294`): validate via `ModelCreateRequest` or `allow_file_only=False` to reject `server_binary`/`extra_args`/`chat_template_path`/`rpc`/`pipeline_peers` with HTTP 422; add contract test in `tests/contract/test_admin.py`.
- [ ] **Pipeline worker path-traversal bypass** (`scripts/mlx_pipeline_worker.py:285-286`, `src/heylook_llm/providers/common/mlx_pipeline.py:514-540`): replace `str(target_dir).startswith(str(models_root))` with `target_dir.is_relative_to(models_root)` (and reject `target_dir == models_root`); cap 8-byte recv lengths and validate resolved symlinks on file receive.
- [ ] **Anatomy `innerHTML` XSS sinks** `[coord: frontend-refactor]` (`frontend/applets/anatomy/index.js:241-289, 882-969, 1567-1601`): escape all capture JSON fields via `escapeHtml()` before `innerHTML`/`<title>` interpolation.
- [ ] **`HostCheckMiddleware._reported` unbounded set & log injection** (`src/heylook_llm/host_check.py:91-103`): cap `_reported` size (e.g., 256) and strip CR/LF/control chars before logging.

### 1B. Backend Core, API, Store & Audio/CoreAI
- [ ] **Streaming `translate_stream` clobbers `stop_reason`** (`src/heylook_llm/messages_api.py:990-992`): guard `if chunk_finish and not translator.stopped and translator.stop_reason != "tool_use":` (or resolve precedence once in `finalize()`).
- [ ] **`ModelRouter` lock-holding teardown, unsafe `clear_cache`, & `unload_model` leak** (`src/heylook_llm/router.py:434-446, 683-698, 851-882`): release `cache_lock` before calling `_teardown_provider` in `_evict_foreign_providers` and `clear_cache`; check `_is_generating()` + run GC/Metal cleanup in `clear_cache`; delegate `unload_model` to `_teardown_provider` and pop `_last_used_ts`.
- [ ] **Non-refcounted `RequestRegistry` streaming cancel 404 window & early-disconnect leak** (`src/heylook_llm/messages_api.py:575-579, 652-673`, `request_registry.py:112-135`, `audio_api.py:584-702`): refcount `(request_id, abort_event)` or transfer ownership cleanly to streaming generator; remove redundant inner `with track_request` at `messages_api.py:673`.
- [ ] **Python 3.12/3.13 import crashes masked by Python 3.14 PEP 649** (`src/heylook_llm/db.py:352-616`, `providers/mlx_provider.py:2524-2692`): add `from __future__ import annotations` and import `Any` in `mlx_provider.py`.
- [ ] **`tool_calling` duplicate `system` message with `system_media`** (`src/heylook_llm/tool_calling.py:220-226`): append instruction text block when `copied[0]["content"]` is a multimodal list instead of inserting a second `role="system"` message.
- [ ] **`continue` mode wipes message media blocks & triggers blob GC** (`src/heylook_llm/conversation_generate_api.py:1027-1035`): preserve existing non-text `content_blocks` when appending continuation text.
- [ ] **`GGUFModelConfig` missing `unload_after_idle_seconds` & unbounded sampler defaults** (`src/heylook_llm/config.py:457-520, 833-1646`): add `unload_after_idle_seconds` to `GGUFModelConfig` and derive sampler field bounds from `ChatRequest.model_fields`.
- [ ] **`ImageBlock`/`AudioBlock`/`ToolResultBlock` silent drops & `data:None`** (`src/heylook_llm/schema/content_blocks.py:99-151`, `schema/converters.py:55-60, 138-151`): reject blank `data`/`url`, require valid `image/*` `media_type` on base64 `ImageBlock`, and surface/handle `ToolResultBlock` `ImageBlock`s & `is_error`.
- [ ] **`capabilities.py` & `mlx_describe.py` ignore `chat_template_source`** (`src/heylook_llm/capabilities.py:111-177`, `providers/mlx_describe.py:422-429`): thread `chat_template_source` into `template_supports_{thinking,thinking_budget,tools}` and `_template_stamp`.
- [ ] **`DELETE /v1/admin/models/{id}` unloads before checking existence/read-only** (`src/heylook_llm/admin_api.py:808-827`): validate read-only mode & config existence before unloading.
- [ ] **`preset_api.py` snapshot endpoints key by raw `preset_id` instead of canonical `preset["id"]`** (`src/heylook_llm/preset_api.py:1132-1255`): use canonical `preset["id"]` after lookup.
- [ ] **`service_manager.py` macOS status checks `stderr` instead of `stdout`** (`src/heylook_llm/service_manager.py:372-383`): check `'"PID"' in result.stdout`.
- [ ] **`cli.py` & `preset_sync.py` metadata drops / false orphan prune** (`src/heylook_llm/cli.py:799-806, 1365-1375`, `preset_sync.py:403-450, 872-889`): preserve `prompt_mode`/`composition` in CLI updates, propagate all 4 fields in `_load_manifest_entries`, and honor `external_key` in `find_orphan_presets`.
- [ ] **Audio/CoreAI worker & router hardening** (`src/heylook_llm/audio_worker.py:316, 866`, `audio_router.py:156-189, 432-646`, `coreai_router.py:300-327, 541, 742-780`, `audio_api.py:1040-1187`): preserve `seed` on ICL cache miss, bound `_early_cancels`, clean up `mkdtemp` on `Popen` failure, guard `json.loads` -> `AudioWorkerError(502/503)`, lock/drain in `CoreAIRouter.unload_model`, sync `VoiceRegistry` in `finally` & unlink orphaned WAV on DB error, use `{model:path}` on `/voices/{model}/{name}`.
- [ ] **`loom_api.py` hardening (`v2.0.444`)** (`src/heylook_llm/applets/loom_api.py:77-236, 316`, `api.py:196-239, 379-380`, `storage_api.py:272-316`): set `include_in_schema=False` on `loom_router` (or declare `"Loom"`/`"Frontend"` in `openapi_tags` and drop unused `"Auth"`), percent-escape SQLite URI + add `busy_timeout`, narrow `OperationalError` to `"no such table"`, bound `title` length, update stale "read-only workbenches" comment, include `loom.db` in `format_storage_startup_summary`.
- [ ] **Secondary backend hardening:**
  - `schema/messages.py:360-402`: add retired-field guard to `CacheWarmRequest`.
  - `chat_template_files.py:375`: use `tempfile.mkstemp` instead of `.tmp.<pid>`.
  - `model_ops_api.py:278, 326`: route MLX `warm` / `warm_vision` through `run_on_pinned_worker`.
  - `embedding_models.py:156`: support Multi-Function `functions[*].inputSchema` in `_ane_vision_token_buckets`.
  - `applets/anatomy_api.py:168, 302, 588`: lock residency check before `generation_active()`, fix `include_tokens=False` ETag shortcut, avoid deep-copying `tokens` before discarding.
  - `ram_fit.py:222, 367-420` & `model_importer.py:386`: use `_shard_set_members(primary)` and guard `.stat()` with `OSError`.
  - `telemetry_api.py:32-65`: validate `isinstance(level, str)` (422) and recursively bound nested containers.
  - `conversation_generate_api.py:909, 1170` & `audio_api.py:533`: map `ValidationError` -> 400 in `preview_prompt`; track fire-and-forget tasks in a strong reference set.
  - `monitoring_api.py:52, 251`, `conversation_api.py:60, 98, 268`, `db.py:279, 309`, `streaming_utils.py:323`: fix `_metrics_collector` router pinning & sync `clear_cache` mutable default; fix `conversation_api` mutable default, `role` validation, and 404 on `DELETE ?after=`; write sanitized `media_type` in `_externalize_media` & handle `video` `frames[]`; use `asyncio.get_running_loop()`.

### 1C. Providers, Distributed Pipeline & Cartridges
- [ ] **`mlx_pipeline.py` 3 high-severity bugs** (`src/heylook_llm/providers/common/mlx_pipeline.py:991, 2058-2068, 2152-2155`):
  - Replace undefined `parse_pipeline_peers(peers)` with `parse_peer_list(peers)` (also un-mock `probe_worker_ceilings` in `test_ram_fit.py`).
  - Bind `lookup_exact_cache` instead of non-existent `get_exact_cache` in `install_rank0_apc_sync` (and update `test_mlx_pipeline.py`).
  - Dispatch `install_rank0_step_coordinator` per-instance (avoiding permanent `lm_cls.__call__` closure weight leak and second-load deadlock).
  - Also reset via `lm.make_cache()` in `_sync_worker_cache_offset` (`:1936-1949`) and clean up `/tmp/mlx_ring_rank*.json` (`:213`).
- [ ] **`build_cartridge` missing `force=` & `distill_cartridge` `lm.eval()`** (`src/heylook_llm/providers/common/cartridge.py:1056-1161, 1249-1252`): pass `force=should_force_install(tinfo, AUTO)` to `install_chat_template` and wrap `distill_cartridge` in `try ... finally: lm.eval()`.
- [ ] **Mid-stream `llama-server` timeout/disconnect escapes `GenerationFailed`** (`src/heylook_llm/providers/llama_server_provider.py:2265-2295, 2397`): translate `(TimeoutError, OSError, http.client.HTTPException, URLError)` inside the streaming loop into `GenerationFailed`.
- [ ] **Post-timeout dead GGUF embedding provider stays cached -> `TypeError`** (`src/heylook_llm/providers/gguf_embeddings.py:36-50`): guard `_base_url is None` and evict dead provider from `router.providers` (or detect unloaded GGUF in `router.get_provider`).
- [ ] **Unsupported DFlash drafter + stateless penalty bypasses `b1_runner` check** (`src/heylook_llm/providers/common/vlm_engine.py:1196-1244`, `b1_runner.py:595-609`): evaluate `drafting_blocker_info(..., b1_dflash_penalties=True)` consistently before `can_use_b1_runner`.
- [ ] **MLX provider lifecycle & cache fixes** (`src/heylook_llm/providers/mlx_provider.py:2362, 2569-2691, 2732-2747, 2855-2858`, `prefix_cache.py:2179`, `vlm_engine.py:869, 1310`, `base.py:430-433`):
  - `clear_cache()`: re-install pipeline APC sync + `CMD_RESET_CACHE`, clear `_prefix_snapshot_report`.
  - `unload()`: set `self.model = None` / `self.processor = None` instead of `del`.
  - Replace zero-arg `mx.eval()` with `mx.synchronize()`.
  - Route `warm_and_export_prefix_snapshot` through `vlm_prepare_inputs` + `get_input_embeddings` + `semantic_hash`.
  - Teach `detach_for_cache` to descend into `getattr(item, "state", None)` on live cache instances.
  - Include `pixel_values_videos` in `vlm_engine.py:1310` `has_media`; store `_heylook_evictions_seen` on `apc_manager` instead of module dict keyed by `id()`.
  - Move `with resolved_items(...)` in `BaseProvider.embed` *outside* `self._gen_gate`.
- [ ] **GGUF spawn & describe hardening** (`src/heylook_llm/providers/llama_server_provider.py:94-112, 730-826, 1523-1627`, `gguf_describe.py:153, 345, 400`): safe `_parse_int` on `extra_args`; close `_log_handle` / clear `_proc` & `_ACTIVE_PROCS` on failed spawn; `SIGKILL` escalation in `_kill_orphans`; `.expanduser()` on `model_path` in `gguf_describe._speculative`.
- [ ] **Seeded speculative sampling `RequestRNG` & sparse nucleus** (`gemma4_runtime.py:2047-2078`, `mlx_vlm_patches.py:986-1040`): resolved cleanly via Wave 3's shared verify/draft helper (or patched directly in Wave 1 if Wave 3 is deferred).

### 1D. Frontend `[coord: frontend-refactor]`
- [ ] **Chat Think depth cycling broken** (`frontend/applets/chat/index.js:492, 1096`): read `thinking?.depth?.values` instead of non-existent `thinking?.depths`.
- [ ] **Invisible loaded-model dot in Switcher** (`frontend/css/shell.css:431`): replace undefined `var(--ok)` with a defined token from `tokens.css`.
- [ ] **Nested `<dialog>` Escape & Switcher `Enter` trap** (`frontend/core/drawer.js:92-97, 155`, `frontend/core/switcher.js:325-330`): don't close Settings Drawer on Escape while a child `<dialog open>` is open; use `document.activeElement?.blur?.()`; don't hijack `Enter` on Switcher footer buttons/links.
- [ ] **`v2.0.444` regressions:**
  - `frontend/applets/loom/canvas.js:167-261`: fix ghost `activePointers` on uncaptured `.loom-cnode` drag (capture or window `pointerup`/`lostpointercapture`).
  - `frontend/js/preset-bar.js:562-612, 784, 829`: don't wipe active preset stack with `writeStackIds([saved.id])` on partial-role saves; disable `createBtn` while saving; randomize `preset-picker-title` ID.
  - `frontend/applets/loom/index.js:1789, 2114-2240, 2482-2526`: prevent stacking `beforetoggle` listeners on detached buttons; guard `startFork` against double-launch; add revision/sequence guards to `saveCurrentWeave` & `openSavedWeave`.
  - `frontend/applets/chat/thread.js:711-777`: check `e.touches.length === 0` in `onTouchEnd` and reset `scrollTouchActive` on conversation switch/suspend.
- [ ] **Loom, Audio, Chat & Stream edge cases:**
  - `frontend/applets/loom/substrates.js:350-356`: honor `thinking_budget_tokens === 0` uncap sentinel (and validate `seed >= 0` / `reasoning_effort`).
  - `frontend/applets/audio/index.js:463-464, 627-870`: keep `sttRecBtn.disabled` true when `!micSupported()`, refcount TTS/STT `setBusy`, clear stale `maxLength`, guard `rec.stop()` with `try/catch` + `ctx.active`.
  - `frontend/applets/chat/index.js:1783-1795`: clear `s.systemMedia = []` in `refreshAfterResume` when open conversation was deleted.
  - `frontend/applets/chat/attachments.js:217-230, 376-400`: skip `/image-plan` when `sized.length === 0`; guard `applyImageBudget` against overlapping runs.
  - `frontend/js/audio-client.js:681-745` & `embed-kit.js:74-83`: `reader.cancel()` in `finally`; honor `AbortSignal` in retry `sleep()`.
  - `frontend/applets/presets/index.js:1474-1533, 2276-2320` & `anatomy/index.js:1650-1689`: prevent `armedConfirm` clobbering dynamic bulk label, disable save/rename during await, add sequence guard to `loadPrimaryAndCompare`.

### 1E. Scripts & Hooks
- [ ] **`scripts/hooks/config_toml_posttool.py:42`**: validate override-only `heylook.toml` with `AppConfig(**{"models": [], **data})` and validate `[settings]` via `SettingsSchema`.
- [ ] **`scripts/perf_ab.py:277, 314`**: replace `LlamaServerModelConfig` with `GGUFModelConfig`.
- [ ] **`scripts/gguf_probe.py:167, 225-227`**: omit `"seed"` when `args.seed < 0` so documented `--seed -1` works.
- [ ] **Consolidate `pytest.ini` vs `pyproject.toml [tool.pytest.ini_options]`** (`pytest.ini:1-27`, `pyproject.toml:120-130`): keep one authoritative pytest config with `contract` marker registered and `filterwarnings` active.

**Wave 1 Verification Gate:** `uv run pytest tests/unit/ tests/contract/ -q`, `scripts/syntax_check.py`, `scripts/vendor_frontend.py --verify`, plus `node --test tests/e2e/*.test.mjs` & `cd tests/e2e && node run.mjs` for any 1D frontend edits.

---

## Wave 2 — Pure Dead-Code, Orphan-Asset & Stale-Doc Deletion

### 2A. Backend Dead Code (~550+ LOC)
- [ ] Delete dead logging/metrics in `src/heylook_llm/utils.py:31-37, 328-655` (~330 LOC: `RealTimeLogger`, `RequestMetrics`, `rt_logger`, `sanitize_request_for_debug`, `log_request_*`, `log_response_summary`).
- [ ] Delete unreachable Linux systemd code in `src/heylook_llm/service_manager.py` (~170 LOC), `--system-wide` in `server.py:152`, and unused locals `plist_path`/`status_lines`.
- [ ] Delete dead `_alternative_vlm_load` stub in `src/heylook_llm/providers/mlx_provider.py:1963-1993` (re-raise real Strategy 3b exception).
- [ ] Delete verified zero-caller symbols: `ModelService.get_field_reload_info` (`model_service.py:541-560`), `ModelImporter._has_vision_files` + `self.models` (`model_importer.py:23, 50, 698`), `live_calls` & `_any_model_config` (`router.py:766, 792`), `_STEERING_SUBCOMMANDS` (`app_launcher.py:50`), duplicate `StopReason` (`memory.py:54`), `MTP_QMV_MAX_T` (`mlx_vlm_patches.py:57`), `PipelineAssignment.num_local_layers` (`mlx_pipeline.py:107`), `_TrainableArraysCache.update_recurrent` (`cartridge.py:507`), dead `trailing_text_hidden` branch (`audio_runtime.py:2335`), unused `mx_file` param (`mlx_overlay.py:726`), and ~20 unused imports across `src/` & `scripts/`.
- [ ] Prune superseded test-only production helpers (and update their single unit test): `snapshot_rotating_fallbacks` (`prefix_cache.py:704`), `drafting_blocker_code` (`vlm_engine.py:1064`), `video_windows.plan` (`video_windows.py:80`), `recommend_split_ratios` (`ram_fit.py:697`), `seconds_since_worker_step` (`streaming_utils.py:82`), `unique_markdown_filenames` / `parse_presets_zip` (`preset_io.py:312, 853`).
- [ ] Evaluate retiring `src/heylook_llm/providers/common/lm_detokenizer.py` (358 LOC) against `mlx-vlm 0.8.4` (`BPEStreamingDetokenizer` + `_ServerTokenStreamer`, adapting `_seeding_subclass` in `generation_core.py`).

### 2B. Frontend Dead Code & CSS `[coord: frontend-refactor]`
- [ ] Delete unused tokens `--data-chip-{ink,low,mid,hi}` (`frontend/css/tokens.css:34-37`), orphaned `.preset-stack` (`app.css:183-187`), invalid `flex-wrap: balance;` (`loom.css:348`), duplicate heading `text-wrap: balance` (`chat.css:216`).
- [ ] Remove unused `{ api }` import (`embeddings/index.js:4`), dead `clearReticles` (`loom/weave.js:266-274`), dead `control.resetControl` hook (`settings-panel.js:246, 299`), unused `adminRow` param (`engine.js:356`), unused `api.createMessage` (`api.js:134`), and untracked `frontend/package-lock.json`.

### 2C. Scripts, Tests & Local Clutter
- [ ] Retire root `setup.sh` (superseded by `scripts/setup.py`), `tests/img/oldman_in_diner_1920s.png` (526 KB), `tests/fixtures/__init__.py`, `tests/e2e/bun.lock`, dead `PATCH_GDN_PACKED` fork test (`tests/unit/test_mlx_pipeline.py:264-309`), 4 unused fixtures in `tests/conftest.py:123-198`, and dead `isStreaming` / `clearData` in `tests/e2e/`.
- [ ] Remove untracked local clutter (not git-staged): `dataconversations.db`, `models.toml.bak`, `start.sh`, `data/conversations_debug.db`, `tests/eval/results.jsonl`, `scripts/.claude/.cc-writes/`, `tests/**/.claude/.cc-writes/` (confirm with owner before touching `apps/archive/` 121 MB).

### 2D. Stale, Contradicted & Superseded Docs / Rules
- [ ] Delete obsolete docs: `docs/prompts/optimizer_and_improvement_loops/` (2 files), `docs/frontend_v3.md`, and 5 superseded July–Sept `docs/architecture/{config,conversation_store,mlx_provider,ecosystem_strategy,mlx_runtime_design}.md` (updating `docs/architecture/README.md` & `docs/README.md`).
- [ ] Split `docs/frontend_v3_spec.md` §4 into standalone `docs/api_contract.md` (adding missing `/v1/admin/reload`, `/v1/telemetry/events`, `/v1/ui/applets`, `/api/applets/{anatomy,loom}/*`, `loom_weaves`, `/` namespace split, removing false "503 analytics extra") and retire the obsolete v3 proposal sections.
- [ ] Fix factual contradictions:
  - `README.md`: remove non-existent `POST /v1/messages/count_tokens` (L81), retired Notebook (L27, L106), and unpinned `xcodebuild -downloadComponent MetalToolchain` (L70).
  - `PRODUCT.md:41`: mark Loom opt-in persistence shipped (`v2.0.444`).
  - `docs/wiki/performance_optimizations.md:140`: fix spec-decode default **ON** (contradicts `llama_server_build_and_spawn.md` & `gguf.md`).
  - `docs/api_integration.md:1033, 1279` & `docs/sampling_and_steering_recipes.md:123`: update `<model_dir>/voices/` -> `data/voices/`, `/` namespace split, and applet routes.
  - `.claude/rules/{api-and-store,engine-contract,frontend,gguf}.md` & `.claude/skills/dev-server/SKILL.md`: remove retired `notebooks`/`settings` table claims, deleted `chat.js`/`reconcileSettings`/`bindDocumentParams`, pre-v4 preset drawer wording, `plan_registry_sidecars.md`, and `models.toml`.
  - `docs/wiki/architecture_overview.md:197`, `docs/wiki/backend_core.md`, `docs/wiki/frontend_core.md`, `docs/wiki/frontend/*.md`: remove remaining v3 page/facade/Notebook leftovers and add missing Storage/Loom/Audio/Anatomy references.
- [ ] Prune `docs/project/BACKLOG.md` (93 `[x]` items + 15+ already-shipped items) and `docs/project/TODO.md` (completed Tracks 2/3 & shipped battery cuts); inspect/clean orphaned `## [Unreleased]` block at `CHANGELOG.md:16021`.

> **Do NOT Remove (Verified Active Carries):** `torch>=2.13.0` (`transformers 5.27.1` eager import via `mlx_vlm`), `ProcessorMixin` shim (`mlx_provider.py:71-102`), `EmbeddingGemma2Processor` shim (`mlx_embeddings.py:21-60`), active `mlx_vlm_patches.py` carries (`PATCH_2356`, `PATCH_RESTORE_BATCH`, `PATCH_STORE_CHECKPOINT`, `PATCH_QWEN4_MOE_MTP`), `apps/batch-labeler`, and `apps/steering-lab`'s Mixer/SpanBank/ChainLens half.

**Wave 2 Verification Gate:** `uv run pytest tests/unit/ tests/contract/ -q` (incl. `test_docs_hygiene.py`, `test_rule_paths.py`, `test_status_doc_size.py`), `scripts/syntax_check.py`, `scripts/vendor_frontend.py --verify`.

---

## Wave 3 — High-Leverage Deduplication

- [ ] **Consolidate speculative verify `_walk()` (~645 LOC triplicated) & draft sampling (4×)** across `speculative_session.py`, `dflash_runtime.py`, `mlx_vlm_patches.py`, and `gemma4_runtime.py` into one shared module (permanently fixes `RequestRNG` & `_heylook_sparse_spec_probs_checked` drift).
- [ ] **Hoist shared request prep out of `vlm_engine.py` vs `b1_runner.py`** (media detection, vision-feature cache prep, `drafting_blocker_info`, `end_thinking` tracking).
- [ ] **Deduplicate backend boilerplate:**
  - Shared subprocess supervision helper for `audio_router.py` & `coreai_router.py` (~120 LOC).
  - Parameterize `mlx_overlay.py` paired MLX/Python overlay helpers (~250 LOC).
  - Single `get_audio_router` / `get_coreai_router` helper across `audio_api`, `embeddings_api`, `model_ops_api`.
  - Unify `audio_runtime.py` streaming decode loop & LRU cache; unify `RequestEvent` logging across `messages_api` & `conversation_generate_api`; return typed `PresetDiff` from `preset_io.diff_preset`.
  - Fix "Derive, don't copy" violations: `router._identity` -> `model_registry.path_identity`, `monitoring_api.valid_ranges`, `ram_fit._SHARD_RE` -> `SPLIT_RE`, `host_check` headers -> `auth`, `model_importer` `"embedding_gemma2"`, `schema/audio` bounds, `template_info` -> `LlamaServerProvider` layering inversion.
- [ ] **Deduplicate frontend primitives** `[coord: frontend-refactor]`:
  - Extract `wireDialogLightDismiss(dialog)` into `frontend/js/utils.js` (replacing 7 copies).
  - Route `frontend/js/preset-assist.js` through `parseSseStream` (`js/streaming.js`).
  - Share `KIND_LABELS`/`presetKind` + preset form/knob/system-media builder across `preset-bar.js`, `prompt-section.js`, and `presets/index.js` (~220 LOC saved); align Loom `sanitizeLoomParams` with `js/settings.js`.

**Wave 3 Verification Gate:** Full `pytest tests/unit/ tests/contract/`, `scripts/chain_probe.py` on Gemma 4 & Qwen3.5/Qwen4 for speculative/cache refactors, `cd tests/e2e && node run.mjs` for frontend deduplication.

---

## Wave 4 — App & Script Decisions (Blocked on Open Decisions 1–3)

- [ ] **Execute Decision 1 (`apps/steering-lab` Anatomy half):** retire or share duplicate Anatomy UI/API, switch `scripts/probe_qwen4_moe_anatomy.py` to `heylook_llm.applets.anatomy_{api,capture}`, and relocate default capture dir if approved.
- [ ] **Execute Decision 2 (`scripts/benchmark.py`):** retire (and remove `rich` from dev deps) or repair Messages arm + `--json` `NameError` + model-kind filter.
- [ ] **Execute Decision 3 (`apps/optloop-lib`):** repair `heylook.toml` resolution, recursive `rglob("run_*.json")`, and modern `mlx_vlm` + `torch`, or archive.
- [ ] **Fix `apps/batch-labeler` bugs:** escape filenames/paths/models in Rich markup (`cli.py:192-478`) and remove `.heic`/`.heif` from `scanner.py:18-19` or add `pillow-heif`.
- [ ] **Fix minor script bugs:** `scripts/worker_node.py:91-95, 162-171` (`--rpc-cache-dir`), `scripts/build_tts_prosody_pack.py:536-543` (`overwrite=True` + duplicate branch), `scripts/ram_report.py:290` (`os.chdir` before arg parse), and update `scripts/README.md`.

---

## Wave 5 — Test Harness Hardening & Opportunistic Monolith Splits

- [ ] **Fix test isolation & harness bugs:**
  - Add autouse `mock_router.providers.clear()` reset + `HEYLOOK_LOOM_DB_PATH` & `HEYLOOK_ANATOMY_DIR` isolation in `tests/contract/conftest.py` and `test_storage_api.py`.
  - Fix `tests/e2e/package.json:8` (`"test:unit": "node --test *.test.mjs"`), `tests/e2e/run.mjs:213` (exclude audio from `chatModels`), `tests/e2e/run.mjs:2732-2785` (real viewport shrink + non-vacuous streaming check), and `tests/e2e/ios-sim.mjs:329-335` (`skip()` instead of silent pass).
  - Fix `tests/smoke/run.py` (non-200 check, stop-race skip, `--model audio=ID`, `quote(..., safe="")`), `tests/smoke/embeddings.py` (`import urllib.error`, dynamic dim), `tests/eval/run.py` (non-zero exit on missing `--models`), and `tests/eval/lifecycle.py` (thinking-safe wait, `try/finally` conversation cleanup, quoted model IDs).
  - Fix `tests/unit/test_mlx_pipeline.py:98-108` env leak & `tests/unit/test_cache_clear.py:4` top-level `import mlx.core`.
- [ ] **Consolidate fragmented & misplaced tests:**
  - Move `TestOwnedGemma4Runtime` (1,186 LOC) out of `tests/contract/test_mlxvlm_surface.py` + stray Gemma 4 tests into `tests/unit/test_gemma4_runtime.py`.
  - Split `tests/unit/test_prefix_cache_and_b1_runner.py` (3,038 LOC) into `test_prefix_cache.py` + `test_b1_runner.py` (folding `test_qsa_prefix_cache.py`).
  - Fold 16 tiny/misfiled test files (including `tests/unit/mlx_perf/` dir & `tests/contract/test_admin_config_clear.py`).
  - Extract `tests/helpers/http.py` (5 copies), reuse `tests/helpers/sse.py` (5 hand-rolled parsers), and extract `tests/e2e/lib/fake-dom.mjs` (4 FakeDOMs).
- [ ] **Opportunistic monolith splits (apply only when next touching each file):**
  - Backend: `mlx_provider.py` -> `mlx_strategies.py` + `mlx_snapshots.py`; `llama_server_provider.py` -> `gguf_spawn.py`; `audio_runtime.py` -> split `bind_qwen3_tts_runtime` (1,040 LOC); `mlx_pipeline.py` -> `transport` vs `runtime`; `config.py` -> move admin/monitoring/fit DTOs to `schema/`; `db.py` -> `store/` package; `qwen3_5_runtime.py` -> extract `qwen4_runtime.py`; `gemma4_runtime.py` -> extract shared `mlx_qmv_kernels.py`.
  - Frontend `[coord: frontend-refactor]`: `loom/index.js`, `presets/index.js`, `anatomy/index.js`, `chat/index.js`, `loom.css` (via manifest `styles` array), `preset-io.js` -> `codec`/`diff`/`zip`.

## Exit Rule

When all waves are complete (or any remaining opportunistic splits are consciously deferred to `../BACKLOG.md`), remove this file (`git rm docs/project/active/repo-cleanup.md`) and its row from `../CURRENT.md` in the closing commit.
