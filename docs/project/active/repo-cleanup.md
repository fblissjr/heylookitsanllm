# Repo Cleanup & Complexity Reduction

- **Status:** Active (Wave 1 complete `v2.0.446`–`v2.0.451`; Wave 2A–2D-core complete `v2.0.452`–`v2.0.453`, `v2.0.457`; Wave 4 complete `v2.0.455`; `api_contract.md` split & plugin sync deferred behind `preset-schema-and-receipts`; Wave 3 & Wave 5 next)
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

---

## Wave 1 — Surgical Bug & Security Fixes

### 1A. Security & Boundary Bypasses
- [x] **`POST /v1/admin/models` bypasses `FILE_ONLY_FIELDS`** (`v2.0.446` — `ModelCreateRequest` in `config.py`, `admin_api.py`, contract test in `tests/contract/test_admin.py`).
- [x] **Pipeline worker path-traversal bypass** (`v2.0.446` — `scripts/mlx_pipeline_worker.py` `is_relative_to`, `mlx_pipeline.py` 64 MiB recv cap + resolved symlink guard, unit test in `test_wave1_backend_fixes.py`).
- [x] **Anatomy `innerHTML` XSS sinks** `[coord: frontend-refactor]` (`v2.0.451` — escaped capture JSON fields via `escapeHtml()` before `innerHTML`/`<title>` interpolation in `frontend/applets/anatomy/index.js`).
- [x] **`HostCheckMiddleware._reported` unbounded set & log injection** (`v2.0.446` — capped at 256 + `_sanitize_log_host` in `host_check.py`, unit test in `test_wave1_backend_fixes.py`).

### 1B. Backend Core, API, Store & Audio/CoreAI
- [x] **Streaming `translate_stream` clobbers `stop_reason`** (`v2.0.446` — guarded in `messages_api.py:991`, unit test in `test_messages_api.py`).
- [x] **`ModelRouter` lock-holding teardown, unsafe `clear_cache`, & `unload_model` leak** (`v2.0.446` — lock-free `_evict_foreign_providers`/`clear_cache`, busy check, `unload_model` via `_teardown_provider` + `_last_used_ts` cleanup, `memory.py` reasons).
- [x] **Non-refcounted `RequestRegistry` streaming cancel 404 window & early-disconnect leak** (`v2.0.446`, `v2.0.450` — refcounted `RequestRegistry` with `RLock` + eager `_TrackedAsyncStream(..., on_close=...)` in `request_registry.py`, `messages_api.py`, and `audio_api.py`, unit tests in `test_request_registry.py` & `test_wave1_part3_fixes.py`).
- [x] **Python 3.12/3.13 import crashes masked by Python 3.14 PEP 649** (`v2.0.446` — `from __future__ import annotations` in `db.py` & `mlx_provider.py`, imported `Any` in `mlx_provider.py`).
- [x] **`tool_calling` duplicate `system` message with `system_media`** (`v2.0.446` — appends text part to multimodal `system` list in `tool_calling.py`, unit test in `test_wave1_backend_fixes.py`).
- [x] **`continue` mode wipes message media blocks & triggers blob GC** (`v2.0.446` — preserves non-text `content_blocks` in `conversation_generate_api.py:_persist_result`, unit test in `test_wave1_backend_fixes.py`).
- [x] **`GGUFModelConfig` missing `unload_after_idle_seconds` & sampler default bounds** (`v2.0.446`, `v2.0.450` — added `unload_after_idle_seconds` and `ChatRequest`-matching sampler bounds to `MLXModelConfig`/`GGUFModelConfig` in `config.py`, unit tests in `test_wave1_backend_fixes.py` & `test_wave1_part3_fixes.py`).
- [x] **`ImageBlock`/`AudioBlock` validation & `ToolResultBlock` `ImageBlock`/`is_error`** (`v2.0.446`, `v2.0.450` — blank payload & base64 `ImageBlock` `media_type` rejected in `schema/content_blocks.py`; `AudioBlock` keeps advisory `media_type`; `ToolResultBlock` preserves `ImageBlock` + `is_error` in `schema/converters.py`, unit tests in `test_messages_api.py` & `test_wave1_part3_fixes.py`).
- [x] **`capabilities.py` & `mlx_describe.py` ignore `chat_template_source`** (`v2.0.447` — threaded `source` through `_template_stamp` and `template_supports_{thinking,thinking_budget,tools}`, unit test in `test_wave1_provider_fixes.py`).
- [x] **`DELETE /v1/admin/models/{id}` unloads before checking existence/read-only** (`v2.0.446` — `refuse_if_readonly` + `has_explicit_config` before unload in `admin_api.py`, contract test in `tests/contract/test_admin.py`).
- [x] **`preset_api.py` snapshot endpoints key by raw `preset_id` instead of canonical `preset["id"]`** (`v2.0.446` — canonical `preset["id"]` across create/load/delete in `preset_api.py`).
- [x] **`service_manager.py` macOS status checks `stderr` instead of `stdout`** (`v2.0.446` — checks `'"PID"' in result.stdout`, unit test in `test_wave1_backend_fixes.py`).
- [x] **`cli.py` & `preset_sync.py` metadata drops / false orphan prune** (`v2.0.450` — preserved `prompt_mode`/`composition`/`tags`/`external_key` in CLI `sync`/`cartridge`, propagated all 5 metadata fields in `_load_manifest_entries`, and honored `external_key` in `find_orphan_presets`, unit test in `test_wave1_part3_fixes.py`).
- [x] **Audio/CoreAI worker & router hardening** (`v2.0.450` — preserved `seed` on ICL cache-key miss, bounded `_early_cancels`, cleaned up `mkdtemp` on `Popen` failure, guarded `json.loads` -> `AudioWorkerError(502)`, locked/drained `CoreAIRouter.unload_model`, synced `VoiceRegistry` in `finally` & unlinked orphaned WAV on DB error, used `{model:path}` on `/voices/{model}/{name}`, unit tests in `test_wave1_part3_fixes.py`).
- [x] **`loom_api.py` hardening (`v2.0.444`)** (`v2.0.446` — `include_in_schema=False`, `"Frontend"` OpenAPI tag, URI-escaped `_connect_ro` + `busy_timeout`, narrow `"no such table"` handling, 256-char `title` cap, startup summary in `storage_api.py`, unit tests in `test_loom_api.py`).
- [x] **Secondary backend hardening (`v2.0.450`):**
  - `schema/messages.py`: shared retired/misspelled field guard wired onto `CacheWarmRequest`.
  - `chat_template_files.py`: `tempfile.mkstemp` atomic write.
  - `model_ops_api.py`: routed MLX `warm` / `warm_vision` through `run_on_pinned_worker`.
  - `embedding_models.py`: Multi-Function `functions[*].inputSchema` support in `_ane_vision_token_buckets`.
  - `applets/anatomy_api.py`: locked residency check before `generation_active()`, fixed `include_tokens=false` 304 ETag, removed `deepcopy` in `strip_run_tokens`.
  - `ram_fit.py` & `model_importer.py`: `_shard_set_members(primary)` + `OSError`-safe `.stat()`.
  - `telemetry_api.py`: string `level` validation (422) + recursive container/string bounds.
  - `conversation_generate_api.py` & `audio_api.py`: `ValidationError` -> 400 in `preview_prompt` (`v2.0.446`) + strong `_BG_TASKS` tracking (`v2.0.450`).
  - `monitoring_api.py`, `conversation_api.py`, `db.py`, `streaming_utils.py`: router-aware `_metrics_collector`, off-loop `clear_caches` without mutable default, `MessageCreate.role` validation & 404 on `DELETE ?after=`, sanitized `media_type` & `video` `frames[]` externalization/clone/wire-build, `asyncio.get_running_loop()`.

### 1C. Providers, Distributed Pipeline & Cartridges
- [x] **`mlx_pipeline.py` 3 high-severity bugs** (`v2.0.447` — `parse_peer_list` in `probe_worker_ceilings`, `lookup_exact_cache` binding in `install_rank0_apc_sync`, per-instance `install_rank0_step_coordinator`, full reset in `_sync_worker_cache_offset`, `atexit` temp ring cleanup, unit tests in `test_mlx_pipeline.py` & `test_wave1_provider_fixes.py`).
- [x] **`build_cartridge` missing `force=` & `distill_cartridge` `lm.eval()`** (`v2.0.447` — `should_force_install` + `try/finally: lm.eval()` in `cartridge.py`).
- [x] **Mid-stream `llama-server` timeout/disconnect escapes `GenerationFailed`** (`v2.0.447` — translated in `llama_server_provider.py`, unit test in `test_wave1_provider_fixes.py`).
- [x] **Post-timeout dead GGUF embedding provider stays cached -> `TypeError`** (`v2.0.447` — `_base_url` guard in `gguf_embeddings.py` + dead-provider eviction in `embeddings_api.py`, unit test in `test_wave1_provider_fixes.py`).
- [x] **Unsupported DFlash drafter + stateless penalty bypasses `b1_runner` check** (`v2.0.447` — `b1_dflash_penalties=True` check before `can_use_b1_runner` in `vlm_engine.py`).
- [x] **MLX provider lifecycle & cache fixes** (`v2.0.447` — `mx.synchronize()`, `clear_cache()` pipeline reset/rebind + `_prefix_snapshot_report` clear, `warm_and_export_prefix_snapshot` `get_input_embeddings` + `semantic_hash`, `detach_for_cache` descending into `.state`, `pixel_values_videos` `has_media`, `_heylook_evictions_seen` on `apc_manager`, `b1_runner` `in_thinking_fn` + video fallback parity, `BaseProvider.embed` `resolved_items` outside `_gen_gate`).
- [x] **GGUF spawn & describe hardening** (`v2.0.447` — `_parse_extra_int` in `llama_server_provider.py` & `gguf_describe.py`, `Popen` cleanup & `_ACTIVE_PROCS` discard on early exit, `SIGKILL` escalation in `_kill_orphans`, `.expanduser()` in `gguf_describe._speculative`).
- [ ] **Seeded speculative sampling `RequestRNG` & sparse nucleus** (`gemma4_runtime.py:2047-2078`, `mlx_vlm_patches.py:986-1040`): resolved cleanly via Wave 3's shared verify/draft helper (or patched directly in Wave 1 if Wave 3 is deferred).

### 1D. Frontend `[coord: frontend-refactor]`
- [x] **Chat Think depth cycling broken** (`v2.0.451` — `frontend/applets/chat/index.js`: reads `thinking?.depth?.values`).
- [x] **Invisible loaded-model dot in Switcher** (`v2.0.451` — `frontend/css/shell.css`: uses `var(--viz-4)`).
- [x] **Nested `<dialog>` Escape & Switcher `Enter` trap** (`v2.0.451` — `frontend/core/drawer.js` yields on child `<dialog open>` + optional `blur()`, `frontend/core/switcher.js` skips footer buttons/links).
- [x] **`v2.0.444` regressions (`v2.0.451`):**
  - `frontend/applets/loom/canvas.js`: window `pointerup`/`pointercancel` + `lostpointercapture` cleanup.
  - `frontend/js/preset-bar.js`: partial-role saves preserve active stack; `createBtn` disabled while saving; unique `preset-picker-title-<n>` ID.
  - `frontend/applets/loom/index.js`: deduplicated `beforetoggle` listener; `startingFork` double-launch guard; `weaveRev` & `openWeaveSeq` guards on `saveCurrentWeave`/`openSavedWeave`.
  - `frontend/applets/chat/thread.js`: `e.touches.length === 0` in `onTouchEnd` + `scrollTouchActive` reset on suspend/forced scroll.
- [x] **Loom, Audio, Chat & Stream edge cases (`v2.0.451`):**
  - `frontend/applets/loom/substrates.js`: honors `thinking_budget_tokens === 0` uncap sentinel + validates `seed`/`reasoning_effort`.
  - `frontend/applets/audio/index.js`: keeps `sttRecBtn.disabled = !micSupported()`, refcounts `busyCount` across TTS/STT `setBusy`, clears stale `maxlength`, wraps `rec.stop()` with `try/catch` + `ctx.active`.
  - `frontend/applets/chat/index.js`: clears `s.systemMedia = []` in `refreshAfterResume` on deleted conversation.
  - `frontend/applets/chat/attachments.js`: skips `/image-plan` when `sized.length === 0`; adds `imageBudgetSeq` guard to `applyImageBudget`.
  - `frontend/js/audio-client.js` & `embed-kit.js`: `reader.cancel()` in `finally`; abort-aware retry delay.
  - `frontend/applets/presets/index.js`, `utils.js`, & `anatomy/index.js`: `armedConfirm` captures current label on `arm()`, disables Save/Rename during await, and adds `loadSeq` guard to `loadPrimaryAndCompare`.

### 1E. Scripts & Hooks
- [x] **`scripts/hooks/config_toml_posttool.py:42`** (`v2.0.446` — validates override-only `heylook.toml` + `[settings]` via `SettingsSchema`, unit test in `test_wave1_backend_fixes.py`).
- [x] **`scripts/perf_ab.py:277, 314`** (`v2.0.446` — uses `GGUFModelConfig` with `LlamaServerModelConfig` fallback).
- [x] **`scripts/gguf_probe.py:167, 225-227`** (`v2.0.446` — omits `"seed"` when `< 0`).
- [x] **Consolidate `pytest.ini` vs `pyproject.toml [tool.pytest.ini_options]`** (`v2.0.446` — added `contract` marker to `pytest.ini`, removed dead shadowed block from `pyproject.toml`).

**Wave 1 Verification Gate:** `uv run pytest tests/unit/ tests/contract/ -q`, `scripts/syntax_check.py`, `scripts/vendor_frontend.py --verify`, plus `node --test tests/e2e/*.test.mjs` & `cd tests/e2e && node run.mjs` for any 1D frontend edits.

---

## Wave 2 — Pure Dead-Code, Orphan-Asset & Stale-Doc Deletion

### 2A. Backend Dead Code (~550+ LOC)
- [x] Delete dead logging/metrics in `src/heylook_llm/utils.py` (`v2.0.453` — removed `RealTimeLogger`, `RequestMetrics`, `rt_logger`, `sanitize_request_for_debug`, `log_request_*`, `log_response_summary`, `psutil`; kept `_format_bytes` used by `load_image`).
- [x] Delete unreachable Linux systemd code in `src/heylook_llm/service_manager.py`, `heylookllm.service.template`, `--system-wide` in `server.py`, and unused locals `plist_path`/`status_lines` (`v2.0.452`–`v2.0.453`).
- [x] Delete dead `_alternative_vlm_load` stub in `src/heylook_llm/providers/mlx_provider.py` (`v2.0.453` — re-raises real Strategy 3b `strict=False` exception).
- [x] Delete verified zero-caller symbols (`v2.0.453` — `ModelService.get_field_reload_info`, `ModelImporter._has_vision_files` + `self.models`, `router.py` always-empty `live_calls` [kept `_any_model_config`, active at `:790`/`:837`], `_STEERING_SUBCOMMANDS`, duplicate `StopReason`, `MTP_QMV_MAX_T`, `PipelineAssignment.num_local_layers`, `_TrainableArraysCache.update_recurrent`, dead `trailing_text_hidden` branch in `audio_runtime.py`, unused `mx_file` param in `mlx_overlay.py`, and unused imports).
- [x] Prune superseded test-only production helpers (`v2.0.453` — removed `snapshot_rotating_fallbacks`, `drafting_blocker_code`, `video_windows.plan`, `recommend_split_ratios`, `seconds_since_worker_step`, `unique_markdown_filenames` and updated their unit tests; kept `parse_presets_zip` which has 10 zip-bomb unit tests in `test_preset_io_cli.py`).
- [x] Evaluate retiring `src/heylook_llm/providers/common/lm_detokenizer.py` (`v2.0.453` — **kept**: `mlx-vlm 0.8.4`'s `tokenizer_utils.py` eagerly imports `mlx.core` and `transformers.AutoTokenizer`, which would break headless/non-Metal unit tests such as `test_continuation.py`).

### 2B. Frontend Dead Code & CSS `[coord: frontend-refactor]`
- [x] Delete unused tokens `--data-chip-{ink,low,mid,hi}` (`v2.0.451` — `frontend/css/tokens.css`, `tests/unit/test_css_token_contrast.py`), orphaned `.preset-stack` (`app.css`), invalid `flex-wrap: balance;` (`loom.css`), duplicate heading `text-wrap: balance` (`chat.css`).
- [x] Remove unused `{ api }` import (`v2.0.451` — `embeddings/index.js`), dead `clearReticles` (`loom/weave.js`), dead `control.resetControl` hook (`settings-panel.js`), unused `adminRow` param (`engine.js`), unused `api.createMessage` (`api.js`). (Untracked `frontend/package-lock.json` remains local clutter.)

### 2C. Scripts, Tests & Local Clutter
- [x] Retire root `setup.sh`, `tests/img/oldman_in_diner_1920s.png`, `tests/fixtures/__init__.py`, `tests/e2e/bun.lock`, dead `PATCH_GDN_PACKED` fork test (`tests/unit/test_mlx_pipeline.py`), 4 unused fixtures in `tests/conftest.py` (kept active `sample_multimodal_request`), and dead `isStreaming` / `clearData` in `tests/e2e/` (`v2.0.452`–`v2.0.453`).
- [x] Remove untracked local clutter (`v2.0.453` — deleted `apps/archive/` [121 MB, owner-approved], `dataconversations.db`, `models.toml.bak`, `start.sh`, `data/conversations_debug.db`, `tests/eval/results.jsonl`, `tests/fixtures/`, and all 5 `.cc-writes/` dirs under `scripts/` and `tests/`).

### 2D. Stale, Contradicted & Superseded Docs / Rules
- [x] Delete obsolete docs (`v2.0.457`): `docs/prompts/optimizer_and_improvement_loops/` (2 files), `docs/frontend_v3.md`, and 5 superseded July–Sept `docs/architecture/{config,conversation_store,mlx_provider,ecosystem_strategy,mlx_runtime_design}.md` (updated `docs/architecture/README.md`, `docs/README.md`, `sharp_edges.md`, `radix_thread_affinity.md`, `frontend_v3_user_guide.md`, and `.claude/rules/{frontend,mlx,registry-config}.md`).
- [ ] **[coord: preset-schema-and-receipts]** Split `docs/frontend_v3_spec.md` §4 into standalone `docs/api_contract.md` (adding missing `/v1/admin/reload`, `/v1/telemetry/events`, `/v1/ui/applets`, `/api/applets/{anatomy,loom}/*`, `loom_weaves`, `/` namespace split, removing false "503 analytics extra") + final sync of `docs/api_integration.md`, `docs/wiki/frontend/*.md`, and `fb-gemini-plugins/skills/heylook-provider` once `active/preset-schema-and-receipts.md` finishes Wave 2 (`performance.sampling`) & Wave 3.
- [x] Fix non-overlapping factual contradictions (`v2.0.457`):
  - `README.md`: removed non-existent `POST /v1/messages/count_tokens`, retired Notebook, and pinned `xcodebuild -downloadComponent MetalToolchain -buildVersion <xcode_build>`.
  - `PRODUCT.md`: marked Loom opt-in persistence (`data/loom.db`) shipped (`v2.0.444`) and updated preset kinds (`Add-on`, `Media`).
  - `docs/wiki/performance_optimizations.md`: fixed spec-decode default **ON** and updated streaming applet note.
  - `docs/sampling_and_steering_recipes.md`: updated `<model_dir>/voices/` -> `data/voices/` and `reconcileSettings` -> `settingsBag.reconcile(...)`.
  - `.claude/rules/{api-and-store,engine-contract,frontend,gguf,mlx,registry-config}.md` & `.claude/skills/dev-server/SKILL.md`: removed retired `notebooks`/`settings` table claims, deleted `chat.js`/`reconcileSettings`/`bindDocumentParams`, pre-v4 preset drawer wording, `plan_registry_sidecars.md`, and `models.toml`.
  - `docs/wiki/{architecture_overview,backend_core,frontend_core}.md`: updated to v4 shell/applets, `data/anatomy/`, `data/loom.db`, Perf Storage, `settingsBag`, and 4-row Recipe Card.
- [x] Prune `docs/project/BACKLOG.md` (93 `[x]` + 24 shipped `[ ]` removed -> 470 lines, 37 open), `docs/project/TODO.md` (27 `[x]` removed, 2 partial tightened -> 56 lines, 13 open), and renamed orphaned `## [Unreleased]` at `CHANGELOG.md:16115` to `## [1.20.x (pre-1.21.0)]` (`v2.0.457`).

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
  - [x] Extract `wireDialogLightDismiss(dialog)` into `frontend/js/utils.js` (`v2.0.451` — replaced copies in `hotkeys.js`, `preset-bar.js`, `presets/index.js`, `anatomy/index.js`, `embeddings/index.js`).
  - [ ] Route `frontend/js/preset-assist.js` through `parseSseStream` (`js/streaming.js`).
  - [ ] Share `PRESET_KIND_LABELS`/`derivePresetKind` (`v2.0.451` — done in `preset-io.js`) + remaining form/knob/system-media builder across `preset-bar.js`, `prompt-section.js`, and `presets/index.js`; align Loom `sanitizeLoomParams` with `js/settings.js`.

**Wave 3 Verification Gate:** Full `pytest tests/unit/ tests/contract/`, `scripts/chain_probe.py` on Gemma 4 & Qwen3.5/Qwen4 for speculative/cache refactors, `cd tests/e2e && node run.mjs` for frontend deduplication.

---

## Wave 4 — App & Script Decisions (Complete in `v2.0.452`–`v2.0.455`)

- [x] **Execute Decision 1 (`apps/steering-lab` Anatomy half):** retired `apps/steering-lab`'s duplicate `/anatomy` UI/API/CLI/tests, switched `scripts/probe_qwen4_moe_anatomy.py` to `heylook_llm.applets.anatomy_api`, and relocated default capture dir to `data/anatomy/` (`v2.0.455`, owner-approved).
- [x] **Execute Decision 2 (`scripts/benchmark.py`):** retired `scripts/benchmark.py` and dropped `rich` from root dev deps (`v2.0.455`, owner-approved).
- [x] **Execute Decision 3 (`apps/optloop-lib`):** retired `apps/optloop-lib/`, `docs/optloop_guide.md`, `docs/optimization_log.md`, and all references in `.gitignore`, `.claude/rules/scripts-and-apps.md`, `README.md`, `docs/README.md`, and `docs/project/BACKLOG.md` (`v2.0.452`–`v2.0.453`, owner-approved).
- [x] **Fix `apps/batch-labeler` bugs:** escaped dynamic filenames/paths/models/tasks in Rich markup (`cli.py`) and removed unsupported `.heic`/`.heif` from `scanner.py` with unit tests (`v2.0.455`).
- [x] **Fix minor script bugs:** forwarded `--rpc-cache-dir` via `LLAMA_CACHE` in `scripts/worker_node.py`, fixed `overwrite=args.overwrite` + duplicate status branch in `scripts/build_tts_prosody_pack.py`, fixed relative `--path`/`--config` before `os.chdir` in `scripts/ram_report.py`, and updated `scripts/README.md` (`v2.0.455`).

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
