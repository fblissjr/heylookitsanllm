# Persistent TODOs

Cross-session task backlog organized by priority.

*Last reviewed: 2026-12-09 (addendum & stale-item sweep at v2.0.365; prior full triage 2026-10-30 through v2.0.221 and 2026-09-25 through v2.0.154). Every section was classed done, obsolete, open or mixed with evidence (`internal/claude/todo_triage.md`); the done and obsolete ones moved verbatim to `internal/archive/todo_closed_2026-09-25.md`. Mixed sections stay whole: their checked-off items are history kept beside the open ones.*

Sections dated 2026-10-05 and earlier, and the P2/P3 lists, moved unchanged
to [BACKLOG.md](./BACKLOG.md) on 2026-12-11. A reference elsewhere to an item
"in TODO.md" may now be in either file; the two together are the backlog.

## From the 2026-12-11 review (v2.0.391 - v2.0.399)

- [ ] **Finish the v4 applet shell.** Two applets still mount a v3 page through `wrapLegacyPage` (`frontend/core/applet.js`): `audio`, `presets` (`frontend/applets/*/index.js`; `perf`, `models`, and `embeddings` were ported to native `createApplet` + scoped CSS in Pass 1). Port the remaining two to native `createApplet`, then rewrite `docs/wiki/frontend/shell-and-lifecycle.md` against `frontend/core/shell.js` and `applet.js`: apart from its unmount section it still maps the v3 `js/app.js` router and `createPage`. `git grep wrapLegacyPage -- frontend/applets` empty is the done check.

## From the 2026-12-09 Multimodal, Audio Prosody, CoreAI ANE & Steering Milestone (v2.0.346 - v2.0.364)

### Soon (Host, Release & ANE Window Horizon)

- [x] **Xcode `MetalToolchain` component for C++/Metal MLX overlay rebuilds (`v2.0.352` -> closed `v2.0.367`).** Installed `MetalToolchain` (`xcrun metal -v`) and verified `uv run scripts/build_mlx.py` + canonical MLX overlay startup cleanly.
- [ ] **Combined 4-arm live `tests/smoke/run.py` (`mlx-text`, `mlx-vision`, `gguf`, `audio`) + `tests/eval/run.py` sweep.** Run on an isolated `scripts/dev_server.sh` instance when cutting the next milestone (`--arm audio` and `node tests/e2e/run.mjs` ran individually during `v2.0.358`–`v2.0.363`).
- [x] **Multi-bucket CoreML ANE `EmbeddingGemma2TextANE.mlmodelc` (`> 512` tokens) for longer ANE video windows (closed `v2.0.372` + companion `heylookitsanllm-macos` `ac23aed`).** Added PEP 723 standalone exporter/compiler `scripts/build_ane_embeddings.py` producing a deduplicated Multi-Function CoreML MLProgram (`seq_128`, `seq_256`, `seq_512`, `seq_1024`, `seq_2048`, exact `|i - j| <= 512` local-window mask on `sliding_attention` layers for `T > 512`), wired Multi-Function `metadata.json` discovery in `embedding_models._ane_text_max_tokens` and `MLModelConfiguration.functionName` bucket routing in `heylookitsanllm-macos` (`ANETowerInspector` / `ANECoreMLRuntime`), rebuilt `heylook-coreai-worker`, and verified 100% ANE residency across all 5 buckets plus live multi-bucket text, audio, multi-image, and video-window parity (`internal/log/log_2026-12-09.md`; why Multi-Function replaced `ct.EnumeratedShapes` is recorded in `docs/architecture/sharp_edges.md`).

### Parked on Purpose (Trigger Conditions & Settled Design Constraints)

- [ ] **Step 2b -- `Qwen4 -> Qwen3-TTS` clause-onset prosody ridge probe (parked after `v2.0.353` / `v2.0.358`).** Decoupled from Step 2a's LLM-agnostic `prosody` / `prosody_end` wire controls on `POST /v1/audio/speech`. Revisit only if live `talking-head` sessions expose an expressive gap that explicit mood tags, intra-clause trajectories, and X-Ray sliders cannot bridge. Constraints if built: tap **non-thinking** clause-onset residuals rather than post-`</think>`, target the 8 post-prefix `prosody_axes` floats via a tiny linear/ridge probe so `TalkerPrefixCache` stays hot and wire values remain inspectable, and pre-dump Qwen4 activations offline rather than co-loading Qwen4 + TTS during probe fitting.
- [ ] **Step 3 Tier-2 -- Audio Conformer -> Qwen4 soft-token projector (parked after `v2.0.363`).** Skipped in favor of Tier-1: zero-Metal-contention CoreAI ANE STT running in parallel with Metal `POST /v1/cache/warm`, paired with stateless physical `acoustics` on `POST /v1/audio/transcriptions`. Feeding raw audio soft-tokens into Qwen4 on Metal would serialize STT behind Metal prefill, expand per-turn KV length, and risk ASR regressions on names and accents; revisit only if native omni-audio weights land upstream in `mlx-vlm`.
- [ ] **Standalone `heylookitsanllm-macos` HTTP server & SwiftUI parity beyond `v2.0.251` (parked while Python `heylookllm` is primary host).** `heylook-coreai-worker` is in lockstep with `v2.0.364` for ANE STT, ANE `EmbeddingGemma 2`, and `video_windows.stride`, whereas the standalone Swift HTTP server/UI in `heylookitsanllm-macos` does not yet mirror `/v1/audio/speech` `Qwen3-TTS` prosody/voices, standalone Swift `acoustics`, or `/v1/cache/warm` + video blocks; only needed if serving directly from the standalone Swift app.

## From the 2026-12-05 Qwen4 bring-up (v2.0.300)

- **Qwen4 drafting after `bind_qwen4_hc_verify` (v2.0.302): `scripts/perf_ab.py` verdict in, drafting on (owner, 2026-12-05).** By revision, three arms (undrafted, drafted on the previous revision, drafted with the binding), `short`, `followup`, `long` and `vision`, run with `--gpu-max` relaxed (the report says so): drafted with the binding decodes faster than undrafted on `short`, `followup` and `vision` and reads as noise on `long` only because one measured repetition stopped after a few tokens (the workloads sample; its range then overlaps undrafted, while every full-length repetition is above undrafted's range); drafted on the previous revision is slower than undrafted on all four. Drafting costs a little time to first token and the drafter's memory either way, so the overall verdict reads `tradeoff`. Record: the `ab_Qwen4-35B-A3B-MLX-8bit_20261205-180614.json` file under `internal/claude/perf/`. Greedy replies with the binding equal the undrafted ones over two turns (text, a prompt past the sparse-attention budget, an image prompt), with the follow-up restoring the same cached length in both modes: `internal/claude/qwen4/e2e_bound_*.log`. The head lives outside the scan folder and the model's `model.heylook.toml` names it in `draft_model_path` (a relative path), so the model serves drafted. Not checked: a 4-bit copy, the eval bank with the drafter on, block sizes other than the default. Upstream's verify dispatch drifting from sequential decode is worth reporting (owner go-ahead).
- **Qwen4's chunking sensitivity: localized 2026-12-05, nothing to fix here.** It is rounding noise flipping near-tied MoE expert picks, not a wrong computation (`sharp_edges.md`, Prompt cache; local `internal/claude/qwen4/routing_q4.log`, `localize_q4.log`). A greedy reply is not unique on this model; cache reuse and the prefill step each pick a variant. An upstream note is optional and is a suggestion, not a bug report (computing the router in float32 would make exact ties rarer; it would not remove the effect). Posting anything needs the owner's go-ahead. Not checked: the Qwen 3.5 MoE models.
- **`scripts/vlm_parity_probe.py` cannot certify Qwen4 either (explained 2026-12-05).** It diverges at the first token, and the cause is the same chunking sensitivity: upstream's own `generate_step` output changes when only its `prefill_step_size` changes (`--step 0` against `--step 64`, local `internal/claude/qwen4/parity_step0.log` and `parity_step64.log`), and the runner and the `BatchGenerator` fallback agree with each other (the parallel session's run). The bound vision tower's output equals upstream's on the same pixels (`verify_trackb.log`), which is the check that does hold on this model.
- **An instrument for restores on a chunk-sensitive model.** `chain_probe.py` cannot certify Qwen4. The fixed-chunking comparison lives only in the local `internal/claude/qwen4/restore_exact_q4.py`; whether it becomes a mode of `chain_probe.py` is an owner call (instrument count is a cost). It does not cover an image turn.
- **Retire `PATCH_QWEN4_MOE_MTP`** when mlx-vlm#2899 or #2911 ships in the overlay: the contract test skips with a message saying so.
- **The PyPI pin does not load `qwen4_moe`.** The model serves only with the overlay until the pin moves.
- **Cartridges on Qwen4 are refused, not supported (v2.0.301).** `heylook cartridge build` raises on its sparse-attention cache and its four-slot n-gram cache; supporting them means parameterizing or freezing the indexer and n-gram state, and nobody has asked for it.
- **`tests/unit/test_qsa_prefix_cache.py` is a new test file** (written by a parallel session); fold it into `test_prefix_cache_snapshot.py` if the count matters.

## 2026-10-30 Roadmap (Upstream Convergence, Engine Control, & Mobile Workbench)

Five active tracks across upstream kernels, backend engine control, model registry/observability, and the mobile/desktop workbench, ordered by impact:

### Track 1: Upstream Convergence, Kernel Upgrades, & Speculative Decoding
- [x] **1.1 Distributed Multi-Mac Inference (`v2.0.208` - `v2.0.210`).** Asymmetric MLX pipeline sharding (`mlx_pipeline.py`), persistent worker daemon (`mlx_pipeline_worker.py --daemon`), secondary-Mac supervisor (`worker_node.py`), Rank-0 speculative decoding across pipelined ranks (`CMD_START_SPEC`/`CMD_COMMIT_SPEC`/`CMD_ABORT_SPEC`), live worker Metal working-set ceilings in `ping`/`prepare_model` and `ram_fit`, GGUF `describe_observed()` `rpc = "single-node (fallback)"`, and `pipeline_ratios` `ui="advanced"` on the Models page.
- [x] **1.2 `mlx-vlm` `918763c6` + `llama.cpp` `a34de8618` (build 12015) convergence & Bundled MLX MTP auto-discovery (`v2.0.214`).**
  - Updated `vlm_engine.capture_lengths` and `install_capture_policy` for upstream `APCCoordinator.checkpoint_lengths` (`f4064e95`: `extra_hash`, `stable_prefix_len`, and `mgr.checkpoint_prefix_length` boundary folding).
  - Auto-discover MLX checkpoints that bundle `mtp.*` weights inside their own shards (`loader_routing.has_bundled_mlx_mtp` via `mlx_vlm.speculative.drafters.mtp_split`, `mlx-vlm#2457`), self-pairing `draft_model_path = str(path)` on scan and reporting `"built-in MTP head"` in `mlx_describe` and `MLXProvider.describe_observed()`.
  - Refused `LiquidAI/d1` (`D1Model`) sequence-classification checkpoints in `ModelImporter.scan_directory` (`_is_decision_checkpoint`, matching `mlx-vlm` `c62dbf92`).
- [ ] **1.3 `mlx >= 0.32.5` core kernel bump & `scripts/build_mlx.py` source builds -- planned in [plan_mlx_0325_upgrade.md](./plan_mlx_0325_upgrade.md).**
  - Status 2026-12-11: `uv.lock` resolves `mlx 0.32.5` from PyPI (the `pyproject.toml` floor is still `>=0.32.3`), and `scripts/build_mlx.py` was verified at v2.0.367. The kernel pass ran at v2.0.398 on overlay `245dac14` (`CURRENT.md` Start here and its verification rows): the Gemma 4 Experts T=1 kernel stays; `PATCH_GDN_PACKED` (no registered model reached it) and `PATCH_GDN_PACKED_STATES` (no gain in two drafted Qwen4 `perf_ab` runs) were removed in v2.0.399 and v2.0.402. What keeps 1.3 open is moving the `pyproject.toml` floor. The upstream-status line below is as of 2026-11-19.
  - Upstream status (2026-11-19): `0.32.4` is still the latest PyPI release; `#4719`, `#4737`, `#4734` (`window_size=` SDPA), `#4723` (`sdpa_split`), and `#4787` are merged on `ml-explore/mlx` `main`, and `#4808` was closed (`2026-11-04`) as a bug in the reporter's strided-buffer read rather than MLX. Canonical `~/.heylook/mlx/overlay` auto-discovery (`v2.0.260`, `mlx_overlay.py`) now runs `main` + `#4890` + `#4826` automatically at server/worker startup mirroring `llama.cpp`, standing down cleanly once PyPI `0.32.5+` lands in `.venv`.
- [x] **1.4 Re-verify local `mlx-vlm` carries (`mlx_vlm_patches.py`) on `918763c6` (`v2.0.218`, record in `internal/claude/perf/mlx_vlm_patches_ab_2026-10-30.md`):**
  - `PATCH_2356`: re-tested on `Qwen3.5-0.8B-MLX-8bit` across cold and APC-restored single-row generations (`internal/claude/perf/mlx_vlm_patches_ab_2026-10-30.md`). **Kept**: without `PATCH_2356`, `APCCoordinator.merge_rows` still wraps a lone restored row in `BatchKVCache`, causing `Qwen3_5Model.__call__` to enter its second `_is_single_row_batch_cache(fa_cache)` block on every decode token and call `cache_left_padding.max().item()` + `query_left_padding.max().item()` synchronously on the CPU, degrading restored single-row decode and suffix prefill relative to cold generation.
  - `PATCH_GDN_PACKED`: upstream `d13bd3cc` added `_gated_delta_kernel_packed` in `mlx_vlm/models/qwen3_5/gated_delta.py`; **removed in v2.0.399** (no registered model reached it: Qwen 3.5/3.8/4 use the `qwen3_5` module's own kernel; record in `CURRENT.md`). Was: kept `PATCH_GDN_PACKED` scoped to shared `mlx_vlm/models/gated_delta.py` (`qwen3_next`, `kimi_linear`, `lfm3`) until upstream ports it there.
  - Drafted APC capture-boundary PR (`vlm_engine.install_capture_policy`), once approved by owner to file.
- [x] **1.5 MLX vision parity & Gemma 4 `8dd77461` verification (`scripts/vlm_parity_probe.py`, `v2.0.221`, record in `internal/claude/perf/vlm_parity_2026-10-30.md`):**
  - Ran `scripts/vlm_parity_probe.py --model Qwen3.5-0.8B-MLX-8bit` on `mlx-vlm` `918763c6`: `ok=true`, `negative_control_images_differ=true`, `prompt_matches_mlx_vlm=true`, `feature_cache_hit=true`, `equals_cold_run=true` (`MATCH` on vision-after-text and exact match between cached-feature prefill and cold prefill; 1-quantum bf16 `NEAR-TIE` on vision-after-vision).
  - Verified `mlx_vlm.models.gemma4` commit `8dd77461` (`Model.sanitize` channels-last weight transposition, `Gemma4ImageProcessor` / `Gemma4UnifiedImageProcessor` 1px/3px PIL channels-last fix, `VisionModel`, and `UnifiedModel.encode_image`) in-process on synthetic configurations (no autoregressive Gemma 4 VLM checkpoint is currently stored in the local model directory).
- [ ] **1.6 Live 2-Mac speculative benchmark (`scripts/perf_ab.py`).** Run a clean `perf_ab.py` comparison on a 2-Mac pipelined model with and without its MTP/DFlash drafter and record in `internal/claude/perf/`.

### Gemma 4 MLX Customizations: Shipped vs Parked (v2.0.245 - v2.0.247)

Summary of what shipped for converted Gemma 4 Dense (`31B-it`) + MoE (`26B-A4B-it`) + MTP checkpoints vs what was deliberately left on the table (`internal/claude/perf/gemma4_customizations_2026-11-14.md` and `internal/claude/perf/gemma4_31b_26b_opt_2026-11-15.md`):

- [x] **Shared vision position gather + 3D/4D visual padding trim (`v2.0.245`, `providers/common/gemma4_vision.py`).** `bind_position_gather` and 3D/4D `trim_visual_padding` wired into both `MLXProvider` and `mlx_embeddings`, replacing `one_hot` blowups on multi-frame visual inputs while matching upstream logits.
- [x] **Asymmetric standalone drafter discovery (`v2.0.245`, `loader_routing.drafter_target_hidden_size`, `ModelImporter._pick_mlx_drafter`).** Pairs `gemma4_assistant` (`<stem>-8bit` + `<stem>-mtp`) and asymmetric `dflash`/`dspark` folders without misclassifying drafter folders as servable models.
- [x] **Single-row text mask fast path (`v2.0.246`, `gemma4_vision.bind_text_masks` / `gemma4_make_masks`).** Eliminates synchronous `.item()` mask stalls and redundant 4D mask materializations on unpadded single-row caches while preserving 4D sliding masks when `BatchRotatingKVCache` rotates or crosses `window_size` with `N > 1` (`Gemma4ExactSpeculativeVerifier`); pinned by `tests/contract/test_mlxvlm_surface.py::TestOwnedGemma4TextMasks`.
- [x] **Per-request `draft_max_context` prompt-length gate (`v2.0.246`, `config.py`, `vlm_engine.drafting_blocker`).** Allows opting long-context prompts out of multi-token target verification where `N > 1` verification on long KV prefixes is slower than `N = 1` split-K decode, while keeping short/medium turns drafted.
- [x] **`scripts/perf_ab.py` speculative acceptance telemetry (`v2.0.246`).** Scrapes `chunk.spec` (`spec_accept_rate`, `followup_spec_accept_rate`) as informational `(info)` rows outside speed/memory verdicts.
- [x] **`llama.cpp` `3549c274dc` GGUF build-pin sync (`v2.0.246`).** `spec_type_from_gguf` returns `"draft-dflash"` for `arch == "dflash"` (`DRAFT_DSPARK` folded into `DRAFT_DFLASH`), and `tests/unit/test_gguf_non_causal_images.py` tracks `tools/mtmd/mtmd-impl.h` / `mtmd-model.cpp`.
- [x] **Gemma 4 Dense (`31B-it`) & MoE (`26B-A4B-it`) + MTP runtime optimizations, nested-VLM APC media boundary fix, & relaxed 40-hex dependency guard (`v2.0.247`).** Added `providers/common/gemma4_runtime.py` (`bind_gemma4_runtime`, `bind_gemma4_drafter`, `gemma4_qmv_multi`, `gemma4_qmv_fused`, transaction-safe `_scalar_rope_offset`, cached MoE `Router` norm weights, sync-free `B=1` `shared_kv_from_cache`, hoisted `Gemma4AssistantDraftModel.draft_block` masks), generator-scoped MTP single-row wrappers in `mlx_vlm_patches.py` (`PATCH_MTP_B1_WALK`, `PATCH_MTP_LEFT_PADDING`), `vlm_engine.install_media_token_ids` (outer `model.config` + `processor` placeholder IDs so APC never splits bidirectional image blocks), retired `TestCarriedPatches` PR red-tests, relaxed `scripts/guard_stable_channel.sh` to permit exact 40-hex `rev` pins without `HEYLOOK_ALLOW_CHANNEL_COMMIT=1`, and updated `mlx-vlm` pin + `uv.lock`. Verified live with `vlm_parity_probe.py` and `chain_probe.py` on both `gemma-4-26B-A4B-it-8bit` and `gemma-4-31B-it-8bit` (`internal/claude/perf/gemma4_31b_26b_opt_2026-11-15.md`).
- [ ] **Deferred `scripts/perf_ab.py` A/B measurement on `gemma-4-26B-A4B-it-8bit` and `gemma-4-31B-it-8bit` (`v2.0.247`).** Skipped during release by owner request; re-run with `--quiet-timeout 15` (`internal/claude/perf/gemma4_31b_26b_opt_2026-11-15.md`).
- [ ] **Parked / Left on the table -- Auto-computed `draft_max_context` crossover heuristic (`#2b`).** Left manual/explicit (`default=None`) because the break-even context length depends on prompt domain acceptance rate, `draft_block_size`, and upcoming `mlx >= 0.32.5` SDPA kernel changes (Track 1.3), so a hardcoded threshold would go stale silently.
- [ ] **Parked / Left on the table -- Custom Metal / MLX C++ multi-query (`N=4..5`) split-K SDPA + MoE verify kernel (`#3a`).** Stage profiling traced long-context MTP slowdown to `N > 1` target verification leaving MLX's `N=1` `sdpa_vector` split-K path for tiled 16-head SDPA on `full_attention` layers plus sparse MoE fanout; belongs in upstream `mlx` core (`mlx >= 0.32.5` Track 1.3 first) rather than bespoke Metal kernels owned inside `heylook`.
- [ ] **Parked / Left on the table -- Tree / adaptive-`k` draft speculation (`#3b`).** Would require owning tree attention masks plus KV rollback and position tracking across `SpeculativeGenerationBatch` and `Gemma4ExactSpeculativeVerifier`; high maintenance coupling when `draft_block_size` and `draft_max_context` already cover practical tuning.
- [x] **MLX prefix-cache byte budget sized per machine, not mlx-vlm's fixed cap (`v2.0.252`, `vlm_engine.APC_MEMORY_SHARE`).** The 31B's snapshots filled mlx-vlm's cap with about one request, so going back to an earlier chat re-prefilled it while the 26B-A4B restored (`internal/claude/perf/apc_budget_gemma4_2026-11-19/`).
- [x] **Trim sliding-layer snapshots to the window before APC stores them + MLX APC placement/vision prefix fixes (`v2.0.255`).** Generator-scoped `PATCH_STORE_CHECKPOINT` in `providers/common/mlx_vlm_patches.py` trims `RotatingKVCache` / `BatchRotatingKVCache` layers to `max_size` (preserving `keep` sink tokens and true sequence `offset` from `c.offset[0]`) with one batched `mx.eval` and zero-copy views before `store_exact_cache`, dropping prefill-chunk overshoot and upstream's extra batch-extraction copy. `vlm_engine.py` also adds coarse interior checkpoints (`APC_INTERIOR_STRIDE_TOKENS` / `APC_INTERIOR_MAX_CAPTURES`) for `user_only` shared prefixes, a directional `< eff_interval` micro-delta guard on observed `stable` captures, and `APC_CHECKPOINT_ENTRIES = 32`; `VLMVisionStrategy.generate` passes `depth=` (fixing silent `system_prefix_tokens` failure on vision requests). Verified via `chain_probe.py` on `gemma-4 31B`, `gemma-4 26B-A4B`, and `Qwen3.8 27B` plus `apc_occupancy_probe_v2.py` (`internal/claude/perf/apc_fixes_2026-11-19/`).
- [x] **Unexplained 31B stalls outside generation time (`over_ms`) & MLX fixed prefill intercept replay (`v2.0.258` - `v2.0.259`).** Idle-GPU `:8991` replay (`internal/claude/perf/mlx_main_2026-11-19/phase2_diagnostics.md`) proved external GPU contention accounted for the earlier multi-second `over_ms` stalls, and stage timing + `B=1` runner (`b1_runner.py`, `prefix_cache.py`, `v2.0.258` - `v2.0.259`) eliminated `BatchGenerator` / `APCCoordinator` fixed per-step and deep-clone prefill overhead down to the underlying Metal QMM + SDPA hardware floor (`b1_runner_results.md`, `phase2b_results.md`).
- [ ] **Each loaded MLX model gets its own `APC_MEMORY_SHARE` of the working set (`v2.0.252`).** Moot at `max_loaded_models = 1` (the default). Above 1, one model's idle store keeps its memory until that model unloads or `monitoring_api.clear_caches` runs: APC checks headroom only on its own saves and restores, so nothing shrinks it when another model loads. Untested. Options: divide the share by `max_loaded_models`, or clear idle stores before a load.
- [x] **Single-row batch APC restore without double copy or per-layer syncs (`PATCH_RESTORE_BATCH`, `v2.0.256`).** Generator-scoped wrapper on `RESTORE_MERGE` in `providers/common/mlx_vlm_patches.py` for drafted unquantized checkpoint generators: wraps cloned single-row `RotatingKVCache` / `KVCache` / `ArraysCache` entries into `Batch*` objects under one batched `mx.eval`, preserving pre-reserved `KVCache` capacity while keeping `prepare_prefill` memory admission intact (`internal/claude/perf/apc_fixes_2026-11-19/`).
- [ ] **Still pending upstream PyPI release -- `mlx >= 0.32.5` core upgrade (Track 1.3).** Plan in [plan_mlx_0325_upgrade.md](./plan_mlx_0325_upgrade.md); `v2.0.257` - `v2.0.260` landed `scripts/build_mlx.py` source overlays, zero-config canonical `~/.heylook/mlx/overlay` auto-discovery + PyPI stand-down (`mlx_overlay.py`, mirroring `llama.cpp`), native `window_size=` SDPA (`mlx#4734`), adaptive native vs hoisted 8-bit QMV (`mlx#4890` + `mlx#4826`), and the thin `B=1` runner + CoW `PrefixCacheStore` (`b1_runner.py`, `prefix_cache.py`), while `pyproject.toml` / `uv.lock` wait for the PyPI `0.32.5` wheel release.

### Track 2: Engine Runtime, Mid-Stream Thinking Control, & Caching (`docs/project/plan_runtime_visibility.md`)
- [x] **2.1 GGUF `--cache-reuse`, `--checkpoint-min-step`, `--ctx-checkpoints`, `-cram` auto-sizing, and `flash_attn="on"` default (`v2.0.207`).**
- [x] **2.2 MLX true text/image interleaving (`v2.0.207`), bilateral near-tie detection (`v2.0.211`), and load-time template block-content probe (`v2.0.211`).**
- [x] **2.3 Live Mid-Stream "End Thinking" Control (`POST /v1/conversations/{id}/generate/reasoning-end`, `POST /v1/requests/{id}/reasoning-end`, + Chat UI button, `v2.0.215`):**
  - **GGUF arm**: sends `reasoning_control: true` on thinking-enabled `/v1/chat/completions` payloads and forwards `{"id": cmpl_id, "action": "reasoning_end"}` to `llama-server` `POST /v1/chat/completions/control` (`llama.cpp` `b7c95d4c5` / `#31390`) via `AbortEvent.set_end_reasoning_callback`.
  - **MLX arm**: attaches a standby `ThinkingBudgetCriteria` (`_end_thinking_criteria`) that stays out of `drafting_blocker` until triggered by `AbortEvent.pop_end_reasoning()`, then arms `budget_exceeded = True` and forces the closing `\n` + `</think>` sequence on the next decode steps.
  - **Chat UI**: renders an inline **"End thinking"** button (`button.thinking__end`) inside the streaming `<details class="thinking"><summary>` header (`frontend/js/pages/chat.js`) on `thinking_budget`-capable models and hides it once assistant response content starts streaming.
- [x] **2.4 GGUF `/props` `chat_template_caps` (`#31271`, `v2.0.215` - `v2.0.216`) & hybrid recurrent speculative rollback (`#31350`, `v2.0.221`, record in `internal/claude/perf/gguf_hybrid_spec_and_reasoning_cache_2026-10-30.md`):**
  - Read `chat_template_caps` (`supports_system_role`, `supports_tools`, `supports_parallel_tool_calls`, `supports_typed_content`) from `llama-server` `/props` into `LlamaServerProvider.chat_template_caps` during `_read_running_ctx()` and surfaced it as `engine.template.caps` (`TemplateFacts.caps` in `providers/contract.py`, `v2.0.216`).
  - Verified speculative decoding (`--spec-type draft-mtp`, auto-paired from built-in `blk.64.nextn.*` tensors) on hybrid recurrent `unsloth_Qwen3.8-27B-UD-Q8_K_XL` against `llama-server` build 12015 (`#31350` `checkpoint_interval` recurrent state rollback): `describe_observed()` reports `speculative.in_force = True` and high draft acceptance across both greedy and stochastic sampling (`internal/claude/perf/gguf_hybrid_spec_and_reasoning_cache_2026-10-30.md`).
- [x] **2.5 Reasoning-strip vs preserved-reasoning cache reuse measurement on GGUF (`v2.0.221`, record in `internal/claude/perf/gguf_hybrid_spec_and_reasoning_cache_2026-10-30.md`):**
  - Measured 3-turn thinking conversations on `unsloth_Qwen3.8-27B-UD-Q8_K_XL`: with `heylook`'s default (`ChatMessage.thinking` sent as `reasoning_content` + `llama-server` `--reasoning-preserve` and `supports_preserve_reasoning: true`), `llama-server` reuses the slot prefix through the prior turn's final checkpoint and only prefills the new user turn plus the trailing tokens after the last checkpoint; when prior `thinking` is stripped (`thinking=None`), the template's empty `<think>` block causes immediate divergence at the start of the prior assistant turn and forces re-prefill of the entire prior assistant reply plus the new user turn.
- [x] **2.6 Stage 3B — Model-agnostic Self-Study KV Cartridges distillation for MLX models (`v2.0.298`; research record in `internal/research/cartridges_lab/results/cartridge_comparison.json`).**
  - Built directly on Stage 3A's `heylook_prefix_snapshot_v1` `.safetensors` format (`prefix_cache.py`, `preset_snapshots.py`, `v2.0.293`–`v2.0.296`) with zero inference runtime changes:
    1. Promoted model-agnostic 3-stage compiler into `src/heylook_llm/providers/common/cartridge.py` (multi-pass self-study Q&A + deterministic section recall, single-prefill sparse top-`K` teacher logprob extraction, and RMS-normalized residual `x = x0 + delta_u * rms(x0)` virtual KV + Gated DeltaNet recurrent distillation via `mx.value_and_grad`).
    2. Added `uv run heylook cartridge build` (with `--preset` integration writing straight to `data/prefix_snapshots/`) and Metal-free `uv run heylook cartridge inspect` in `src/heylook_llm/cli.py`, plus cartridge header metadata in `src/heylook_llm/preset_snapshots.py`.
    3. Benchmarked head-to-head through production `MLXProvider` + `b1_runner` + MTP drafters on both `gemma-4-26B-A4B-it-8bit` (MoE sliding+global) and `Swift-1.5-Qwen3.8-27B-MLX-8bit` (64-layer hybrid Gated DeltaNet + full attention) at ~60–64× token compression (`internal/research/cartridges_lab/results/cartridge_comparison.json`).

### Track 3: Model Registry Ergonomics, Observability, & Runtime Visibility UI
- [x] **3.1 Runtime Visibility UI (`docs/project/plan_runtime_visibility.md`, `v2.0.213`, `v2.0.216`):**
  - Per-message assistant footer (`formatStats` in `frontend/js/pages/chat.js`) displays prompt cache reuse (`cache X/Y`), cache miss/ineligible cause (`causeWords`), and speculative acceptance / draft share (`draft N% (accepted/drafted)` / `N% from draft (accepted/emitted)`), alongside the phone chat-bar compact readout (`paintReadout`, `v2.0.213`).
  - Cross-page nav activity indicator (`heylook:chat-activity` in `frontend/js/app.js` + `frontend/js/pages/chat.js` + `.nav-item--busy` in `frontend/css/app.css`, `v2.0.216`) keeps the `Chat` nav tab marked while a generation continues on the server in the background.
- [x] **3.2 Model Registry `kind` & GGUF derive-at-load (`v2.0.215`):**
  - Added `kind: Optional[Literal["chat", "embedding"]] = None` to `ModelConfig` (derived automatically via `embedding_models.embedding_info` when omitted, without marking `"kind"` in `__pydantic_fields_set__`, and honored in `capabilities.derived_model_facts`), alongside standalone drafter and `D1Model` refusal in `ModelImporter.scan_directory`.
  - Added `GGUFModelConfig._resolve_modalities_and_thinking` to derive `modalities` (`gguf_metadata.detect_modalities`) and `supports_thinking` (`gguf_metadata.supports_thinking`) at validation time without marking them in `__pydantic_fields_set__`, matching `MLXModelConfig._resolve_modalities`.
- [x] **3.3 `memory.py` baseline spine routing (`v2.0.215`):**
  - Routed `MemoryManager.maybe_log_baseline()` snapshots through `observability.record_event("memory_baseline", tier="metrics", min_level="standard", fields=snapshot)` in addition to `memory_baseline.jsonl` so periodic memory telemetry flows through the unified `metrics.jsonl` spine.
- [x] **3.4 Observability Config + View UI (`v2.0.216`):**
  - Added `GET /v1/admin/config/logs?stream={events|metrics}&limit={1..500}` (`src/heylook_llm/config_api.py`) reading the tail of `events.jsonl` or `metrics.jsonl` from `observability_log_dir()`, newest first.
  - Added the **Observability** section on `#/perf` (`frontend/js/pages/perf.js`, `frontend/js/api.js`, `frontend/css/app.css`) with live `observability_level` (`off` / `minimal` / `standard` / `debug`) and `observability_retention_days` controls plus an `events` / `metrics` JSONL log reader table.

### Track 4: Mobile & Dark-Mode Workbench (`docs/project/plan_dark_mode.md` Phases 4 & 5)
- [x] **4.1 Phase 1–3b + Phase 4 Steps 1–5 (`v2.0.191` - `v2.0.204`, `v2.0.212` - `v2.0.213`).** Lamplight tokens, Safari fixes, Home Screen manifest, Preset manager (`#/presets`), spacing tokens, iOS Text Size support (`-apple-system-body` on touch, verified on iPhone 17 Pro), phone top-bar navigation (`#phone-nav` segmented control + single gear, `+11px` message viewport), two-row capsule composer (`360pt` field width at `402pt`, icon Send/Stop button), and phone chat-bar compact readout line (`button.chat__readout` showing runtime, context, cold state, cache reuse, tok/s, preset and system-prompt state without a tap, expanding `.chat__bar-detail` + `#chat-engine-panel` on tap).
- [ ] **4.2 Phase 4 Steps 6–7 (Token sweeps & Safari 27 scroller check):**
  - Defined `--text-xs: 0.75rem`, `--ctrl-h-sm: 28px`, `--ctrl-h: 36px`, and `--ctrl-h-touch: 44px` in `:root` (`v2.0.216`) and swept all `28px`, `36px`, and `44px` control height/width literals across `frontend/css/app.css` (`v2.0.218`).
  - Remaining: Scroller ownership check on Safari 27 + off-grid spacing/radius sweep for Step 7 (Graphite palette evaluation).
- [x] **4.3 Phase 5 CSS/DOM paint & background-tab cuts (`v2.0.215`, `e2e:cost` probe recorded in `v2.0.218`):**
  - Step 1 (`bun run e2e:cost` paint-cost probe) shipped in `v2.0.201`.
  - Step 3 (`v2.0.215`): streaming paragraphs/list items use greedy `text-wrap: wrap` during active streaming (`.message--streaming .message-content :is(p, li) { text-wrap: wrap; }`) and settle to `text-wrap: pretty` when complete; backgrounded tabs toggle `html.tab-hidden` on `visibilitychange` (`frontend/js/app.js`) to pause all CSS animations (`animation-play-state: paused !important`). (`content-visibility` stays deliberately absent per `.claude/rules/frontend.md`.)
  - Step 4 (`v2.0.218`): ran `bun run e2e:cost` A/B/A/B comparison (`wrap` vs `pretty` during streaming) and recorded in `internal/claude/perf/paint_cost_2026-10-30.md`.

### Track 5: Embedding Workbench Extensions (`#/embeddings`, `jspace`, Notebook)
- [x] **5.1 Unified `#/embeddings` studio (`frontend/js/pages/embeddings.js`, `frontend/js/embed-kit.js`, `frontend/js/storage.js`, `tests/e2e/embed-kit.test.mjs`, `tests/unit/test_frontend_storage_guard.py`): Compare and Embedding Lab (`v2.0.205` - `v2.0.206`, folded into `#/embeddings` and standalone apps retired in `v2.0.232` / `v2.0.240` - `v2.0.241`; browser Media Finder tab retired in `v2.0.243`), windowed video embeddings (`v2.0.233` - `v2.0.235`, default `"fps"` sampling and duration-scaled `"content"` budget in `v2.0.243`), `engine.embedding.limits` (`v2.0.238` - `v2.0.240`), audio attachment E2E check (`v2.0.213`), and Notebook `refreshAfterResume` (`v2.0.211`).**
- [x] **5.2 Shared Keyboard Shortcuts (`frontend/js/hotkeys.js`, `v2.0.218` - `v2.0.219`):**
  - Added `frontend/js/hotkeys.js` (`mountHotkeysModal` + `registerPageHotkeys`) wired across `app.js`, `chat.js`, `notebook.js`, `models.js`, and `presets.js`: `Cmd/Ctrl+Enter` sends/generates, `Escape` stops an active stream or closes open bar/preview/config/editor/dialog overlays, and `?` (outside editable fields) toggles a native `<dialog class="hotkeys-dialog" closedby="any">` shortcut sheet with Safari backdrop light-dismiss fallback (`render.mjs` 109/109).
- [ ] **5.3 `jspace` Part 2 (`docs/jspace_integration_plan.md`):**
  - Flip `jspace` analyze to chat-turn default, display special tokens, and add assistant prefill / per-token possibility-horizon inspection.
- [x] **5.3 Notebook Save-to-Conversations:** retired in `v2.0.364` alongside Notebook (`/v1/notebooks`, `#/notebook`) in favor of Chat and `/loom`.
- [ ] **5.4 Live browser verification & expanded evaluation sets:** run `#/embeddings` Compare and Embedding Lab across audio/video and larger multimodal corpora on MLX and GGUF embedding models.

## From the 2026-11-24 frontend review (v2.0.279)

The review, its evidence labels and the full finding list are in the local
report `internal/reports/2026-11-24_frontend_review.md`. What is open:

The open defects are listed one per row, with location and status, in
[frontend_open_bugs.md](./frontend_open_bugs.md).

- [ ] **Runaway scroll on editor focus (iPhone): a trial is in, not a
  confirmed fix** (P1). Owner report: in a very long conversation, focusing an
  in-place message editor scrolls the view up without stopping until Send is
  tapped. No app code can drive it (`sharp_edges.md`, "Scroll anchoring").
  v2.0.279 opts `html`, `#main` and every `textarea` out of scroll anchoring.
  To close: the owner reproduces before and after on the phone. If it still
  happens, the report's section 1 has the Web Inspector capture snippet and
  how to read it, and the next candidates (iOS selection autoscroll; an edit
  box taller than the area above the keyboard).
- [x] **The browser e2e harness could not launch** -- DONE v2.0.281. `puppeteer-core`
  was removed in v2.0.240 and `launchBrowser()` threw, so no browser check ran
  for three weeks. Owner call 2026-11-24: remove the puppeteer-shaped suites
  and write checks natively on a zero-dependency DevTools-protocol driver
  (`tests/e2e/lib/cdp.mjs`, `tests/e2e/run.mjs`; `sharp_edges.md`, "Browser
  E2E").
- [ ] **Port what the removed suites held, as changes reach each area** (P2).
  `tests/e2e/README.md` ("What was removed, and where it is") has the list and
  the commit to read them from. First, in this order: the message list being
  reconciled rather than rebuilt (it is what keeps an open editor's draft and
  the scroll position), tail-follow across a mid-stream viewport change, and
  the paint-cost instrument the battery phase needs. The stub store and SSE
  drip in the old `render.mjs` are plain node and plain objects; a server-free
  suite can serve them directly instead of intercepting requests. Older
  sections of this file that name `render.mjs`, `suites/chat.mjs` or
  `suites/pages.mjs` describe checks that no longer exist.
- [x] **Owner decisions the review raised** -- ANSWERED 2026-11-24, built in
  v2.0.282: on touch, Return is a newline; a model switch leaves the reply in
  flight alone and a run the page is not subscribed to is watched until it
  ends (`sharp_edges.md`, "A model switch leaves the reply alone"); a scrim
  behind the phone list panes; tap boxes at the touch height on the small
  buttons that are a phone's only way to an action, at their old size; the
  load controls show by themselves when the chosen model is not loaded;
  `html.tab-hidden` removed; the dead unsaved-row code removed. Regenerate
  stays unarmed (owner: no).
- [x] **Held back, then fixed in v2.0.282**: the select-load window
  (`s.loadingId`), the switch-model warning sharing the status line (its own
  element), the streaming caret outliving its stream.
- [ ] **Left on purpose** (owner asked for a recommendation, 2026-11-24; do
  them when their page is next worked on): the Models page rebuilds every row
  and the open config editor on any action (the largest of the five, nothing
  breaks, a page rarely used on the phone); the notebook's system prompt
  typed before any notebook exists lives only in page state (it only bites
  with zero notebooks, and the fix is another stored key; notebook half retired in `v2.0.364`).
- [ ] **Confirm on the phone** (v2.0.282 was checked in Chrome only): Return
  gives a newline; the tap boxes feel right on the message actions; the Load
  strip appearing for a cold model does not crowd the bar at the owner's text
  size; the scrim. And that removing `html.tab-hidden` changed nothing visible.
- [ ] **Battery cuts wait for the phone baseline** (`plan_dark_mode.md` Phase 5
  step 2, still not run): the thinking trace as one growing text node, the
  per-paint sanitize and re-parse of the streaming tail, the admin model list
  refetched after every reply, and the per-row model note in the row
  signature. `e2e:cost` cannot see the first three as its workload stands
  (fixed-length thread, no thinking, short blocks).
