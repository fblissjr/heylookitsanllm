# 2026-12-20 Research, Audits & Active Plans Index

- **Created:** 2026-12-20
- **Repository Snapshot:** `main` at `74e8ffa3` (`v2.0.558`, covering `v2.0.534`–`v2.0.558`; pushed to `origin/main` & `nas/main`; **all 2026-12-20 tracks closed**; sibling `fb-gemini-plugins` `heylook-provider v0.30.18` at `aa4fee9`)
- **Target Hardware Context:** Single-user Apple Silicon workstation, GPU gen 14 (`applegpu_g14d`, non-NAX, 192 GB unified RAM), MLX `0.34.0` overlay (PyPI `0.33.0` in `.venv`), `llama-server` (`b13524`)
- **Audience:** Written for both **human review** and **future AI coding agents** starting work in any of these tracks.
- **Link & Measurement Policy:**
  - Tracked files use relative markdown links (checked by `tests/unit/test_docs_hygiene.py`). Because this file sits inside `docs/project/`, direct links to `./active/*.md` are valid and checked.
  - Gitignored local-only files (`internal/...`, `data/perf/...`) and closed/deleted plans are formatted as **inline code paths** (not relative links) so clean checkouts and worktrees never hit broken-link failures.
  - Per `AGENTS.md`, **no measured throughput, latency, or benchmark numbers** are duplicated in this tracked file. Exact raw measurements, eval scores, and KL tables live in `internal/log/log_2026-12-20.md`, `internal/research/2026-12-20_quantization_landscape_and_gemma4_wave3.md`, and `data/perf/`.

---

## 1. Agent Quick-Start Routing Table

Read the matching doc(s) below **before** editing code in that area:

| If your task touches… | Read first (in order) | Key invariants / traps to watch |
| :--- | :--- | :--- |
| **Model conversion, QAT packing, `oQe`, CT repacking, or Hadamard rotations** | [../mlx_conversion_guide.md](../mlx_conversion_guide.md) → `internal/research/2026-12-20_quantization_landscape_and_gemma4_wave3.md` (Parts 1 & 3) → `scripts/convert_mlx.py` & `scripts/_quant_ops.py` | Keep `affine` + `bfloat16` `scales`/`biases` (required by `DensePrefillQuantizedLinear`, `FusedQuantizedLinears`, `moe_kernels.py`). `3/5/6`-bit CT `pack-quantized`, divergent sibling NVFP4 scales, and `--hadamard-rotate` + bundled MTP fail closed (`v2.0.552`); bundled Qwen 3.5/4 `mtp.*` is extracted before `model.sanitize()`. Keep `--hadamard-rotate` strictly opt-in. |
| **Single-user multi-branch batching (`B > 1`), Loom forks, or `shared_prefix_sdpa_lse`** | `shared-prefix-batch-decode.md` (closed `v2.0.557`) → `src/heylook_llm/providers/common/branch_runner.py` & `src/heylook_llm/models/_primitives/{caches,kernels/prefix_sdpa}.py` | Never wrap `B=1` in `BatchKVCache` or add coalescing timers to `/v1/messages`. Baseline speedups against **sequential `B=1` with MTP enabled**. Shipped `branch_runner.py`, `POST /v1/messages/branches`, Loom `canBatchArms`, `ForkedPrefixKVCache`, and 2-kernel Metal `shared_prefix_sdpa_lse` (`HEYLOOK_SHARED_PREFIX_SDPA=0`). |
| **Chat templates, `thinking_prefix`, Muse thinking budgets, `SS_XTC`, `Top-NSigma`, `DRY`, `Adaptive-P`, or `layer_cd`** | `template-sampling-diversity.md` (closed `v2.0.555`) → [../sampling_and_steering_recipes.md](../sampling_and_steering_recipes.md) → [../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md](../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md) → [../../src/heylook_llm/data/chat_templates/README.md](../../src/heylook_llm/data/chat_templates/README.md) | `loop_cd.py` is deleted (`422`), `layer_cd.py` is fixed, `thinking_phase.py` + `ThinkingConfig.prefix` shipped (`v2.0.551`), Muse multi-token channel-hop budgets shipped (`v2.0.553`), and `(B, V)` reply-only `SS_XTC` + `Top-NSigma` + `presets.description` (`v9`) + 12-preset `Knobs` catalog + `help` metadata shipped (`v2.0.555`). `DRY` and `Adaptive-P` are parked in `BACKLOG.md`. |
| **Frontend applets, dialogs, `ctx.shell`, `document-settings`, CSS layers, or monolith splits** | `frontend-unification.md` (closed `v2.0.558`) → [../../frontend/PRIMITIVES.md](../../frontend/PRIMITIVES.md) → [../wiki/frontend_core.md](../wiki/frontend_core.md) → [../../frontend/DESIGN.md](../../frontend/DESIGN.md) | Keep zero-build/zero-bundler strict routing. Waves 0–4 and all 7 monolith splits shipped in `v2.0.558`, guarded by `test_frontend_js_invariants.py`, `test_frontend_css_invariants.py`, and `test_frontend_mounts.py`. |
| **Native VLM vision sizing, `image_max_tokens`, `supported_soft_tokens`, `/image-plan`, or `coderef/` substrate fixes** | `substrate-and-vision-hardening.md` (closed `v2.0.552`) → `src/heylook_llm/providers/common/vision_resize.py` → `src/heylook_llm/image_plan.py` | Preserve batch-invariant 1-by-1 ViT encoding in `VisionFeatureCache`; never treat Gemma 4's default `280` as a hard ceiling (`_SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)`); keep `qmv_mma_min_rows` unified across `M = B * T`. |
| **Gemma 4 runtime kernels, `DensePrefillQuantizedLinear`, or `D=512` SDPA** | [../wiki/performance/mlx_and_hardware.md](../wiki/performance/mlx_and_hardware.md) → [./BACKLOG.md](./BACKLOG.md) → `internal/research/2026-12-20_quantization_landscape_and_gemma4_wave3.md` (Parts 2 & 3) | `DensePrefillQuantizedLinear` is bounded to `256 <= out_rows <= 131072` on GPU gen `13/14`. `_d512_verify_chunk_size` keeps `gqa * chunk <= 24` on `D=512` causal verify (`window_size=None`). Do **not** quantize or dense-prefill narrow `router.proj` away from `qmm`. |
| **What was verified today & parked ideas** | [./CURRENT.md](./CURRENT.md) → [./BACKLOG.md](./BACKLOG.md) → `internal/log/log_2026-12-20.md` | Raw JSON/JSONL runs live in `data/perf/`, `data/chain_probe/`, and `data/vlm_parity_*.json`. |

---

## 2. Master Document Inventory (All Sessions, 2026-12-20)

### A. Active Multi-Day Plans (`docs/project/active/`, tracked)

| Document | Status & Baseline | Purpose & Scope | Key Coordination Edges |
| :--- | :--- | :--- | :--- |
| `substrate-and-vision-hardening.md` | **Closed** (`v2.0.552`) | Stage A substrate & vision hardening Waves 1–2: all 6 `coderef/` audit fixes plus native VLM vision sizing parity (`MLXModelConfig.image_max_tokens`, Gemma 4 `70..1120` `supported_soft_tokens` in `/image-plan`, Muse/Mistral zero-resample, `mediaSalt` grid hardening). | Shared `linear_kernels.py` `M = B * T` completed once for `shared-prefix-batch-decode.md` Wave 0. |
| `shared-prefix-batch-decode.md` | **Closed** (`v2.0.557`) | Native pure-MLX + Metal single-user multi-branch decode (`B = 2..8`): Wave 0 (`v2.0.552`), Waves 1–2 (`v2.0.556`: `branch_runner.py`, `POST /v1/messages/branches`, `min_branch_batch_size = 2`, Loom `canBatchArms`), and Wave 3 (`v2.0.557`: `ForkedPrefixKVCache`, 2-kernel Metal `shared_prefix_sdpa_lse` with runtime `params` buffer, `HEYLOOK_SHARED_PREFIX_SDPA=0`). Deferred items parked in [./BACKLOG.md](./BACKLOG.md). | Completed Loom `runner.js`/`index.js` hooks ahead of `frontend-unification.md` Wave 3 splits. |
| `template-sampling-diversity.md` | **Closed** (`v2.0.555`) | Cross-engine sampler/template plan completed across `v2.0.547`–`v2.0.555`: `preserve_thinking`, `22 -> 17` templates, `probe --vision` / `--params`, `thinking_phase.py`, `layer_cd.py` fix, `loop_cd.py` retired, `ThinkingConfig.prefix`, Muse channel-hop budgets/loop guard, `(B, V)` reply-only `SS_XTC` + `Top-NSigma`, `presets.description` (`v9`), `/v1/presets/schema` `help`, and 12-preset `Knobs` catalog. Deferred `DRY`/`Adaptive-P` parked in [./BACKLOG.md](./BACKLOG.md). | Completed minimal `main` data-table syncs (`settings.js`, `preset-io.js`, `substrates.js`). |
| `frontend-unification.md` | **Closed** (`v2.0.558`) | Cross-applet frontend unification Waves 0–4: `frontend/PRIMITIVES.md`, `ctx.shell` + `ctx.onKey`/`ctx.listen`, `core/ui/{dialog,model-picker,document-settings,knob-help}.js`, all 7 splits (`model-template-editor.js`, `presets/{editor,io-dialogs,assist-dialog}.js`, `anatomy/{charts,microscope,capture-dialog}.js`, `loom/{controls,tree-pane,weaves-io}.js`, `chat/{model-bar,sidebar}.js`, `preset-bar-logic.js`, `audio/{tts,stt,voices}.js`), `?v=3.5.2` + modulepreloads, CSS layer/scope cleanup, and static JS AST/export/facade guards. | Closed after `v2.0.557` Loom hooks merged; all 4 active tracks closed. |

### B. Permanent Tracked Research & Design Blueprints (`docs/research/`, tracked)

| Document | Commit / Version | What It Contains |
| :--- | :--- | :--- |
| [../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md](../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md) | `d1df3753` (refined in `daf689d4` / `v2.0.548`) | Line-by-line audit of existing Advanced samplers (`loop_cd.py` dead code, `layer_cd.py` Muse `output_multiplier` bug, `ThinkingPhaseSession` salvage), 2025–2026 7-engine matrix, exact division-free log-space `SS_XTC`, `Top-NSigma`, host-token Z-algorithm `DRY`, `Adaptive-P` + `llama-server` greedy guard, MTP/DFlash speculative compatibility matrix, and Top 10 / Bottom 10 priority rankings. |

*(Prior permanent research doc in the same directory, not created today: [../research/2026-11-23_qwen38_svd_erasure_and_steering.md](../research/2026-11-23_qwen38_svd_erasure_and_steering.md).)*

### C. New / Substantially Updated Permanent Guides & Dashboards (tracked)

| Document | Commit / Version | What Changed Today |
| :--- | :--- | :--- |
| [../mlx_conversion_guide.md](../mlx_conversion_guide.md) | `113fbb40` (`v2.0.539`), `7e289193` (`v2.0.544`), `d717ef5b` (`v2.0.552`) | Rewritten around native pure-MLX `scripts/convert_mlx.py` + `scripts/_quant_ops.py`: `--mode auto\|qat\|ct\|quantize\|oqe\|copy\|mistral5\|int4`, microscale observers, pre-`sanitize()` Qwen 3.5/4 `mtp.*` extraction, opt-in Hadamard rotations, fusion-safe MoE recipes, isolated media shards, and `--verify`. |
| [../../src/heylook_llm/data/chat_templates/README.md](../../src/heylook_llm/data/chat_templates/README.md) | `048d63dd` (`v2.0.538`), pruned `daf689d4` (`v2.0.548`) | Documents the bundled creative chat-template library generated by `scripts/chat_templates.py` across 5 families (`muse_glimmer_1_5`, `muse_glimmer_1_0`, `gemma4`, `qwen4`, `qwen3_8`), pruned from 22 to 17 structural variants once `preserve_thinking` became a runtime control. |
| [../sampling_and_steering_recipes.md](../sampling_and_steering_recipes.md) | `0b985c7e` (`v2.0.555`) | Refreshed around the sparse 12-preset `Knobs` catalog, `SS_XTC`, `Top-NSigma`, `thinking_prefix`, Muse channel-hop budgets, and Gemma 4 / Muse 1.5 / Qwen 4 field notes. |
| [../../frontend/PRIMITIVES.md](../../frontend/PRIMITIVES.md) | `169780ed`, `9430b0cc`, `74e8ffa3` (`v2.0.558`) | Agent golden-path frontend capability map (`ctx.shell`, `ctx.onKey`/`ctx.listen`, `core/ui/{dialog,model-picker,document-settings,knob-help}.js`, 3-layer directory contract). |
| [../wiki/performance/mlx_and_hardware.md](../wiki/performance/mlx_and_hardware.md) | `21bdad7c` (`v2.0.536`), `3e84d07a` (`v2.0.542`), `fdbaadab` (`v2.0.547`), `cde02524` (`v2.0.557`) | Documents `DensePrefillQuantizedLinear` (`256..131072`), `_d512_verify_chunk_size`, `ForkedPrefixKVCache`, and 2-kernel Metal `shared_prefix_sdpa_lse`. |
| [./CURRENT.md](./CURRENT.md) | `74e8ffa3` (`v2.0.558`) | Live dashboard showing **0 active mini-projects** (all 2026-12-20 tracks closed) and latest verification state (`2,832` Metal, `123` JS, `55/55` Chrome CDP E2E). |
| [./BACKLOG.md](./BACKLOG.md) | `fdbaadab` (`v2.0.547`), `0b985c7e` (`v2.0.555`), `cde02524` (`v2.0.557`) | Holds parked upstream `ml-explore/mlx` watches, `gated_delta.py` `grid.y = batch`, lone-survivor MTP handoff, `DRY`, `Adaptive-P` (`llama-server` `temp == 0.0` guard), Muse `to=commentary`, direct-variant metadata, and extreme-context KV/media-eviction items. |

### D. Closed & Removed Today (In Git History)

- **`docs/project/active/gemma4-31b-optimization.md`** — Opened in `4ba0af70` (`v2.0.537`), updated through `v2.0.544`, closed and `git rm`'d in `fdbaadab` (`v2.0.547`). Retrieve anytime via ``git show fdbaadab~1:docs/project/active/gemma4-31b-optimization.md``. Remaining deferred items moved to [./BACKLOG.md](./BACKLOG.md).

### E. Local-Only Research & Logs (`internal/`, gitignored — not in clean clones/worktrees)

- **`internal/research/2026-12-20_quantization_landscape_and_gemma4_wave3.md`** — Consolidated 3-part unversioned research report:
  - *Part 1:* Dec 2026 LLM/VLM quantization survey matrix (20+ methods across MLX, `mlx-lm`, `mlx-vlm`, `oMLX`, `ExLlamaV3`, `llm-compressor`, `vLLM`, `SGLang`, `mlx-swift-lm`, `coreai-optimization`, academic 2024–2026 papers).
  - *Part 2:* Gemma 4 31B Wave 3 `D=512` verify SDPA root-cause analysis, full microbenchmark tables (`stock` vs `ch1/ch2/ch3` vs `omlx` vs custom Metal prototypes), sliding `D=256` table, unclamped `block_size` sweep, and `perf_ab.py` raw results.
  - *Part 3:* 5-repo `coderef/` gap audit (`llm-compressor`, `vllm`, MLX `0.34.0`, `mlx-lm`, `sglang`) documenting 6 correctness/parity issues (with `git blame` origins), `sdpa_vector_2pass` `TK=2` register-spill root cause, `qmv_fast` tail-block unlock, `spin12` R1+R2-only GSM8K regression warning, and `8-bit K=5376` bandwidth analysis.
- **`internal/research/2026-12-20_research_walkthrough.html`** — Local-only full-numbers offline HTML edition (includes raw KL, `D=512` SDPA, `branch_crossover`, and `prefix_sdpa_31b` charts omitted from tracked `./2026-12-20_research_walkthrough.html`).
- **`internal/log/log_2026-12-20.md`** — Chronological raw session log for all today's workstreams, exact measurements, checkpoint swaps, eval pass counts, and cross-session handoffs.
- **Raw local measurement records (`data/perf/`, `data/chain_probe/`, `data/`):**
  - `data/perf/ab_gemma-4-31B-it-8bit_dense_prefill_20261220.json`
  - `data/perf/ab_gemma-4-31B-it-qat-4bit-g32_d512_chunk_20261220.json`
  - `data/perf/ab_gemma-4-31B-it-qat-4bit-g32_d512_default_sampling_20261220.json`
  - `data/perf/branch_crossover_20261220.json`
  - `data/perf/prefix_sdpa_31b_20261220.json`
  - `data/perf/eval_gemma-4-26B-A4B-it-qat-4bit-g32_20261220.jsonl`
  - `data/perf/eval_31b_qat_vs_8bit.jsonl`
  - `data/perf/logit_parity_31b_qat_vs_bf16_chat.json`, `data/perf/logit_parity_31b_qat_vs_8bit_chat.json`
  - `data/perf/logit_parity_26b_old_rtn_vs_bf16_chat.json`, `data/perf/logit_parity_26b_qat_vs_bf16_chat.json`
  - `data/perf/profile_gemma-4-26B-A4B-it-qat-4bit-g32_20261220.json`, `data/perf/profile_gemma-4-31B-it-qat-4bit-g32_20261220-082420.json`
  - `data/perf/wave3_bs{4,5,6,7}_20261220.json`
  - `data/vlm_parity_gemma4_31b_qat.json`, `data/vlm_parity_gemma4_26b_qat.json`

*(Note: `internal/research/2026-12-20_quantization_landscape_and_gemma4_wave3.md` was written as a local-only artifact. Its actionable code bugs are summarized in Section 4 below so agents in clean worktrees still see them.)*

---

## 3. Chronological Release & Commit Spine (2026-12-20)

| Commit | Version / Kind | Track | Summary |
| :--- | :--- | :--- | :--- |
| `51c1120c` | `v2.0.534` | Frontend | Mobile/iOS ergonomics, `--vvh` token, icon-only think toggle, CSS invariants, `createTailFollower`, open-fence fast path |
| `e5d5b067` | `v2.0.535` | Frontend | Wake-sync throttling, emit diffing, idle paint cuts, keyboard-aware `--vvh` dialogs |
| `21bdad7c` | `v2.0.536` | Gemma 4 / MLX | `DensePrefillQuantizedLinear` for M1/M2-class GPUs (`HEYLOOK_DENSE_PREFILL=0` off-switch), `moe_kernels._quantized_ok` fix |
| `4ba0af70` | `v2.0.537` | Gemma 4 / MLX | Drafter SWA `key_offset` + `slice_sliding_shared_kv` full-window fix; opened `gemma4-31b-optimization.md` |
| `048d63dd` | `v2.0.538` | Templates | Bundled creative chat-template library (22 variants, 5 families) + `scripts/chat_templates.py` |
| `113fbb40` | `v2.0.539` | Quant / MLX | Native pure-MLX `scripts/convert_mlx.py` + `scripts/logit_parity_probe.py` + lossless Gemma 4 31B QAT & nested `mtp/` |
| `62171781` | `v2.0.540` | Frontend | Live-browser e2e fixes (open-fence trailing newline, coarse `.btn--sm` specificity, `pin()` post-mutation) |
| `604d46c7` | `v2.0.541` | Templates | First-class `preserve_thinking` control + server-rendered chat-template preview/diff/badges |
| `3e84d07a` | `v2.0.542` | Gemma 4 / MLX | Pure-MLX `_d512_verify_chunk_size` causal verify SDPA chunking (`HEYLOOK_D512_VERIFY_CHUNK=0`) |
| `cc3bc404` | `v2.0.543` | Templates | System-prefix cache key fix, Qwen 4/tool-scope badges, one-click Apply/Reload, `scripts/chat_templates.py probe` |
| `7e289193` | `v2.0.544` | Quant / MLX | `scripts/_quant_ops.py` + `convert_mlx.py`: general `--mode ct`, pure-MLX `--mode oqe` (Metal LSQ + MACaQ), `mxfp4_ceil_x` / NVFP4 `4over6`, opt-in `--hadamard-rotate` |
| `3cd7e433` | `v2.0.545` | Frontend | Holistic `PARAM_META` parity across Settings/Presets/Loom, Dynamic Type form widths, armed variant-only Apply |
| `6765ad95` | docs | Templates | Added `template-sampling-diversity.md` |
| `d1df3753` | docs | Templates | Added [../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md](../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md) |
| `e6e528e9` | `v2.0.546` | Frontend | Unified new-doc sampler carry + `Carried: … [Reset]` bar, mobile-first `#/models -> Chat template` sheet, Chat de-clutter |
| `5866519f` | docs | Frontend | Documented reconciled sampler carry and Carried Reset bar |
| `fdbaadab` | `v2.0.547` | Gemma 4 / Quant | Closed Gemma 4 track; swapped lossless 26B-A4B QAT + `mtp/`; `256..131072` dense-prefill bounds; `HEYLOOK_OQE_METAL=0`; `speculative_argmax_from_hidden`; fixed `preserve_thinking` parity test |
| `9bbd90bc` | docs | Frontend | Added `frontend-unification.md` (closed `v2.0.558`) |
| `daf689d4` | `v2.0.548` | Templates | `sources[].summary`, preview `reasoning_effort` selector, pruned `22 -> 17` bundled variants, blueprint review fixes |
| `b006c441` | docs | Frontend | Tightened `frontend-unification.md` from cross-session review |
| `1fb58f87` | `v2.0.549` | Frontend | Moved `.cfg-tmpl-sheet*` out of applet `@scope`, `closedby: 'closerequest'`, missing `carriedBar.clear()` paths |
| `389f929b` | docs | Batching | Added `shared-prefix-batch-decode.md` (closed `v2.0.557`) |
| `afcd16ad` | docs | Batching / Index | Added [./2026-12-20_research_and_plans_index.md](./2026-12-20_research_and_plans_index.md) & linked in `CURRENT.md` |
| `e7570073` | docs | Batching / Index | Added self-contained offline [./2026-12-20_research_walkthrough.html](./2026-12-20_research_walkthrough.html) |
| `622097ff` | chore / docs | Frontend / Plans | Updated `purify.es.mjs` (`3.5.2`) in `vendor.json` & added `substrate-and-vision-hardening.md` |
| `5bb276ed` | `v2.0.550` | Docs / Hygiene | Retired `.claude/` scaffolding, slimmed `AGENTS.md`, modularized `docs/architecture/sharp_edges/` and `docs/wiki/` |
| `5ef88067` | `v2.0.551` | Templates / Samplers | Extracted `thinking_phase.py`, fixed `layer_cd.py` Muse `output_multiplier`, deleted `loop_cd.py` (`422`), added `ThinkingConfig.prefix` & `probe --vision` |
| `169780ed` | docs / tests | Frontend | Wave 0 complete: added `frontend/PRIMITIVES.md`, `tests/unit/test_frontend_js_invariants.py`, updated unification plan |
| `d717ef5b` | `v2.0.552` | Quant / `B > 1` / Vision | Closed `substrate-and-vision-hardening.md`; fixed all 6 Part 3 audit bugs, `B > 1` Wave 0 (`fork_cache`, `rope.py`, `qwen4`, `qmv_mma_min_rows`), and native VLM vision sizing parity |
| `9342dde5` | `v2.0.553` | Templates / MLX | Muse multi-token channel-hop `thinking.budget_tokens` and `thinking_loop_guard` on MLX |
| `8926141a` | `v2.0.554` | Docs / Hygiene | Modularized `docs/api_contract/` and `docs/api_integration/` with 40 KB size cap (`test_status_doc_size.py`) |
| `81e3d37c` | scripts / docs | Templates | Fixed `chat_templates.py probe` inproc import & `vision_cached_images` reporting; marked Wave 0 complete |
| `cea70cfa` | docs | Index | Refreshed index and offline HTML walkthrough to `v2.0.554` / `81e3d37c` |
| `0b985c7e` | `v2.0.555` | Templates / Samplers | Closed `template-sampling-diversity.md`: `(B, V)` reply-only `SS_XTC` + `Top-NSigma`, per-row Metal top-k `inv_temp[row]`, `db.py` `v8 -> v9` `presets.description`, structured `help`, sparse 12-preset `Knobs` catalog |
| `4c8dbf4b` | `v2.0.556` | Batching / API | `branch_runner.py`, `select_cache_rows` (+ `fork_cache` empty-list guards), `POST /v1/messages/branches`, `min_branch_batch_size = 2`, Loom `canBatchArms` |
| `cde02524` | `v2.0.557` | Batching / Metal | Closed `shared-prefix-batch-decode.md`: `ForkedPrefixKVCache`, 2-kernel Metal `shared_prefix_sdpa_lse` (`HEYLOOK_SHARED_PREFIX_SDPA=0`), `_BRANCH_ARM_KEYS` derived from `PARAM_META` |
| `f684ab42`..`e048fd52` | branch (11) | Frontend | Waves 1–4 of `frontend-unification.md`: `ctx.shell` + `ctx.onKey`/`ctx.listen`, `core/ui/{dialog,model-picker,document-settings,knob-help}.js`, Wave 3.1–3.5 splits, CSS layer cleanup, `xtc_threshold` `dependsOn`, and Wave 3 import fixes + static JS export/facade guards |
| `74e8ffa3` | `v2.0.558` | Frontend / Hardening | Closed `frontend-unification.md`: completed `chat/sidebar.js`, `preset-bar-logic.js`, `audio/{tts,stt,voices}.js`, `index.html` `?v=3.5.2` + modulepreloads, `canBatchArms` full-prefix guard, `BranchArmParams` parity test, `ForkedPrefixKVCache` SWA suffix compaction (`55/55` Chrome CDP E2E, `2,832` Metal tests; `origin/main` HEAD) |

---

## 4. Consolidated Cross-Track Findings, Verified Landmines & Open Bugs

### A. Part 3 5-Repo Audit Items — **ALL CLOSED in `d717ef5b` (`v2.0.552`)**

From `internal/research/2026-12-20_quantization_landscape_and_gemma4_wave3.md` Part 3:

1. **FIXED (`v2.0.552`) — Gemma 4 E2B/E4B mixed image+audio mask mismatch:** Unified `_uses_bidirectional_vision` across `chunked_prefill_policy` and `_make_masks` in `src/heylook_llm/models/gemma4/language.py`.
2. **FIXED (`v2.0.552`) — `_ExactGemma4Verifier` drops `per_layer_inputs`:** Forwarded `per_layer_inputs` (with cache-offset slice fallback) in `src/heylook_llm/models/gemma4/language.py`.
3. **FIXED (`v2.0.552`) — Bundled Qwen 3.5/4 `mtp.*` stripped before shard split:** Extracted raw `mtp.*` before `model.sanitize()` via `_prepare_bundled_mtp_for_conversion()` in `scripts/convert_mlx.py` (including Qwen 4 FP8 conversion, lazy load check, and `--hadamard-rotate` fail-closed guard).
4. **FIXED (`v2.0.552`) — `pad4` hardcoded `min_rows = 4`:** Added `apple_gpu_is_ultra()` and `qmv_mma_min_rows(bits, mode)` (`3 / 4 / 6`) in `src/heylook_llm/models/_primitives/capabilities.py`, wired via `_pad_and_project_qmv_mma` (`HEYLOOK_VERIFY_PAD4`) in `linear_kernels.py` and `verify_linear.py`.
5. **FIXED (`v2.0.552`) — `compressed-tensors` `pack_factor` on 3/5/6-bit:** Failed closed on `3/5/6`-bit `pack-quantized` in `unpack_ct_int32`, `_match_ct_weight_group`, and `convert_compressed_tensors` (`scripts/_quant_ops.py`); only `2/4/8`-bit proceed.
6. **FIXED (`v2.0.552`) — Divergent sibling NVFP4 `weight_global_scale` check:** `convert_compressed_tensors` now raises `ValueError` (pointing to `--nvfp4-dequant-fallback`) when `_SIBLING_FUSION_GROUPS` siblings carry divergent NVFP4 global scales.

### B. Dead Code & Sampler Traps (`template-sampling-diversity.md`)

- **FIXED (`v2.0.551`) — `loop_contrast` (`loop_cd.py`):** Deleted module & unit test, retired across frontend/E2E, and guarded via `422` in `MessageCreateRequest`.
- **FIXED (`v2.0.551`) — `layer_contrast` (`layer_cd.py`):** Replaced hand-copied head projection (fixing Muse 1.5 `output_multiplier`), pruned retired `mlx-vlm` model types to the 4 native families, and extracted `ThinkingPhaseSession` into `providers/common/thinking_phase.py`.
- **PARKED (`BACKLOG.md`) — `llama-server` `adaptive_p` trap:** `common/sampling.cpp` silently ignores `adaptive_target` unless `"adaptive_p"` is explicitly listed in `"samplers"`, and skips greedy fallback at `temp == 0.0` whenever `"adaptive_p"` is included.

### C. `B > 1` Landmines (`shared-prefix-batch-decode.md`) — **ALL CLOSED (`v2.0.552`–`v2.0.558`)**

1. **FIXED (`v2.0.552`) — `_run_mrope_kernel` contiguity (`rope.py`):** Added `mx.contiguous(x)` and `mx.contiguous(position_ids)` before indexing zero-stride views.
2. **FIXED (`v2.0.552`) — Qwen 4 `rope_deltas` & MoE guard (`qwen4/language.py`):** Tiled `delta` to `(batch_size, 1)` when `< batch_size`, and relaxed `Qwen4SparseMoeBlock.__call__` to `1 <= B * T <= WINDOW_MAX_ROWS`.
3. **FIXED (`v2.0.552` / `v2.0.556` / `v2.0.558`) — `QSAKVCache` 3D `index_position_ids` & `ForkedPrefixKVCache` (`caches.py`):** Handled axis-1 tiling inside `fork_cache(..., consume_donor=False)` with empty-list guards (`v2.0.556`), `select_cache_rows`, `ArraysCache.is_speculating` guard, fail-closed `TypeError`, and SWA suffix compaction once `suffix_len > max_size + step` (`v2.0.558`).
4. **FIXED (`v2.0.552`) — `pad4` scope (`linear_kernels.py` / `verify_linear.py`):** Generalized to flattened `M = B * T` against `qmv_mma_min_rows(bits, mode)` (documented scope: `head` and `FusedQuantizedLinears` with `out_rows >= 32768`; standalone `o_proj`/`down_proj` remain unwrapped).
5. **FIXED (`v2.0.558`) — Loom `canBatchArms` & `BranchArmParams` parity (`loom/runner.js`, `test_request_schema_parity.py`):** `canBatchArms` now compares every key outside `_BRANCH_ARM_KEYS`, and `BranchArmParams` is test-locked against non-thinking `REQUEST_SAMPLER_FIELDS` and `PARAM_META`.

### D. Important Empirical Cautions From Today

- **26B-A4B `router.proj` stays `8b g64`:** In-memory ablation proved keeping `router.proj` at `8b g64` outperformed BF16 against the BF16 QAT source; the residual floor comes from 1-ULP hidden-state sensitivity across 30 layers of discrete top-8-of-128 routing, not router quantization.
- **`DensePrefillQuantizedLinear` needs both floor and ceiling (`256..131072`):** Narrow 128-row MoE routers must stay on `qmm` so prefill and decode never flip discrete expert selections, while giant untied vocab heads stay off dense prefill to avoid transient multi-GB BF16 buffers.
- **Opt-in `--hadamard-rotate` caution:** `llm-compressor`'s empirical Qwen3 W4A16 benchmark reports that R1+R2-only (without runtime R4) regressed GSM8K and inflated tied checkpoints (`tie_word_embeddings=false`). Keep `--hadamard-rotate` strictly opt-in and benchmark before promoting.
- **Single-user 192 GB priorities:** Focus on bandwidth (`affine` + `bfloat16` scales: QAT 4-bit `g32`, `8b g64`, `oQe` 4/5/6-bit), single-stream MTP latency, and shared-prefix Loom batching (`B = 4..8` vs sequential MTP `B=1` baseline). Keep `w4a16-ct` re-downloads, runtime vision-shard eviction, KVarN/TurboQuant KV compression below extreme context, and local `qmv_fast` fork patches parked or skipped.

---

## 5. Consolidated Citations, Papers, Upstream PRs & Reference Codebases

### A. Academic Papers (arXiv & Conferences)

| Citation / ID | Title / Topic | Referenced In |
| :--- | :--- | :--- |
| [arXiv:2611.10649](https://arxiv.org/abs/2611.10649) | **MACaQ Flip-Refinement** (AAAI '27, Huawei CSL) — shrunk Gram `H + 3 * diag(H)` coordinate-descent code refinement | `scripts/_quant_ops.py`, `internal/research/2026-12-20_quantization_landscape_and_gemma4_wave3.md` |
| [arXiv:2607.24377](https://arxiv.org/abs/2607.24377) | **MXFP4 Universal Optimal Scaling (`ceil_x`, `c = 7.25`)** — data-free BF16 shared-exponent scaling | `scripts/_quant_ops.py`, [../mlx_conversion_guide.md](../mlx_conversion_guide.md) |
| [arXiv:2504.19874](https://arxiv.org/abs/2504.19874) | **TurboQuant** (Google Research) — rotated Lloyd-Max KV quantization (2–4b) | `internal/research/2026-12-20_quantization_landscape_and_gemma4_wave3.md` |
| [arXiv:2501.01005](https://arxiv.org/abs/2501.01005) | **Cascade / Split-Context Attention LSE Merge** (§2.2, `merge_attn_states`) | `shared-prefix-batch-decode.md` (closed `v2.0.557`), [../wiki/performance/mlx_and_hardware.md](../wiki/performance/mlx_and_hardware.md) |
| [arXiv:2403.10444](https://arxiv.org/abs/2403.10444) | **Lossless Block Verification** (Sun et al.) for speculative decoding | [../wiki/performance/mlx_and_hardware.md](../wiki/performance/mlx_and_hardware.md) |
| [arXiv:2407.01082](https://arxiv.org/abs/2407.01082) | **Min-P Sampling** — dynamic relative truncation threshold | [../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md](../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md) |
| [arXiv:2411.07641](https://arxiv.org/abs/2411.07641) | **Top-$n\sigma$** (ACL 2025) — temperature-invariant logit-space cutoff | [../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md](../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md), `template-sampling-diversity.md` |
| [arXiv:2503.24370](https://arxiv.org/abs/2503.24370) | **Thinking Intervention** (Wu et al., Mar 2025) — in-thought token steering | `template-sampling-diversity.md` |
| [arXiv:2510.12063](https://arxiv.org/abs/2510.12063) | **ThinkPilot** (Oct 2025) — training-free token-0 think-prefixes | `template-sampling-diversity.md` |
| [arXiv:2506.19143](https://arxiv.org/abs/2506.19143) | **Thought Anchors** (Macar et al., Jun 2025) — causal resampling of early CoT sentences | `template-sampling-diversity.md` |
| [arXiv:2510.01171](https://arxiv.org/abs/2510.01171) | **Verbalized Sampling** (Zhang et al., ICML 2026) — tail-candidate ideation diversity | `template-sampling-diversity.md` |
| [arXiv:2510.15061](https://arxiv.org/abs/2510.15061) | **Antislop / FTPO** (Paech et al., ICLR 2026) | `template-sampling-diversity.md` |
| [arXiv:2602.04896](https://arxiv.org/abs/2602.04896) | **Steering Externalities** (Xiong et al., Feb 2026) — why runtime steering stays in `apps/steering-lab/` | `template-sampling-diversity.md` |
| [arXiv:2606.00206](https://arxiv.org/abs/2606.00206) | **OverthinkPenalizer** — non-equivalent to logit bias under Gemma 4 `softcap` | `internal/research/2026-12-20_quantization_landscape_and_gemma4_wave3.md` |
| [arXiv:2612.02436](https://arxiv.org/abs/2612.02436) | **When Budget Forcing Fails** (Dec 2026) — `"Wait"` extensions add noise vs clean caps | `template-sampling-diversity.md`, [../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md](../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md) |

*(Additional methods surveyed without arXiv IDs in the notes: SpinQuant ICLR '25, QuaRot NeurIPS '24, FlatQuant ICML '25, OSTQuant ICLR '25, QEP NeurIPS '25, AutoRound / SignRoundV1-V2, Unsloth Dynamic 2.0, ParoQuant, FITQ, oQe/oQh, EXL3/QTIP/yaqa, SliM-LLM, BiLLM, ParetoQ, EoRA, LQER, Adaptive-P.)*

### B. Upstream Repositories, Docs & PR/Issue Citations

- **Quantization & Serving Docs:** [vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) · [vLLM docs](https://docs.vllm.ai) · [sgl-project/sglang](https://github.com/sgl-project/sglang) · [sgl-project org repos](https://github.com/orgs/sgl-project/repositories?type=all)
- **`ml-explore/mlx`:** `#2118` (Metal resource leak on stream teardown — `StreamPool` rationale), `#4294` (tiled 2-pass SDPA decode port in `omlx`), `#4860` / `#4890` / `#5100` (2/3/5/6-bit affine `qmv_mma` & aligned `qdot_safe` removal), `#5006` / `#5041` (FP32 intermediates in `mx.hadamard_transform`), `#5155` (SDPA short-context vector support), `#5177` (template parameter names in custom kernel cache keys), `#5178` (`MLX_ENABLE_INT8_QMM`, NAX-only), `#5182` (signed int32 overflow in SDPA window bounds), `#5195` (QR decomposition, `16ffd94a` overlay HEAD).
- **`vllm-project/vllm-metal`:** `#1576` (grouped GQA `h4` NAX SDPA prefill, parked in [./BACKLOG.md](./BACKLOG.md)).
- **`ggml-org/llama.cpp`:** PRs `#17927` / `#25830` (Adaptive-P), `#18675` / `#21551` (differential PEG autoparser), `#22645` (Top-$n\sigma$), `#25961` / `#28356` (`--reasoning-budget` + message).
- **`vllm` / `SGLang` / `oMLX`:** `vllm` PR `#37112` (`thinking_token_budget`); `sglang` `#51615` / `#51718` (Gemma 4 vision pooling padding/FP32, already clean in Heylook), `#52081` (SpecForge/vLLM DFlash unscaled Gemma 4 embeddings); `omlx` commits `6d4b7d53` (M3-class dense-prefill regression), `774b56b1` (higher MTP ceiling), `#900` / `#903` / `#934` (`BatchRotatingKVCache.merge()` overshoot), `#2057` / `#4385` (`oQ4e` LSQ refit).
- **Template & Parser Issues:** `huggingface/transformers#46561`, `transformers#35433`, `#40687`, `openvinotoolkit/model_server#4773`.

### C. Local Reference Checkouts Referenced (`coderef/` & Sibling Checkouts)

- `coderef/apple-mlx/mlx` (`16ffd94aa`), `coderef/apple-mlx/mlx-lm` (`0.31.4.dev131`), `coderef/apple-mlx/mlx-swift`, `coderef/apple-mlx/mlx-swift-lm`
- `coderef/omlx` (`0.8.7`), `coderef/exllamav3` (`1.7.5`, `4a6d9e2255`), `coderef/mlx-vlm` (`0.8.5`)
- `coderef/llm-compressor` (`6bb3b356b`), `coderef/vllm` (`82ff36623d`), `coderef/sglang` (`a879a02165`, outside default sandbox)
- `coderef/llama.cpp` (canonical checkout `18e1bd7e51`, `b13524`), `coderef/apple-coreai/coreai-optimization` (`0.5.0` / `0.5.1.dev0`)

---

## 6. Suggested Reading Order

- **For a human catching up in 10 minutes:**
  1. Open the self-contained visual walkthrough [./2026-12-20_research_walkthrough.html](./2026-12-20_research_walkthrough.html) in a browser (or scan Section 3 above).
  2. Read the **Executive Matrix** in `internal/research/2026-12-20_quantization_landscape_and_gemma4_wave3.md` (Part 1.1) and **Part 3.1** (open bugs).
  3. Skim [../wiki/performance/mlx_and_hardware.md](../wiki/performance/mlx_and_hardware.md) §2.8 (`shared-prefix-batch-decode.md`, closed `v2.0.557`).
  4. Skim [../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md](../research/2026-12-20_native_mlx_samplers_and_template_boundary_design.md) Section 4 (**Top 10 / Bottom 10**).
  5. Skim [../../frontend/PRIMITIVES.md](../../frontend/PRIMITIVES.md) (`frontend-unification.md`, closed `v2.0.558`).
- **For an agent resuming execution:**
  1. Read [./CURRENT.md](./CURRENT.md) (no active mini-projects remain) and the matching subsystem doc from Section 1 above.
  2. Check Section 4 above before touching `convert_mlx.py`, `gemma4/language.py`, `rope.py`, `qwen4/language.py`, `caches.py`, `linear_kernels.py`, `layer_cd.py`, or `loom/runner.js` (all 2026-12-20 tracks closed by `v2.0.558`).
  3. Check `internal/log/log_2026-12-20.md` only when you need exact historical numbers or command invocations.

---

## 7. Holistic Execution Sequence & Cross-Cutting System Invariants

### A. Stage A–D Execution Order (Single Metal GPU Owner on `main`)

1. **Stage A — DONE (`v2.0.552`):** Core substrate, all 6 `coderef/` audit items, all 4 `B > 1` Wave 0 landmines (`fork_cache`, `rope.py`, `qwen4`, `qmv_mma_min_rows`), and native VLM vision sizing parity (`image_max_tokens`, Gemma 4 `70..1120`, zero-resample short-circuits, `mediaSalt` grid check).
2. **Stage B — DONE (`v2.0.551`, `v2.0.553`, `v2.0.555`, `v2.0.556`):** `thinking_phase.py`, `loop_cd.py` deletion (`422`), `layer_cd.py` fix, `ThinkingConfig.prefix`, Muse multi-token channel-hop budgets, `probe --vision` / `--params`, `(B, V)` reply-only `SS_XTC` + `Top-NSigma`, `db.py` `v8 -> v9` `presets.description` + `help` metadata + sparse 12-preset `Knobs` catalog + [../sampling_and_steering_recipes.md](../sampling_and_steering_recipes.md), `branch_runner.py`, `POST /v1/messages/branches`, and Loom `canBatchArms`.
3. **Stage C — DONE (`v2.0.558`):** `frontend/PRIMITIVES.md`, `ctx.shell` + `ctx.onKey`/`ctx.listen`, `core/ui/{dialog,model-picker,document-settings,knob-help}.js`, all 7 monolith splits, CSS layer/scope cleanup, `?v=3.5.2` + modulepreloads, static JS import/facade invariants, `canBatchArms` full-prefix guard, `BranchArmParams` parity test, and `ForkedPrefixKVCache` SWA suffix compaction (`55/55` Chrome CDP E2E, `123/123` JS, `2,832` Metal tests).
4. **Stage D — DONE (`v2.0.557`):** Shipped `ForkedPrefixKVCache` + zero-copy 2-kernel Metal `shared_prefix_sdpa_lse` / `shared_prefix_cascade_attention` (runtime `uint32` `params` buffer, `HEYLOOK_SHARED_PREFIX_SDPA=0`, `SHARED_PREFIX_MIN_SAVED_KV_TOKENS = 4096`), verified end-to-end win and memory reduction on 31B QAT. Deferred watches (`gated_delta.py` `grid.y = batch`, lone-survivor MTP handoff, `DRY`, `Adaptive-P`, upstream MLX PRs) remain parked in [./BACKLOG.md](./BACKLOG.md).

### B. 5 Cross-Cutting System Invariants

1. **Heterogeneous Silicon Co-Residency:** Overlap zero-Metal-contention CoreAI ANE STT/embeddings with `POST /v1/cache/warm` (`open_final_user_turn: true`) while coordinating `PrefixCacheStore`, `VisionFeatureCache`, `branch_runner` fork headroom (`ram_fit.py`), and `mlx-audio` TTS under one unified-memory budget.
2. **Consumer & Ecosystem Contract Sync:** Sync `GET /openapi.json`, `/v1/capabilities`, [../api_contract.md](../api_contract.md), external `heylook-provider` client documentation, and sibling Swift client wire models whenever request or engine schemas evolve.
3. **5-Probe Promotion Scoreboard:** Gate checkpoints, kernels, templates, and samplers across `scripts/convert_mlx.py --verify`, `scripts/logit_parity_probe.py --check-dense-prefill`, `scripts/chain_probe.py --vision`, `scripts/chat_templates.py probe --vision`, and uncontended default-sampling (`temp > 0`) `scripts/perf_ab.py` + `tests/eval/run.py`.
4. **Dual-Track MLX Lifecycle:** Keep `pyproject.toml`/`uv.lock` on stable PyPI (`scripts/guard_stable_channel.sh`), centralize runtime capability probes in `src/heylook_llm/models/_primitives/capabilities.py`, and pair every custom Metal kernel or overlay dispatch rule with an `ENV_*` off-switch, fallback test, and upstream retirement condition.
5. **Truthful Runtime Telemetry & Health Advisories:** Surface active runtime behavior (`supported_soft_tokens`, zero-resample hits, `thinking_prefix`/`SS_XTC` stamps, shared-prefix KV reuse, checkpoint `health_warnings`) in `message_stop.performance` and `/v1/admin/models`.
