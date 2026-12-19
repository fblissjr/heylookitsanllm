# Wave 3B & Architectural Hardening (`mlx-vlm` Exit + Frontend P0–P4)

- **Status:** Active
- **Started:** 2026-12-19
- **Baseline:** `v2.0.518` (`914d321a`)

## Goal & Done Criteria

Align `heylookitsanllm` with the revised `VISION.md` Principle 6 (two-tier model boundary: owned daily-driver families directly on `mlx` + `_primitives/`, zero-patch day-0 adoption via `llama.cpp` and optional `ml-explore/mlx-lm` / isolated sidecars), sever `mlx-vlm` from core dependencies, close the frontend P0–P4 audit findings (especially iOS 27.3 / iPhone 17 Pro & keyboard accessibility), and enforce invariants deterministically.

Done means every wave below is checked off with its verification gates passing, `mlx-vlm` is absent from `pyproject.toml` and `src/heylook_llm/`, and all unit, contract, and E2E suites are green.

## Owned Scope & Coordination

- **Track A (Frontend Waves F1–F4 + `VISION.md` / `docs/project/`):** `frontend/**`, `tests/e2e/**`, `tests/contract/test_frontend_mounts.py`, `tests/unit/test_frontend_*`, `VISION.md`, `docs/project/**`.
- **Track B (Backend Waves B0–B4 + B3B — coordinated with parallel session):** `src/heylook_llm/models/**`, `src/heylook_llm/providers/**`, `src/heylook_llm/{memory,coreai_router,tool_calling,reasoning_parser,thinking_controls,capabilities}.py`, `tests/unit/**`, `tests/contract/**`.
- Single-owner rule on `CHANGELOG.md`, `src/heylook_llm/__init__.py`, `docs/project/CURRENT.md` (serialized at commit time); leave unstaged `uv.lock` untouched until Wave B3B.

## Open Decisions

- **Wave B3B edge touchpoints:** MLX `embedding_gemma2` (port onto `models/` vs CoreAI ANE + GGUF) and text diffusion (`stream_diffusion_generate`: port/sidecar vs delete).
- **Wave B4 schema & contract cleanup:** `db.py` additive `ALTER TABLE` rule alignment vs `PRAGMA user_version` recreate; coordinated `POST /v1/telemetry/events` & `DELETE ?after=` retirement check against `heylookitsanllm-macos`.

## Waves

### Track A — Frontend Hardening & iOS 27.3
- [x] **Wave F1 (P0 blockers) (`v2.0.519`):** `prompt-section.js` `flushNow` Clear/Cancel persistence; `shell.css` landscape Dynamic Island safe-area insets; Chat `.conv-item` keyboard accessibility & `:focus-within`; `anatomy/index.js` `renderHeaderStatus()` crash fix. Gate: `node --test tests/e2e/*.test.mjs` (89/89) + `cd tests/e2e && node run.mjs` (53/53).
- [x] **Wave F2 (Core primitives & P1/P2 wiring) (`v2.0.519`):** `settings-panel.js` `Off` clearing `reasoning_effort` + `settings.js` `toMessagesParams`/`bindDocument` PUT serialization; `utils.js` `createEl` skipping `undefined`/`null`; `shell.js` View Transition `navToken` guard, 401 hash retention, `ensureStyle` promise map; `context-select.js` WebKit `input` commit & `beforeCustom` guard; `streaming.js` pre-aborted `sleep`/EOF/multi-line `data:`; `drawer.js` & `anatomy` light-dismiss; `hotkeys.js` modal guard; `anatomy` `activate(ctx, intent)` + `api.js` routing; `presets` import matching `external_key` first; `server.js` `updateAdminRow` cache guard; `models` `Configure`/`Close` & server cache sync; `perf` error notes & `keepalive` retention flush. Gate: 89/89 Node + 114/114 pytest + 53/53 Chrome CDP E2E green.
- [x] **Wave F3 (Battery, Jetsam & iOS 27.3) (`v2.0.521`):** 180s mic auto-teardown + pre-`getUserMedia` `AudioContext` unlock + suspended-drain escape; Loom `thumbDataUrl` retention, `syncStreamingTail` incremental append + measure-before-write, non-image drop guard, multi-fork resume-drop halt, and landscape single-pane rule; unified HEIC/HEIF classifier; Chat `Load failed` recovery backoff (`REMOTE_WATCH_MAX_MS=25000`); pointer-gated `autofocus`; expanded `<44px` coarse touch targets + `[contenteditable]` `16px` zoom floor; milestone-only STT `aria-live`.
- [x] **Wave F4 (UX & Contrast) (`v2.0.521`):** Deepened light `--warn` (`L=0.50`, emptying `KNOWN_LIGHT_MISSES`); dark-mode Anatomy `--anat-heat-pct: 28%` + `test_anatomy_dark_heatmap_tones_meet_text_floor()` + `.chart-hit:focus-visible` SVG ring; Embeddings `--accent` hit ink; in-spec `color-mix` Perf bars; Chat rotating `.thinking` chevron, `45dvh` mobile cap, `-4px` thumb badge inset, and `aria-current="true"` sync on in-place row switch; Switcher Tab+`Enter` fix; `armedConfirm` `aria-label` warning. Gate: 92/92 Node + 115/115 pytest + 53/53 Chrome CDP E2E + independent Visual QA Verifier **PASS** on 9 desktop/iPhone 17 Pro stills & 3 `.1fps` clips. *(Optional minor follow-ups noted by visual QA: larger `.thinking` chevron, compact touch `.chat__jump-btn`, collapsed landscape cold-model bar, and mobile-neutral Loom empty-root copy.)*

### Track B — Backend Architecture & Wave 3B (`mlx-vlm` Exit)
- [x] **Wave B0 (Telemetry, Flakes & 4-bit Native Routing) (`v2.0.520`):** Fix `MLXProvider.get_metrics()` (`_heylook_b1_cache` -> `PrefixCacheStore`) and `MemoryManager._prompt_cache_stats()` (`"total_bytes"`); sever socket before `DELETE` in `coreai_router.py` + deterministic `accepted.set()` and ordering test in `test_track3c_audio_and_coreai_workers.py`; defer collection-time Metal checks via `tests/helpers/metal.py` in 4 test files; route 4-bit `qmv_multi`/`qmv_fused`, unmasked `decode_quantized_argmax`, and unmasked Qwen4 greedy/verify argmax onto native `mx.quantized_matmul` + `mx.argmax` with pure-MLX `T in (2, 3)` pad-to-4 `quantized_head_logits`. Gate: sandboxed + full Metal `pytest` green, Wave B1 micro-benchmarks + `scripts/perf_ab.py` captured in `internal/log/log_2026-12-19.md`.
- [x] **Wave B1 (Kernel Reckoning & Dead-Code Sweep) (`v2.0.523`, plus `v2.0.522` upstream kernel ports):** Retired `_hoisted_8bit_qmv_kernel` and all 12 legacy affine/NVFP4 kernels in `verify_linear.py` (replaced by native `mx.quantized_matmul` + pure-MLX `T in (2, 3)` `pad4` in `quantized_head_logits`, `FusedQuantizedLinears.project_raw`, and `target_verify_quantized_argmax`, retaining exact singleton verify for opt-in/HC oracle); added `Qwen4LanguageModel` load-time sibling fusion (`_fused_in_proj_4`, `_fused_qkv`, `_fused_gate_up`); verified `_mrope_apply_kernel` (added `HEYLOOK_MROPE_KERNEL` off-switch + 4-bar parity/launch-count test) and `_DFLASH2_CONV_KERNEL` on MLX `0.33.0`, alongside `v2.0.522`'s `gdp.py`/`qsa_kernel.py`/`sparse_attention.py` ports and existing 4-bar `mxfp4.py`/`moe_kernels.py` suites; deleted 8 zero-caller `mlx_vlm_adapter.py` wrappers and `scripts/worker_node.py` `coderef/` fallback. Gate: full Metal `2,679/2,679` pytest, sandboxed `30 passed / 42 skipped`, survivor micro-benchmarks + `Qwen4-35B` `perf_ab.py` logged in `internal/log/log_2026-12-19.md`.
- [ ] **Wave B2 (Native Protocols):** Expand `models/_primitives/protocol.py` + `caches.py` + declarative `models/registry.py`; migrate `vision_feature_cache.py`, `dflash_runtime.py`, `b1_runner.py`, `prefix_cache.py`, `speculative_session.py` off private attrs and per-family branches.
- [ ] **Wave B3A (Engine Symmetry & `mlx_provider.py` Split):** Decompose `mlx_provider.py` (<500 LOC); unify MLX/GGUF tool/choice/channel-hop/cache/OOM gates, static+observed `describe`, `SchemaParamCodec`, and `_BufferedChannelParser`; add `FakeGGUFProvider` to contract suite.
- [ ] **Wave B3B (Complete `mlx-vlm` Removal):** Own streaming detokenizers, `StoppingCriteria`, LoRA loader, `vlm_inputs.py`, and native tool parsers; settle `embedding_gemma2` & diffusion; wire Tier-2 adoption seam (`llama.cpp` + optional `mlx-lm`/sidecar); delete `mlx_vlm_adapter.py`, `mlx_vlm_patches.py`, `qwen3_5_runtime.py`, `gemma4_runtime.py`, `qwen4_moe_kernels.py`, remove `mlx-vlm` from `pyproject.toml`, enforce zero `mlx_vlm` imports in `src/`.
- [ ] **Wave B4 (Enforcement, Schema Hydration & KB Truth):** Add `test_arch_invariants.py`; close hook fail-open gaps; track generic pre-commit checks in `scripts/hooks/`; unload-safe `/image-plan`; hydrate `frontend/js/settings.js` from `/v1/presets/schema`; reconcile `docs/wiki/`, `docs/api_contract.md`, `docs/architecture/sharp_edges.md`, `frontend/DESIGN.md`, `AGENTS.md`, `scripts/README.md`.

## Exit Rule

Delete this file (`git rm docs/project/active/wave3b_mlx_vlm_exit.md`) and its row in [../CURRENT.md](../CURRENT.md) in the closing commit; move any consciously deferred items to [../BACKLOG.md](../BACKLOG.md).
