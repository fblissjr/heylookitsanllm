# Wave 3A — Native `B=1` MLX Model & Drafter Ownership

- **Status:** Active
- **Started:** 2026-12-17
- **Baseline:** `v2.0.498` (`dd9835db`)

## Goal & Done Criteria

Own daily-driver MLX model and drafter architectures natively under `src/heylook_llm/models/` composed over reusable `B=1` primitives (`src/heylook_llm/models/_primitives/`), while keeping `src/heylook_llm/providers/common/mlx_vlm_adapter.py` as the day-0 fallback zoo for all other checkpoints and `HEYLOOK_NATIVE_MODELS=0` as a runtime switch for upstream A/B verification.

Done means every active wave's model and drafter passes synthetic `.safetensors` numerical parity against `HEYLOOK_NATIVE_MODELS=0` (including vision, speculative verify/rollback, and `PrefixCacheStore` snapshots), keeps zero direct `mlx_vlm` imports inside `src/heylook_llm/models/**`, clears the full backend/contract/JS/lint/hygiene suites, and passes live checkpoint `perf_ab.py` / `vlm_parity_probe.py` parity when Metal is idle.

## Owned Scope & Coordination

- **Owned:**
  - `src/heylook_llm/models/**` (two-tier registry, `_primitives/`, and per-family modules)
  - `src/heylook_llm/providers/mlx_provider.py`, `src/heylook_llm/providers/mlx_describe.py`
  - `src/heylook_llm/providers/common/{mlx_vlm_adapter,prefix_cache,loader_routing,mlx_pipeline,qwen3_5_runtime,dflash_runtime}.py`
  - `src/heylook_llm/applets/anatomy_capture.py`
  - `tests/unit/test_native_qwen4.py`, `tests/unit/test_mlx_decoupling_boundary.py`
- **Coordination:**
  - Live server `:42193` currently hosts `Qwen4-35B-A3B-MLX-8bit-e4bit` for active sessions. Hold all live 35B Metal `perf_ab.py` and `vlm_parity_probe.py` runs until `:42193` is stopped/idle.
  - Keep `engine.runtime.value == "mlx-vlm"` on the wire for OpenAPI/frontend compatibility; surface native ownership in `engine.runtime.source`, load logs, and `_heylook_native_*` binding stamps.

## Open Decisions

- None blocking Waves `3A-0` and `3A-1`.
- Wave `3B` (removing `mlx-vlm` from `pyproject.toml`) remains out of scope and parked in [../BACKLOG.md](../BACKLOG.md) pending an explicit edit to `VISION.md` Principle 6.

## Waves

### Wave `3A-0` — Loader Seam & Shared `B=1` Primitives
- [x] Extend `src/heylook_llm/providers/common/mlx_vlm_adapter.py` with format-independent processor, RoPE, SDPA, rollback, and row-invariant verifier resolvers.
- [x] Add `src/heylook_llm/models/_primitives/` (`protocol.py`, `caches.py`, `fp8.py`, `loader.py`, `rope.py`, `gated_delta.py`, `moe.py`, `vision_qwen.py`, `verify_linear.py`, `mtp.py`, `dflash.py`) with zero direct `mlx_vlm` imports.
- [x] Add `src/heylook_llm/models/{__init__,registry}.py` with `HEYLOOK_NATIVE_MODELS` (default on) and truthful load/provenance reporting.

### Wave `3A-1` — Native `Qwen4` Family + Drafters (`qwen4_exp_mtp`, `dflash2`)
- [x] Add `src/heylook_llm/models/qwen4/` (`config.py`, `qsa_kernel.py`, `ple_storage.py`, `language.py`, `model.py`, `mtp.py`) covering `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4`, and `qwen4_text` plus `qwen4_exp_mtp` (standalone & bundled) and `dflash2` (including causal sliding-window `is_causal=True`).
- [x] Wire `mlx_provider.py`, `mlx_describe.py`, `prefix_cache.py`, `loader_routing.py`, `mlx_pipeline.py`, `qwen3_5_runtime.py`, `dflash_runtime.py`, and `applets/anatomy_capture.py` (removing `applets/anatomy_capture.py` from `_ALLOWED_MLX_VLM_IMPORTERS`).
- [x] Add `tests/unit/test_native_qwen4.py` covering synthetic `.safetensors` parity (`HEYLOOK_NATIVE_MODELS=1` vs `0`) across dense/sparse QSA, PLE, vision/M-RoPE, speculative verify/rollback, `PrefixCacheStore` snapshots, dense/text-only/FP8/`mlx-lm` sanitizers, `qwen4_exp_mtp`, `dflash2`, and anatomy detection.
- [x] **Live Metal Gate:** Verified on `Qwen4-35B-A3B-MLX-8bit-e4bit` (with paired `Qwen4-35B-A3B-MLX-8bit-mtp`) once `:42193` went idle: uncontaminated `scripts/perf_ab.py` (`HEYLOOK_NATIVE_MODELS=0` vs `1`, 2 rounds x 2 reps across `short,long,followup,vision`) returned `overall: free lunch` (faster prefill TTFT on `long` and `followup`, decode throughput and peak memory within noise at matched tokens/round, fused MoE active on all target + MTP blocks, zero monkeypatches; local record `data/perf/ab_Qwen4-35B-A3B-MLX-8bit-e4bit_20261217-161704.json`). `scripts/chain_probe.py` matched 4/5 hops verbatim on native vs 2/5 on upstream (`data/chain_probe/chain_Qwen4-35B-A3B-MLX-8bit-e4bit_20261217-160358.json` vs `160436.json`); `scripts/vlm_parity_probe.py` matched upstream's `generate_step` reference verbatim on case 1 with `NEAR-TIE` and `equals_cold_run=true` on cached-feature cases (upstream also flagged the same case-1 margin).

### Wave `3A-2` — Native `Gemma 4` + Drafters *(Pending)*
- [ ] Port `gemma4`, `gemma4_text`, `gemma4_unified`, `gemma4_assistant`, and `gemma4_dspark` onto `src/heylook_llm/models/gemma4/` (folding `gemma4_runtime.py` + `gemma4_vision.py`, dropping unused audio tower).

### Wave `3A-3` — Native `Qwen3.5` / `Qwen3.8` + MTP *(Pending)*
- [ ] Port `qwen3_5`, `qwen3_5_moe`, `qwen3_5_text`, `qwen3_5_moe_text`, and `qwen3_5_mtp` onto `src/heylook_llm/models/qwen3_5/` reusing `_primitives/{gated_delta,moe,vision_qwen,mtp}`.

## Exit Rule

When the active waves are complete, delete this file (`git rm docs/project/active/wave-3a-native-models.md`) and remove its row from [../CURRENT.md](../CURRENT.md) in the closing commit. Move any consciously deferred wave back to [../BACKLOG.md](../BACKLOG.md).
