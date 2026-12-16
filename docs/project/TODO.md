# Persistent TODOs

Cross-session task backlog organized by priority.

*Last reviewed: 2026-12-15 (Wave 2D pruning at `v2.0.456`: removed 27 completed `[x]` items including completed Track 2 & Track 3; prior sweeps at `v2.0.436`, `v2.0.365`, `v2.0.221`, and `v2.0.154`).*

Older P2/P3 items live in [BACKLOG.md](./BACKLOG.md); active multi-day workstreams live in [CURRENT.md](./CURRENT.md) (`docs/project/active/`).

## Parked on Purpose (Trigger Conditions & Settled Design Constraints)

- [ ] **Step 2b -- `Qwen4 -> Qwen3-TTS` clause-onset prosody ridge probe (parked after `v2.0.353` / `v2.0.358`).** Decoupled from Step 2a's LLM-agnostic `prosody` / `prosody_end` wire controls on `POST /v1/audio/speech`. Revisit only if live `talking-head` sessions expose an expressive gap that explicit mood tags, intra-clause trajectories, and X-Ray sliders cannot bridge. Constraints if built: tap **non-thinking** clause-onset residuals rather than post-`</think>`, target the 8 post-prefix `prosody_axes` floats via a tiny linear/ridge probe so `TalkerPrefixCache` stays hot and wire values remain inspectable, and pre-dump Qwen4 activations offline rather than co-loading Qwen4 + TTS during probe fitting.
- [ ] **Step 3 Tier-2 -- Audio Conformer -> Qwen4 soft-token projector (parked after `v2.0.363`).** Skipped in favor of Tier-1: zero-Metal-contention CoreAI ANE STT running in parallel with Metal `POST /v1/cache/warm`, paired with stateless physical `acoustics` on `POST /v1/audio/transcriptions`. Feeding raw audio soft-tokens into Qwen4 on Metal would serialize STT behind Metal prefill, expand per-turn KV length, and risk ASR regressions on names and accents; revisit only if native omni-audio weights land upstream in `mlx-vlm`.
- [ ] **Standalone `heylookitsanllm-macos` HTTP server & SwiftUI parity beyond `v2.0.251` (parked while Python `heylookllm` is primary host).** `heylook-coreai-worker` is in lockstep with `v2.0.431` (`b125720`) for ANE STT, multi-bucket ANE `EmbeddingGemma 2`, interleaved `prompt_name` placement, and `video_windows.stride`, whereas the standalone Swift HTTP server/UI in `heylookitsanllm-macos` does not yet mirror `/v1/audio/speech` `Qwen3-TTS` prosody/voices, standalone Swift `acoustics`, or `/v1/cache/warm` + video blocks; only needed if serving directly from the standalone Swift app.

## From the 2026-12-05 Qwen4 bring-up (v2.0.300)

- **Qwen4 drafting after `bind_qwen4_hc_verify` (v2.0.302): `scripts/perf_ab.py` verdict in, drafting on (owner, 2026-12-05).** Drafted with the binding decodes faster than undrafted on `short`, `followup`, and `vision` (`internal/claude/perf/ab_Qwen4-35B-A3B-MLX-8bit_20261205-180614.json`). Not checked: a 4-bit copy, the eval bank with the drafter on, block sizes other than the default. Upstream's verify dispatch drifting from sequential decode is worth reporting (owner go-ahead).
- **Qwen4's chunking sensitivity: localized 2026-12-05, nothing to fix here.** Rounding noise flipping near-tied MoE expert picks, not a wrong computation (`sharp_edges.md`, Prompt cache). Not checked: the Qwen 3.5 MoE models.
- **`scripts/vlm_parity_probe.py` cannot certify Qwen4 either (explained 2026-12-05).** Same chunking sensitivity; the bound vision tower's output equals upstream's on the same pixels (`verify_trackb.log`).
- **An instrument for restores on a chunk-sensitive model.** `chain_probe.py` cannot certify Qwen4. The fixed-chunking comparison lives only in local `internal/claude/qwen4/restore_exact_q4.py`; whether it becomes a mode of `chain_probe.py` is an owner call.
- **Cartridges on Qwen4 are refused, not supported (v2.0.301).** `heylook cartridge build` raises on its sparse-attention cache and four-slot n-gram cache.

## Open Roadmap Items

### Upstream Convergence, Kernels & Speculative Decoding
- [ ] **Live 2-Mac speculative benchmark (`scripts/perf_ab.py`).** Run a clean `perf_ab.py` comparison on a 2-Mac pipelined model with and without its MTP/DFlash drafter and record in `internal/claude/perf/`.
- [ ] **Deferred `scripts/perf_ab.py` A/B measurement on `gemma-4-26B-A4B-it-8bit` and `gemma-4-31B-it-8bit` (`v2.0.247`).** Skipped during release by owner request; re-run with `--quiet-timeout 15` (`internal/claude/perf/gemma4_31b_26b_opt_2026-11-15.md`).
- [ ] **Parked / Left on the table -- Auto-computed `draft_max_context` crossover heuristic (`#2b`).** Left manual/explicit (`default=None`) because break-even context length depends on prompt domain acceptance rate, `draft_block_size`, and upstream MLX SDPA changes.
- [ ] **Parked / Left on the table -- Custom Metal / MLX C++ multi-query (`N=4..5`) split-K SDPA + MoE verify kernel (`#3a`).** Belongs in upstream `mlx` core rather than bespoke Metal kernels owned inside `heylook`. Upstream `ml-explore/mlx` watch: `vllm-metal #1576` grouped GQA (`h4`) NAX SDPA prefill vs MLX's current `h1` `sdpa_full_self_attention_nax` (**M5/NAX-only; does not fire on non-NAX Apple Silicon**, benefits Gemma 4, Qwen4, and Qwen3.8 on M5 once absorbed upstream).
- [ ] **Evaluate `vllm-metal #1476` JIT GDN decode / `Conv1d [linear_attn]` fusion on Qwen4.** Cleared the `scripts/mlx_profile.py` share gate on `Qwen4-35B-A3B-MLX-8bit` (local record in `internal/claude/perf/profile_Qwen4-35B-A3B-MLX-8bit_20261216-134718.json`); benchmark against native `PATCH_NATIVE_GDN` via `scripts/perf_ab.py` before carrying any new kernel.
- [ ] **Apple Silicon `prefill_step_size` sweep (`1024` vs `2048` vs `4096`).** Run `scripts/perf_ab.py` on Gemma 4 and Qwen4 MoE to check whether larger prefill chunks saturate unified memory bandwidth better without hurting peak memory.
- [ ] **Optional QoL — Per-request prefix-cache bypass (`cache_prompt: false`, `omlx #6430`).** Wire a clean cold-prefill bypass through `ChatRequest` -> `vlm_engine` -> `b1_runner` without clearing `PrefixCacheStore`.
- [ ] **Parked / Left on the table -- Tree / adaptive-`k` draft speculation (`#3b`).** High maintenance coupling when `draft_block_size` and `draft_max_context` already cover practical tuning.
- [ ] **Each loaded MLX model gets its own `APC_MEMORY_SHARE` of the working set (`v2.0.252`).** Moot at `max_loaded_models = 1` (default). Above 1, one model's idle store keeps its memory until unload or `monitoring_api.clear_caches`. Options: divide share by `max_loaded_models`, or clear idle stores before a load.

### Frontend
- Open frontend work (iPhone 17 Pro Safari device pass, `FB-01`, streaming battery cuts, remaining E2E coverage gaps, and `#/embeddings` live checks) is consolidated in [active/frontend-polish.md](./active/frontend-polish.md).
