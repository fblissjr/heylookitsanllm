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
- **Retire `PATCH_QWEN4_MOE_MTP`** when `mlx-vlm#2899` or `#2911` ships in the overlay: the contract test skips with a message saying so.
- **The PyPI pin does not load `qwen4_moe`.** The model serves only with the overlay until the pin moves.
- **Cartridges on Qwen4 are refused, not supported (v2.0.301).** `heylook cartridge build` raises on its sparse-attention cache and four-slot n-gram cache.
- **`tests/unit/test_qsa_prefix_cache.py`**: tracked for folding in Wave 5 of [active/repo-cleanup.md](./active/repo-cleanup.md).

## Open Roadmap Items

### Upstream Convergence, Kernels & Speculative Decoding
- [ ] **Live 2-Mac speculative benchmark (`scripts/perf_ab.py`).** Run a clean `perf_ab.py` comparison on a 2-Mac pipelined model with and without its MTP/DFlash drafter and record in `internal/claude/perf/`.
- [ ] **Deferred `scripts/perf_ab.py` A/B measurement on `gemma-4-26B-A4B-it-8bit` and `gemma-4-31B-it-8bit` (`v2.0.247`).** Skipped during release by owner request; re-run with `--quiet-timeout 15` (`internal/claude/perf/gemma4_31b_26b_opt_2026-11-15.md`).
- [ ] **Parked / Left on the table -- Auto-computed `draft_max_context` crossover heuristic (`#2b`).** Left manual/explicit (`default=None`) because break-even context length depends on prompt domain acceptance rate, `draft_block_size`, and upstream MLX SDPA changes.
- [ ] **Parked / Left on the table -- Custom Metal / MLX C++ multi-query (`N=4..5`) split-K SDPA + MoE verify kernel (`#3a`).** Belongs in upstream `mlx` core rather than bespoke Metal kernels owned inside `heylook`.
- [ ] **Parked / Left on the table -- Tree / adaptive-`k` draft speculation (`#3b`).** High maintenance coupling when `draft_block_size` and `draft_max_context` already cover practical tuning.
- [ ] **Each loaded MLX model gets its own `APC_MEMORY_SHARE` of the working set (`v2.0.252`).** Moot at `max_loaded_models = 1` (default). Above 1, one model's idle store keeps its memory until unload or `monitoring_api.clear_caches`. Options: divide share by `max_loaded_models`, or clear idle stores before a load.

### Mobile, Dark-Mode & Embeddings Workbench
- [ ] **Phase 4 Steps 6–7 (Token sweeps & Safari 27 scroller check):** scroller ownership check on Safari 27 + off-grid spacing/radius sweep for Step 7 (Graphite palette evaluation).
- [ ] **Live browser verification & expanded evaluation sets (`#/embeddings`):** run Compare and Embedding Lab across audio/video and larger multimodal corpora on MLX and GGUF embedding models.

## From the 2026-11-24 frontend review (v2.0.279)

Open defects are tracked in [frontend_open_bugs.md](./frontend_open_bugs.md).

- [ ] **Runaway scroll on editor focus (iPhone): a trial is in, not a confirmed fix** (P1). Owner report: in a very long conversation, focusing an in-place message editor scrolls the view up without stopping until Send is tapped (`sharp_edges.md`, "Scroll anchoring"). `v2.0.279` opts `html`, `#main`, and every `textarea` out of scroll anchoring. To close: reproduce before and after on the phone.
- [ ] **Port what the removed E2E suites held, as changes reach each area** (P2). `tests/e2e/README.md` ("What was removed, and where it is") has the list and commit. First, in order: message list reconciled rather than rebuilt, tail-follow across a mid-stream viewport change, and the paint-cost instrument the battery phase needs.
- [ ] **Left on purpose (do when touched):** the Models applet rebuilds every row and the open config editor on any action (nothing breaks, rarely used on the phone).
- [ ] **Confirm on the phone** (`v2.0.282` was checked in Chrome only): Return gives a newline; tap boxes feel right on message actions; the Load strip for a cold model does not crowd the bar at the owner's text size; the scrim; removing `html.tab-hidden` changed nothing visible.
- [ ] **Remaining battery cuts (wait for phone baseline):** the thinking trace as one growing text node, and the per-paint sanitize/re-parse of the streaming tail (the other two cuts — redundant warm-turn `refreshLoadedIds()` and whole-thread `mixedModels` signature churn — shipped in `v2.0.439`).
