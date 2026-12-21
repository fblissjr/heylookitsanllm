# Backlog

Parked designs, upstream watches, and lower-priority follow-ups (not read at session start; search before starting work in an area). Pruned at `v2.0.481` to remove retired DuckDB/`models.toml`/`BatchGenerator`/`frontend v3` archaeology.

## Parked on Purpose (Trigger Conditions & Settled Constraints)

- [ ] **`Qwen4 -> Qwen3-TTS` clause-onset prosody ridge probe (parked after `v2.0.353`/`v2.0.358`).** Decoupled from LLM-agnostic `prosody`/`prosody_end` controls on `POST /v1/audio/speech`. Revisit only if live `talking-head` sessions expose an expressive gap explicit mood tags and trajectories cannot bridge. Constraints: tap non-thinking clause-onset residuals, target the 8 post-prefix `prosody_axes` floats via a linear/ridge probe so `TalkerPrefixCache` stays hot, and dump activations offline.
- [ ] **Audio Conformer -> Qwen4 soft-token projector (parked after `v2.0.363`).** Skipped in favor of zero-Metal-contention CoreAI ANE STT running in parallel with Metal `POST /v1/cache/warm` + stateless `acoustics`. Revisit only if native omni-audio weights land upstream in `mlx-vlm`.
- [ ] **Fixed-chunking restore probe for chunk-sensitive MoE models (`Qwen4`).** `scripts/chain_probe.py` cannot certify Qwen4 due to near-tied MoE rounding; the fixed-chunking check lives in local `internal/claude/qwen4/restore_exact_q4.py`. Promote into `chain_probe.py` only if needed.
- [ ] **Auto-computed `draft_max_context` crossover heuristic.** Left manual/explicit (`default=None`) because break-even context length depends on domain acceptance rate, `draft_block_size`, and upstream MLX SDPA changes.
- [ ] **Custom Metal / MLX C++ multi-query split-K SDPA + `vllm-metal #1576` NAX SDPA watch.** Belongs in upstream `ml-explore/mlx` rather than bespoke kernels here (`vllm-metal #1576` grouped GQA `h4` NAX SDPA prefill is M5/NAX-only).
- [ ] **Upstream `ml-explore/mlx` watches (Gemma 4 optimization track closeout, `v2.0.547`).** `D=512` `sdpa_vector_2pass` threadgroup occupancy cap on earlier non-NAX Apple GPU generations (currently handled in-repo via query chunking in `models/_primitives/attention.py`) and 4-bit `qmv_fast` `K % 256 == 0` alignment for undrafted `T=1` decode (`K=5376`; moot under MTP drafting where target projections take `qmv_mma`).
- [ ] **Extreme-context full-attention KV compression & mid-session media-shard eviction (parked after `v2.0.547`).** `Affine4`/`Affine8` or deferred-Hadamard KV compression for full-attention layers and releasable media shards are deferred until `128k+` full-attention KV bandwidth or tight-RAM hosts justify the lifecycle complexity; `models/gemma4/dspark.py` stays ready if a 31B DSpark drafter ships.
- [ ] **Multi-model `APC_MEMORY_SHARE` budgeting (`v2.0.252`).** Moot at default `max_loaded_models = 1`. Above `1`, each loaded MLX model currently claims its own `APC_MEMORY_SHARE`; divide share by `max_loaded_models` or clear idle stores before load if `> 1` becomes common.
- [ ] **Streaming battery / paint-cost instrumentation (`paint_cost.mjs`).** Port `git show 310c7ac4:tests/e2e/paint_cost.mjs` onto `tests/e2e/lib/cdp.mjs` only if real-phone battery/heat telemetry justifies refactoring thinking-trace DOM growth or streaming-tail sanitization.
- [ ] **Deferred sampler & template enhancements (`template-sampling-diversity.md` closeout, `v2.0.555`).** Host-token Z-algorithm `DRY` penalty, `Adaptive-P` (remembering `llama-server`'s `common/sampling.cpp` silently skips greedy fallback at `temp == 0.0` when `"adaptive_p"` is in `"samplers"`), Muse `to=commentary` routing metadata, and non-comment direct-variant chat-template metadata.
- [ ] **Deferred shared-prefix batch enhancements (`shared-prefix-batch-decode.md` closeout, `v2.0.557`).** Batched `gated_delta.py` `grid.y = batch` Metal kernel for `B > 1` hybrid recurrent models (`Qwen3.5`/`Qwen4`), and lone-survivor MTP handoff when `B_active` compacts down to `1` inside `branch_runner.py`.

## Open Follow-Ups

### Inference & Providers
- [ ] **GGUF `Continue` on Gemma 4:** Compare `llama-server`'s `/apply-template` for history + generation prompt vs continuation render (MLX fixed Gemma 4's empty thought channel in `v2.0.85`).
- [ ] **Gemma 4 E2B/E4B mixed image+audio `_make_masks` guard:** Suppress the bidirectional vision overlay in `Gemma4TextModel._make_masks` when audio tokens (`mm_token_type_ids == 3`) are present in the same prompt (matching `chunked_prefill_policy`; not triggered on 26B-A4B or 31B where `audio_config` is null).
- [ ] **`Qwen3.8-Flash-Next` split `MTP/` drafter:** Lacks `token_embd.weight` so `llama-server` cannot load it; drop `unset = ["draft_model_path"]` from its `model.heylook.toml` once upstream supports split heads.
- [ ] **`mlx_vlm_supports` import-failure distinction:** Distinguish an import/environment error from an unregistered `model_type` so an install issue does not silently drop `vision` capability on `loader=auto` models.
- [ ] **Intermittent Metal fault cascade under heavy load-unload churn:** Investigate `kIOGPUCommandBufferCallbackErrorSubmissionsIgnored` cascade observed under repeated load/unload churn; candidate mitigation is detecting the fault signature and surfacing a restart hint.
- [ ] **List-form `chat_template` handling:** Decide whether `_read_embedded_template` picks the `"default"` entry from HF's `[{"name", "template"}]` list format or logs the list case explicitly.
- [ ] **Coordinated removal of `config.vision` mirror:** Migrate remaining readers (`capabilities.py`, `model_importer.py`, `loader_routing.py`) to `modalities`, then remove the derived `vision` bool mirror in one coordinated change.

### Observability, Presets & Tooling
- [ ] **Observability signals:** Thread `modalities` dimension into `request_complete`, and add a never-stops health signal for models consistently hitting `stop_reason=length`/`abort`.
- [ ] **Small backend config/schema nits:** Serialize `extra_args` `items` type in OpenAPI; allow `null` clearing of top-level `description`/`tags`; warn when `$HEYLOOK_LLAMA_SERVER` points at an older build than the default; consider `-t`/`--threads` and `n_gpu_layers` `"auto"`/`"all"`.
- [ ] **Local `data/conversations.db` preset curation (owner-driven):** Review app-owned presets missing `external_key` and legacy `bundle` presets to migrate or prune.
- [ ] **Long-base `Base + Add-on` prefill measurement:** Measure TTFT with `scripts/perf_ab.py` on long composable stacks before considering open-system-turn boundary snapshots.
- [ ] **CI/CD pipeline:** Add GitHub Actions workflows (`.github/workflows/test.yml`, `lint.yml`) if public CI is wanted.
- [ ] **Does calibration beat plain rounding on our MoE builds? (owner deferred 2026-12-21)** Build Qwen 4 35B-A3B with `scripts/convert_mlx.py --mode oqe --oqe-refine --recipe moe_8_4 --imatrix-path <file>`, the same layout as the existing `8bit-e4bit` build (core layers 8-bit, routed experts 4-bit), then run `scripts/logit_parity_probe.py` on it and on the `e4bit` build against the full-precision checkpoint. Same size and speed, so any KL or top-1 gap is calibration alone. Needs the full-precision checkpoint downloaded. Only if calibration wins: try `moe_8_4_down6` / `moe_8_5` from the saved imatrix, then Gemma 4 26B from Google's regular `-it` checkpoint against its QAT 4-bit build. Reconverting Gemma does not change vision: the vision encoder is identical in the regular and QAT checkpoints (`data/perf/gemma4_vision_qat_vs_regular_20261221.*`), and every local build keeps it at bf16.

### Templates, Thinking & Sampling (lost at the 2026-12-20 plan close)
- [ ] **Keep only the last N turns' thinking.** A middle setting for `preserve_thinking`, raised 2026-12-20 and never recorded: replay thinking from the most recent one or two assistant turns and drop older ones. Needs either bundled templates that read an integer (generated by `scripts/chat_templates.py`) or a server-side strip before rendering; check prefix-cache reuse across turns.
- [ ] **Loom reply-opening pre-fills.** Pre-fill the first one to three tokens of a reply (a quote mark, a dash, a name, a verb) to break the model's stock openings, sent as a trailing assistant turn, which `/v1/messages` already treats as a continuation. Measure with the probe's `unique_openings`.
- [ ] **Snapshot prefix cache at thinking-close.** Save an APC checkpoint when a reasoning block closes so `preserve_thinking: true` reuses prior thinking even on templates whose close formatting differs slightly from generation (including stock Gemma 4).

### MLX Runtime Decoupling — Deferred Wave 3 Horizons (post-`v2.0.477`)
*(Wave 3B promoted to `docs/project/active/wave3b_mlx_vlm_exit.md` after explicit `VISION.md` Principle 6 update.)*
