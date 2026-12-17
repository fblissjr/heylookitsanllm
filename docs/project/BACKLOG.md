# Backlog

Parked designs, upstream watches, and lower-priority follow-ups (not read at session start; search before starting work in an area). Pruned at `v2.0.481` to remove retired DuckDB/`models.toml`/`BatchGenerator`/`frontend v3` archaeology.

## Parked on Purpose (Trigger Conditions & Settled Constraints)

- [ ] **`Qwen4 -> Qwen3-TTS` clause-onset prosody ridge probe (parked after `v2.0.353`/`v2.0.358`).** Decoupled from LLM-agnostic `prosody`/`prosody_end` controls on `POST /v1/audio/speech`. Revisit only if live `talking-head` sessions expose an expressive gap explicit mood tags and trajectories cannot bridge. Constraints: tap non-thinking clause-onset residuals, target the 8 post-prefix `prosody_axes` floats via a linear/ridge probe so `TalkerPrefixCache` stays hot, and dump activations offline.
- [ ] **Audio Conformer -> Qwen4 soft-token projector (parked after `v2.0.363`).** Skipped in favor of zero-Metal-contention CoreAI ANE STT running in parallel with Metal `POST /v1/cache/warm` + stateless `acoustics`. Revisit only if native omni-audio weights land upstream in `mlx-vlm`.
- [ ] **Fixed-chunking restore probe for chunk-sensitive MoE models (`Qwen4`).** `scripts/chain_probe.py` cannot certify Qwen4 due to near-tied MoE rounding; the fixed-chunking check lives in local `internal/claude/qwen4/restore_exact_q4.py`. Promote into `chain_probe.py` only if needed.
- [ ] **Auto-computed `draft_max_context` crossover heuristic.** Left manual/explicit (`default=None`) because break-even context length depends on domain acceptance rate, `draft_block_size`, and upstream MLX SDPA changes.
- [ ] **Custom Metal / MLX C++ multi-query split-K SDPA + `vllm-metal #1576` NAX SDPA watch.** Belongs in upstream `ml-explore/mlx` rather than bespoke kernels here (`vllm-metal #1576` grouped GQA `h4` NAX SDPA prefill is M5/NAX-only).
- [ ] **Multi-model `APC_MEMORY_SHARE` budgeting (`v2.0.252`).** Moot at default `max_loaded_models = 1`. Above `1`, each loaded MLX model currently claims its own `APC_MEMORY_SHARE`; divide share by `max_loaded_models` or clear idle stores before load if `> 1` becomes common.
- [ ] **Streaming battery / paint-cost instrumentation (`paint_cost.mjs`).** Port `git show 310c7ac4:tests/e2e/paint_cost.mjs` onto `tests/e2e/lib/cdp.mjs` only if real-phone battery/heat telemetry justifies refactoring thinking-trace DOM growth or streaming-tail sanitization.

## Open Follow-Ups

### Inference & Providers
- [ ] **GGUF `Continue` on Gemma 4:** Compare `llama-server`'s `/apply-template` for history + generation prompt vs continuation render (MLX fixed Gemma 4's empty thought channel in `v2.0.85`).
- [ ] **`Qwen3.8-Flash-Next` split `MTP/` drafter:** Lacks `token_embd.weight` so `llama-server` cannot load it; drop `unset = ["draft_model_path"]` from its `model.heylook.toml` once upstream supports split heads.
- [ ] **`mlx_vlm_supports` import-failure distinction:** Distinguish an import/environment error from an unregistered `model_type` so an install issue does not silently drop `vision` capability on `loader=auto` models.
- [ ] **Intermittent Metal fault cascade under heavy load-unload churn:** Investigate `kIOGPUCommandBufferCallbackErrorSubmissionsIgnored` cascade observed under repeated load/unload churn; candidate mitigation is detecting the fault signature and surfacing a restart hint.
- [ ] **List-form `chat_template` handling:** Decide whether `_read_embedded_template` picks the `"default"` entry from HF's `[{"name", "template"}]` list format or logs the list case explicitly.
- [ ] **Coordinated removal of `config.vision` mirror:** Migrate remaining readers (`capabilities.py`, `model_importer.py`, `loader_routing.py`) to `modalities`, then remove the derived `vision` bool mirror in one coordinated change.
- [ ] **Distributed MLX pipeline ring deadlocks & 2-rank mock-ring harness (deferred Track 7 from `v2.0.481` audit):** Audit `mlx_pipeline.py` collective `all_sum`/`all_gather` mismatch and exception-recovery paths across asymmetric multi-Mac ranks, and add a deterministic 2-rank mock-ring test harness before expanding multi-Mac MLX pipeline features.

### Observability, Presets & Tooling
- [ ] **Observability signals:** Thread `modalities` dimension into `request_complete`, and add a never-stops health signal for models consistently hitting `stop_reason=length`/`abort`.
- [ ] **Small backend config/schema nits:** Serialize `extra_args` `items` type in OpenAPI; allow `null` clearing of top-level `description`/`tags`; warn when `$HEYLOOK_LLAMA_SERVER` points at an older build than the default; consider `-t`/`--threads` and `n_gpu_layers` `"auto"`/`"all"`.
- [ ] **Local `data/conversations.db` preset curation (owner-driven):** Review app-owned presets missing `external_key` and legacy `bundle` presets to migrate or prune.
- [ ] **Long-base `Base + Add-on` prefill measurement:** Measure TTFT with `scripts/perf_ab.py` on long composable stacks before considering open-system-turn boundary snapshots.
- [ ] **Improvement-loops scoreboard setup:** Fill `docs/loops.md` Measurement with `/design-scoreboard` (user-invoked) and promote loop scenario runner from `internal/claude/improve/harness/` into `scripts/` if reused.
- [ ] **CI/CD pipeline:** Add GitHub Actions workflows (`.github/workflows/test.yml`, `lint.yml`) if public CI is wanted.

### MLX Runtime Decoupling — Deferred Wave 3 Horizons (post-`v2.0.477`)
- [ ] **Wave 3A (Optional, aligned with `VISION.md` Principle 6):** Own daily-driver model definitions (`gemma4`, `qwen4`/`qwen3_5`, and their drafters) natively while keeping `providers/common/mlx_vlm_adapter.py` as the day-0 fallback zoo for all other checkpoints.
- [ ] **Wave 3B (Blocked on explicit `VISION.md` edit):** Full removal of `mlx-vlm` from `pyproject.toml`. Do not start unless `VISION.md` Principle 6 ("not a model zoo") is explicitly revised by the owner.
