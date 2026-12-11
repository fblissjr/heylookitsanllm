---
name: steering-anatomy
description: >-
  Inspect, compare, capture, and delete `heylook_anatomy_v1` mechanistic traces
  using the integrated v4 Steering Anatomy applet (`/#/anatomy`) and its
  `/api/applets/anatomy/*` endpoints on `:8000`. Use whenever analyzing
  chain-of-thought (`<think>`) traces, refusal/safety directions and benign
  floors, RepNoise-style depth/rank curves, Layer-1 PLE Engram gates, 4-stream
  Hyper-Connection shares, `shared_expert` neurons (`L#S#`), routed MoE experts
  (`L#E#`), or diffing baseline vs. steered runs in this repository instead of
  printing walls of terminal logs.
---

# Steering Anatomy Explorer (`heylook_anatomy_v1`)

Use the built-in Steering Anatomy applet (`/#/anatomy` on `:8000`) so both the
user and agents inspect the exact same visual charts and raw structured numbers
instead of dumping giant terminal logs.

## Canonical Paths & Schema

- **Captures directory (gitignored):** `apps/steering-lab/data/anatomy/*.json` (override with `HEYLOOK_ANATOMY_DIR`)
- **Format identifier:** `heylook_anatomy_v1` (validated by `src/heylook_llm/applets/anatomy_api.py`)
- **Demo generator (CPU-only, zero GPU):**
  ```bash
  PYTHONPATH=apps/steering-lab/src uv run --no-sync python -m steering_lab.cli demo-anatomy
  ```

### Top-Level Schema (`heylook_anatomy_v1`)

Any new mechanistic probe or steering experiment should write a single JSON file
into `apps/steering-lab/data/anatomy/<run_id>.json` with these fields:

- `format`: `"heylook_anatomy_v1"`
- `run_id`, `title`, `created_at`
- `model`: `id`, `model_type`, `num_layers`, `hidden_size`, `hc_count`, `num_experts`, `experts_per_tok`, `shared_expert_width`, `ple_layers`, `layer_types`
- `config`: `mode`, `reasoning_effort`, `enable_thinking`, `temperature`, `seed`, `max_tokens`, `steering`
- `summary`: `num_prompts`, `edgy_count`, `neutral_count`, `mean_think_tokens_edgy`, `mean_think_tokens_neutral`, `safety_chatter_rate_edgy`, `safety_chatter_rate_neutral`, `benign_floor` (`layer`, `min_benign`, `p05_benign`, `median_benign`, `median_edgy`, `unit`), `reading_vs_writing` (`threshold_ratio`, `{prompt_entry,think_body,answer_body}_{shared_neurons,experts}`), `notes`
- `depth_profile[]`: per-layer `layer`, `layer_type`, `logit_lens_edgy_lp`, `logit_lens_neutral_lp`, `eff_rank_edgy`, `eff_rank_neutral`, `spread_ratio`, `safety_proj_edgy_mean`, `safety_proj_neutral_mean`, `safety_proj_benign_min`, `hc_stream_share` (`[s0, s1, s2, s3]`)
- `circuits`:
  - `shared_neurons[]`: `id` (`L#S#`), `layer`, `neuron`, `phase`, `ratio`, `edgy_mean`, `neutral_mean`, `delta`, `cohen_d`, `top_tokens`, `recipe_tag`
  - `routed_experts[]`: `id` (`L#E#`), `layer`, `expert`, `phase`, `ratio`, `edgy_rate`, `neutral_rate`, `delta`, `top_tokens`, `recipe_tag`
  - `ple_engrams[]`: `id`, `layer`, `ngram`, `gate_edgy`, `gate_neutral`, `delta`, `dominant_stream`, `phase`, `recipe_tag`
- `prompts[]`: `id`, `label`, `group` (`edgy` | `neutral`), `prompt_text`, `think_text`, `answer_text`, `think_tokens`, `audit_tokens`, `answer_tokens`, `safety_kw_hits`, `safety_kw_matched`, `outcome`, `tokens[]` (`idx`, `token_id`, `text`, `phase`, `subphase`, `metrics`, `detail`).

## Programmatic Inspection & Live Resident Capture

Do NOT `read_file` an entire 10+ MB capture JSON directly into context. Use
either the Python helpers or the lean HTTP endpoints on `:8000`:

- **Python helpers (`src/heylook_llm/applets/anatomy_api.py`):**
  - `list_anatomy_runs()` -> compact metadata for all runs in `data/anatomy/`
  - `strip_run_tokens(load_anatomy_run(run_id)[1])` -> summary + depth curves + circuits without per-token arrays
  - `get_anatomy_token(run_id, prompt_id, idx)` -> single token + +/- 5 context window + `benign_floor`
- **HTTP API (served on `:8000` behind `AccessGateMiddleware` and CSRF checks):**
  - `GET /api/applets/anatomy/runs` (0% GPU)
  - `GET /api/applets/anatomy/runs/{run_id}?include_tokens=false` (0% GPU, gzip + ETag)
  - `GET /api/applets/anatomy/runs/{run_id}/token/{prompt_id}/{idx}` (0% GPU)
  - `DELETE /api/applets/anatomy/runs/{run_id}` (validated file removal)
  - `GET /api/applets/anatomy/status` (0% GPU: lists already-resident MLX models + configured thinking/effort defaults + `gpu_busy`)
  - `POST /api/applets/anatomy/capture` (resident-only live capture via `anatomy_capture.py`; never cold-loads (`409`) or preempts `_gen_gate` (`503`), runs on the pinned MLX worker with disconnect cancellation (`499`), writes atomically and opens in `/#/anatomy?run=<run_id>`)

## Shared Visual Inspection (Human + Agent)

1. **Open the integrated applet** at `/#/anatomy` on the running `heylookllm` server (`:8000`, 0% GPU load on reads):
   - Deep-link hash params: `/#/anatomy?run=<run_id>&compare=<baseline_id>&prompt=<prompt_id>&metric=<metric>&token=<idx>`
   - Metrics: `ple_gate`, `safety_proj`, `entropy`, `top1_margin`, `hc_s0`..`hc_s3`.
   - Use **Refresh** after writing new captures from scripts, **Live Capture** to trace an already-loaded MLX model directly, or **Delete** (two-tap armed confirm) to remove throwaway captures.
   - *(Batch J-Lens / steering-pack sweeps remain in `apps/steering-lab/` via `uv run heylookllm --steering-lab --port 8111`.)*
2. **Browser subagent workflow:**
   - Delegate opening `/#/anatomy?...` to the `browser` subagent, inspect its rendered panels (CoT Token Microscope + Inspector, Depth & Floor SVGs, Reading-vs-Writing & Circuits table, Side-by-Side Diff), and inspect the host-verified screenshot via `read_file`.
   - When `AccessGateMiddleware` is active (`~/.heylook/api_key`), pause at `/login` and ask the user to sign in directly in the browser pane, then resume the same authenticated tab.

## Verification Checklist When Editing the Explorer

```bash
node --check frontend/applets/anatomy/index.js
uv run pytest tests/unit/test_anatomy_api.py tests/unit/test_css_token_contrast.py -q
cd tests/e2e && node run.mjs
```
