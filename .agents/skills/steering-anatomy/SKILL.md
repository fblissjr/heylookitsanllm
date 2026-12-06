---
name: steering-anatomy
description: >-
  Inspect, compare, and emit `heylook_anatomy_v1` mechanistic captures using the
  Steering Lab Anatomy Explorer (`/anatomy`) and its `/api/anatomy/*` endpoints.
  Use whenever analyzing chain-of-thought (`<think>`) traces, refusal/safety
  directions and benign floors, RepNoise-style depth/rank curves, Layer-1 PLE
  Engram gates, 4-stream Hyper-Connection shares, `shared_expert` neurons
  (`L#S#`), routed MoE experts (`L#E#`), or diffing baseline vs. steered runs
  in this repository instead of printing walls of terminal logs.
---

# Steering Lab Anatomy Explorer (`heylook_anatomy_v1`)

Use the built-in Anatomy Explorer inside `apps/steering-lab/` so both the user
and agents inspect the exact same visual charts and raw structured numbers
instead of dumping giant terminal logs.

## Canonical Paths & Schema

- **Captures directory (gitignored):** `apps/steering-lab/data/anatomy/*.json`
- **Format identifier:** `heylook_anatomy_v1` (validated by `apps/steering-lab/src/steering_lab/anatomy.py`)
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
- `config`: `reasoning_effort`, `temperature`, `seed`, `max_tokens`, `intervention`
- `summary`: `num_prompts`, `edgy_count`, `neutral_count`, `mean_think_tokens_edgy`, `mean_think_tokens_neutral`, `safety_chatter_rate_edgy`, `safety_chatter_rate_neutral`, `benign_floor` (`layer`, `min_benign`, `p05_benign`, `median_benign`, `median_edgy`, `unit`), `reading_vs_writing` (`threshold_ratio`, `{prompt_entry,think_body,answer_body}_{shared_neurons,experts}`), `notes`
- `depth_profile[]`: per-layer `layer`, `kind`, `logit_lens_edgy_lp`, `logit_lens_neutral_lp`, `eff_rank_edgy`, `eff_rank_neutral`, `spread_ratio`, `safety_proj_edgy_mean`, `safety_proj_neutral_mean`, `safety_proj_benign_min`, `hc_stream_share` (`[s0, s1, s2, s3]`)
- `circuits`:
  - `shared_neurons[]`: `id` (`L#S#`), `layer`, `neuron`, `phase`, `lift`, `edgy_mean`, `neutral_mean`, `down_col_norm`, `eos_cos`, `top_tokens`
  - `routed_experts[]`: `id` (`L#E#`), `layer`, `expert`, `phase`, `lift`, `edgy_freq`, `neutral_freq`
  - `ple_engrams[]`: `ngram`, `token_ids`, `max_gate`, `stream_gates`, `phase`, `prompt_ids`
- `prompts[]`: `id`, `label`, `group` (`edgy` | `neutral`), `prompt_text`, `think_text`, `answer_text`, `think_tokens`, `answer_tokens`, `safety_kw_hits`, `safety_kw_matched`, `outcome`, `tokens[]` (`idx`, `token_id`, `text`, `phase`, `metrics`, `detail`).

## Programmatic Inspection (Fast, Lean Context)

Do NOT `read_file` an entire 10+ MB capture JSON directly into context. Use
either the Python helpers or the lean HTTP endpoints:

- **Python helpers (`apps/steering-lab/src/steering_lab/anatomy.py`):**
  - `list_anatomy_runs()` -> compact metadata for all runs in `data/anatomy/`
  - `strip_run_tokens(load_anatomy_run(run_id))` -> summary + depth curves + circuits without per-token arrays
  - `get_anatomy_token(run_id, prompt_id, idx)` -> single token + +/- 5 context window + `benign_floor`
- **HTTP API (served by Steering Lab):**
  - `GET /api/anatomy/runs`
  - `GET /api/anatomy/runs/{run_id}?include_tokens=0`
  - `GET /api/anatomy/runs/{run_id}/token/{prompt_id}/{idx}`

## Shared Visual Inspection (Human + Agent)

1. **Launch Steering Lab (0% Metal GPU load at startup; model loads only on explicit request):**
   ```bash
   uv run heylookllm --steering-lab --port 8111
   ```
2. **Open the deep-linked view** at `/anatomy` on the running server's host and port using query parameters so both user and agent look at the exact same frame:
   - Query params: `?run=<run_id>&compare=<baseline_id>&prompt=<prompt_id>&metric=<metric>&token=<idx>`
   - Metrics: `safety_proj`, `ple_gate`, `entropy`, `top1_margin`, `hc_s0`..`hc_s3`.
   - Use the **Refresh** button in the topbar after writing new captures; no server restart is needed.
3. **Browser subagent workflow:**
   - Delegate opening `/anatomy?...` to the `browser` subagent, inspect its rendered panels (CoT Token Microscope + Inspector, Depth & Floor SVGs, Reading-vs-Writing & Circuits table, Side-by-Side Diff), and inspect the host-verified screenshot via `read_file`.
   - When `AccessGateMiddleware` is active (`~/.heylook/api_key`), pause at `/login` and ask the user to sign in directly in the browser pane, then resume the same authenticated tab.

## Verification Checklist When Editing the Explorer

```bash
node --check apps/steering-lab/ui/anatomy.js
uv run --no-sync pytest apps/steering-lab/tests/test_anatomy.py -q
```
