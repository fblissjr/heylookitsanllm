---
name: perf-dashboard
description: >-
  Launch, monitor, and inspect live or historical MLX/GGUF A/B benchmarks
  (`scripts/perf_ab.py`) and in-process MLX profiles (`scripts/mlx_profile.py`)
  using the Live Perf & Profile Observatory (`scripts/perf_dashboard.py`) and
  its `/api/*` endpoints. Use whenever running multi-arm speed/memory A/Bs,
  checking speculative decoding accept-length histograms, auditing active
  `_heylook_*` runtime bindings, profiling prefill/decode submodules, or
  streaming live progress into a browser dashboard instead of reading huge raw
  JSON files or walls of terminal output.
---

# Live Perf & Profile Observatory (`scripts/perf_dashboard.py`)

Use the built-in zero-dependency Perf & Profile Observatory so both the user and
agents inspect the same live progress, charts, verdicts, and structured numbers
while `scripts/perf_ab.py` or `scripts/mlx_profile.py` runs.

## Canonical Paths & Formats

- **Records directory (gitignored):** `internal/claude/perf/`
- **Supported files:**
  - `ab_<model>_<stamp>.json` — written incrementally by `scripts/perf_ab.py` (starts with `"status": "running"`, updates after every arm, ends with `"status": "done"`). All verdicts, contamination checks, and aggregations are computed server-side by calling `scripts/perf_ab.py` directly.
  - `profile_<model>_<stamp>.json` — written by `scripts/mlx_profile.py` with `bindings` (Pass 0), `pass1` (unperturbed throughput + speculative ratios/histograms), and `pass2` (synchronized speculative phase timings + prefill/decode module breakdown).
  - `.live_status.json` — atomic heartbeat written by `scripts/_inproc.py`'s `write_live_status()` and read with PID liveness verification by `read_live_status()`.

### Emitting Live Progress From Custom Scripts

Any future benchmark, sweep, or profiler script can stream live progress into
the same dashboard without touching dashboard code:

```python
from _inproc import write_live_status

write_live_status({
    "job": "custom_bench",
    "status": "running",          # "running" | "done"
    "model": model_id,
    "record_file": out.name,      # ab_*.json or profile_*.json to auto-follow
    "phase": "step_1",
    "completed_steps": 1,
    "total_steps": 4,
    "started_at": started_at,
    "last_metrics": {"decode_tps": 61.2, "ttft_s": 0.18},
})
```

## Recommended Run Order

1. **Start the dashboard (0% Metal GPU load; read-only `127.0.0.1`):**
   ```bash
   uv run python scripts/perf_dashboard.py --port 8787 --open
   ```
2. **Run `scripts/mlx_profile.py` first (~30–60 s, single model load):**
   Verifies active `_heylook_*` bindings/patches (Pass 0), captures unperturbed
   realistic sampler/thinking throughput and `accept_hist` (Pass 1), and runs a
   short synchronized speculative-phase + submodule trace (Pass 2) before
   committing to a multi-arm A/B:
   ```bash
   uv run python scripts/mlx_profile.py --model <MODEL_ID> \
     --both-thinking \
     --trace-modules hyper_conn,router,gate,indexer,ngram,qsa
   ```
   Use `--list-modules` on an unfamiliar architecture to inspect submodule class
   names and counts before picking `--trace-modules` patterns.
3. **Run `scripts/perf_ab.py` (clean multi-arm A/B):**
   ```bash
   uv run python scripts/perf_ab.py run --model <MODEL_ID> \
     --arm base=<REV> \
     --arm candidate=. \
     --top-k 20 --gpu-max 20
   ```
   Defaults stay backwards-compatible (`temperature=1.0, top_p=0.95, top_k=0,
   enable_thinking=False`); pass `--top-k`, `--temperature`, `--top-p`,
   `--thinking`, or `--max-tokens` when testing non-default sampling.

## Programmatic Lean Inspection (Avoid Raw Multi-MB JSON Reads)

Do **not** `read_file` a 500 KB+ `ab_*.json` (tens of thousands of sampled
memory rows) directly into context. Use either the HTTP endpoints or the Python
helpers in `scripts/perf_dashboard.py`:

- **HTTP API (on the running dashboard host/port):**
  - `GET /api/live` — current `.live_status.json` (with `alive` PID check) + host GPU % / RAM snapshot
  - `GET /api/runs` — compact metadata + verdicts for every `ab_*.json` and `profile_*.json` newest-first
  - `GET /api/run/<filename>` — full record plus server-computed `computed` block (`verdicts`, `overall`, `contamination`, `spec_hists`, `arm_bindings`)
- **Python helpers (`scripts/perf_dashboard.py` & `scripts/perf_ab.py`):**
  - `uv run python scripts/perf_ab.py report internal/claude/perf/ab_<...>.json`
  - `list_runs(perf_dir)` and `enrich_ab_record(record)` in `scripts/perf_dashboard.py`

## Shared Visual Inspection (Human + Browser Subagent)

- Open `http://127.0.0.1:8787/` (or the configured `--port`). With
  **Auto-refresh** and **Follow live** enabled, the UI polls every 2 s while a
  job is active (5 s when idle) and automatically tracks the active run's
  progress bar, Decode tok/s & TTFT bar+whisker charts, speculative
  accept-length histograms, memory/GPU timelines, runtime binding diffs, and
  Pass 2 sortable module table.
- When delegating visual checks to the `browser` subagent, point it directly at
  the running local dashboard URL and inspect the host-verified screenshot.

## Verification Checklist When Editing the Dashboard or Profilers

```bash
uv run pytest tests/unit/test_perf_dashboard.py tests/unit/test_perf_ab_verdict.py tests/unit/test_mlx_profile.py -v
uv run python scripts/syntax_check.py
```
