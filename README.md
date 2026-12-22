# Hey Look, It's an LLM

Last updated: 2026-12-16

<p align="center">
  <a href="assets/heylookitsanllm.jpeg">
    <img src="assets/heylookitsanllm.jpeg" alt="Hey Look It's an LLM" width="400">
  </a>
</p>

Local multimodal LLM inference server, web UI, and CLI for Apple Silicon. Runs MLX models in-process (`mlx-vlm`) and GGUF models through managed `llama.cpp` subprocesses behind one Anthropic Messages-conformant API, with isolated audio workers and server-side SQLite storage.

**Contents:** [What It Does](#what-it-does) · [Quick Start](#quick-start) · [Models & Config](#models-drafters--configuration) · [API](#api) · [Web UI, CLI & Apps](#web-ui-cli--related-apps) · [Monitoring](#monitoring--troubleshooting) · [Docs](#documentation) · **[Credits & Upstream](./CREDITS.md)**

---

## What It Does

- **One inference wire**: Anthropic Messages-conformant `/v1/messages` with typed content blocks (`text`, `image`, `thinking`, `tool_use`/`tool_result`), Anthropic `tools`/`tool_choice`, and SSE streaming across both MLX and GGUF; `/v1/models` exposes discovery and live engine/cache/speculative facts.
- **Two LLM engines**:
  - **MLX** (pure MLX in `models/`, in-process): text and vision models, single-row `b1_runner` with copy-on-write prefix caching, MTP and `DFlash`/`DFlash2` speculative drafting with lossless block verification, `layer_contrast` (DoLa), per-request stateless `seed`, and preloaded KV prefix snapshots / self-study Cartridges.
  - **GGUF** (`llama.cpp` `llama-server`, one managed subprocess per loaded model): text, vision (`mmproj`), audio clip input, speculative/MTP sidecars, and `ggml-rpc` multi-Mac tensor split.
- **Thinking controls**: template-derived reasoning parsing (Qwen `<think>`, Gemma thought channels, recipient/message frames), thinking toggle or trained effort tiers, `thinking_budget_tokens` with graceful closing, and live mid-stream **End thinking**.
- **Multimodal embeddings**: `/v1/embeddings` for ordered text, image, audio, and windowed video inputs with Matryoshka dimension truncation, plus optional CoreML Apple Neural Engine (ANE) `EmbeddingGemma 2` bundles.
- **Non-evicting audio (STT & TTS)**: isolated child workers serving `/v1/audio/transcriptions` (`mlx-audio` `Parakeet-TDT`, `Nemotron 3.5 ASR`, `Cohere Transcribe 2.0`, plus optional Apple CoreAI/CoreML ANE workers) and `/v1/audio/speech` (streaming PCM16/WAV `Qwen3-TTS` with voice cloning, `instruct`, continuous `prosody` steering, decoupled `subtalker_*` sampling, and `seed`) concurrently with LLM generation without evicting the active LLM.
- **Distributed multi-Mac inference**: asymmetric MLX pipeline sharding (`pipeline_ratios`, `mlx.launch`) and GGUF `ggml-rpc` (`tensor_split`) over Thunderbolt Bridge.
- **Local-first storage & access control**: conversations and presets live in a single SQLite (WAL) database (`data/conversations.db`, relocatable via `HEYLOOK_DB_PATH`), with opt-in Loom weaves in `data/loom.db`. Defaults to `127.0.0.1:8000` with always-on `Host` and CSRF checks; opt-in server-wide auth via `HEYLOOK_API_KEY` or mode-600 `~/.heylook/api_key` (`heylookllm key create`).

---

## Quick Start

Requires Apple Silicon macOS (Python 3.12+ managed automatically by `uv`).

```bash
git clone https://github.com/fblissjr/heylookitsanllm
cd heylookitsanllm
uv run scripts/setup.py                 # interactive onboarding (config, uv sync, presets, optional builds)
uv run heylookllm --log-level INFO      # serves API + UI on http://localhost:8000/
```

`scripts/setup.py` runs before `.venv` exists: it checks unified RAM and Metal working-set ceilings, writes a minimal override-only `heylook.toml`, runs `uv sync`, seeds the bundled starter presets, optionally stages MLX/GGUF builds or installs the background service (offering to install or print commands for any missing build tools), and prints discovered models, auto-paired drafters, and RAM fit. Non-interactive form: `uv run scripts/setup.py --models-dir /path/to/models --yes` (or `--check` for a read-only preflight).

Manual setup:

```bash
uv sync                                         # runtime + dev tooling (or `uv sync --no-dev`)
# copy heylook.example.toml -> heylook.toml and set [scan].folders
uv run heylookllm --log-level INFO
```

A new database starts with the bundled starter presets. To add ones shipped later to an existing database, run `uv run heylook presets sync --bundled --apply`.

Background service (macOS LaunchAgent / Linux systemd):

```bash
uv run heylookllm service install               # status | start | stop | restart | uninstall (--host 0.0.0.0 for LAN)
```

---

## Models, Drafters & Configuration

- **`heylook.toml` is override-only** (see [`heylook.example.toml`](./heylook.example.toml)). Every MLX or GGUF directory under `[scan].folders` is discovered and served automatically with defaults derived from its own files (modalities, chat template, sampling, KV sizing). `max_loaded_models = 1` with LRU eviction and optional `idle_unload_seconds` is the default.
- **Per-model overrides live in `model.heylook.toml`** inside the model's folder (see [`model.heylook.example.toml`](./model.heylook.example.toml)). Relative `*_path` values resolve against the model folder. After hand-editing `heylook.toml` on a running server: `curl -X POST http://localhost:8000/v1/admin/reload`.
- **Drafter auto-pairing**: speculative decoding turns on automatically whenever discovery finds a matching drafter:
  - MLX: a nested subfolder (e.g. `<model>/mtp/`), a sibling folder matching `<model-stem>-mtp` (or `-(mtp|dspark|dflash|eagle3|assistant)`), or `mtp.*` weights bundled inside the checkpoint.
  - GGUF: a drafter file beside the weights, in an immediate subfolder (`MTP/`), built into the GGUF, or in a matching sibling folder (`mmproj` projectors auto-pair the same way).
  - Turn off a discovered drafter per model with `unset = ["draft_model_path"]` in `model.heylook.toml`.
- **Optional engine builds** (kept out-of-repo under `~/.heylook/` while `pyproject.toml` / `uv.lock` stay on PyPI releases):
  - **MLX overlays**: `uv run scripts/build_mlx.py --only mlx-vlm` tracks pure-Python `mlx-vlm` `main` (git-only, no compiler). Full `uv run scripts/build_mlx.py` also compiles `ml-explore/mlx` from source (requires `cmake`, full Xcode, and `xcodebuild -downloadComponent MetalToolchain -buildVersion <xcode_build>` — `build_mlx.py` prints the exact pinned command when missing). Auto-discovered at startup by `mlx_overlay.py`; disable with `HEYLOOK_OVERLAYS=0`.
  - **GGUF backend**: `uv run scripts/build_llama.py` builds `llama-server`, `llama-bench`, `llama-fit-params`, and `ggml-rpc-server` into `~/.heylook/llama.cpp` (requires `cmake` + Xcode CLT; embeds Metal shaders so full Xcode is not needed).

---

## API

Interactive OpenAPI docs at `http://localhost:8000/docs`; live schema at `/openapi.json`. For full wire details, capability discovery, SSE event grammar, and deliberate differences from Anthropic's hosted spec, see [`docs/api_integration.md`](./docs/api_integration.md).

| Route Group | Purpose |
| :--- | :--- |
| `POST /v1/messages` | Stateless inference (text, image, thinking, tools, streaming) |
| `/v1/conversations/*`, `POST /v1/conversations/{id}/generate` | Server-owned chat persistence, branching/truncation, streaming generation, and live `reasoning-end` |
| `/v1/presets/*`, `POST /v1/presets/{sync,resolve}`, `POST /v1/cache/warm` | Preset CRUD, rename-safe manifest sync, static capability-filtered resolution, and KV prefix warming |
| `POST /v1/embeddings` | Ordered multimodal text, image, audio, and windowed video embeddings |
| `/v1/audio/{transcriptions,speech,voices}` | Non-evicting STT, streaming TTS with voice cloning and prosody control, and named voice registry |
| `/v1/models`, `/v1/admin/*`, `GET /health` | Model discovery, load/unload, RAM fit, config/template editing, and stall/health checks |

Minimal non-streaming call:

```bash
curl -s http://localhost:8000/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "<id from GET /v1/models>",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Say hello."}]
  }'
```

Images use Anthropic content blocks (`{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "..."}}`); downscale on the client before sending.

---

## Web UI, CLI & Related Apps

- **Web UI (`/`)**: vanilla JS, HTML, and CSS with no bundler or build step. Includes **Chat**, **Loom** (`#/loom` branching canvas/tree workbench; `/loom` redirects `307`), **Presets** (editor, JSON/Markdown import/export, AI-assisted revision, prefix snapshots), **Models** (watch folders, RAM fit, config & template editor), **Performance**, **Embeddings**, **Audio**, and **Anatomy** (`#/anatomy`).
- **CLI (`uv run heylook ...`)**: zero-MLX command-line utility for preset management (`heylook presets list|export|import|sync|assist`) and self-study KV Cartridges (`heylook cartridge build|inspect`).
- **Related apps**:
  - [`apps/batch-labeler/`](./apps/batch-labeler/) — CLI for labeling image directories over `/v1/messages`.
  - [`apps/steering-lab/`](./apps/steering-lab/) — standalone MLX mechanistic & steering lab (`docs/steering_lab_guide.md`).

---

## Monitoring & Troubleshooting

Telemetry is off by default (`observability_level` in `heylook.toml` or `#/perf`). When enabled, metrics and lifecycle events write locally to `logs/metrics.jsonl` and `logs/events.jsonl` (`HEYLOOK_LOGS_DIR` relocates them).

```bash
uv run heylookllm --log-level DEBUG
uv run python scripts/ram_report.py             # unified RAM, Metal ceiling, and per-model fit
uv run scripts/build_mlx.py --status            # active MLX / mlx-vlm overlay vs .venv versions
```

---

## Documentation

- [**Engineering Wiki**](./docs/wiki/README.md) — end-to-end architecture, backend, frontend, providers, `llama-server` deep dive, performance, and distributed multi-Mac guides.
- [**API Integration Guide**](./docs/api_integration.md) — wiring external clients to `/v1/messages`, `/v1/embeddings`, and `/v1/audio/*`.
- [**Sampling, Thinking & Steering Recipes**](./docs/sampling_and_steering_recipes.md) — sampler cascade, presets, thinking caps, DoLa, and per-model notes.
- [**Product & UI Overview**](./PRODUCT.md), [**Frontend Wiki**](./docs/wiki/frontend/README.md) & [**Loom Guide**](./docs/loom.md) — how the browser surfaces work.
- [**Scripts Reference**](./scripts/README.md) — onboarding, engine builds, profiling, A/B benchmarking, and ANE export tools.
- [**Vision**](./VISION.md) & [**Full Docs Index**](./docs/README.md) — project principles and complete document catalog.

---

## Credits & License

Built on Apple MLX, `mlx-vlm`, `mlx-lm`, `mlx-audio`, `llama.cpp`, and methods adapted from `oMLX`, `vllm-metal`, `ExLlamaV3`, and published decoding research. See **[CREDITS.md](./CREDITS.md)** for full attributions and paper references.

Licensed under the [MIT License](./LICENSE).
