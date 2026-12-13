# Hey Look, It's an LLM

Last updated: 2026-12-13

<p align="center">
  <a href="assets/heylookitsanllm.jpeg">
    <img src="assets/heylookitsanllm.jpeg" alt="Hey Look It's an LLM" width="400">
  </a>
  <br>
</p>

Local multimodal LLM API server with an Anthropic Messages-conformant
inference endpoint, a vanilla-JS web UI, and on-the-fly model swapping.

Built on Apple MLX for text and vision, with GGUF models served through a
managed [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server`
subprocess -- one API, one UI, per-model engine choice.

**Documentation**: start with the [wiki](docs/wiki/README.md) -- how the
system works end to end, from the API and the web UI down to how llama-server
is built and spawned and where caching happens. The full doc index is
[docs/README.md](docs/README.md). What the project is for and the principles
it holds to: [VISION.md](VISION.md).

## Features

- **One inference API**: Anthropic Messages-conformant `/v1/messages` with
  typed content blocks (text, image, thinking, `tool_use`/`tool_result`) plus
  Anthropic `tools`/`tool_choice` across both MLX and GGUF and documented
  heylook extensions; `/v1/models` keeps the OpenAI-shaped list for
  discovery clients. The OpenAI-compatible `/v1/chat/completions` route was
  removed in v1.79.66: no page of the web UI had used it since v1.74.0 and the
  owner's other project speaks `/v1/messages`, so one generation now has one
  grammar.
- **Two providers**: MLX text + vision ([mlx-vlm](https://github.com/Blaizzy/mlx-vlm)'s
  engine, with a streaming detokenizer vendored from
  [mlx-lm](https://github.com/ml-explore/mlx-lm)), and GGUF via a managed
  llama-server subprocess (vision mmproj sidecars, audio input, speculative
  decoding/MTP, prefix caching)
- **Thinking blocks**: format-aware reasoning parsing driven by the model's
  own chat template (Qwen `<think>` styles, gemma channel format), with
  round-trip editing, streaming, and a per-request toggle
- **Vision and audio input**: images on both engines and in the chat UI; audio
  clips (WAV/MP3/FLAC) on GGUF models -- MLX models reject audio with a
  clear 400
- **Embeddings**: `/v1/embeddings` on embedding models of either engine,
  one vector per ordered text/image/audio/video item
- **Native Audio (STT & Streaming TTS)**: isolated, non-evicting child workers
  serving `/v1/audio/transcriptions` (MLX `parakeet`, `nemotron_asr`,
  `cohere_asr`/`cohere_asr_v2`, plus Apple Neural Engine CoreAI/CoreML
  `.aimodel`/`.mlmodelc` speech bundles via `heylook-coreai-worker`),
  `/v1/audio/speech` (streaming containerless PCM16 and WAV Qwen3-TTS with
  voice cloning and optional `instruct`), and `/v1/audio/voices` (named voice
  registry), running concurrently with LLM generation without evicting the
  active LLM
- **Model management**: watch folders, configure, load/unload from the web UI
  or API
- **Local-only logging**: opt-in JSONL metrics/events under `logs/`

## Things to know (heylook-specific)

- **Defaults**: port 8000 (`--port`), bound to `127.0.0.1` (`--host 0.0.0.0`
  to expose it on your network). HTTPS is not built in; put your own reverse
  proxy in front if you need it.
- **Opt-in server-wide access gate, off by default**: set `HEYLOOK_API_KEY` or
  create a mode-600 `~/.heylook/api_key` (`heylookllm key create`) to require
  `x-api-key`, `Authorization: Bearer`, or a `/login` session cookie across
  every route with zero IP exemptions. `HEYLOOK_ADMIN_TOKEN`
  (`X-Heylook-Admin-Token`) is an optional second factor for headless admin
  callers only. Always-on browser defenses (`Host` check, state-changing
  `Origin`/`Sec-Fetch-Site` CSRF guard, no CORS, `frame-ancestors 'self'`)
  apply regardless of whether a key is set.
- **`heylook.toml` is override-only.** Anything under a `[scan].folders` watch
  folder is served automatically with defaults derived from the model's own
  files (modalities, chat template, sampling, KV-cache sizing) -- a new
  download needs no edit. A `[[models]]` entry always wins as an explicit
  override; the Models page's config editor writes one when you change a
  setting.
- **One model resident by default** (`max_loaded_models = 1`): LRU eviction,
  optional idle unload (`idle_unload_seconds`). Loading a model on request is
  disclosed in the UI, never confirmed away.
- **GGUF needs a llama-server binary**, built by
  `uv run scripts/build_llama.py` (`uv sync` cannot build C++). One subprocess
  per loaded model. The chat template is the operator override
  `chat_template.heylook.jinja` beside the .gguf (what the models page's
  template editor writes) if there is one, else a `chat_template.jinja` beside
  it, else the template embedded in the GGUF by the quant publisher;
  `chat_template_path` overrides all of them, and
  `use_sidecar_chat_template = false` keeps the embedded one over the
  `chat_template.jinja` without deleting the file. Every spawn logs which one
  it used. An omitted `max_tokens` gets a 16384 default (an explicit value
  always wins);
  llama-server's own "unlimited" default is never passed through.
- **Telemetry is off by default** (`observability_level`, settable via
  `PUT /v1/admin/config`); raising it writes JSONL under `logs/`, local files
  only.
- **Server-side storage** (conversations, notebooks, presets, settings) is a
  single SQLite (WAL) file (`data/conversations.db`); `HEYLOOK_DB_PATH`
  relocates it, `HEYLOOK_LOGS_DIR` the log dir.

## Web UI

Vanilla JS frontend at `/` -- no bundler, no node_modules, no build step;
served directly by the backend. Conversations, notebooks, and presets are
stored server-side in SQLite (WAL mode; messages as content blocks; images
round-trip).

Pages: **Chat** (streaming with thinking blocks, capability-gated image/audio
attach, per-conversation system prompt + presets, honest mid-conversation
model switching), **Notebook** (base-model continuation), **Presets** (editor,
JSON/Markdown import/export with diff review, and streaming **Assist with AI**
tool-calling edits), **Models** (watch folders, load/unload, schema-driven
per-model config editor), **Performance**, and **Embeddings** (Compare +
Embedding Lab).

Build contract: [docs/frontend_v3_spec.md](./docs/frontend_v3_spec.md) (§4 =
the backend API contract).

## Quick Start

```bash
git clone https://github.com/fblissjr/heylookitsanllm
cd heylookitsanllm
uv run scripts/setup.py                 # interactive onboarding (config, uv sync, presets, optional builds)
uv run heylookllm --log-level INFO      # serves API + UI on :8000
```

`scripts/setup.py` runs before `.venv` exists: it checks the machine's RAM and
Metal working set, writes an override-only `heylook.toml`, runs `uv sync`,
seeds the bundled starter presets, optionally stages MLX/GGUF builds or
installs the background service (offering to install or print commands for any
missing build prerequisites), and reports discovered models, paired drafters,
and RAM fit. Non-interactive form:
`uv run scripts/setup.py --models-dir /path/to/models --yes` (or `--check` for a
read-only preflight).

Manual setup works the same way (`uv sync`, point `[scan].folders` in
`heylook.toml` at your models directory, and run `uv run heylookllm`).

Then open `http://localhost:8000/`.

Run it as a background service with `uv run heylookllm service install`
(`status|start|stop|restart|uninstall`; `--host 0.0.0.0` for LAN).

### Adding models

Put the model under a watch folder (`[scan].folders` in `heylook.toml`, the
Models page, or `PUT /v1/admin/models/scan-config`). Everything under one is
served with no entry, with its settings derived from the model's own files at
load time. The scan understands MLX/safetensors dirs and GGUF dirs (mmproj
projectors and `mtp-*` drafter sidecars auto-paired). A `heylook.toml` entry
exists only to override something. Formats: `heylook.example.toml` (the server
config, including `allowed_hosts` for reaching the server by a LAN or VPN
name) and `model.heylook.example.toml` (a model's own settings, in its folder).

After hand-editing `heylook.toml` on a running server:
`curl -X POST http://localhost:8000/v1/admin/reload`.

## API

Interactive docs at `http://localhost:8000/docs`; live schema at
`/openapi.json`. Key endpoints: `/v1/messages` (inference),
`/v1/conversations/{id}/generate` (server-owned chat), `/v1/models`,
`/v1/embeddings`.

A first call, streaming off:

```bash
curl -s http://localhost:8000/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "<an id from GET /v1/models>",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Say hello."}]
  }'
```

Images ride the same route as content blocks with a nested `source`
(`{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
"data": "..."}}`); downscale before sending, the server does not resize.

Wiring an **external app** to this server: [docs/api_integration.md](docs/api_integration.md)
covers which endpoint to pick, capability discovery, the image block shape,
the SSE grammar and the error taxonomy -- the parts a schema cannot express.

## Related apps

- [`apps/batch-labeler/`](apps/batch-labeler/) -- standalone CLI for labeling
  image directories with VLMs, on `/v1/messages`.
- [`apps/optloop-lib/`](apps/optloop-lib/) -- library-level benchmark harness
  for mlx-lm/mlx-vlm fork experiments ([guide](docs/optloop_guide.md))

## Monitoring

The `#/perf` page sets `observability_level` and shows recent records
(`GET /v1/admin/config/logs`). With the level raised, `tail -f logs/metrics.jsonl` (per-request
metrics) or `logs/events.jsonl` (errors + model lifecycle), or point DuckDB at
the files for aggregates:
`duckdb -c "SELECT model, quantile_cont(generation_tps,0.95) FROM read_json_auto('logs/metrics.jsonl') GROUP BY model"`.

## Troubleshooting

```bash
heylookllm --log-level DEBUG
```

## License

MIT License -- see [LICENSE](LICENSE)
