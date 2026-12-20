# Architecture Overview

This document details the high-level system topology, process boundaries, execution flows, and threading models across `heylookitsanllm`.

---

## 1. System Topology

`heylookitsanllm` is split into two primary components:
1. A **Python FastAPI backend** (`src/heylook_llm/`) running on Apple Silicon.
2. A **vanilla JavaScript frontend** (`frontend/`) served by the backend at `/`.

In addition, when serving GGUF models, the backend spawns and manages an external C++ binary:
3. **`llama-server` subprocess(es)** built from llama.cpp.

```mermaid
flowchart TB
    subgraph Browser ["Client Browser (Desktop / Mobile Safari)"]
        UI["Vanilla JS Frontend (/)<br/>v4 Hash Routing (#/chat, #/loom, #/audio, #/anatomy, #/embeddings, #/presets, #/models, #/perf)"]
        MStream["MarkdownStream (Incremental Renderer)"]
        StoreMirror["Document & Preset In-Memory Mirror"]
    end

    subgraph BackendProcess ["Backend Process: heylook_llm (FastAPI / Uvicorn)"]
        RouterHub["API Router Assembly (api.py)"]
        MsgWire["Messages Wire Router (/v1/messages & /v1/conversations/{id}/generate)"]
        AudioEmbWire["Audio & Embeddings Routers (/v1/audio/*, /v1/embeddings)"]
        ReqReg["RequestRegistry & AbortEvent"]
        SQLite[("SQLite WAL Store (conversations.db)<br/>Single Serialized Thread")]
        ConfigEngine["Config Engine & ModelRegistry"]
        GenGate["Process-Global FIFO GenerationGate"]
        ModelRouter["ModelRouter (LRU Eviction / Lifecycle)"]
        AudioRouter["AudioRouter (Non-Evicting Pool)"]
        CoreAIRouter["CoreAIRouter (Non-Evicting ANE Pool)"]

        subgraph InProcessProviders ["In-Process Providers (Metal Engine)"]
            MLX["MLXProvider (native pure-MLX)<br/>Text, Vision & GPU Embeddings"]
            PromptCache["Prefix Cache (b1_runner CoW / APC)"]
            VisionCache["Vision Feature LRU Cache"]
        end

        subgraph SubprocessProvider ["GGUF Provider Layer"]
            LlamaProvider["LlamaServerProvider"]
        end
    end

    subgraph ExternalProcesses ["Operating System Subprocesses"]
        LlamaServerProc["llama-server Subprocess<br/>(-m model.gguf -np 1 -ngl 999 --no-webui)"]
        AudioWorkerProc["audio_worker Subprocess<br/>(mlx-audio STT/TTS, loopback UDS)"]
        CoreAIWorkerProc["heylook-coreai-worker Subprocess<br/>(CoreAI ANE STT & CoreML Embeddings)"]
    end

    UI -->|"HTTP & SSE Streams"| RouterHub
    RouterHub --> MsgWire
    RouterHub --> AudioEmbWire
    MsgWire --> ReqReg
    MsgWire --> SQLite
    MsgWire --> ModelRouter
    AudioEmbWire --> ReqReg
    AudioEmbWire --> ModelRouter
    AudioEmbWire --> AudioRouter
    AudioEmbWire --> CoreAIRouter
    ModelRouter --> GenGate

    GenGate --> MLX
    GenGate --> LlamaProvider
    MLX --> PromptCache
    MLX --> VisionCache

    LlamaProvider -->|"HTTP /v1/chat/completions (SSE)"| LlamaServerProc
    AudioRouter -->|"Framed Binary IPC (UDS)"| AudioWorkerProc
    CoreAIRouter -->|"Loopback HTTP"| CoreAIWorkerProc
    LlamaServerProc -->|"Metal GPU Shaders"| AppleSiliconGPU["Apple Silicon Unified GPU / Metal"]
    MLX -->|"Metal GPU Shaders"| AppleSiliconGPU
    AudioWorkerProc -->|"Isolated Metal Command Queue"| AppleSiliconGPU
    CoreAIWorkerProc -->|"Apple Neural Engine"| AppleSiliconANE["Apple Silicon Neural Engine (ANE)"]
```

---

## 2. Process Boundaries & Subprocess Isolation

A foundational design decision in `heylookitsanllm` is how providers are hosted:

| Provider | Host Execution Model | Dependency Boundary | Lifecycle Model |
| :--- | :--- | :--- | :--- |
| **`mlx`** (Text/Vision) | **In-Process** | `mlx` and owned `src/heylook_llm/models/` running on GPU streams | Memory-managed by MLX cache and Python GC; pinned executor threadpool |
| **`gguf`** | **Out-of-Process Subprocess** | Zero MLX dependency; pure Python stdlib (`urllib`, `subprocess`, `socket`) | 1 `llama-server` process per loaded model; spawned on load, killed on unload |
| **`mlx-audio`** (STT/TTS) | **Out-of-Process Subprocess** | Isolated `audio_worker.py` (`mlx-audio` + `audio_runtime.py`) over loopback UDS | Non-evicting pool separate from LLM LRU & FIFO gate; parent-EOF + process-group reaped |
| **`coreai-ane`** (ANE STT & Embeddings) | **Out-of-Process Subprocess** | Isolated Swift `heylook-coreai-worker` (`.aimodel` / `.mlmodelc` on Apple Neural Engine) over loopback HTTP | Non-evicting pool separate from LLM LRU & GPU (co-resident STT + ANE embeddings); parent-EOF + process-group reaped |

### Why Out-of-Process `llama-server`?
1. **Crash Isolation**: a memory fault, invalid GGUF tensor format, or Metal shader abort inside llama.cpp crashes only the child process, leaving the FastAPI backend alive to report it. How it surfaces depends on whether headers have gone out: a **non-streaming** request raises and becomes an HTTP 500; a **streaming** one is already past its 200, so the failure arrives as an in-band SSE `error` event, never as a status code. A 503 is *not* a crash outcome -- that code belongs to the gate's backpressure contract (§3.1) and to an uninitialized database.
2. **Deterministic Cleanup & LRU**: when `ModelRouter` unloads a model (LRU eviction or idle timeout), it issues `SIGTERM` to the `llama-server` process **group**, escalating to `SIGKILL` if that is ignored, and the OS reclaims the process's memory on exit. Note the asymmetry with MLX: `MLXProvider.unload()` waits for in-flight generations *and* gate waiters (30s cap), because `_active_generations` is MLX-local. The gguf unload never waits for in-flight *requests* -- SIGTERM goes out regardless -- but it does wait for the process to exit before escalating, so it is not a bare signal either.
3. **No llama.cpp C-extension in the Python process**: nothing links llama.cpp into the backend, so there are no CFFI/pybind11 build conflicts or GIL interactions from *it*. The environment does ship other native extensions (MLX); the claim is scoped to llama.cpp.

---

## 3. Concurrency & Gate Invariants

### 3.1. Single-Tenant Serialized Inference
The reason in the source is **one GPU**, not memory-bandwidth economics. [`generation_gate.py`](../../src/heylook_llm/providers/common/generation_gate.py) states it: a single GPU with one loaded model and a shared KV cache means only one generation can run at a time, so concurrent requests should *queue and each complete* rather than the newest aborting the in-flight one. [`mlx_provider.py`](../../src/heylook_llm/providers/mlx_provider.py) adds the cross-model half: generation must serialize across all loaded MLX models, or two providers would run concurrent generations on the shared Metal command queue.

No throughput claim is made here, and none should be added -- read the two sources above for the design's actual premise.
- **Process-Global FIFO Generation Gate** ([`get_process_gate`](../../src/heylook_llm/providers/common/generation_gate.py)): a process-wide singleton with exactly two consumers -- [`mlx_provider.py`](../../src/heylook_llm/providers/mlx_provider.py) (through its kept-name wrapper `_get_generation_gate`) and [`llama_server_provider.py`](../../src/heylook_llm/providers/llama_server_provider.py).
- The **first provider constructed wins**: it fixes the queue depth for the whole process, which is why that field is classified load-time-only rather than as per-model tuning. Because the gate is process-wide, `generation_queue_stats()` reports process traffic, not per-model traffic, and any "is this model busy" logic built on it is conservative across models.
- **Admission Queue**: admits waiting requests in arrival order up to `max_queue_depth` (the bound and its default live on the provider config in [`config.py`](../../src/heylook_llm/config.py)). A request arriving when the queue is saturated gets `503 Service Unavailable` via `ModelBusyError`.
- **One Active Slot (`-np 1`)**: For GGUF models, `llama-server` is spawned strictly with `-np 1`. Heylook holds the generation gate before forwarding the request, ensuring requests never silently queue in `llama-server`'s internal HTTP queue where they might exceed read timeouts.

### 3.2. Pinned Executor Pool for MLX
Generation is driven with `loop.run_in_executor`, and asyncio's **default** executor is a multi-thread pool -- so successive `next()` calls on one generator could land on different threads. MLX keeps thread-local Metal streams, and a thread that dies still holding MLX state tears that state down without the GIL, aborting the process rather than raising.
- `heylookitsanllm` therefore leases from a dedicated, non-shrinking [`_PinnedExecutorPool`](../../src/heylook_llm/streaming_utils.py) (module-level instance `_executor_pool`): one pinned thread per admitted request, kept alive for the life of the process, and *quarantined* rather than shut down if a generator wedges. Read that module for the failure it encodes.

### 3.3. Parallel Residency Pools & Workload Placement

Although `ModelRouter` serializes GPU LLM inference behind `GenerationGate`, the backend maintains **three independent residency pools** across Metal and the Apple Neural Engine. Models in different pools never evict one another and can execute concurrently across OS process and accelerator boundaries:

| Pool | Router & Worker | Accelerator | Residency Policy | Execution Concurrency |
| :--- | :--- | :--- | :--- | :--- |
| **Main LLM & GPU Embeddings** | [`ModelRouter`](../../src/heylook_llm/router.py) (`MLXProvider` or `LlamaServerProvider`) | Metal GPU | Bounded by [`max_loaded_models`](../../src/heylook_llm/config.py) (LRU eviction); switching `mlx` <-> `gguf` always evicts the other engine family | Serialized globally behind [`GenerationGate`](../../src/heylook_llm/providers/common/generation_gate.py) across `/v1/messages`, `/v1/cache/warm`, and GPU `/v1/embeddings` |
| **Isolated MLX Audio** | [`AudioRouter`](../../src/heylook_llm/audio_router.py) -> [`audio_worker.py`](../../src/heylook_llm/audio_worker.py) | Metal GPU (separate OS process & Metal queue) | Resident in `_models` until explicitly unloaded; never touches `ModelRouter` LRU | Runs **in parallel with `ModelRouter`** (streaming TTS overlaps LLM decoding); internal STT/TTS calls serialize behind `_infer_lock` in `audio_worker.py` |
| **Isolated CoreAI ANE** | [`CoreAIRouter`](../../src/heylook_llm/coreai_router.py) -> `heylook-coreai-worker` | Apple Neural Engine (ANE) | Co-resident STT and CoreML ANE embedding bundles up to [`COREAI_WORKER_MAX_LOADED_MODELS`](../../src/heylook_llm/coreai_router.py); never touches `ModelRouter` LRU or `GenerationGate` | Runs **in parallel with both Metal pools** on separate silicon; concurrent ANE calls share the OS Neural Engine scheduler |

Because of those pool boundaries, workload placement directly governs end-to-end latency and eviction behavior:

- **Primary chat/VLM on `ModelRouter`; keep routine embeddings off `ModelRouter` during live sessions.** At default `max_loaded_models`, sending `/v1/embeddings` to an `mlx` or `gguf` embedding model evicts the active chat model. Reserve GPU embedding models for offline or batch indexing (or raise `max_loaded_models` on high-memory hosts, noting that `GenerationGate` still serializes Metal calls and `mlx` vs. `gguf` remain mutually exclusive).
- **Prefer `coreai-ane` STT over `mlx-audio` STT during interactive voice calls.** Running STT on `CoreAIRouter` keeps transcription off `audio_worker`'s `_infer_lock` (preventing barge-in contention with streaming TTS) and leaves the Metal GPU completely idle during transcription so a client can overlap `POST /v1/cache/warm` (`open_final_user_turn: true`) with concurrent ANE STT and CPU [`audio_acoustics.py`](../../src/heylook_llm/audio_acoustics.py) extraction.
- **Keep one donor-backed `CustomVoice` TTS checkpoint on `AudioRouter`.** A single `CustomVoice` model with a grafted `speaker_encoder` and `prosody_axes` sidecar serves built-in speakers, registered clones, `instruct`, and continuous `prosody` / `prosody_end` trajectories without loading a sibling `Base` checkpoint. [`scripts/build_tts_prosody_pack.py`](../../scripts/build_tts_prosody_pack.py) builds the `prosody_axes` sidecar.
- **Place continuous background embeddings near the media source, with `coreai-ane` as non-evicting shared service or failover.** In multi-host setups where a companion GPU host already receives live camera frames, running a lightweight local embedder there avoids LAN round-trips and keeps the Mac's ANE completely clear for end-of-speech STT, while `CoreAIRouter`'s ANE embedding bundle provides zero-eviction failover and serves local macOS applications without touching the GPU.

---

## 4. Storage & Persistence: The SQLite (WAL) Model

Application state (conversations, messages, media blobs, presets, voices) is persisted in a local stdlib SQLite database (`WAL` mode, `foreign_keys=ON`) at `data/conversations.db`, resolved relative to the working directory and overridable with `$HEYLOOK_DB_PATH` (opt-in Loom weaves live separately in lazy WAL `data/loom.db`, overridable with `$HEYLOOK_LOOM_DB_PATH`):

- **One Connection, One Thread**: a single SQLite connection (`isolation_level=None`), with **every** operation -- reads included -- running on a `ThreadPoolExecutor(max_workers=1)`. That gives strict serialization (stronger than a lock: queued operations do not pile up blocking pooled threads) and keeps DB work off asyncio's shared default executor, while WAL mode permits concurrent external readers. Each operation runs in an explicit `BEGIN`/`COMMIT`/`ROLLBACK` transaction.
- **Dynamic Field Allowlists**: To prevent SQL injection without heavyweight ORMs, database update routines use strict frozensets ([`UPDATABLE_CONVERSATION_FIELDS`](../../src/heylook_llm/db.py), etc.).
- **No Migration Policy**: schema changes bump `_SCHEMA_VERSION`, which **drops and recreates only the versioned tables** -- the drop list is explicit in [`db.py`](../../src/heylook_llm/db.py). `presets` and `voices` are deliberately outside it: they are versionless config/asset registries promised to survive destructive operations. Migrations are explicitly avoided.
- **Authoritative Server Generation**: In chat generation (`POST /v1/conversations/{id}/generate`), the backend owns database persistence. It writes the user prompt, tracks streaming chunks, commits the assistant reply, and emits an authoritative `heylook_saved` event carrying the exact saved message IDs and timestamps.

---

## 5. Directory Structure & Key Packages

```
heylookitsanllm/
├── src/heylook_llm/             # Backend package root
│   ├── api.py                   # FastAPI app composition & middleware
│   ├── router.py                # ModelRouter: load/evict/pin, config merge at load
│   ├── schema/                  # Messages wire models + converters
│   ├── config.py                # Pydantic schemas, effect metadata, heylook.toml parser
│   ├── db.py                    # SQLite (WAL) persistence layer (conversations, presets, voices)
│   ├── tool_calling.py          # Engine-neutral Anthropic tool definitions, policy & stream filter
│   ├── model_registry.py        # Resolved-path model discovery & registry merge
│   ├── model_importer.py        # Model file inspection & sidecar pairing
│   ├── request_registry.py      # Active request tracking & cancellation
│   ├── model_service.py         # heylook.toml read/write, materialization, scan projection
│   ├── ram_fit.py               # Model sizing vs the live Metal working set
│   ├── gguf_metadata.py         # Zero-dependency GGUF header reader
│   ├── reasoning_parser.py      # Routing parsers + the StripSpecials wrapper
│   ├── samplers.py              # The sampler resolution cascade
│   ├── observability.py         # Single JSONL ingestion path (opt-in, default off)
│   ├── toml_comments.py         # Comment-preserving heylook.toml writes
│   ├── preset_io.py             # Portable JSON/Markdown/ZIP preset I/O and diffing
│   ├── preset_sync.py           # Reusable client preset sync (`heylook presets sync`) & Markdown snippet injection
│   ├── cli.py                   # Lightweight zero-MLX CLI (`heylook presets list|export|import|sync|assist`, `cartridge`)
│   ├── auth.py                  # Server-wide ASGI access gate ($HEYLOOK_API_KEY / ~/.heylook/api_key) + optional $HEYLOOK_ADMIN_TOKEN
│   ├── auth_api.py              # Browser session sign-in & logout (/login, /logout)
│   ├── audio_acoustics.py       # Stateless WAV physical signal descriptors for /v1/audio/transcriptions
│   ├── audio_models.py          # Zero-MLX STT/TTS & CoreAI ANE speech bundle recognition and voice discovery
│   ├── audio_router.py          # Isolated non-evicting MLX audio_worker.py subprocess supervisor
│   ├── audio_worker.py          # Child worker running mlx-audio STT (Parakeet, Nemotron, Cohere) & streaming Qwen3-TTS
│   ├── audio_runtime.py         # Signature-guarded MLX audio runtime overlays (Parakeet, CustomVoice speaker_encoder grafting, prosody_axes steering, PreparedVoiceCache, TalkerPrefixCache & compiled code predictor)
│   ├── coreai_router.py         # Isolated non-evicting Swift heylook-coreai-worker supervisor for ANE STT & CoreML ANE embeddings
│   ├── preset_snapshots.py      # Reconstructible MLX KV prefix snapshot disk store
│   ├── voice_store.py           # Content-addressed managed TTS voice store (data/voices/)
│   ├── storage_api.py           # Managed storage inventory & dry-run-default pruning (/v1/admin/storage*)
│   ├── applets/                 # Optional applet backend routers (/api/applets/*)
│   │   ├── anatomy_api.py       # 0% GPU anatomy run reader & live-capture coordinator
│   │   ├── anatomy_capture.py   # Resident-only MLX trace capture engine (data/anatomy/)
│   │   └── loom_api.py          # Opt-in Loom weave persistence (lazy WAL data/loom.db)
│   ├── providers/               # Engine provider implementations
│   │   ├── base.py              # BaseProvider, GenerationChunk, error classes
│   │   ├── mlx_provider.py      # MLX text & vision unified generation
│   │   ├── llama_server_provider.py # GGUF / llama-server subprocess manager
│   │   └── common/              # Shared gate, caches, prompt templates
│   └── *_api.py                 # Modular Starlette/FastAPI route controllers
├── frontend/                    # Vanilla JavaScript frontend (served at /)
│   ├── index.html               # v4 shell markup
│   ├── css/                     # Design tokens (tokens.css), primitives, shell & app CSS
│   ├── core/                    # Applet platform: shell, applet, drawer, switcher, server, ui/settings-panel
│   ├── applets/                 # 8 manifest-driven applets: chat, loom, audio, anatomy, embeddings, presets, models, perf
│   └── js/                      # Shared modules: api, settings, streaming, markdown-stream, load-panel, context-select, model-config, preset-bar, preset-io, preset-assist, audio-client, embed-kit, engine, hotkeys, storage, utils
├── scripts/                     # Developer & operational automation
│   ├── build_llama.py           # Canonical C++ builder for llama-server
│   ├── ram_report.py            # Unified RAM & Metal working set pre-flight
│   ├── gpu_wired_limit.sh       # Read/raise/persist iogpu.wired_limit_mb (set needs root)
│   ├── dev_server.sh            # Isolated test server launcher
│   └── vendor_frontend.py       # Vendored JS: --verify (offline), --check (+npm), --update
└── docs/                        # Tracked documentation and guides
    └── wiki/                    # This engineering wiki
```
