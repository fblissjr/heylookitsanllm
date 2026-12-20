# Llama-Server & GGUF: Build & Spawn

Part of [docs/wiki/gguf/](./README.md). Next: [parameters_and_config.md](./parameters_and_config.md).

## 1. Architectural Overview & Rationale

`heylookitsanllm` supports quantized GGUF models alongside its native Apple MLX models. Rather than linking against `llama.cpp` using Python C-extensions (which introduce GIL contention, thread crashes, and packaging hurdles), `heylookitsanllm` runs **one dedicated `llama-server` subprocess per loaded GGUF model**.

### Key Architectural Invariants
1. **Subprocess Isolation**: If `llama-server` experiences a Metal shader fault, out-of-memory error, or crash, the Python FastAPI backend remains healthy.
2. **Deterministic Cleanup**: "Loaded" means a running subprocess. Evicting a model via LRU or idle timeout simply issues `SIGTERM` to the process group, guaranteeing that 100% of GPU/unified memory is instantly returned to macOS.
3. **Pure Python Standard Library**: [`llama_server_provider.py`](../../../src/heylook_llm/providers/llama_server_provider.py) has zero dependencies on MLX, PyTorch, or external HTTP libraries—it uses Python stdlib (`subprocess`, `urllib`, `socket`, `json`, `signal`).
4. **Single Inference Wire**: The provider translates between internal `ChatRequest` structures and `llama-server`'s `/v1/chat/completions` endpoint, streaming SSE frames back as slotted [`GenerationChunk`](../../../src/heylook_llm/providers/base.py) objects.

---

## 2. Building llama-server: `scripts/build_llama.py`

Because `llama.cpp` is a C++ project, standard Python dependency tools (`uv sync`, `pip`) cannot compile it. The project provides an automated, hardened build script: [`scripts/build_llama.py`](../../../scripts/build_llama.py).

### 2.1. Checkout & Workspace Rules
- **Clone Location**: Kept strictly **outside the repository**, in a fixed directory under the user's home (`.heylook/llama.cpp`); `--dir` or `$HEYLOOK_LLAMA_CPP_DIR` relocate it, in that precedence order. This guarantees multi-gigabyte build trees and C++ dependencies are never committed, packaged into wheels, or mixed with git history.
- **Blobless Clones**: Cloned using `git clone --filter=blob:none`, keeping disk footprints minimal while allowing any commit, tag, or branch to be checked out.
- **Release Versioning**: `llama.cpp` does not use semantic versioning; upstream tags every merge to `master` as `b<N>` (e.g. `b10814`). `build_llama.py` queries `git ls-remote` and builds the newest `b<N>` tag by default.
- **Unshallowing Repair**: `llama.cpp` computes its version number via `git rev-list --count HEAD`. If a checkout was shallow, the binary brands itself with an incorrect build number (e.g., "build 151" instead of "b10472"). `build_llama.py` detects shallow repositories and runs `fetch --unshallow` before compiling.
- **Remote-Tracking Branch Resolution**: When building `--rev master`, `build_llama.py` detaches onto `origin/master`, avoiding the common trap where local `master` remains stale because `git fetch` does not advance local branches.

### 2.2. CMake Flags & Engineering Rationale
The governing invariant for Apple Silicon builds is: **arithmetic executes inside Metal GPU shaders; CPU-side optimizations affect only the glue (tokenization, sampling, HTTP) and offer negligible throughput gains.**

| CMake Flag | Value | Architectural Rationale |
| :--- | :--- | :--- |
| `GGML_METAL` | `ON` | Enables the Metal backend -- the flag the rest of this table's reasoning rests on. |
| `GGML_METAL_EMBED_LIBRARY` | `ON` | Embeds the Metal shader **source** inside the binary, and the OS's Metal compiler builds it when the process starts. The binary is portable across filesystem paths without loose shader files, and shader code generation tracks the installed macOS, not Xcode. |
| `BUILD_SHARED_LIBS` | `OFF` | Produces a single, self-contained static binary suitable for subprocess spawning. |
| `GGML_NATIVE` | `ON` | Passes `-mcpu=native` to Clang, tuning instructions for the specific Apple Silicon host machine (M1/M2/M3/M4). It reaches only the CPU backend, so it tunes glue, not the Metal path. |
| `GGML_ACCELERATE`, `GGML_BLAS`, `GGML_BLAS_VENDOR` | `ON`, `ON`, `Apple` | Uses Apple's Accelerate framework for hardware BLAS matrix operations on CPU. It gets no work while every layer is offloaded, because BLAS takes host buffers only; it matters only if dense weights are ever placed on the CPU. |
| `GGML_CCACHE` | `ON` | Enables compiler caching; subsequent builds after tag bumps complete in seconds. |
| `LLAMA_BUILD_SERVER`, `LLAMA_BUILD_TOOLS` | `ON`, `ON` | `llama-server` lives under `tools/`, so both are needed. `LLAMA_BUILD_EXAMPLES` and `LLAMA_BUILD_TESTS` are `OFF`, and `CMAKE_BUILD_TYPE` is `Release`. |
| `LLAMA_BUILD_UI` | `OFF` | Skips downloading embedded web UI assets from remote network buckets. |
| `GGML_LTO` | `OFF` | Whole-program Link Time Optimization (LTO) only optimizes CPU glue, adds several minutes to linking, and breaks `ccache`. Upstream disables LTO across all platforms. (Opt-in via `--lto`). |
| `GGML_OPENMP` | `OFF` | Without OpenMP, `ggml` takes the `#else` branch of the same graph-compute entry point and uses its own threadpool -- same work partition, same affinity and priority handling. This is a choice of thread runtime, not threading versus none. macOS ships no `libomp`, so `OFF` is already what every upstream mac binary runs. (Opt-in via `--openmp`.) |

The whole flag set was checked against a current build in the [gguf runtime audit](../../testing/gguf_runtime_audit_2026-09-23.md) (§1), with nothing to change; that record also covers what does not apply on this hardware (§2) and when a toolchain update calls for `--rebuild`.

#### Defusing the Upstream `--openmp` Trap
Upstream `ggml` only *warns* when OpenMP is missing and quietly links the default threadpool build anyway, so `-DGGML_OPENMP=ON` can produce a binary identical to a non-OpenMP one while the **requested** cache variable still reads `ON`. The cache keeps the request and the resolution as separate entries, and it is the resolved one that tells the truth.

Both defences below apply **only when you pass `--openmp`** -- the default build is OFF and is not refused:
- `build_llama.py` spells out the exact AppleClang include and library paths for Homebrew `libomp`, because requesting OpenMP alone does not find it.
- After configuration it reads the **resolved** OpenMP variable out of `CMakeCache.txt` and **refuses to build** if it came back off. The manifest records that resolved value too, for the same reason.

#### Why `GGML_METAL_NDEBUG` is Intentionally NOT Set
Setting `GGML_METAL_NDEBUG` compiles out load-time diagnostics, including the critical Metal warning: *"allocated size is greater than recommended max working set size"*. That warning is the ceiling which actually refuses loads on a big-unified-memory Mac, so retaining it is essential for diagnosing memory refusals. There is no throughput to gain by silencing it and real diagnostics to lose.

#### `CMakeCache.txt` Auto-Heal on Stale System Packages
CMake caches `find_package` results as static filepaths. When Homebrew upgrades a dependency (e.g. OpenSSL 3.6.3 to 3.6.4), CMake's cache contains dangling paths. `build_llama.py` catches configure failures on reused build trees, automatically drops `CMakeCache.txt`, and retries configuration cleanly.

### 2.3. Build Manifest & Stamp Verification
The script builds three targets -- `llama-server` plus the two instruments of §2.4. Afterwards it writes a `heylook-build.json` manifest into the build directory, **then** runs `llama-server --version` and verifies the reported build number and Git SHA against the checked-out source. That order is deliberate and commented as such: the manifest must describe the binary that exists even when the stamp check refuses it, or `--status` starts lying.

The manifest records the requested `cmake_args` alongside an `effective` block of **resolved** values -- which is the point of it. Requested args are a statement of intent and CMake can silently downgrade one; the manifest has to describe the binary, not the wish. Shape:
```json
{
  "rev": "<build tag>",
  "sha": "<commit sha>",
  "targets": [...],
  "cmake_args": [...],
  "effective": {"GGML_OPENMP_ENABLED": "OFF", "GGML_LTO": "OFF", ...},
  "binary": "<home>/.heylook/llama.cpp/build/bin/llama-server",
  "sha256": "<binary digest>",
  "version": "<the --version line>",
  "built_at": "<timestamp>"
}
```

### 2.4. Sibling Instruments Built From the Same Commit

Two further binaries come out of the same build. Neither is ever invoked by the
server, and both exist so that a question about llama-server can be answered by
llama.cpp itself rather than by a model of it. Building them here is what makes
them trustworthy: they carry the same commit as the binary whose behaviour they
describe, and a measurement taken with a differently-versioned tool is not a
measurement.

**`llama-bench`** -- the instrument for any "is this flag a win" question:
controlled prompt and generation lengths, repeats, a standard deviation, one
process. Every micro-batch figure behind §4.1 came from it.

**`llama-fit-params`** -- llama.cpp's own memory projector. It prints, per
device, the model / context / compute memory it *would* use, computed from GGUF
metadata with no weights loaded, and exits. Two things about it are worth
knowing before reaching for it:

- **It is not a llama-server flag.** Upstream registers `--fit-print` against
  this tool's example only, so it does not appear in the server's `--help` and
  passing it there is an argument error. The same projection *is* printed
  during a normal verbose spawn, before tensor loading -- but only as a side
  effect of a spawn that then goes on to load the model.
- **It refuses `--mmproj`.** A multimodal projector has to be costed
  separately; llama-server reports its own worst-case projector estimate at
  spawn.

**What it is for, and why the fit panel does not use it.** [`ram_fit`](../../../src/heylook_llm/ram_fit.py)
sizes a GGUF entry by summing **file bytes**, and reads no placement field at
all -- not the expert-offload options, not the GPU-layer count. Its
Metal-working-set line therefore assumes every byte becomes GPU-resident. That
holds for most models here and is false for an architecture that keeps large
tables host-side, where a substantial fraction of the file stays on the host
and the panel overstates GPU need by that amount.

The consequences are bounded, and knowing the bound is what keeps this from
looking more alarming than it is. The reclaimable-RAM line is unaffected, since
host-side bytes are still RAM. Exceeding the working set is a `warn` for GGUF
and never a `fail`, so nothing is wrongly refused. What is left is an
overstated GPU need, a false thin-headroom warning, and
[`_auto_ubatch`](../../../src/heylook_llm/providers/llama_server_provider.py)
choosing the narrow micro-batch where the wide one would have been safe --
recoverable by storing `n_ubatch` on that entry, which always wins.

Wiring `ram_fit` to this tool was **considered and declined** (owner, 2026-09-08):
one served model is affected, the workaround is a single config line, and
adopting it would restate the thin-headroom threshold in units that the two
spawns which calibrated it were never measured in. The tool ships so the true
answer is one command away. The triggers to revisit are named: expert offload
coming into use, which would make the panel wrong *by construction* rather than
for one architecture, or the false warning becoming a nuisance. The verification
and its conditions live in `internal/research/`, per the numbers rule in the
[wiki README](../README.md).

---

## 3. How Heylook Spawns llama-server (`llama_server_provider.py`)

When a model is requested, [`LlamaServerProvider.load_model()`](../../../src/heylook_llm/providers/llama_server_provider.py) initializes and monitors the subprocess.

```mermaid
sequenceDiagram
    participant Router as ModelRouter
    participant Provider as LlamaServerProvider
    participant Subproc as llama-server Subprocess
    participant Health as HTTP Probe (/health & /props)

    Router->>Provider: load_model()
    Provider->>Provider: Resolve binary (config server_binary > $HEYLOOK_LLAMA_SERVER > canonical build)
    Provider->>Provider: Pick port (ephemeral unless configured)
    Provider->>Provider: Resolve chat template (ladder), ONCE
    Provider->>Provider: Pre-flight model, mmproj, draft, template files
    Provider->>Provider: Build argv (auto micro-batch sized here)
    Provider->>Subproc: subprocess.Popen(args, start_new_session=True)
    Note over Provider,Subproc: Tracked in _ACTIVE_PROCS (atexit killer)
    loop Health Check (up to startup_timeout_s)
        Provider->>Health: GET http://127.0.0.1:{port}/health
        alt HTTP 503 "Loading model"
            Health-->>Provider: Warming (continue polling)
        else HTTP 200 OK
            Health-->>Provider: Model ready
        else Process exited (ANY return code, including 0)
            Provider-->>Router: Raise RuntimeError naming the log (or that logging was off)
        end
    end
    Note over Provider,Subproc: on timeout the provider unloads before raising
    Provider->>Health: GET /props
    Health-->>Provider: Capture running context size (n_ctx)
    Provider-->>Router: Ready for generation
```

### 3.1. Binary Resolution Order & Shadow Warnings
[`_resolve_binary()`](../../../src/heylook_llm/providers/llama_server_provider.py) applies a strict lookup hierarchy:
1. `config["server_binary"]` (explicit in `heylook.toml`)
2. `$HEYLOOK_LLAMA_SERVER` environment variable
3. **Canonical Build** (`LlamaServerProvider.DEFAULT_BUILD`): `.heylook/llama.cpp/build/bin/llama-server` under the user's home, built by `scripts/build_llama.py`. If none of the three yields a file, load fails loudly.

**Shadow Warning**: If an environment variable or `heylook.toml` override is used while a canonical build exists, the backend emits a loud warning on every spawn, preventing stale development binaries from silently shadowing fresh canonical builds.

### 3.2. Subprocess Lifecycle & Process Group Isolation
- **`start_new_session=True`**: `llama-server` is spawned in its own process **group**, so unload can signal the whole process tree rather than just the top process.
- **Orphan Prevention (`_ACTIVE_PROCS`)**: When running in an isolated process group, terminal `Ctrl-C` signals are only sent to the foreground group (FastAPI). To prevent orphaned background `llama-server` instances, all spawned processes register in module-level `_ACTIVE_PROCS`. An `atexit` hook iterates through the set and terminates remaining process groups with `SIGTERM`.
- **Ephemeral Port Allocation (`_free_port()`)**: Binds a socket to `127.0.0.1:0` to obtain an available port, avoiding hardcoded port collisions.
- **Log Management**: `llama-server` opens **no files of its own** under heylook's argv. Everything file-shaped in it is opt-in and heylook passes none of it: `--log-file`, `--log-prompts-dir` (prompt TEXT) and `--slot-save-path` (KV cache to disk). Its prompt cache (`-cram`) is RAM-only; there is no disk path for it.

  "Under heylook's argv" is doing real work in that sentence, and there are exactly two ways around it, both handled below rather than assumed away: `extra_args` (**refused** -- `GGUFModelConfig.DISK_WRITING_FLAGS`) and llama.cpp's own `config.ini` (**reported**, because it cannot be overridden). Subject to those, the only reason anything lands on disk is heylook redirecting the child's merged stdout/stderr, controlled by `observability_level`:
  - `observability_level == "off"` (default): the output is kept nowhere. It still goes to a pipe, which a daemon thread (`_pump_output`) drains for the life of the process -- a pipe nobody reads fills and then blocks `llama-server` mid-write -- handing each line to the cache witness (§4.6), which keeps only the cache events it recognizes. Nothing reaches disk.
  - `observability_level > "off"`: the same thread also writes every line to `logs/llama_server_{safe_model_id}.log`.

  At either level, while the model is loading, the pump also hands each line to `SpawnLog`, which holds llama-server's own error if it prints one: the lines from the first error line on (`_LOAD_ERROR_START`: an `E` level line, a bare `error:`, a ggml assert or a C++ abort), bounded by `LOAD_ERROR_LINES`. A load that exits or times out quotes them in its message under `llama-server said:`. Nothing else is held, and `loaded()` drops it once the model serves, so this is the failure's own message, not a log. On exit the wait loop joins the pump before reading it, because the process can be reaped before the pump has read what it printed on the way out.

  Two properties of that file worth knowing before raising the level: it is opened **append**, and it is **not rotated** -- `observability.rotate_streams` covers `metrics.jsonl` and `events.jsonl` only, so this one grows unbounded and retention never prunes it.

  What reaches it: every spawn passes `-lv 4` (trace, one below llama.cpp's debug level; the comment above it in `_build_args` says why: libllama's own INFO lines, which state what an auto setting resolved to, print only at trace). So the stream carries load-time model/Metal info and libllama's INFO lines, per-slot lifecycle and prompt-cache state (`SLT_TRC`/`SRV_TRC`), per-request timings and the per-request **draft-acceptance** line. Request bodies are `SRV_DBG` (debug, level 5) and are not printed. The trace-level calls in the build tree's `tools/server/`, read 2026-10-01, carry token counts, sizes, paths, sampler settings and the chat template's example format (rendered from fixed example messages in `common_chat_format_example`), not prompt or response text.
- **Pre-Flight File Checks**: before spawning, `load_model()` stats `model_path`, `mmproj_path` and `draft_model_path` and names the offending **field** if one is missing. This happens in `load_model`, not in `_build_args` (which stays pure so the argv drift test can call it with paths that do not exist), and it happens *before* argv is built, because the auto micro-batch sizes the model's files and a missing file must fail with the message that names the field rather than inside sizing.

  It matters because at the default observability level the subprocess's output is kept nowhere, so `llama-server` exiting on an absent file left **no diagnostic anywhere** (this was before load failures quoted llama-server's error, above): a `heylook.toml` entry left behind by a directory rename produced `exited with code 1 -- output not captured` and nothing else. Worse, the missing file had already been noticed and thrown away -- `_sidecar_chat_template` stats the weights and returns `None` when they are absent, so the template ladder silently degraded to its bottom rung and the spawn log announced a template decision for a model file that did not exist.

- **`LLAMA_ARG_*` environment variables are surfaced, not stripped -- with exactly one exception**: `llama-server` reads most flags from `LLAMA_ARG_*` env vars. A CLI arg heylook passes **wins** over its env var (llama.cpp warns and overrides), so anything in the spawn argv is safe. But a flag heylook does *not* pass is set **silently**, and the running process then differs from what `heylook.toml` and the admin API say it is. The provider logs a warning naming any such variables it finds. They are deliberately not scrubbed from the child's environment -- someone may be using one on purpose, and quietly editing the child's environment would be its own invisible behaviour change.

  **`LLAMA_ARG_LOG_FILE` is removed** from the child's environment at spawn (`_ENV_STRIPPED_AT_SPAWN`), because it does not merely change behaviour -- it defeats the switch above. Set, it makes `llama-server` open its own log file, so `observability_level = "off"` would still put a file on disk; and llama.cpp's logger writes to a set file **instead of** stdout rather than in addition to it (`common/log.cpp`: `if (!fcur) { fcur = stdout; }`), so it would also divert the stream heylook *does* capture when the level is raised. heylook owns this subprocess's log destination, and `off` has to mean nothing on disk.

  This closes the whole env-borne write surface, not just part of it: of llama.cpp's three disk-writing options, only `--log-file` carries a `.set_env` in `common/arg.cpp`. `--log-prompts-dir` and `--slot-save-path` are CLI-only and can never arrive from the environment. Every *other* `LLAMA_ARG_*` is a behaviour knob someone may be setting deliberately, so it still gets the warning and not the scrub.

  The warning also covers the env vars llama.cpp reads **without** the `LLAMA_ARG_` prefix, which the filter used to miss entirely (`_ENV_SURFACED_UNPREFIXED`). `LLAMA_API_KEY` is the one that breaks heylook rather than merely changing it: set, llama-server demands a bearer token heylook never sends, and `/health` is a **public** endpoint, so the load succeeds, the model reports READY, and every generation afterwards 401s while `_read_running_ctx` swallows its own 401 and leaves `context_running` null. Nothing else in the stack names the cause. `MTMD_BACKEND_DEVICE` (mmproj tower placement) is surfaced for the ordinary reason. `HF_TOKEN` is deliberately excluded -- near-ubiquitous, and heylook passes local paths so llama-server never downloads.

  Two things the strip does **not** reach, both closed or disclosed rather than left implicit:

  - **`extra_args` is appended to argv verbatim** (and is `file_only`: set in `heylook.toml` only, stripped from untrusted `model.heylook.toml` sidecars at discovery, and refused over HTTP since v2.0.123), so it could carry the same three flags straight past the switch -- and `--log-prompts-dir` there writes **prompt text** to disk at `observability_level = "off"` with nothing announcing it. A `GGUFModelConfig` validator now refuses all three (matching the flag *name*, so the `--flag=value` form is caught too) and names `observability_level` as the lever instead. It lives on the config rather than at spawn so an import, an admin `PATCH` and a hand-edited `heylook.toml` all hit it.
  - **llama.cpp reads `/etc/llama.cpp/config.ini` and the user config dir's `llama.cpp/config.ini` (`$XDG_CONFIG_HOME`, else the platform default) before both env and CLI** (`common/arg.cpp`: *"config file applies first, so env variables and CLI arguments override it"*), and their keys dispatch into the same arg handlers. A `log-file` line there is a spawn setting heylook neither passes nor can counter -- the only counter would be passing `--log-file` ourselves, which redirects the stream we capture. So the provider **reports their existence** at spawn instead of claiming an ownership it does not have.

  The removal is **logged at WARNING**, naming the variable and its value. That is what keeps the surfaced-not-stripped reasoning intact rather than contradicting it: the objection to stripping is that it is invisible, not that it is wrong. There is deliberately no shell-level equivalent -- llama.cpp has no negative form of the variable (the only env var is the positive one), and an `unset` in a shell profile would cover an interactive shell while missing launchd, E2E harnesses and every other spawn path.

- **The Metal residency keep-alive is set, not inherited from llama.cpp's default** (`METAL_KEEP_ALIVE_ENV`). ggml-metal keeps the weights' residency requested for `GGML_METAL_RESIDENCY_KEEP_ALIVE_S` after the last GPU work, then lets the pages go cold, and the next request pays to bring them back, which on a model near the working-set ceiling is a large first-token delay. This heartbeat is llama.cpp's, and separate from heylook's idle unload. The provider sets it to `METAL_RESIDENCY_KEEP_ALIVE_S`, which amounts to the life of the process: heylook's idle unload ends the process, so residency lasts exactly as long as heylook keeps the model loaded, and a live change to the idle threshold or a pin cannot leave it stale. It is a finite constant because ggml-metal counts it down in an `atomic_int` of short ticks and a value past that range wraps and disables residency. A value already in heylook's environment wins and is logged. Why and the measured idle cost: [sharp_edges/gguf.md#gguf-metal-residency-keep-alive](../../architecture/sharp_edges/gguf.md#gguf-metal-residency-keep-alive).

- **The template decision is logged at every spawn**, naming which rung of the ladder won and the file (if any). Dropping a `chat_template.jinja` next to the weights is now enough to change the prompt format with no config change at all; unannounced, that is a behaviour change with no artifact naming it, and this log line is that artifact.

- **A template call llama-server cannot run is warned at spawn.** llama-server renders with llama.cpp's own template engine, not jinja2, and it lacks some Python methods. A call to one is a 500 only on the request whose input reaches it, so the template looks fine until then. After the template line, the spawn scans the body in force, whichever rung won, with [`chat_template_files.llama_engine_gaps`](../../../src/heylook_llm/chat_template_files.py), and logs a warning naming each such call and its line. The scan reads the template's syntax tree rather than rendering it, so it finds a call in a branch no test input enters. It checks method calls only (not filters or tests), against `LLAMA_JINJA_METHODS`, a table that a unit test pins to the build's `common/jinja/value.cpp`. The template editor reports the same list as `engine_gaps` on every read. Why: [sharp_edges/gguf.md#gguf-chat-template-ladder](../../architecture/sharp_edges/gguf.md#gguf-chat-template-ladder).

### 3.3. Readiness Polling & Running Context Capture
1. **Polling `/health`**: polls on a fixed short interval up to `startup_timeout_s` (the default is on the field in [`config.py`](../../../src/heylook_llm/config.py)). A 503 carrying `"Loading model"` means it is still loading weights and warming Metal shaders; 200 means ready. Any process exit during the wait -- **including a clean one** -- is a load failure.
2. **Capturing `running_ctx` and `chat_template_caps` via `/props`**: Immediately after `/health` passes, the provider queries `GET /props` (`_read_running_ctx()`) to inspect `default_generation_settings.n_ctx` (the actual context memory allocated by `llama-server`) and `chat_template_caps` (`supports_system_role`, `supports_tools`, `supports_parallel_tool_calls`, `supports_typed_content`), which are surfaced via admin APIs (`engine.context` and `engine.template.caps`).

---
