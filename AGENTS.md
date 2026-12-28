# AGENTS.md

Apple Silicon inference server: FastAPI (`src/heylook_llm/`), pure-MLX (`models/`, `_primitives/`), gguf (`llama-server`), `mlx-audio`/`coreai-ane` workers, vanilla-JS v4 UI (`frontend/`).

## Routing (read only what you touch)

- **Context:** [VISION](VISION.md) · [CURRENT](docs/project/CURRENT.md) · [TODO](docs/project/TODO.md) · [active/](docs/project/active/README.md) · [api_contract](docs/api_contract.md) · [docs/](docs/README.md)
- **Gitignored:** `internal/`, `heylook.toml`, `coderef/` (read-only), `forks/`.

| Area | Rules | Deep dive |
|---|---|---|
| Engine contract, sampling, thinking | [engine-contract](docs/rules/engine-contract.md) | [wiki](docs/wiki/providers/README.md) · [edges](docs/architecture/sharp_edges/engine-contract.md) |
| MLX models, caches, spec, Metal | [mlx](docs/rules/mlx.md) | [wiki](docs/wiki/performance/README.md) · [mlx](docs/architecture/sharp_edges/mlx.md) · [cache/spec](docs/architecture/sharp_edges/mlx-caching-and-spec.md) |
| GGUF & `llama-server` | [gguf](docs/rules/gguf.md) | [wiki](docs/wiki/gguf/README.md) · [edges](docs/architecture/sharp_edges/gguf.md) |
| Registry, `heylook.toml`, API, SQLite | [registry](docs/rules/registry-config.md) · [api](docs/rules/api-and-store.md) | [wiki](docs/wiki/backend_core.md) · [edges](docs/architecture/sharp_edges/api-and-store.md) |
| Audio, TTS, embeddings, ANE | [engine-contract](docs/rules/engine-contract.md) | [edges](docs/architecture/sharp_edges/audio-and-embeddings.md) |
| Frontend (`frontend/`) | [frontend](docs/rules/frontend.md) | [wiki](docs/wiki/frontend/README.md) · [edges](docs/architecture/sharp_edges/frontend.md) |
| Tests, evals, smoke, E2E | [tests](docs/rules/tests.md) | [README](tests/README.md) · [edges](docs/architecture/sharp_edges/repo-and-tests.md) |
| Deps, scripts, apps | [deps](docs/rules/dependencies.md) · [scripts](docs/rules/scripts-and-apps.md) | [README](scripts/README.md) · [edges](docs/architecture/sharp_edges/repo-and-tests.md) |

## Commands

- `uv sync` · `heylookllm --log-level INFO` (`:8000`) · `scripts/dev_server.sh`
- `uv run pytest tests/unit/ tests/contract/ -v` · `cd tests/e2e && node run.mjs` (unsandboxed)

## Core rules

- **Derive, never hand-copy.** Extend canonical tuples/schemas; keep intermediates `None`/omitted until the terminal resolver.
- **Hardware:** 192 GB unified-memory dual-die Apple Silicon (~800 GB/s). Size caches/KV/tiles accordingly.
- **No migrations.** Solo deploy: drop/recreate SQLite tables or config cleanly.
- **Parallel sessions.** Stage files by name (never `git add -A`/`-u`/`.` or `git commit -a`); check `git status` before committing.
- **Git.** Commits OK; never push unless asked. On 1Password GPG errors: `git -c commit.gpgsign=false commit`. `GIT_CONFIG_GLOBAL=/dev/null` only for read-only git commands.
- **Done means:** unit + contract tests green (Metal skips OK), relevant area checks run (`docs/rules/tests.md`), docs updated in the same commit.
