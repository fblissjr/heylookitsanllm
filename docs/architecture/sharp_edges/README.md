# Sharp edges: incident history and rule rationales

Dated history explaining why rules in `docs/rules/` exist — split by subsystem so agents only load the area they are working on. Crash postmortems live in [postmortems/](../postmortems/).

| File | Covers | Companion rules |
|---|---|---|
| [engine-contract.md](./engine-contract.md) | Provider contract, `engine` report parity, thinking, sampling cascade | [engine-contract.md](../../rules/engine-contract.md) |
| [gguf.md](./gguf.md) | `llama-server` template ladder, context, micro-batch, Metal residency, spec decode, build | [gguf.md](../../rules/gguf.md) |
| [mlx.md](./mlx.md) | Media placement, vision prefill, penalties, template ladders, custom kernels, recent model invariants | [mlx.md](../../rules/mlx.md) |
| [mlx-caching-and-spec.md](./mlx-caching-and-spec.md) | Prefix cache, CoW slice views, MTP rejection sampling, Qwen4 verify, recurrent checkpoints | [mlx.md](../../rules/mlx.md) |
| [api-and-store.md](./api-and-store.md) | Model registry, `heylook.toml`, routers, SSRF/CSRF, Messages wire, SQLite WAL, observability, worker locks | [registry-config.md](../../rules/registry-config.md) · [api-and-store.md](../../rules/api-and-store.md) |
| [frontend.md](./frontend.md) | Static serving, generation lifecycle, scroll anchoring, presets, storage, Mobile Safari | [frontend.md](../../rules/frontend.md) |
| [audio-and-embeddings.md](./audio-and-embeddings.md) | Embedding threads, windowed video, CoreML ANE multi-bucket, Qwen3-TTS, audio worker locks | [engine-contract.md](../../rules/engine-contract.md) |
| [repo-and-tests.md](./repo-and-tests.md) | Hand-copied lists, docs layout, dependency pins & overlays, smoke/E2E/MLX mock traps | [dependencies.md](../../rules/dependencies.md) · [tests.md](../../rules/tests.md) |
