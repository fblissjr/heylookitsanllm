# Llama-Server & GGUF Wiki

Deep dive on how `heylookitsanllm` builds, spawns, and tunes `llama-server` for GGUF models. Part of [docs/wiki/](../README.md).

Rules: [docs/rules/gguf.md](../../rules/gguf.md) · Incident history: [sharp_edges/gguf.md](../../architecture/sharp_edges/gguf.md)

| Page | Covers |
|---|---|
| [build_and_spawn.md](./build_and_spawn.md) | Architecture rationale, `scripts/build_llama.py`, subprocess lifecycle & spawning (`llama_server_provider.py`) |
| [parameters_and_config.md](./parameters_and_config.md) | Spawn parameter catalog (incl. prompt reuse, micro-batch, templates, spec decode) and per-model configuration |
