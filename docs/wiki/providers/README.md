# Providers Architecture Wiki

How `heylookitsanllm` abstracts MLX and GGUF engines behind one `BaseProvider` and `engine` contract, plus reasoning parsers, thinking budgets, and persistent snapshots. Part of [docs/wiki/](../README.md).

Rules: [docs/rules/engine-contract.md](../../rules/engine-contract.md) · Incident history: [sharp_edges/engine-contract.md](../../architecture/sharp_edges/engine-contract.md)

| Page | Covers |
|---|---|
| [contract_and_providers.md](./contract_and_providers.md) | Provider topology, `BaseProvider`, `EngineDescription`, `GenerationChunk`, `MLXProvider`, `LlamaServerProvider`, config matrix |
| [reasoning_and_decoding.md](./reasoning_and_decoding.md) | Reasoning parsers, thinking budget & end-thinking, worker lifecycle, `layer_contrast`, prefix snapshots & cartridges, `StripSpecials` |
