# Performance & Optimizations Wiki

End-to-end performance architecture across Apple Silicon hardware concurrency, pure-MLX caching/speculation/kernels, GGUF/`llama-server` tuning, and frontend rendering. Part of [docs/wiki/](../README.md).

Rules: [docs/rules/mlx.md](../../rules/mlx.md) · Incident history: [sharp_edges/mlx-caching-and-spec.md](../../architecture/sharp_edges/mlx-caching-and-spec.md)

| Page | Covers |
|---|---|
| [mlx_and_hardware.md](./mlx_and_hardware.md) | Apple Silicon gate/threads/`wired_limit`, `b1_runner` & `PrefixCacheStore`, vision cache, detokenizer, fast sampling, dense prefill, `D=512` verify SDPA |
| [gguf_and_frontend.md](./gguf_and_frontend.md) | GGUF/`llama-server` optimization flags & spec decode, incremental frontend streaming render |
