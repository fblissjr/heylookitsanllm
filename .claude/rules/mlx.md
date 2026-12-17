---
paths:
  - "src/heylook_llm/models/**"
  - "src/heylook_llm/providers/{mlx_provider,mlx_describe,mlx_embeddings}.py"
  - "src/heylook_llm/providers/common/**"
  - "src/heylook_llm/{reasoning_parser,thinking_parser,streaming_utils,perf_collector,memory}.py"
  - "scripts/{chain_probe,vlm_parity_probe,perf_ab}.py"
---

# MLX engine

- **Two-tier MLX loader & upstream boundary:** MLX models and drafters load through `src/heylook_llm/models/registry.py` (`HEYLOOK_NATIVE_MODELS`, default on). Native families (currently `qwen4*` + `qwen4_exp_mtp` + `dflash2`) live under `src/heylook_llm/models/` over shared `B=1` primitives (`models/_primitives/`) with zero direct `mlx_vlm` imports (AST-enforced by `tests/unit/test_mlx_decoupling_boundary.py`); all other checkpoints (and `HEYLOOK_NATIVE_MODELS=0`) fall back to `providers/common/mlx_vlm_adapter.py`. `models/registry.py` keeps MLX imports lazy so `mlx_describe.py` never imports MLX. Every AR text/vision request runs on `vlm_engine.generate` -> `b1_runner.py` + `PrefixCacheStore` (`prefix_cache.py`). Models with unknown cache classes run uncached B=1 (`reuse_mode: "uncached"`).
- **Owned runtime vs upstream library:** heylook owns the engine loop, `PrefixCacheStore`, samplers (`providers/common/samplers.py`), stop-token set (resolved once at load, never mutated per request), streaming detokenizer (`lm_detokenizer.py`), `GracefulThinkingBudgetCriteria`, `thinking_loop_guard`, `speculative_verify.py`, `CacheReport`, and native Wave 3A model modules (`models/qwen4/`). For unported models it depends on `mlx-vlm` via `mlx_vlm_adapter.py` (which also supplies processors, base cache classes, and row-invariant verifier kernels). `engine.runtime.value` stays `"mlx-vlm"` on the wire; native ownership is reported in `engine.runtime.source`, load logs, and `_heylook_native_*` stamps.
- **Capabilities & media placement:** `resolve_serves_vision` and `serves_video_for_config` (`loader_routing.py`, plus `processor.video_processor is not None`) drive both `/v1/models` and 400 guards. Pass block-form content with bare `{"type":"image"|"video"}` markers in caller order (`vlm_inputs.content_for_template`). `system` image blocks are accepted only when `template_supports_system_media` passes; other non-user images and non-user/unsupported video return HTTP 400. `POST /v1/cache/warm` shares `vlm_inputs.render_warm_prompt` and skips prefill via `PrefixCacheStore.has_exact`.
- **Vision & prefix caching:** `VisionFeatureCache` keys on pixel/video content hashes (never URLs) and encodes missed items individually so BF16 ViT tensors stay batch-invariant. `build_prefix_media_salt` (`PrefixMediaSalt`) salts each prefix length `m` by media spans ending `<= m` and avoids splitting media spans across prefill chunks. `PrefixCacheStore` sizes to `APC_MEMORY_SHARE` (`APC_MEMORY_MAX_GB` wins) and reports pressure misses as `cause: "memory"`. `POST /v1/cache/clear` empties both `PrefixCacheStore` and `VisionFeatureCache`.
- **Penalties & logits shape:** MLX penalties count generated tokens only (`vlm_engine.generate` wraps processors in `generation_core.generated_only`). Logits processors receive `(1, vocab)` — index the vocab axis with 1-D scratch vectors, never `zeros_like(logits).at[tokens]` (unchecked Metal scatter).
- **Speculative decoding (`mtp` & `dflash`):** `MLXProvider._load_drafter` loads drafters via `mlx_vlm_adapter`, binds `mlx_vlm_patches.bind_mtp_drafter` (+ `gemma4_runtime.bind_gemma4_drafter` on Gemma 4), and fails closed with `drafter_skipped` on unsupported drafters. `vlm_engine.drafting_blocker` allows `_heylook_mtp_safe` generated-token penalties and `thinking.budget_tokens`/`thinking_loop_guard`, while blocking `loop_contrast > 0`, `layer_contrast > 0`, and prompts past `draft_max_context`. `speculative_verify.py` runs lossless block verification / Leviathan rejection sampling.
- **Custom Metal kernel 4-bar rule:** Any `mx.fast.metal_kernel` or upstream override must: (1) verify upstream PRs/kernels first and confirm real-model calls; (2) ship an env off-switch from day one (`HEYLOOK_QWEN4_MOE_FUSED`, etc.); (3) show a `scripts/perf_ab.py` win (re-verified after MLX rebuilds); (4) have a unit test asserting launch count + ULP-relative parity.
- **Cache & parity probes:** Run `scripts/chain_probe.py` for cache changes (`NEAR-TIE` within one bf16 quantum is not a failure) and `scripts/vlm_parity_probe.py` for vision changes. Qwen4 is chunk-sensitive (near-tied MoE rounding), so hold chunking fixed rather than expecting free-text equality across chunk sizes.
- **Prompt preview:** `unrendered_media` (sent, not shown) and `dropped_media` (not sent) are distinct fields answered by each provider's `render_prompt_represents_media`.

## Threads, streams, memory

- **Pinned worker & stream:** Every MLX forward off the event loop runs on `streaming_utils._executor_pool` (`async_generator_with_abort` / `run_on_pinned_worker`) inside `with mx.stream(mlx_stream.generation_stream)` (only diffusion keeps `mlx_vlm_adapter.diffusion_generation_stream()`), holds `_get_generation_gate()`, and counts itself via `provider.generation_active()` on the worker. Never run MLX on Starlette's `run_in_threadpool` or `asyncio.to_thread`.
- **Materialize before cross-thread storage:** Any `mx.array` view/tensor stored across requests (`PrefixCacheStore`, `VisionFeatureCache`, cached weights, embedding `model.state`) MUST be materialized with `mx.eval(...)` on the creating worker before storing — unevaluated slices retain the creating thread's `Stream(gpu, k)` and crash later workers. Same for mmap-backed `mx.load` before cross-thread use or overwriting `mx.save_safetensors`.
- **Teardown & limits:** `unload()` waits for actives and gate waiters (30s cap; actives decrement before `gate.release()`). `_await_worker_shielded` shields `sync_gen.close()` from cancelled AnyIO scopes. `b1_runner` holds `mlx_stream.wired_limit(...)`; `vlm_engine` resets peak memory per request. Route MemoryManager calls through `memory.safe_mm_call(...)`.
- **Layer & hook traps:** `.layers` can be a fresh-slice `@property` on pipeline-parallel models — mutate `inner.layers`/`.h`. Fast batch-invariant decode/verify paths (`_batch_invariant_decode`) bypass `DecoderLayer.__call__`; hooks must cover both.
- **Telemetry:** Per-chunk scraping goes through `perf_collector.ChunkTelemetry.absorb()`. TTFT and tok/s exclude `queue_wait_ms`.

## Tokenizers, templates, parsers

- Read EOS stop tokens from both `tokenizer_config.json` (`added_tokens_decoder`) and `tokenizer.json` (`added_tokens`), resolved once at load.
- Stream through vendored `providers/common/lm_detokenizer.py` (never `mlx_vlm`'s BPE detokenizer; nothing imports `mlx_lm`).
- Chat template ladder (`template_info.py`): operator override (`chat_template.heylook.jinja`) > `chat_template.jinja` > embedded `tokenizer_config.json` > `chat_template.json`. Explicit `chat_template_source` force-installs; auto fills only when missing.
- Routing reasoning parsers never strip specials themselves; `StripSpecials` wraps them when declared. `TestParserInvariants` pins chunk invariance and non-structural text preservation.

Why and history: [sharp_edges.md](../../docs/architecture/sharp_edges.md) "MLX engine".
