# MLX engine

- **Native loader & boundary:** Load models/drafters via `src/heylook_llm/models/registry.py` (`NATIVE_MODEL_SPECS` / `NATIVE_DRAFTER_SPECS`) over shared `B=1` primitives (`models/_primitives/`). Zero `mlx_vlm` imports in `src/`; zero `providers/` imports under `models/`; no `default=False` perf flags or non-shapeless `mx.compile` under `models/`. Unowned day-0 architectures run on `gguf`. Keep MLX imports lazy in `models/registry.py` so `mlx_describe.py` never imports MLX; drop `weights` + `mx.clear_cache()` before `bind_runtime_optimizations()`. Every AR request runs `vlm_engine.generate` -> `b1_runner.py` + `PrefixCacheStore` (unknown cache classes run uncached `B=1`).
- **Wire identity:** `engine.runtime.value` reports `"mlx"`; `decoding.model_backend` and `speculative.drafter_backend` report `"native"`.
- **Capabilities & media placement:** `resolve_serves_vision` and `serves_video_for_config` (`loader_routing.py` + `processor.video_processor`) drive `/v1/models` and 400 guards. Pass bare `{"type":"image"|"video"}` markers in caller order (`vlm_inputs.content_for_template`). `system` images require `template_supports_system_media`; other non-user images and non-user/unsupported video return 400. `POST /v1/cache/warm` shares `vlm_inputs.render_warm_prompt` and skips prefill via `PrefixCacheStore.has_exact`.
- **Vision & prefix caching:** `VisionFeatureCache` keys on content hashes and encodes misses individually (BF16 batch invariance). `build_prefix_media_salt` salts prefix lengths by media spans ending `<= m` and avoids splitting spans across prefill chunks. `PrefixCacheStore` sizes to `APC_MEMORY_SHARE` (`APC_MEMORY_MAX_GB` wins); pressure misses report `cause: "memory"`. `POST /v1/cache/clear` empties both caches.
- **Penalties & logits shape:** Penalties count generated tokens only (`generation_core.generated_only`). Logits processors receive `(1, vocab)` — index with 1-D scratch vectors, never `zeros_like(logits).at[tokens]` (unchecked Metal scatter).
- **Speculative decoding (`mtp` & `dflash`):** `mlx_loader.py` binds `DFlashTargetProtocol`/`StatefulMTPDrafterProtocol` and fails closed with `drafter_skipped` on unsupported drafters. `vlm_engine.drafting_blocker` allows `_heylook_mtp_safe` penalties and `thinking.budget_tokens`/`thinking_loop_guard`; blocks `layer_contrast > 0` and prompts past `draft_max_context`. `speculative_verify.py` runs lossless block verification / Leviathan rejection sampling.
- **Custom Metal kernel 4-bar rule:** (1) check upstream PRs/kernels and confirm real-model calls; (2) ship env off-switch from day one (`HEYLOOK_QWEN4_MOE_FUSED`, etc.); (3) show `scripts/perf_ab.py` win (re-verify after MLX rebuilds); (4) unit test launch count + ULP-relative parity.
- **Dense prefill re-class:** Loader replaces `nn.QuantizedLinear` with `DensePrefillQuantizedLinear` (`kernels/linear_kernels.py`, off with `HEYLOOK_DENSE_PREFILL=0`). Accept both classes; `type(m) is nn.QuantizedLinear` matches nothing post-load.
- **Probes & MLX 0.33 trap:** Use `scripts/chain_probe.py` for caches (`NEAR-TIE` within one bf16 quantum OK) and `scripts/vlm_parity_probe.py` for vision. Qwen4 is chunk-sensitive — hold chunking fixed. On MLX `v0.33.0`, never set `MLX_SDPA_D512_MIN_KL=0`: crashes Gemma 4 31B `head_dim=512` `T > 1` verify (`832` vs `1024` threadgroup `RuntimeError`; keep default `1024`).
- **Prompt preview:** `unrendered_media` (sent, not shown) and `dropped_media` (not sent) come from `render_prompt_represents_media`.

## Threads, streams, memory

- **Pinned worker & stream:** Run every MLX forward off the event loop on `streaming_utils._executor_pool` (`async_generator_with_abort` / `run_on_pinned_worker`) inside `with mx.stream(mlx_stream.generation_stream)`, holding `_get_generation_gate()`, counted via `provider.generation_active()`. Never use `run_in_threadpool` or `asyncio.to_thread`.
- **Materialize before cross-thread storage:** Call `mx.eval(...)` on the creating worker before storing any `mx.array` view across requests (`PrefixCacheStore`, `VisionFeatureCache`, cached weights, embedding `model.state`) or overwriting mmap-backed `mx.load` files. Unevaluated slices retain the creating thread's `Stream(gpu, k)` and crash later workers.
- **Teardown & limits:** `unload()` waits for actives and gate waiters (30s cap; decrement actives before `gate.release()`). `_await_worker_shielded` shields `sync_gen.close()` from AnyIO cancellation. `b1_runner` holds `mlx_stream.wired_limit(...)`; `vlm_engine` resets peak memory per request. Route MemoryManager calls through `memory.safe_mm_call(...)`.
- **Layer & hook traps:** `.layers` can be a fresh-slice `@property` on pipeline-parallel models — mutate `inner.layers`/`.h`. `_batch_invariant_decode` bypasses `DecoderLayer.__call__`; hooks must cover both.
- **Telemetry:** Scrape per chunk via `perf_collector.ChunkTelemetry.absorb()`. TTFT and tok/s exclude `queue_wait_ms`.

## Tokenizers, templates, parsers

- Read EOS stop tokens from both `tokenizer_config.json` (`added_tokens_decoder`) and `tokenizer.json` (`added_tokens`) once at load.
- Stream through owned `models/_primitives/detokenizer.py`.
- Template ladder (`template_info.py`): `chat_template.heylook.jinja` > `chat_template.jinja` > embedded `tokenizer_config.json` > `chat_template.json`. Explicit `chat_template_source` force-installs; auto fills only when missing.
- Routing reasoning parsers never strip specials; `StripSpecials` wraps them when declared.

Why and history: [sharp_edges/mlx.md](../architecture/sharp_edges/mlx.md) and [sharp_edges/mlx-caching-and-spec.md](../architecture/sharp_edges/mlx-caching-and-spec.md).
