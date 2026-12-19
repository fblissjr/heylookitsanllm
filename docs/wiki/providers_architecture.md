# Providers Architecture

This document explains the provider subsystem in `heylookitsanllm`. Providers bridge abstract generation requests to specific hardware backends and inference engines.

---

## 1. Provider Topology & Contracts

All providers inherit from [`BaseProvider`](../../src/heylook_llm/providers/base.py). Two are registered (the `mlx_embedding` provider was removed in v2.0.41; nothing used it).

```python
# src/heylook_llm/config.py
PROVIDER_CONFIG_CLASSES = {
    "mlx": MLXModelConfig,
    "gguf": GGUFModelConfig,
}
```

```mermaid
flowchart TD
    Base["BaseProvider (Abstract Interface)"]
    Base --> MLX["MLXProvider<br/>In-Process Metal / mlx-vlm"]
    Base --> GGUF["LlamaServerProvider<br/>Subprocess HTTP SSE Adapter"]

    MLX --> UnifiedText["UnifiedTextStrategy (Text Generation)"]
    MLX --> VLMVision["VLMVisionStrategy (Pre-filled Cache)"]
```

### Embedding operation

The same two providers implement `BaseProvider.embed()`. Recognition and semantic
metadata live in `embedding_models.py`; media ownership and result validation
live in `providers/common/embedding.py`. The route leases a persistent worker,
reserves model activity against eviction and enters the process-wide inference
gate. Cancellation and failures retain ownership until work and cleanup finish.

MLX loads the full upstream mlx-vlm embedding model and processor, including
image and audio towers, and consumes its pooled `text_embeds`. All model state,
including private lazy buffers, is materialized on the loading worker before it
can move to an inference worker. Text-only items in a request share one render
and run as padded forwards, chunked so rows times the longest row stays within
one context; each row's own length comes from its attention mask, so token
counts and the context refusal match a single-item request. Items with media
run one forward each, after trailing patch slots that no image or frame uses are
cut from the processor's padded grid (the tower masks them anyway). At load, `providers/mlx_embeddings.py`
routes `EmbeddingGemma2Processor` through its own `get_processor_dict` / `_get_arguments_from_pretrained`
construction when `transformers >= 5.0` replaces that hook with `_resolve_subprocessors` (standing down
automatically once upstream `mlx-vlm` defines `from_pretrained` or `_resolve_subprocessors`, with zero
global class mutation), and binds heylook's row gather in place of the Gemma 4 vision tower's one-hot
position lookup on that model instance (bit-identical; a contract test pins it to the upstream method). A video block that asks for
`windows` also gets one vector per consecutive or sliding window (`providers/video_windows.py`, with parity in CoreAI ANE):
`stride` defaults to `seconds` (stopping once a window reaches the clip end without a redundant truncated tail,
and refusing requests whose window count exceeds `engine.embedding.video_windows.max_windows`); heylook passes
its own frame sampler to mlx-vlm's decoder, picks frames per window (the model's own fixed `fps` rate by default,
or `"content"` mode's 1 fps anchors plus outlier frames up to a duration-scaled `min(max_frames, max(2, ceil((hi - lo) * fps)))`
budget), and feeds the decoded frames back with upstream sampling off; the whole-video vector
stays upstream's. llama-server samples video itself, so gguf refuses windows. GGUF launches its existing llama-server process
in embedding mode with mean pooling and a non-causal batch covering the context;
its adapter translates ordered content to llama-server's multimodal endpoint.
Neither path passes embedding inputs through generation, chat samplers or APC.

A new upstream embedding family extends recognition/metadata and any necessary
processor adapter, with reference fixtures. It does not add a provider, registry,
scheduler or HTTP route. See [the API contract](../api_contract.md).

### 1.1. BaseProvider Interface Contract
Only two members are `@abstractmethod`; the rest are concrete base-class behaviour a provider may override.

**Must implement:**
- **`load_model()`**: Initializes the model (in-process MLX weights, or the GGUF `llama-server` process).
- **`create_chat_completion(request: ChatRequest, abort_event=None)`**: Generator yielding `GenerationChunk` objects.

**Declared on the base, but the base bodies are stubs -- the behaviour is in the overrides:**
- **`render_prompt(request) -> str`**: the contract is "render the exact prompt the model sees, without taking an execution slot". The **base raises `NotImplementedError`**; MLX and llama-server implement it.
- **`check_capacity()`**: the contract is "raise `ModelBusyError` (HTTP 503) when the queue is saturated". The **base is a no-op** -- no admission limit -- so a provider that does not override it has none.
- **`get_metrics()`** feeds `/v1/system/metrics` and `/status`; both engines implement it, and a reading they cannot make is None, never 0. gguf reads its llama-server process's resident size (`process_memory.resident_mb`, one syscall, no call into the process; not physical footprint, which leaves out the weights llama-server maps from the file), the running context from `/props` at ready, and the last request's token total; MLX reports the whole server's Metal memory.
- **`unload()`**, **`warmup()`**, **`get_metrics()`**, **`clear_cache()`**, **`get_tokenizer()`**, **`template_info()`**, **`thinking_capable`**, **`effective_thinking()`**, **`generation_queue_stats()`** are likewise declared here with defaults.

Read a stub as a contract, not as inherited behaviour: a provider that inherits the no-op `check_capacity` is ungated.

### 1.3. The Engine Contract (`engine` on every model row)

Every engine answers the same questions about a model, and `/v1/models`, the admin row and the frontend read one shape: [`providers/contract.py`](../../src/heylook_llm/providers/contract.py)'s `EngineDescription`. The same keys appear for every engine:

- `runtime` -- the library or worker that runs the model (`mlx-vlm`, `mlx`, `llama.cpp`, `mlx-audio`, or `coreai-ane`; non-CoreAI MLX embedding checkpoints report `runtime = "mlx"`). On MLX, `src/heylook_llm/models/registry.py` implements a declarative two-tier loader (`NativeModelSpec` / `NativeDrafterSpec` in `NATIVE_MODEL_SPECS` and `NATIVE_DRAFTER_SPECS`, deriving all `NATIVE_*` collections and `default_runtime_block_size` while keeping `mlx` imports lazy) controlled by `HEYLOOK_NATIVE_MODELS` (default on): native families under `src/heylook_llm/models/` (`qwen4/`, `gemma4/`, `qwen3_5/`, `mistral5/`, and `muse_glimmer/` over shared `B=1` primitives and Metal kernels in `_primitives/` — including reusable `gated_delta`, `gdp`, `sparse_attention`, `mxfp4`, `moe`, `dflash`, `vision_qwen`, `vision_pixtral`, and `_primitives/kernels/` modules — plus `qwen4_exp_mtp`, `gemma4_assistant`, `gemma4_dspark`, `qwen3_5_mtp`, `mistral5_mtp`, and `dflash2` drafters, with zero direct `mlx_vlm` or `providers/` imports) implement the Wave B2 native protocols in `models/_primitives/{protocol,caches}.py` (`ModelRuntimeCapabilities`, `VisionFeatureEncoderProtocol`, `DFlashTargetProtocol.verify_dflash`, `StatefulMTPDrafterProtocol`, and `PrefixCacheableLayerProtocol`) consumed directly by `vision_feature_cache.py`, `dflash_runtime.py`, `b1_runner.py`, `prefix_cache.py`, `speculative_session.py`, and `mlx_describe.observe_mlx_provider`. They load directly from HF `config.json`, raw Mistral `params.json`/`tekken.json`/`consolidated.safetensors.index.json` snapshots, lossless pre-packed Mistral 5 checkpoints (`scripts/pack_mistral5.py`, separating block-contiguous trunk shards from `model-root`/`model-vision`/`model-mtp` shards with eager `PixtralRotaryEmbedding` materialization for cross-thread `VisionFeatureCache` hits), and lossless or quantized Muse-Glimmer 1.5 checkpoints (`scripts/pack_muse_glimmer_int4.py`, `--mode int4` repacking Meta `fractional_q4` / mixed vision `int4`/`int8` across shard boundaries with BF16 scales, `--mode quantize` producing 8-bit target and 4-bit DFlash-2 assistant packs), while all other checkpoints (and `HEYLOOK_NATIVE_MODELS=0`) fall back to `providers/common/mlx_vlm_adapter.py`. Wire `runtime.value` stays `"mlx-vlm"` for chat models until Wave B3B for frontend compatibility; native ownership is reported in `runtime.source`, `decoding.model_backend`, `speculative.drafter_backend`, load logs, and `is_native_*`/`native_model_type` (with transitional `_heylook_native_*` aliases). `registry.py` keeps MLX imports lazy so `mlx_describe.py` static functions never import MLX.
- `context` -- `length`, the ceiling the model's files declare, and `running`, what a resident gguf process was sized to (not applicable on MLX).
- `template` -- which ladder rung won, the file, and the sha256 of the body the next load will use beside the one the running process loaded; `prefix_stable`, the lint that says whether each turn's prompt extends the previous one's the way a prompt cache needs ([`chat_template_files.prefix_stability`](../../src/heylook_llm/chat_template_files.py): history before the generation prompt must re-render identically, and the generation prompt must share its start with the next turn's render of the reply); and `caps`, the template capability flags (`supports_system_role`, `supports_tools`, `supports_parallel_tool_calls`, `supports_typed_content`) reported as `observed` from `llama-server` `/props` `chat_template_caps` on a loaded GGUF and `not_applicable` on MLX.
- `settings` -- every configurable field of the provider plus the load decisions that have no field (gguf: `binary`, `image_max_tokens`, `metal_keep_alive`), each as `{value, configured, auto, reason, provenance, effect}`.
- `cache` -- how the model's prompt is reused across requests, as Facts. gguf gives the reuse class read from the header (a recurrent or sliding-window model is checkpointed, full attention truncates anywhere), KV shift (auto-enabled on text-only `full_attention` models via [`cache_reuse_decision`](../../src/heylook_llm/providers/llama_server_provider.py), off whenever a projector loads or on recurrent/sliding-window models), the host-RAM prompt-cache budget (sized at load from live working-set headroom when `cache_ram_mb` is unset, reported via `describe_observed()`), the checkpoint settings (`ctx_checkpoints`, and `checkpoint_min_step` which auto-tightens on recurrent and sliding-window models), and `warm_open_user_turn: false`, each as the spawn will get it. MLX gives heylook's `b1_runner` CoW `PrefixCacheStore` (in memory per loaded model): `reuse_mode` (`cow_prefix`, `cow_prefix_recurrent`, or `uncached`), `image_reuse`, checkpoint interval/captures/entries (`vlm_engine` constants), `memory_budget_bytes`, `vision_cache_budget_bytes`, `disk: false`, and `warm_open_user_turn: true` (on loaded diffusion checkpoints, `observe_mlx_provider` marks all cache facts `not_applicable` with `value: null`). What one request actually reused is its `usage` and `performance.cache`, not this.
- `thinking` -- the thinking controls the in-force template offers, found by rendering it ([`thinking_controls.detect`](../../src/heylook_llm/thinking_controls.py) via cached `template_info.template_thinking_controls`): the switch, and the depth variable with its values in the template's own spellings, aliases, default, how it treats an unknown value, and whether depth enters the prompt before the first user turn, plus `template`, the copy it was read from, and `budget` (`{enforced, reason}`): whether a thinking budget can be enforced — known on MLX (heylook forces the close), `enforced: false` symmetrically on both engines for multi-token channel-hop templates (`reply_follows_channel_hop`), and `enforced: null` (unknown) on non-channel-hop gguf templates (llama-server's own parser decides per request). The copy is the one the engine's own template ladder picks, so a `chat_template.jinja` beside the weights decides the levels over a GGUF's embedded template, and on MLX over `tokenizer_config.json`; a template with a switch and no depth offers on/off only. `depth.off` lists the values that render the same prompt as the switch set to false, so the UI thinking control folds them into Off. Within a group of words that render the same prompt, the word the template itself normalizes to names the level (`set effort = 'low'`), else the first one the template uses after the variable's first mention, so a word used earlier for something else never names a depth. It is the only list of depth values anywhere; the capability, the request check and the UI all read it.
- `decoding` -- `mode` (autoregressive, or diffusion for a masked-diffusion checkpoint), `request_fields` (null = all), `continue_final_message` (`"any_turn"` on MLX AR, `not_applicable` on loaded diffusion, `"trailing_assistant_only"` on GGUF), and on MLX `runner` (`"b1_runner"` or `"diffusion"`), `model_backend` (`"native"` or `"mlx-vlm"`), `pipeline`, `prefix_snapshot`, `mlx_build`, `sdpa_window_size`, `sdpa_d512`, and `kernels` (active fused Metal kernel flags observed after load; `observe_mlx_provider()` merges `lm.observed_kernels()` when present and reports `sdpa_window_size` only when `model_runtime_capabilities(lm).uses_sdpa_window_size` or per-attention `_heylook_sdpa_window_size > 0` holds). Static and observed descriptions maintain identical key sets across `settings`, `cache`, `speculative`, and `decoding`, verified for both MLX and GGUF (`FakeGGUFProvider`) in `tests/contract/test_engine_contract.py`. The sampler panel hides controls whose field is unlisted. On `tool_calling.py`, `SchemaParamCodec` and `format_openai_tool_call` (via `json_codec.dumps`) back native schema-aware `Qwen4ToolStreamFilter` and `AtemToolStreamFilter` (with `html.unescape` on invoke/parameter names), `infer_tool_parser_name` supports `"ergo"` plus dict/list multi-variant templates, and `validate_tools_request` enforces symmetric pre-generation tool/choice refusals across MLX and GGUF.
- `speculative` -- `drafter` (the file, `"built-in MTP head"`, or null with reason), `type` (pinned or inferred), `drafter_backend` (`"native"` or `"mlx-vlm"`), `block_size` (derived from config or `NATIVE_DRAFTER_SPECS.default_runtime_block_size`, or observed effective draft block total), and `in_force` (whether the running process drafts, and why if not). When a configured drafter is dropped or skipped at load on either engine (`drafter_skipped`), observed `speculative.drafter`/`type` and `settings.draft_model_path` (plus `spec_type` on GGUF) truthfully report `value: null` (`provenance: "observed"`), and GGUF RPC fallback similarly reports `settings.rpc = "single-node (fallback)"` and `settings.tensor_split = null`. On MLX, `loader_routing.has_bundled_mlx_mtp` checks bundled `mtp.*`/`mtp_*` weights through `models/registry.has_bundled_native_mtp` (for native families, with shard-selective index loading for multi-shard Mistral 5 snapshots) and falls back to `mlx_vlm_adapter.get_mtp_splitter`.
- `vision` -- derived multimodal vision geometry and capability flags on served vision models (null elsewhere): `supports_system_media`, `supports_video`, `patch_align_px`, `min_pixels`, `max_pixels`, `native_grid_px`, `temporal_patch_size`, and `max_soft_tokens`, read from MLX `config.json`/`params.json` + preprocessor files or GGUF `mmproj` `clip.vision.*` keys.
- `embedding`, `audio` -- `engine.embedding` carries modality, width, prompt, video-window, limit, and optional `compute: "ane"` (CoreML ANE `EmbeddingGemma 2` bundles via `CoreAIRouter` / `heylook-coreai-worker`) metadata; `engine.audio` carries `kind` (`stt`/`tts`), `architecture`, optional `compute: "ane"`, sample rate, voice lists (`voices`, `builtin_voices`, `registered_voices` overlaid via [`VoiceRegistry`](../../src/heylook_llm/voice_store.py)), `speaker_encoder_source`, `prosody_axes`/`prosody_source`, observed `runtime_caps`, and limits. Full wire and runtime detail lives in [api_contract.md](../api_contract.md).
- `health_warnings` -- optional lightweight metadata-only checkpoint health warnings (`[{code, severity, message}]`, derived via `model_importer.checkpoint_health_warnings` without importing MLX) flagging conditions such as unquantized oversized weights, sub-5-bit tied embeddings or vision towers, or high default `reasoning_effort`. Null when none apply.
- `image` -- reserved null placeholder (image cost is served by `POST /v1/models/{id}/image-plan` and `engine.vision`).

Each value carries its **provenance** (`derived`, `configured`, `observed`, `observed_cached`, `unknown`, `not_applicable`), so a client never infers where a value came from.

It is built in two halves. The **static half** is one module per engine ([`mlx_describe.py`](../../src/heylook_llm/providers/mlx_describe.py), [`gguf_describe.py`](../../src/heylook_llm/providers/gguf_describe.py)): plain functions over the config and the model's files, so it answers for models that are not loaded. It is cached by a stat-only stamp over every file that can change the answer. The **observed half** is `describe_observed()` on the loaded provider, read back from what `load_model` recorded (the auto micro-batch, the image cap, the binary, the prompt-cache verdict). It never calls into the running process, so a model listing never waits on a generation.

Both halves call the **same decision functions** the spawn and the request path use, so the report cannot drift from behaviour. A value counts as `configured` only when a heylook.toml entry stores it **and** it differs from what discovery derives for that file. A stored copy of a derived value reads as derived. No absolute path appears in `engine`. The frontend reads values through [`js/engine.js`](../../frontend/js/engine.js). Why it is shaped this way: [sharp_edges.md#one-engine-contract](../architecture/sharp_edges.md#one-engine-contract).

### 1.2. The `GenerationChunk` Invariant
Providers yield [`GenerationChunk`](../../src/heylook_llm/providers/base.py) dataclass instances:
- **Slotted Fields** (`@dataclass(slots=True)`, complete set): `text`, `token`, `thinking`, `finish_reason`, `prompt_tokens`, `generation_tokens`, `prompt_tps`, `generation_tps`, `peak_memory`, `queue_wait_ms`, `cache` (a `CacheReport`), `spec` (a `SpecReport`), `decoding` (a `DecodingReport`).
- **`slots=True` is deliberate**: attaching undeclared attributes was the old extension mechanism and must now fail loudly. New telemetry gets a **field here**, absorbed in `perf_collector.ChunkTelemetry.absorb()` -- never an attribute patch at a call site.
- `prompt_tokens` is the **whole prompt on every engine**. The engines count differently at the source -- `b1_runner` prefills only the tail `PrefixCacheStore` did not restore, llama-server reports the whole prompt beside its cached count -- so each provider normalizes at its boundary.
- `cache` (`CacheReport`: whole prompt, cached, outcome `reused`/`miss`/`ineligible`, cause, reason; on gguf the cause comes from the cache witness, see [prompt reuse](./llama_server_build_and_spawn.md#46-prompt-reuse-across-requests)) and `spec` (`SpecReport`: `drafted`, `accepted`, `emitted` on both `b1_runner` and gguf) are **per-request reports**. The telemetry collector **latches the latest not-None** report. The wire's `usage` and `performance.cache`/`performance.speculative` are built from these in one place (`perf_collector`). The two spec-decode rates (`acceptance_rate` = accepted/drafted, `draft_share` = accepted/emitted) are separate fields, never merged.
- **Pre-Split Reasoning**: If an engine natively splits reasoning (such as `llama-server`'s `reasoning_content` delta), it is placed directly into `chunk.thinking`.
- **Error Surfacing Policy**: Providers **never** yield error chunks. Internal errors must **raise** typed exceptions:
  - `InvalidGenerationRequest`: client-side error. HTTP 400 **before** headers go out; once streaming has started it becomes an in-band `invalid_request_error` SSE event.
  - `GenerationFailed`: engine/hardware failure. HTTP 500 before headers, an in-band `api_error` SSE event after. `InvalidGenerationRequest` subclasses it.

---

## 2. MLXProvider: Thin Coordinator & Modular Subsystems

[`MLXProvider`](../../src/heylook_llm/providers/mlx_provider.py) is a thin coordinator (<500 LOC) for text-only LLMs and multimodal Vision-Language Models (VLMs) running natively on Apple Silicon Metal. Its responsibilities are split cleanly by seam:
- **Loading, warmup, metrics, cache clear, teardown**: [`common/mlx_loader.py`](../../src/heylook_llm/providers/common/mlx_loader.py) (including `sync_template_info_body` after template installation so `loaded_chat_template` and `_template_info` never split-brain).
- **Prompt/template & multimodal input preparation**: [`common/vlm_inputs.py`](../../src/heylook_llm/providers/common/vlm_inputs.py) (also consumed directly by `image_plan.py`).
- **Generation strategies & request admission**: [`common/mlx_strategies.py`](../../src/heylook_llm/providers/common/mlx_strategies.py) (`UnifiedTextStrategy`, `VLMVisionStrategy`, `DiffusionStrategy`, `apply_mlx_model_defaults_with_sampling`, `validate_mlx_request_capabilities`).
- **Disk prefix snapshots**: [`common/prefix_snapshots.py`](../../src/heylook_llm/providers/common/prefix_snapshots.py).
- **Engine contract (static + observed)**: [`mlx_describe.py`](../../src/heylook_llm/providers/mlx_describe.py) (`describe_static`, `static_inputs`, `observe_mlx_provider`).
- **Shared OOM headroom diagnostics**: [`base.py`](../../src/heylook_llm/providers/base.py) (`describe_oom_headroom`, shared with `LlamaServerProvider`).

### 2.1. One Engine: `mlx_vlm_adapter` + Owned Runtime
Every MLX model, text-only included, loads through [`mlx_vlm_adapter.py`](../../src/heylook_llm/providers/common/mlx_vlm_adapter.py) (the single canonical boundary for generic `mlx_vlm` calls, enforced by `tests/unit/test_mlx_decoupling_boundary.py`) and generates on heylook's owned single-row `b1_runner` engine (leaving only diffusion denoising on upstream `stream_diffusion_generate`). `engine.runtime` reads `mlx-vlm` for every MLX model (and `llama.cpp` for gguf), answered for unloaded models too.

[`loader_routing.py`](../../src/heylook_llm/providers/common/loader_routing.py) resolves one bool, `resolve_serves_vision`, which `is_vlm` is; it picks no library (the `loader` field that could force one was retired in stage 3; the checkpoint's declared `modalities` and whether mlx-vlm registers its `model_type` are the inputs). It decides whether a model is served as vision-capable (the reported `vision` capability and the provider's image guard read the same resolver, so `/v1/models` cannot advertise images a 400 then refuses) and which template path renders the prompt.

Because it reads each model directory's `config.json`, the two admin read routes that build a model response are plain `def` (threadpool), not `async def`.

### 2.2. The Generation Path: `vlm_engine` & `b1_runner`
[`vlm_engine.generate`](../../src/heylook_llm/providers/common/vlm_engine.py) routes every autoregressive MLX request through heylook's `B=1` runner ([`b1_runner.py`](../../src/heylook_llm/providers/common/b1_runner.py), [`prefix_cache.py`](../../src/heylook_llm/providers/common/prefix_cache.py), [`mlx_stream.py`](../../src/heylook_llm/providers/common/mlx_stream.py), [`speculative_session.py`](../../src/heylook_llm/providers/common/speculative_session.py), [`speculative_verify.py`](../../src/heylook_llm/providers/common/speculative_verify.py), [`dflash_runtime.py`](../../src/heylook_llm/providers/common/dflash_runtime.py), [`fast_sampling.py`](../../src/heylook_llm/providers/common/fast_sampling.py), [`turn_checkpoints.py`](../../src/heylook_llm/providers/common/turn_checkpoints.py), [`ple_guard.py`](../../src/heylook_llm/providers/common/ple_guard.py), plus model-family runtime bindings in [`gemma4_runtime.py`](../../src/heylook_llm/providers/common/gemma4_runtime.py), [`qwen3_5_runtime.py`](../../src/heylook_llm/providers/common/qwen3_5_runtime.py), and [`qwen4_moe_kernels.py`](../../src/heylook_llm/providers/common/qwen4_moe_kernels.py)); `BatchGenerator` and `APCManager` are retired, models with unknown cache classes run uncached B=1 gracefully, and unsupported drafters fail closed at load (see [performance guide §2.1](./performance_optimizations.md#21-the-mlx-prefix-cache-and-b1-runner)). The strategies only build the request:
- **`UnifiedTextStrategy`** renders the prompt (the template path, thinking, continuation shapes), tokenizes it through mlx-vlm's `prepare_inputs` like mlx-vlm's own loop, and hands it to the engine.
- **`VLMVisionStrategy`** does the same with images and videos: [`vlm_inputs.content_for_template`](../../src/heylook_llm/providers/common/vlm_inputs.py) preserves the caller's exact interleaved sequence of text, image, and video blocks inside each user turn (and interleaved text/image blocks inside a `system` turn when runtime-probed `template_supports_system_media` is true, matching `LlamaServerProvider` on gguf), [`video_input.prepare_video_inputs`](../../src/heylook_llm/providers/common/video_input.py) decodes zero-MP4 `frames` bursts directly into `(T, 3, H, W)` uint8 arrays or bounded `base64`/`url` video clips into scoped temporary files, `prepare_inputs` builds the pixel tensors and expanded prompt with media markers at those exact positions, the vision feature cache supplies batch-invariant per-image/per-video features to the embedding step only (interleaving mixed image+video features in prompt order on Qwen3.5/Qwen4), and the engine prefills the whole prompt.
- **`DiffusionStrategy`** covers mlx-vlm diffusion models on their own denoising engine; it does not use `vlm_engine`.

What heylook keeps as its own inside the engine: its sampler and logits processors ([`samplers.py`](../../src/heylook_llm/providers/common/samplers.py), penalties scoped to generated tokens by `generation_core.generated_only`), its thread-local Metal stream and wired-limit context ([`mlx_stream.py`](../../src/heylook_llm/providers/common/mlx_stream.py)), its stop set (resolved once at load and checked in the engine's loop; nothing is added to the shared tokenizer), its streaming detokenizer (§2.4), per-request timing and peak memory, and the `CacheReport`. Prefill progress is reported after every prefill chunk by `b1_runner`, and a cancel stops cleanly between chunks while persisting completed chunks to `PrefixCacheStore`. A generator is closed on the thread that made it; its stream is thread-local.

### 2.3. Audio Input Is a Loud Refusal on MLX
Audio towers are stripped at load on the MLX path, so `input_audio` content parts are **gguf-only**. The 400 guard lives in `MLXProvider.create_chat_completion` and must stay loud -- silently dropping an audio part would produce a confident answer about nothing.

### 2.4. Stop-Token & Detokenizer Hardening
- **EOS union at load** ([`stop_tokens.py`](../../src/heylook_llm/providers/common/stop_tokens.py)): a raw HF tokenizer does not absorb `generation_config.json`, so a model whose tokenizer declares one eos while its generation config declares several will generate straight past its own end-of-turn. `MLXProvider` unions the generation-config ids into the tokenizer's set at load. Gemma 4 is the live case.
- Do not confuse that with the **dual-source special-token read** in [`template_info.py`](../../src/heylook_llm/providers/common/template_info.py), which merges `tokenizer_config.json`'s `added_tokens_decoder` with `tokenizer.json`'s `added_tokens` to build an id-to-string map for template validation and the strip set. Different files, different purpose: only the first feeds the stop set generation halts on.
- **Streaming detokenizer**: the engine streams through mlx-lm's detokenizer, vendored as `lm_detokenizer.py` (mlx-lm is not a dependency), primed at load with `model_path` (`detokenizer_source`), with the continuation seam seeded (`continuation_detokenizer`). mlx-vlm's own BPE detokenizer holds every token until the end when none starts with a space -- a count, code, CJK text -- so an answer like that would arrive in one lump; the smoke walk-away check caught it.

---

## 3. LlamaServerProvider (GGUF) Overview

[`LlamaServerProvider`](../../src/heylook_llm/providers/llama_server_provider.py) provides out-of-process serving of quantized GGUF models via `llama-server`:
- Spawns one isolated subprocess per resident model.
- Communicates over localhost HTTP via Server-Sent Events (SSE).
- Uses `-np 1` with process-level FIFO queue synchronization.
- Pre-splits reasoning traces via `reasoning_content`.
- Implements `clear_cache()` via `POST /slots/0?action=erase` (refusing when active and resetting `CacheWitness` on success) and shares `describe_oom_headroom`, `validate_tools_request`, `validate_thinking_budget_support`, and `drop_sampling_key` with `MLXProvider`.
- Implements the chat template ladder: explicit path, then the operator override beside the weights, then the publisher sidecar, then the GGUF-embedded template.

*(For the complete deep dive on building `llama-server`, process lifecycle, CLI flags, and parameter resolution, see [**Llama-Server & GGUF Deep Dive**](./llama_server_build_and_spawn.md).)*

### 3.1. Where the Two Engines Differ: Prompt Reuse and Image Geometry

The same model can behave differently on the two engines in ways no config field shows. Two matter most.

**Prompt reuse across requests.**
- *gguf*: `llama-server` reuses the longest common prefix from its slot, restores earlier states from a host-RAM prompt cache, and on sliding-window and hybrid models restores context checkpoints. Image requests are covered, and an image before the match point is not re-encoded. See [its prompt reuse](./llama_server_build_and_spawn.md#46-prompt-reuse-across-requests).
- *MLX*: heylook's `b1_runner` CoW `PrefixCacheStore`, in memory per loaded model ([performance guide §2.1](./performance_optimizations.md#21-the-mlx-prefix-cache-and-b1-runner)). Hybrid and sliding-window models restore checkpoints taken during prefill (and persist `[prompt + gen]` across mid-round EOS stops on drafted hybrid models via `SpeculativeSession`); plain KV models reuse CoW slices. Text follow-ups reuse on every supported class, prefix-scoped media salts (`v2.0.346`) reuse earlier text and pinned-image prefixes even when a later turn adds or swaps images (`image_reuse: true`), and `POST /v1/cache/warm` (`v2.0.347`) prefills system or open-user-turn prefixes ahead of generation. Models with unknown cache classes run uncached B=1 gracefully with a truthful `CacheReport`.

**Image geometry.** Each engine maps an image's size to a resized size and a token count with its own preprocessing, and they disagree even for one model family. Image cost and what the model actually sees must be reasoned about per engine and per model via `POST /v1/models/{id}/image-plan` and `engine.vision` rather than a hand-copied table.

---

## 3.5. Which Config Fields Apply to Which Engine

Do not look for that answer here, and do not write a table of it anywhere.
It is declared at each field and served, derived, from
[`GET /v1/admin/model-options`](../../src/heylook_llm/admin_api.py):

```
GET /v1/admin/model-options
  providers.<provider>.fields[]
    name          the config key
    effect        WHEN a change lands (per_request, requires_reload, ...)
    description   what it does and why you would reach for it
    arg, ui, shape, reason, type, default, bounds, enum
```

**The provider key is the engine.** Each provider runs one engine (MLX on `b1_runner` over `mlx-vlm`, gguf on `llama-server`), so a field reaches the engine of the config class that declares it. One exception, named in the field's own description:

- `max_queue_depth` is declared on the MLX config but configures the
  process-global generation gate that gguf generations queue in too (the gguf
  provider looks for the same key on its own config, where no such field
  exists, and so always contributes the default).

When a field is inert on some architectures of its engine, its own `description` has to say so. (Legacy MLX `kv_bits` knobs were retired in `v2.0.477`.)

Fields that exist on one engine and have no counterpart on the other are the
common case, and the descriptions name the counterpart where one exists. The
pair worth knowing before reasoning about either:

- gguf `ctx_size` is a REAL allocation -- llama-server sizes the KV slot at
  spawn, so lowering it reclaims memory and can make a model load that
  otherwise would not.
- MLX `context_length` allocates nothing. The MLX KV cache grows lazily in
  256-token steps and is constructed per generation, not at load, so the field
  cannot reduce load time, time-to-first-token or memory. Its only consumers
  are the over-length refusal and the admin row.

Importing the gguf intuition into MLX is the specific mistake this section
exists to stop.

**Adding a field.** Declare `effect` and `description` on it.
`config.py` refuses to import otherwise, and
`tests/unit/test_config_effects.py` covers the same ground for the suite. Do
not add the facts to this page instead: a hand-maintained second copy of what
the config classes already know is this repo's named defect class, and it has
already cost it the reload set, the import allowlist and three more.

---

## 4. Reasoning Parsers & Stream Separation

Models format their internal reasoning in diverse, vendor-specific ways. The parser subsystem ([`reasoning_parser.py`](../../src/heylook_llm/reasoning_parser.py)) separates reasoning thoughts from final assistant content:

`select_reasoning_parser()` picks exactly one of **six** routing parsers off `ModelTemplateInfo`, in this order:

| Engine / Family | Selector | Routing Parser | Handling |
| :--- | :--- | :--- | :--- |
| **gpt-oss / harmony** | `has_harmony_structure` | `HarmonyChannelParser` (`_BufferedChannelParser`) | Tracks harmony channel markers. **Both** `analysis` and `commentary` route to thinking; everything else is text. |
| **Gemma 4** | `has_gemma_channel_structure` | `GemmaChannelParser` (`_BufferedChannelParser`) | Same shape, gemma's own thought/content channels. |
| **Muse** | `has_recipient_channel_structure` | `RecipientChannelParser` (`_BufferedChannelParser`) | Every assistant message is addressed in its header (`<\|start\|>assistant to=RECIPIENT<\|message\|>`). `to=self` routes to thinking; `to=user`, a tool recipient or no recipient is text. The generation prompt ends at `<\|start\|>assistant`, so a fresh stream opens with the rest of a header; text there that cannot be a header is the reply. |
| **Inkling 2** | `has_message_frame_structure` | `MessageFrameParser` (`_BufferedChannelParser`) | Every output segment is its own message (`<\|message_model\|>[recipient]<\|content_KIND\|>body<\|end_message\|>`). The `thinking` kind routes to thinking; `text` and unknown kinds are text. A tool call (`invoke_tool_json`) passes through as text frame and all, because mlx-vlm's `inkling` tool extractor starts and ends a call on the frame tokens; `tool_calling._TOOL_PRESERVE_TOKENS` keeps them through the strip when the request has tools. The generation prompt opens nothing, so a fresh stream starts outside a message. |
| **DeepSeek / Qwen / Mistral 5** | `has_thinking_markers` | `StreamingThinkingParser` (lives in `thinking_parser.py`) | Unified state machine over `<think>`/`</think>` and `[THINK]`/`[/THINK]` (replacing the retired `HybridThinkingParser`). |
| **GGUF (`llama-server`)**, and any model with none of the above | *(fallthrough)* | `PassThroughParser` | The provider's `template_info()` is `None`, so routing is pass-through by construction. `llama-server` has already pre-split `reasoning_content`; re-parsing another engine's split output is exactly what this avoids. |

Two selection subtleties, both about where a stream *starts*:
- `prefills_thinking` is consulted in the **marker branch only** -- the channel parsers never look at it. There, a template that pre-fills an unclosed `<think>` means the model's output begins **inside** the block, so the parser starts in thinking state, but only when thinking is actually enabled *and* the request is not a **continuation**. A continuation has no generation prompt at all, so nothing opened a block, and a parser armed that way would misfile the whole continuation as thinking.
- A content continuation (the final assistant message has text) is rendered on the **generation prompt** plus that text whenever the template's history render drops part of what the generation prompt put before the reply -- gemma-4 with thinking off opens an empty thought channel there that its history render omits, and without it the continuation degrades. Otherwise the template's own `continue_final_message` render stands. One helper, [`continue_from_generation_prompt`](../../src/heylook_llm/providers/common/vlm_inputs.py), on the text and vision paths.
- `resumes_thinking` is the one continuation that *does* start inside the block: the final assistant message carries thinking and no content, so the provider reopened the block. Every routing parser accepts it -- harmony starts inside `analysis`, gemma inside `thought`, Muse inside `to=self`, Inkling inside a `<\|content_thinking\|>` message, the marker parser inside `<think>`. The Muse parser also takes `continuing`: with no generation prompt there is no header to read, so the stream starts inside the reply.

Both rules live in one function, [`starts_inside_thinking`](../../src/heylook_llm/reasoning_parser.py), which the MLX thinking budget reads too.

### Thinking budget (plan W7) and mid-stream "End thinking" (`v2.0.215`)
A request's `thinking.budget_tokens` (`ChatRequest.thinking_budget_tokens`) is an engine-enforced cap, never trimmed by heylook's text: on gguf it is llama-server's per-request `reasoning_budget_tokens` (applied where llama-server found the template's thinking end tags), and on MLX it is heylook's [`GracefulThinkingBudgetCriteria`](../../src/heylook_llm/providers/common/thinking_budget.py) across `b1_runner`, `SpeculativeSession`, and `DFlashSession`, driven by an explicit terminal `ThinkingState` enum (`BEFORE_THINK`, `AWAITING_CHANNEL` for Gemma 4 `<|channel>` -> `thought`, `IN_THINK`, `CLOSING`, `DONE`) with a strict single-token marker invariant (`_encode_single_token`, gracefully disabling and clearing `loop_guard` on multi-token splits). Standby `end_thinking_criteria` tracks transitions via `observe_standby_token()` (never reviving terminal `DONE`), and `ThinkingPhaseSession` / `make_phase_session_from_template()` in [`layer_cd.py`](../../src/heylook_llm/providers/common/layer_cd.py) tracks parser-driven reasoning spans (`in_thinking` on `HarmonyChannelParser`, `RecipientChannelParser`, `MessageFrameParser`) even on always-reasoning Muse/Harmony protocols. For budgets past `min_graceful_budget`, once reasoning enters the final graceful window, it decodes a small rolling tail and closes cleanly at the next natural line break or sentence boundary (guarding against decimals, abbreviations, ellipses, inline code, and dotted code receivers, and skipping the redundant leading newline when the closing token already ends with `\n`), falling back to a hard close once the count passes the budget (the token that crosses it is still emitted, so the close comes one token over); smaller budgets and live `end_reasoning` overrides keep exact immediate closing with zero decoding. Forced close tokens stream like any other, so parsers see an ordinary closed block and MTP/DFlash speculative drafting stays active. The criteria can force only ONE close token, so [`thinking_budget_markers`](../../src/heylook_llm/providers/common/template_info.py) offers `<think>`/`</think>` and gemma-4's channel and refuses harmony and diffusion checkpoints; the `thinking_budget` capability and the provider both read it, so the control appears exactly where it is enforced, and a budget sent to a harmony MLX model is a 400.

### Provider Lifecycle, Worker Concurrency & AST Boundaries
- **Lease/drain lifecycle ([`base.py`](../../src/heylook_llm/providers/base.py), [`router.py`](../../src/heylook_llm/router.py))**: `BaseProvider` coordinates active generations and short metadata/cache leases (`acquire_lease()`, `begin_drain()`, `mark_unloaded()`) via a lifecycle condition variable so unload/eviction drains active readers before tearing down weights or subprocesses. `ModelRouter._teardown_provider` captures the provider's `_gen_gate` before releasing the provider reference so `mx.clear_cache()` is skipped if another MLX generation holds Metal.
- **Worker routers & shutdown ([`coreai_router.py`](../../src/heylook_llm/coreai_router.py), [`audio_router.py`](../../src/heylook_llm/audio_router.py), [`audio_worker.py`](../../src/heylook_llm/audio_worker.py), [`api.py`](../../src/heylook_llm/api.py))**: `CoreAIRouter` tracks in-flight worker requests with cancellation-atomic `abort_box` accounting across `load_model`, `embed`, and `transcribe`; `audio_worker.py` pins all MLX/Metal work onto a single immortal `_mlx_executor`, pre-registers cancel events before enqueueing, and fails loudly when an explicit overlay override cannot activate. Lifespan shutdown runs `audio_router.shutdown()` and `coreai_router.shutdown()` off the asyncio event loop (`asyncio.to_thread`) so drain waits never deadlock event-loop callbacks.
- **AST-enforced `mlx_vlm` boundary ([`test_mlx_decoupling_boundary.py`](../../tests/unit/test_mlx_decoupling_boundary.py), [`test_mlxvlm_surface.py`](../../tests/contract/test_mlxvlm_surface.py))**: Direct `mlx_vlm` imports are restricted by AST tests across both `src/heylook_llm/` and `apps/steering-lab/src/`, and `TestAstGeneratedMlxVlmSurfacePins` pins every upstream symbol imported by the adapter and allowlisted runtime modules.

Live mid-stream termination (`POST /v1/conversations/{id}/generate/reasoning-end` and `POST /v1/requests/{id}/reasoning-end`, wired to `button.thinking__end` in the Chat UI) reuses the same engine primitives without aborting the response:
- **GGUF**: `LlamaServerProvider._build_payload` includes `"reasoning_control": True` whenever thinking is enabled or resumed; only then (`_stream_chunks(..., reasoning_control=True)`), on the first SSE chunk carrying `"id"`, `_stream_chunks` registers an `AbortEvent.set_end_reasoning_callback` that POSTs `{"id": cmpl_id, "action": "reasoning_end"}` to `llama-server` `POST /v1/chat/completions/control`.
- **MLX**: when a thinking-capable model runs without an explicit `thinking_budget_tokens`, `vlm_inputs._end_thinking_criteria` constructs a standby `GracefulThinkingBudgetCriteria` (budget 0, held inactive until armed) passed to `vlm_engine.generate(..., end_thinking_criteria=...)`. `vlm_engine` keeps it out of `drafting_blocker_info` so speculative decoding runs unimpeded during reasoning until `abort_event.pop_end_reasoning()` fires, then arms `budget_exceeded = True` and forces the closing `\n` + `</think>` sequence on the next decode steps.

### Loop Contrastive Decoding (`loop_contrast`, `v2.0.288`)
Looped-transformer MLX checkpoints supported by [`loop_cd.py`](../../src/heylook_llm/providers/common/loop_cd.py) (derived from `config.json` `loop_config.num_passes > 1` on supported `model_type`s) advertise the `loop_contrast` capability. When a request or per-model config sets `loop_contrast > 0`, `vlm_engine` and `b1_runner` wrap `language_model` in a non-mutating per-request proxy that runs the reference pass (`R - 1`) through the coda layers against the live pass-`R` coda caches inside `start_speculative_cache` (evaluating `href` before `abort()` rolls back the caches, leaving KV and `ShortConv` state bit-identical to native pass `R` so cross-request prefix caching stays intact across toggles) and contrasts pass-`R` vs reference-pass logits using top-2 probability-margin adaptive weighting with a plausibility floor (`loop_cd.DEFAULT_LOOP_CONTRAST_MODE`, `DEFAULT_LOOP_CONTRAST_ALPHA`), while preserving native pass-`R` logits on tokenizer special control tokens (`collect_control_token_ids`). Intermediate prefill chunks bypass contrast for zero prefill overhead, and `drafting_blocker_info` disables speculative drafting while `loop_contrast > 0` because the contrasted target distribution differs from the pass-`R` drafter; setting `loop_contrast = 0` or leaving it unset keeps speculative drafting active with zero overhead. Non-looped MLX models, diffusion checkpoints, and GGUF models refuse non-zero `loop_contrast` with `400`.

### Layer Contrastive Decoding (`layer_contrast`)
Non-looped MLX transformer checkpoints whose `mlx-vlm` model family supports `capture_layer_ids` ([`layer_cd.py`](../../src/heylook_llm/providers/common/layer_cd.py), mutually exclusive with `loop_contrast`) advertise the `layer_contrast` capability. When a request or per-model config sets `layer_contrast > 0`, `vlm_engine` and `b1_runner` wrap `language_model` in a non-mutating per-request proxy that captures one upper-middle premature layer (~75% depth via `capture_layer_ids`, snapping hybrid linear/attention models such as Qwen4 and Qwen3.5 onto the nearest non-linear attention layer, and bypassing `_batch_invariant_decode` on Qwen3.5/Qwen4 `T=1` decode only for that call so MRoPE and position logic stay intact), projects only the final token through the model's readout norm, `lm_head` / tied `embed_tokens.as_linear`, and optional `final_logit_softcapping`, and applies the shared `loop_cd.apply_adaptive_alpha_contrast` top-2 margin weighting, plausibility floor, and control-token exemption. While the model is inside an open reasoning block (`in_thinking == True`, tracked per request via `layer_cd.make_phase_session` from `thinking_budget` / `end_thinking_criteria`), `layer_cd` is an exact zero-overhead passthrough so internal chain-of-thought reasoning and fast single-token decode paths (`_batch_invariant_decode`) run natively, engaging contrast automatically on visible answer tokens once thinking closes (or from the first generated token when thinking is off). Zero extra transformer layers run, intermediate prefill chunks bypass contrast, and all KV / recurrent caches remain bit-identical for cross-request prefix reuse. `drafting_blocker_info` disables speculative drafting while `layer_contrast > 0`; GGUF, diffusion, looped, and unsupported MLX checkpoints refuse explicit non-zero `layer_contrast` with `400`.

### Persistent Prefix Snapshots (MLX)
- **Persistent prefix snapshots ([`prefix_cache.py`](../../src/heylook_llm/providers/common/prefix_cache.py))**: `PrefixCacheStore.export_snapshot` and `import_snapshot` serialize and rehydrate complete MLX cache entries (`KVCache`, `RotatingKVCache`, `AttentionSinkKVCache`, `ArraysCache`, nested `CacheList`, `_OffsetStubCache`, optional `rope_deltas`, and drafter state) as self-contained `heylook_prefix_snapshot_v1` `.safetensors` files with `model_type`, `template_sha256`, and layer-count validation. Setting `MLXModelConfig.prefix_snapshot_path` (`EFFECT_REQUIRES_RELOAD`, `ui="advanced"`) preloads a snapshot at model load into the B=1 CoW `PrefixCacheStore` (`b1_runner`) and reports it as `engine.decoding.prefix_snapshot`.
- **Self-study KV Cartridges ([`cartridge.py`](../../src/heylook_llm/providers/common/cartridge.py), `heylook cartridge build|inspect`, `v2.0.298`)**: offline model-agnostic context distillation that compresses a document corpus into a compact virtual prefix cache exported in the exact same `heylook_prefix_snapshot_v1` format, requiring zero runtime inference changes. Stage 1 generates multi-pass synthetic Q&A drills plus deterministic section-recall pairs; Stage 2 prefills the full corpus once into `PrefixCacheStore` and extracts sparse top-`K` teacher log-probabilities on assistant tokens; Stage 3 freezes the leading sink slot (`k_freeze=1`), parameterizes every trainable KV and recurrent (`ArraysCache`) tensor in RMS-normalized residual space (`x = x0 + delta_u * rms(x0)`) with AdamW weight decay anchoring `delta_u` toward the Step-0 manifold (so layers with very different natural RMS — such as Gemma 4 `scale=1.0` `k_norm` keys vs `v_norm` values, or Qwen 3.5/3.8 Gated DeltaNet recurrent states — train stably under one learning rate without attention collapse), and minimizes sparse forward KL divergence. Passing `--preset <name>` creates or updates the preset with the trigger system prompt and writes directly into `data/prefix_snapshots/` so applying the preset in Chat rehydrates the Cartridge automatically. Empirical comparison data across Gemma 4 MoE and Qwen 3.8 hybrid-recurrent checkpoints lives in `internal/research/cartridges_lab/results/cartridge_comparison.json`. The compiler parameterizes plain `KVCache`, the two rotating classes, and a two-slot `ArraysCache`, matched by exact type; any other cache class (a subclass carrying extra state, such as Qwen4's sparse-attention cache, or an `ArraysCache` with more slots) is refused with a `TypeError` naming the layer, so no state is dropped silently.

### StripSpecials Wrapper
Stripping is **not** each parser's job. Declared control tokens (including non-`<`-shaped families such as Mistral's `[INST]`) are removed by one wrapper, [`StripSpecials`](../../src/heylook_llm/reasoning_parser.py), composed over whichever routing parser was selected -- and only when the model declares specials, so a model declaring none gets the bare parser.

It strips **after** routing, so the inner parser still sees the raw stream its state machine was written for. Its holdback is a **prefix-set membership test, not a fixed-size buffer**: the held-back tail is the longest suffix of the emitted text that is still a proper prefix of some declared special. That is what makes it correct regardless of how long a special is relative to the inner parser's own structural tokens -- an inner parser's buffering can emit a control token in two halves across separate deltas, and a per-delta `sub()` misses both.

`strip_specials=False` composes no wrapper at all, for the frontend's "Show special tokens" display preference. Routing is unaffected either way: a routing parser still consumes its own structural tokens, because those are what it splits with.

Behaviour is pinned by **properties**, not examples (`TestParserInvariants`): output is invariant to how the stream was chunked, and text carrying no structural tokens survives intact.
