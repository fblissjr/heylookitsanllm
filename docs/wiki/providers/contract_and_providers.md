# Providers: Contract, MLXProvider & LlamaServerProvider

Part of [docs/wiki/providers/](./README.md). Next: [reasoning_and_decoding.md](./reasoning_and_decoding.md).

## 1. Provider Topology & Contracts

All providers inherit from [`BaseProvider`](../../../src/heylook_llm/providers/base.py). Two are registered (the `mlx_embedding` provider was removed in v2.0.41; nothing used it).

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
    Base --> MLX["MLXProvider<br/>In-Process Metal / Native MLX"]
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

MLX loads the native `models/embedding_gemma2/` model and processor, including
image and audio towers, and consumes its pooled `text_embeds`. All model state,
including private lazy buffers, is materialized on the loading worker before it
can move to an inference worker. Text-only items in a request share one render
and run as padded forwards, chunked so rows times the longest row stays within
one context; each row's own length comes from its attention mask, so token
counts and the context refusal match a single-item request. Items with media
run one forward each, after trailing patch slots that no image or frame uses are
cut from the processor's padded grid (the tower masks them anyway), with row
gather on the Gemma 4 vision tower and optional fused video kernel
(`HEYLOOK_EMBEDDING_VIDEO_KERNEL`). A video block that asks for
`windows` also gets one vector per consecutive or sliding window (`providers/video_windows.py`, with parity in CoreAI ANE):
`stride` defaults to `seconds` (stopping once a window reaches the clip end without a redundant truncated tail,
and refusing requests whose window count exceeds `engine.embedding.video_windows.max_windows`); heylook's
native video decoder picks frames per window (the model's own fixed `fps` rate by default,
or `"content"` mode's 1 fps anchors plus outlier frames up to a duration-scaled `min(max_frames, max(2, ceil((hi - lo) * fps)))`
budget). llama-server samples video itself, so gguf refuses windows. GGUF launches its existing llama-server process
in embedding mode with mean pooling and a non-causal batch covering the context;
its adapter translates ordered content to llama-server's multimodal endpoint.
Neither path passes embedding inputs through generation, chat samplers or APC.

A new upstream embedding family extends recognition/metadata and any necessary
processor adapter, with reference fixtures. It does not add a provider, registry,
scheduler or HTTP route. See [the API contract](../../api_contract.md).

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

Every engine answers the same questions about a model, and `/v1/models`, the admin row and the frontend read one shape: [`providers/contract.py`](../../../src/heylook_llm/providers/contract.py)'s `EngineDescription`. The same keys appear for every engine:

- `runtime` -- the library or worker that runs the model (`mlx`, `llama.cpp`, `mlx-audio`, or `coreai-ane`). On MLX, `src/heylook_llm/models/registry.py` implements a declarative loader (`NativeModelSpec` / `NativeDrafterSpec` in `NATIVE_MODEL_SPECS` and `NATIVE_DRAFTER_SPECS`, deriving all `NATIVE_*` collections and `default_runtime_block_size` while keeping `mlx` imports lazy): native families under `src/heylook_llm/models/` (`qwen4/`, `gemma4/`, `qwen3_5/`, `mistral5/`, `muse_glimmer/`, and `embedding_gemma2/` over shared `B=1` primitives and Metal kernels in `_primitives/` — including reusable `gated_delta`, `gdp`, `sparse_attention`, `mxfp4`, `moe`, `dflash`, `vision_qwen`, `vision_pixtral`, `processor`, `detokenizer`, `pooling`, `lora`, and `_primitives/kernels/` modules — plus `qwen4_exp_mtp`, `gemma4_assistant`, `gemma4_dspark`, `qwen3_5_mtp`, `mistral5_mtp`, and `dflash2` drafters, with zero `mlx_vlm` or `providers/` imports) implement the native protocols in `models/_primitives/{protocol,caches}.py` (`ModelRuntimeCapabilities`, `VisionFeatureEncoderProtocol`, `DFlashTargetProtocol.verify_dflash`, `StatefulMTPDrafterProtocol`, and `PrefixCacheableLayerProtocol`) consumed directly by `vision_feature_cache.py`, `dflash_runtime.py`, `b1_runner.py`, `prefix_cache.py`, `speculative_session.py`, and `mlx_describe.observe_mlx_provider`. They load directly from HF `config.json`, raw Mistral `params.json`/`tekken.json`/`consolidated.safetensors.index.json` snapshots, lossless pre-packed Mistral 5 checkpoints (`scripts/pack_mistral5.py`), and lossless or quantized Muse-Glimmer 1.5 checkpoints (`scripts/pack_muse_glimmer_int4.py`). Wave B3B removed `mlx-vlm` and retired the legacy runtime shims; `runtime.value` reports `"mlx"` and `registry.py` keeps MLX imports lazy so `mlx_describe.py` static functions never import MLX.
- `context` -- `length`, the ceiling the model's files declare, and `running`, what a resident gguf process was sized to (not applicable on MLX).
- `template` -- which ladder rung won, the file, and the sha256 of the body the next load will use beside the one the running process loaded; `prefix_stable`, the lint that says whether each turn's prompt extends the previous one's the way a prompt cache needs ([`chat_template_files.prefix_stability`](../../../src/heylook_llm/chat_template_files.py): history before the generation prompt must re-render identically, and the generation prompt must share its start with the next turn's render of the reply); and `caps`, the template capability flags (`supports_system_role`, `supports_tools`, `supports_parallel_tool_calls`, `supports_typed_content`) reported as `observed` from `llama-server` `/props` `chat_template_caps` on a loaded GGUF and `not_applicable` on MLX.
- `settings` -- every configurable field of the provider plus the load decisions that have no field (gguf: `binary`, `image_max_tokens`, `metal_keep_alive`), each as `{value, configured, auto, reason, provenance, effect}`.
- `cache` -- how the model's prompt is reused across requests, as Facts. gguf gives the reuse class read from the header (a recurrent or sliding-window model is checkpointed, full attention truncates anywhere), KV shift (auto-enabled on text-only `full_attention` models via [`cache_reuse_decision`](../../../src/heylook_llm/providers/llama_server_provider.py), off whenever a projector loads or on recurrent/sliding-window models), the host-RAM prompt-cache budget (sized at load from live working-set headroom when `cache_ram_mb` is unset, reported via `describe_observed()`), the checkpoint settings (`ctx_checkpoints`, and `checkpoint_min_step` which auto-tightens on recurrent and sliding-window models), and `warm_open_user_turn: false`, each as the spawn will get it. MLX gives heylook's `b1_runner` CoW `PrefixCacheStore` (in memory per loaded model): `reuse_mode` (`cow_prefix`, `cow_prefix_recurrent`, or `uncached`), `image_reuse`, checkpoint interval/captures/entries (`vlm_engine` constants), `memory_budget_bytes`, `vision_cache_budget_bytes`, `disk: false`, and `warm_open_user_turn: true`. What one request actually reused is its `usage` and `performance.cache`, not this.
- `thinking` -- the thinking controls the in-force template offers, found by rendering it ([`thinking_controls.detect`](../../../src/heylook_llm/thinking_controls.py) via cached `template_info.template_thinking_controls`): the switch, and the depth variable with its values in the template's own spellings, aliases, default, how it treats an unknown value, and whether depth enters the prompt before the first user turn, plus `template`, the copy it was read from, and `budget` (`{enforced, reason}`): whether a thinking budget can be enforced — known on MLX (heylook forces the close), `enforced: false` symmetrically on both engines for multi-token channel-hop templates (`reply_follows_channel_hop`), and `enforced: null` (unknown) on non-channel-hop gguf templates (llama-server's own parser decides per request). The copy is the one the engine's own template ladder picks, so a `chat_template.jinja` beside the weights decides the levels over a GGUF's embedded template, and on MLX over `tokenizer_config.json`; a template with a switch and no depth offers on/off only. `depth.off` lists the values that render the same prompt as the switch set to false, so the UI thinking control folds them into Off. Within a group of words that render the same prompt, the word the template itself normalizes to names the level (`set effort = 'low'`), else the first one the template uses after the variable's first mention, so a word used earlier for something else never names a depth. It is the only list of depth values anywhere; the capability, the request check and the UI all read it.
- `decoding` -- `mode` (`"autoregressive"`), `request_fields` (null = all), `continue_final_message` (`"any_turn"` on MLX, `"trailing_assistant_only"` on GGUF), and on MLX `runner` (`"b1_runner"`), `model_backend` (`"native"`), `pipeline`, `prefix_snapshot`, `mlx_build`, `sdpa_window_size`, `sdpa_d512`, and `kernels` (active fused Metal kernel flags observed after load; `observe_mlx_provider()` merges `lm.observed_kernels()` when present and reports `sdpa_window_size` only when `model_runtime_capabilities(lm).uses_sdpa_window_size` or per-attention `_heylook_sdpa_window_size > 0` holds). Static and observed descriptions maintain identical key sets across `settings`, `cache`, `speculative`, and `decoding`, verified for both MLX and GGUF (`FakeGGUFProvider`) in `tests/contract/test_engine_contract.py`. The sampler panel hides controls whose field is unlisted. On `tool_calling.py`, `SchemaParamCodec`, pure-stdlib `tool_parsers/`, and `format_openai_tool_call` (via `json_codec.dumps`) back native schema-aware `Qwen4ToolStreamFilter` and `AtemToolStreamFilter` (with `html.unescape` on invoke/parameter names), `infer_tool_parser_name` supports `"ergo"` plus dict/list multi-variant templates, and `validate_tools_request` enforces symmetric pre-generation tool/choice refusals across MLX and GGUF.
- `speculative` -- `drafter` (the file, `"built-in MTP head"`, or null with reason), `type` (pinned or inferred), `drafter_backend` (`"native"`), `block_size` (derived from config or `NATIVE_DRAFTER_SPECS.default_runtime_block_size`, or observed effective draft block total), and `in_force` (whether the running process drafts, and why if not). When a configured drafter is dropped or skipped at load on either engine (`drafter_skipped`), observed `speculative.drafter`/`type` and `settings.draft_model_path` (plus `spec_type` on GGUF) truthfully report `value: null` (`provenance: "observed"`), and GGUF RPC fallback similarly reports `settings.rpc = "single-node (fallback)"` and `settings.tensor_split = null`. On MLX, `loader_routing.has_bundled_mlx_mtp` checks bundled `mtp.*`/`mtp_*` weights through `models/registry.has_bundled_native_mtp` (with shard-selective index loading for multi-shard Mistral 5 snapshots).
- `vision` -- derived multimodal vision geometry and capability flags on served vision models (null elsewhere): `supports_system_media`, `supports_video`, `patch_align_px`, `min_pixels`, `max_pixels`, `native_grid_px`, `temporal_patch_size`, and `max_soft_tokens`, read from MLX `config.json`/`params.json` + preprocessor files or GGUF `mmproj` `clip.vision.*` keys.
- `embedding`, `audio` -- `engine.embedding` carries modality, width, prompt, video-window, limit, and optional `compute: "ane"` (CoreML ANE `EmbeddingGemma 2` bundles via `CoreAIRouter` / `heylook-coreai-worker`) metadata; `engine.audio` carries `kind` (`stt`/`tts`), `architecture`, optional `compute: "ane"`, sample rate, voice lists (`voices`, `builtin_voices`, `registered_voices` overlaid via [`VoiceRegistry`](../../../src/heylook_llm/voice_store.py)), `speaker_encoder_source`, `prosody_axes`/`prosody_source`, observed `runtime_caps`, and limits. Full wire and runtime detail lives in [api_contract.md](../../api_contract.md).
- `health_warnings` -- optional lightweight checkpoint health warnings (`[{code, severity, message}]`, derived via `model_importer.checkpoint_health_warnings` without importing MLX, from metadata plus a few rows of a 4-bit Gemma 4 embedding's scales and biases) flagging conditions such as unquantized oversized weights, sub-5-bit tied embeddings or vision towers, or high default `reasoning_effort`. Null when none apply.
- `image` -- reserved null placeholder (image cost is served by `POST /v1/models/{id}/image-plan` and `engine.vision`).

Each value carries its **provenance** (`derived`, `configured`, `observed`, `observed_cached`, `unknown`, `not_applicable`), so a client never infers where a value came from.

It is built in two halves. The **static half** is one module per engine ([`mlx_describe.py`](../../../src/heylook_llm/providers/mlx_describe.py), [`gguf_describe.py`](../../../src/heylook_llm/providers/gguf_describe.py)): plain functions over the config and the model's files, so it answers for models that are not loaded. It is cached by a stat-only stamp over every file that can change the answer. The **observed half** is `describe_observed()` on the loaded provider, read back from what `load_model` recorded (the auto micro-batch, the image cap, the binary, the prompt-cache verdict). It never calls into the running process, so a model listing never waits on a generation.

Both halves call the **same decision functions** the spawn and the request path use, so the report cannot drift from behaviour. A value counts as `configured` only when a heylook.toml entry stores it **and** it differs from what discovery derives for that file. A stored copy of a derived value reads as derived. No absolute path appears in `engine`. The frontend reads values through [`js/engine.js`](../../../frontend/js/engine.js). Why it is shaped this way: [sharp_edges/engine-contract.md#one-engine-contract](../../architecture/sharp_edges/engine-contract.md#one-engine-contract).

### 1.2. The `GenerationChunk` Invariant
Providers yield [`GenerationChunk`](../../../src/heylook_llm/providers/base.py) dataclass instances:
- **Slotted Fields** (`@dataclass(slots=True)`, complete set): `text`, `token`, `thinking`, `finish_reason`, `prompt_tokens`, `generation_tokens`, `prompt_tps`, `generation_tps`, `peak_memory`, `queue_wait_ms`, `cache` (a `CacheReport`), `spec` (a `SpecReport`), `decoding` (a `DecodingReport`).
- **`slots=True` is deliberate**: attaching undeclared attributes was the old extension mechanism and must now fail loudly. New telemetry gets a **field here**, absorbed in `perf_collector.ChunkTelemetry.absorb()` -- never an attribute patch at a call site.
- `prompt_tokens` is the **whole prompt on every engine**. The engines count differently at the source -- `b1_runner` prefills only the tail `PrefixCacheStore` did not restore, llama-server reports the whole prompt beside its cached count -- so each provider normalizes at its boundary.
- `cache` (`CacheReport`: whole prompt, cached, outcome `reused`/`miss`/`ineligible`, cause, reason; on gguf the cause comes from the cache witness, see [prompt reuse](../gguf/parameters_and_config.md#46-prompt-reuse-across-requests)) and `spec` (`SpecReport`: `drafted`, `accepted`, `emitted` on both `b1_runner` and gguf) are **per-request reports**. The telemetry collector **latches the latest not-None** report. The wire's `usage` and `performance.cache`/`performance.speculative` are built from these in one place (`perf_collector`). The two spec-decode rates (`acceptance_rate` = accepted/drafted, `draft_share` = accepted/emitted) are separate fields, never merged.
- **Pre-Split Reasoning**: If an engine natively splits reasoning (such as `llama-server`'s `reasoning_content` delta), it is placed directly into `chunk.thinking`.
- **Error Surfacing Policy**: Providers **never** yield error chunks. Internal errors must **raise** typed exceptions:
  - `InvalidGenerationRequest`: client-side error. HTTP 400 **before** headers go out; once streaming has started it becomes an in-band `invalid_request_error` SSE event.
  - `GenerationFailed`: engine/hardware failure. HTTP 500 before headers, an in-band `api_error` SSE event after. `InvalidGenerationRequest` subclasses it.

---

## 2. MLXProvider: Thin Coordinator & Modular Subsystems

[`MLXProvider`](../../../src/heylook_llm/providers/mlx_provider.py) is a thin coordinator (<500 LOC) for text-only LLMs and multimodal Vision-Language Models (VLMs) running natively on Apple Silicon Metal. Its responsibilities are split cleanly by seam:
- **Loading, warmup, metrics, cache clear, teardown**: [`common/mlx_loader.py`](../../../src/heylook_llm/providers/common/mlx_loader.py) (including `sync_template_info_body` after template installation so `loaded_chat_template` and `_template_info` never split-brain).
- **Prompt/template & multimodal input preparation**: [`common/vlm_inputs.py`](../../../src/heylook_llm/providers/common/vlm_inputs.py) (also consumed directly by `image_plan.py`).
- **Generation strategies & request admission**: [`common/mlx_strategies.py`](../../../src/heylook_llm/providers/common/mlx_strategies.py) (`UnifiedTextStrategy`, `VLMVisionStrategy`, `apply_mlx_model_defaults_with_sampling`, `validate_mlx_request_capabilities`).
- **Disk prefix snapshots**: [`common/prefix_snapshots.py`](../../../src/heylook_llm/providers/common/prefix_snapshots.py).
- **Engine contract (static + observed)**: [`mlx_describe.py`](../../../src/heylook_llm/providers/mlx_describe.py) (`describe_static`, `static_inputs`, `observe_mlx_provider`).
- **Shared OOM headroom diagnostics**: [`base.py`](../../../src/heylook_llm/providers/base.py) (`describe_oom_headroom`, shared with `LlamaServerProvider`).

### 2.1. One Engine: Native `models/registry.py` + Owned Runtime
Every MLX model, text-only included, loads through [`models/registry.py`](../../../src/heylook_llm/models/registry.py) (with zero `mlx_vlm` imports, enforced by `tests/unit/test_mlx_decoupling_boundary.py`) and generates on heylook's owned single-row `b1_runner` engine. `engine.runtime` reads `mlx` for every MLX model (and `llama.cpp` for gguf), answered for unloaded models too.

[`loader_routing.py`](../../../src/heylook_llm/providers/common/loader_routing.py) resolves one bool, `resolve_serves_vision`, which `is_vlm` is; it picks no library (the checkpoint's declared `modalities` and whether `models/registry.py` registers its `model_type` are the inputs). It decides whether a model is served as vision-capable (the reported `vision` capability and the provider's image guard read the same resolver, so `/v1/models` cannot advertise images a 400 then refuses) and which template path renders the prompt.

Because it reads each model directory's `config.json`, the two admin read routes that build a model response are plain `def` (threadpool), not `async def`.

### 2.2. The Generation Path: `vlm_engine` & `b1_runner`
[`vlm_engine.generate`](../../../src/heylook_llm/providers/common/vlm_engine.py) routes every autoregressive MLX request through heylook's `B=1` runner ([`b1_runner.py`](../../../src/heylook_llm/providers/common/b1_runner.py), [`prefix_cache.py`](../../../src/heylook_llm/providers/common/prefix_cache.py), [`mlx_stream.py`](../../../src/heylook_llm/providers/common/mlx_stream.py), [`speculative_session.py`](../../../src/heylook_llm/providers/common/speculative_session.py), [`speculative_verify.py`](../../../src/heylook_llm/providers/common/speculative_verify.py), [`dflash_runtime.py`](../../../src/heylook_llm/providers/common/dflash_runtime.py), [`fast_sampling.py`](../../../src/heylook_llm/providers/common/fast_sampling.py), [`turn_checkpoints.py`](../../../src/heylook_llm/providers/common/turn_checkpoints.py), [`ple.py`](../../../src/heylook_llm/models/_primitives/ple.py), backed directly by native [`gemma4/language.py`](../../../src/heylook_llm/models/gemma4/language.py), [`qwen3_5/language.py`](../../../src/heylook_llm/models/qwen3_5/language.py), and [`moe_kernels.py`](../../../src/heylook_llm/models/_primitives/kernels/moe_kernels.py)); `BatchGenerator`, `APCManager`, and legacy `mlx_vlm` monkeypatch shims are retired, models with unknown cache classes run uncached B=1 gracefully, and unsupported drafters fail closed at load (see [performance guide §2.1](../performance/mlx_and_hardware.md#21-the-mlx-prefix-cache-and-b1-runner)). The strategies only build the request:
- **`UnifiedTextStrategy`** renders the prompt (template path, thinking, continuation shapes), tokenizes it through native `models/_primitives/processor.py` (`prepare_inputs`), and hands it to the engine.
- **`VLMVisionStrategy`** does the same with images and videos: [`vlm_inputs.content_for_template`](../../../src/heylook_llm/providers/common/vlm_inputs.py) preserves the caller's exact interleaved sequence of text, image, and video blocks inside each user turn (and interleaved text/image blocks inside a `system` turn when runtime-probed `template_supports_system_media` is true, matching `LlamaServerProvider` on gguf), [`video_input.prepare_video_inputs`](../../../src/heylook_llm/providers/common/video_input.py) decodes zero-MP4 `frames` bursts directly into `(T, 3, H, W)` uint8 arrays or bounded `base64`/`url` video clips into scoped temporary files, `prepare_inputs` builds the pixel tensors and expanded prompt with media markers at those exact positions, the vision feature cache supplies batch-invariant per-image/per-video features to the embedding step only (interleaving mixed image+video features in prompt order on Qwen3.5/Qwen4), and the engine prefills the whole prompt.

What heylook keeps as its own inside the engine: its sampler and logits processors ([`samplers.py`](../../../src/heylook_llm/providers/common/samplers.py), penalties scoped to generated tokens by `generation_core.generated_only`), its thread-local Metal stream and wired-limit context ([`mlx_stream.py`](../../../src/heylook_llm/providers/common/mlx_stream.py)), its stop set (resolved once at load and checked in the engine's loop; nothing is added to the shared tokenizer), its streaming detokenizer (§2.4), per-request timing and peak memory, and the `CacheReport`. Prefill progress is reported after every prefill chunk by `b1_runner`, and a cancel stops cleanly between chunks while persisting completed chunks to `PrefixCacheStore`. A generator is closed on the thread that made it; its stream is thread-local.

### 2.3. Audio Input Is a Loud Refusal on MLX
Audio towers are stripped at load on the MLX path, so `input_audio` content parts are **gguf-only**. The 400 guard lives in `MLXProvider.create_chat_completion` and must stay loud -- silently dropping an audio part would produce a confident answer about nothing.

### 2.4. Stop-Token & Detokenizer Hardening
- **EOS union at load** ([`stop_tokens.py`](../../../src/heylook_llm/providers/common/stop_tokens.py)): a raw HF tokenizer does not absorb `generation_config.json`, so a model whose tokenizer declares one eos while its generation config declares several will generate straight past its own end-of-turn. `MLXProvider` unions the generation-config ids into the tokenizer's set at load. Gemma 4 is the live case.
- Do not confuse that with the **dual-source special-token read** in [`template_info.py`](../../../src/heylook_llm/providers/common/template_info.py), which merges `tokenizer_config.json`'s `added_tokens_decoder` with `tokenizer.json`'s `added_tokens` to build an id-to-string map for template validation and the strip set. Different files, different purpose: only the first feeds the stop set generation halts on.
- **Streaming detokenizer**: the engine streams through owned `models/_primitives/detokenizer.py` (neither `mlx-vlm` nor `mlx-lm` is a dependency), primed at load with `model_path` (`detokenizer_source`), with the continuation seam seeded (`continuation_detokenizer`). It flushes BPE and SPM tokens incrementally even across space-free runs (counts, code, CJK).

---

## 3. LlamaServerProvider (GGUF) Overview

[`LlamaServerProvider`](../../../src/heylook_llm/providers/llama_server_provider.py) provides out-of-process serving of quantized GGUF models via `llama-server`:
- Spawns one isolated subprocess per resident model.
- Communicates over localhost HTTP via Server-Sent Events (SSE).
- Uses `-np 1` with process-level FIFO queue synchronization.
- Pre-splits reasoning traces via `reasoning_content`.
- Implements `clear_cache()` via `POST /slots/0?action=erase` (refusing when active and resetting `CacheWitness` on success) and shares `describe_oom_headroom`, `validate_tools_request`, `validate_thinking_budget_support`, and `drop_sampling_key` with `MLXProvider`.
- Implements the chat template ladder: explicit path, then the operator override beside the weights, then the publisher sidecar, then the GGUF-embedded template.

*(For the complete deep dive on building `llama-server`, process lifecycle, CLI flags, and parameter resolution, see [**Llama-Server & GGUF Deep Dive**](../gguf/README.md).)*

### 3.1. Where the Two Engines Differ: Prompt Reuse and Image Geometry

The same model can behave differently on the two engines in ways no config field shows. Two matter most.

**Prompt reuse across requests.**
- *gguf*: `llama-server` reuses the longest common prefix from its slot, restores earlier states from a host-RAM prompt cache, and on sliding-window and hybrid models restores context checkpoints. Image requests are covered, and an image before the match point is not re-encoded. See [its prompt reuse](../gguf/parameters_and_config.md#46-prompt-reuse-across-requests).
- *MLX*: heylook's `b1_runner` CoW `PrefixCacheStore`, in memory per loaded model ([performance guide §2.1](../performance/mlx_and_hardware.md#21-the-mlx-prefix-cache-and-b1-runner)). Hybrid and sliding-window models restore checkpoints taken during prefill (and persist `[prompt + gen]` across mid-round EOS stops on drafted hybrid models via `SpeculativeSession`); plain KV models reuse CoW slices. Text follow-ups reuse on every supported class, prefix-scoped media salts (`v2.0.346`) reuse earlier text and pinned-image prefixes even when a later turn adds or swaps images (`image_reuse: true`), and `POST /v1/cache/warm` (`v2.0.347`) prefills system or open-user-turn prefixes ahead of generation. Models with unknown cache classes run uncached B=1 gracefully with a truthful `CacheReport`.

**Image geometry.** Each engine maps an image's size to a resized size and a token count with its own preprocessing, and they disagree even for one model family. Image cost and what the model actually sees must be reasoned about per engine and per model via `POST /v1/models/{id}/image-plan` and `engine.vision` rather than a hand-copied table.

---

## 3.5. Which Config Fields Apply to Which Engine

Do not look for that answer here, and do not write a table of it anywhere.
It is declared at each field and served, derived, from
[`GET /v1/admin/model-options`](../../../src/heylook_llm/admin_api.py):

```
GET /v1/admin/model-options
  providers.<provider>.fields[]
    name          the config key
    effect        WHEN a change lands (per_request, requires_reload, ...)
    description   what it does and why you would reach for it
    arg, ui, shape, reason, type, default, bounds, enum
```

**The provider key is the engine.** Each provider runs one engine (MLX on `b1_runner` over native `models/`, gguf on `llama-server`), so a field reaches the engine of the config class that declares it. One exception, named in the field's own description:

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
