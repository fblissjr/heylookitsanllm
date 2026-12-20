# Performance: GGUF / llama-server & Frontend Rendering

Part of [docs/wiki/performance/](./README.md). Prev: [mlx_and_hardware.md](./mlx_and_hardware.md).

## 3. GGUF / Llama-Server Optimizations

### 3.1. Embedded Metal Shaders
`scripts/build_llama.py` compiles `llama-server` with `GGML_METAL_EMBED_LIBRARY=ON`, putting the Metal shader **source** inside the binary; the OS's Metal compiler builds it when the process starts. The point is portability, not startup latency: the binary can be moved without dragging a loose shader file along, which is what a subprocess-spawning provider wants. A side effect worth knowing is that shader code generation tracks the installed macOS rather than Xcode (the [gguf runtime audit](../../testing/gguf_runtime_audit_2026-09-23.md) §1 has the rest of the build review). `BUILD_SHARED_LIBS=OFF` completes that picture with a single self-contained static binary.

`GGML_METAL_NDEBUG` is deliberately **not** set. It compiles out load-time logging only -- including the *"allocated size is greater than the recommended max working set size"* warning, which is the ceiling that actually refuses loads on a big-unified-memory Mac. No throughput to gain, real diagnostics to lose.

### 3.2. KV Cache Quantization (`-ctk` / `-ctv`)
Long-context workloads can cause KV cache memory to rival model weights in size.
- **The KV cache is `f16` by default and stays that way.** `cache_type_k` / `cache_type_v` exist for headroom emergencies, not as a tuning default.
- When headroom is genuinely the binding constraint, quantizing key and value tensors frees unified memory for a larger context. No quality figure is quoted here because none has been measured on this hardware for these models. **A quantized V-cache needs flash attention** (§3.6), so check that before assuming `-ctv` is free.

### 3.3. Automatic Micro-Batch Sizing (`-ub`)
`n_ubatch` is unset by default and resolves **at spawn**, not to a constant:
- The provider sizes the model the way the admin fit panel does (weights plus sidecars against the live Metal working set) and reads the resulting headroom.
- Clearing the thin-headroom threshold gets the wider micro-batch; otherwise the spawn inherits llama-server's own default. Both the threshold and the wide value are constants in [`ram_fit.py`](../../../src/heylook_llm/ram_fit.py) and [`llama_server_provider.py`](../../../src/heylook_llm/providers/llama_server_provider.py) -- read them there. A stored `n_ubatch` wins over the auto answer in both directions.
- **The spawn log names the micro-batch it resolved.** The answer moves with `iogpu.wired_limit_mb` and with what else sits in the model directory, so a spawn quietly taking the narrow default would otherwise be indistinguishable from one quietly taking the wide one. (A *stored* value short-circuits the auto path without its own line; the full argv in the spawn log is what discloses that case.)

The wider micro-batch is a prefill win on dense and MoE models at no generation cost, but it costs materially more compute buffer -- which is why it is conditional. A vision model with thin headroom *loaded* at the wide setting (with `--fit` quietly trimming its context) and then died in its first decode with a Metal OOM that llama.cpp's own pre-flight never saw.

### 3.4. Idle Hibernation (`--sleep-idle-seconds`)
When `sleep_idle_seconds` is configured, `llama-server` frees model weights and KV buffers after the idle timeout while keeping the HTTP process alive. It is **strictly cheaper than heylook's own idle-unload**, which SIGTERMs the process group and respawns it -- that is the comparison the config field makes, and it is a local subprocess comparison, not a network one.

Do not read "cheaper" as "fast". A sleeping server **reloads the model before it emits anything**, and for a large model that reload is minutes rather than seconds -- which is why the provider raises its socket read timeout to the startup timeout for a wake instead of the normal SSE read timeout. How the weights come back is a per-model choice (`load_mode` / `-lm`), not fixed to `mmap`.

### 3.5. Speculative Decoding Mechanics & Observations
Speculative decoding uses a lightweight draft model or next-token prediction head (`-md`, `--spec-type`) to propose $N$ draft tokens that the main model verifies in a single forward pass.
- **MTP block sizing** (`models/_primitives/mtp.py` + `NativeDrafterSpec.default_runtime_block_size`, MLX only -- gguf uses spawn flags): treats a user-requested block total above the assistant's configured depth as a ceiling, falling back until recent `accept_lens` show consistent prefix hits (bypassed when `prefer_requested_block_size` is set). Sweeps on MoE Gemma 4 keep the default block size (`data/perf/`).
- **Speculative decoding defaults to ON** whenever discovery pairs a drafter file or built-in MTP head (owner decision 2026-09-24), with per-model opt-out via `unset = ["draft_model_path", "spec_type"]` in `model.heylook.toml` and automatic RAM-fit / unloadable-drafter fallback at spawn (see [llama_server_build_and_spawn.md](../gguf/README.md)).

**Gains are model- and regime-dependent, not guaranteed** -- the durable content of this subsystem is measurement discipline rather than any headline number:

- On the one case examined most carefully -- a dense gemma-4 MTP model at vendor sampling, realistic context, matched warm cache, long generation -- spec on versus off was **a wash**, indistinguishable from noise. Every larger effect seen alongside it dissolved once one more variable was controlled: an apparent tuning win was a greedy artifact, an apparent cost was a short-generation artifact, an apparent context effect was a prompt-cache ordering mistake, and a "broken drafter" was refuted by the drafter's own output.
- **The mechanism is not understood.** Draft volumes collapse as context grows and no explanation for that has been established here, so attributing the wash to memory-bus contention would be a guess rather than a finding.
- `spec_draft_n_max` and `spec_draft_p_min` **interact, and the interaction inverts** -- a one-dimensional sweep of either finds a different and wrong optimum. There is no defensible global default: `p_min` values that help one model family cost throughput on another at every value tested.
- **Never measure this at temp 0.** Greedy acceptance is exact argmax matching; temp > 0 is rejection sampling. That is a different regime, not a quieter one. Temp 0 is fine for reproducibility and never for a throughput claim.
- Match prompt length, generation length, seed, sampling, **which binary**, and prompt-cache state across arms. An unmatched cache produced a large phantom that survived repeats and looked exactly like a finding. Matching every control you thought of only rules out the confounds you imagined.
- **MLX drafting (`mtp` & `dflash`):** Discovery pairs standalone drafters (`<model>-mtp`, `dflash`, `-dflash2`, or bundled `mtp.*` heads); `mlx_loader.py` loads native drafters directly through `models/registry.py` (`gemma4_assistant`, `gemma4_dspark`, `qwen3_5_mtp`, `qwen4_exp_mtp`, `mistral5_mtp`, `dflash2`), failing closed with `drafter_skipped` on unsupported drafters. `b1_runner` (`SpeculativeSession` / `DFlashSession`) runs lossless block verification / Leviathan rejection sampling via [`speculative_verify.py`](../../../src/heylook_llm/providers/common/speculative_verify.py) with generated-token penalties (`_heylook_mtp_safe`) and `thinking.budget_tokens`/`thinking_loop_guard` active, while `layer_contrast`, `pipeline_parallel`, and prompts past `draft_max_context` run undrafted.
- **Native pure-MLX model optimizations (`src/heylook_llm/models/`):**
  - *Shared substrate (`_primitives/`):* pure-MLX `mx.quantized_matmul` with `T in (2, 3)` pad-to-4 (`pad4`) on wide quantized heads and fused projections (`quantized_head_logits`, `FusedQuantizedLinears.project_raw`, and `target_verify_quantized_argmax`) plus fused MRoPE (`_mrope_apply_kernel`, `HEYLOOK_MROPE_KERNEL` off-switch), load-time weight-dict release (`weights.clear(); del weights; mx.clear_cache()`) before `bind_runtime_optimizations()` plus periodic `mx.clear_cache()` during fusion to avoid transient load-time peak-RAM spikes, on-GPU `masked_scatter_mlx` vision-token merge across native `gemma4`, `qwen3_5`, and `qwen4` (eliminating host `np.where` synchronization), `nvfp4` `global_scale` forwarding in `QuantizedSwitchLinear` / `split_expert_projection` and `QuantizedMMapNGramEmbedding`, and canonical sorted-key tool-call argument serialization in [`tool_calling.py`](../../../src/heylook_llm/tool_calling.py) so multi-turn tool histories preserve KV prefix cache reuse across dict key-order variance.
  - *Gemma 4 (`models/gemma4/`):* 2-launch fused Gemma 4 MoE Metal kernel (`run_fused_gemma4_moe`, routing + FP32 softmax + fused gate/up+down), load-time QKV/QK and dense MLP `gate+up` fusion, hoisted 2D vision RoPE, O(L*D) FP32 scatter `VisionPooler` (`std_bias`), span-safe chunked vision prefill, `speculative_argmax_from_hidden` skipping monotonic `final_logit_softcapping` on greedy speculative verify, and native `gemma4_assistant` (`default_runtime_block_size = 5`) / `gemma4_dspark` drafters (`internal/benchmarks/`, `internal/probes/`).
  - *Qwen 3.5 / 3.8 & Qwen4 (`models/qwen3_5/`, `models/qwen4/`):* native `mx.fast.gated_delta_update`, fused small-`T` GDN `Conv1d + SiLU + conv_state` Metal kernel (`run_fused_gdn_conv1d_silu`, `HEYLOOK_GDN_FUSED_CONV=0` off-switch), load-time 4-way GDN (`qkvz`+`ba`), 3-way FA/QSA QKV, and 2-way dense/shared-expert MLP `gate+up` sibling fusion across both Qwen 3.5/3.8 and Qwen4 (`FusedQuantizedLinears.project_raw` with `T in (2, 3)` `pad4` dispatch), native `qwen3_5_mtp` (`default_runtime_block_size = 4`), Qwen4 hyper-connection fusion, QSA short-context skip, trim preservation, and fused prefill `indexed_attention` (`HEYLOOK_SPARSE_ATTN_KERNEL` off-switch, gated at `q_len >= _QSA_FUSED_MIN_Q_LEN` so short decode/verify steps stay on the gather path), `Qwen4TextConfig` non-positive divisor validation, CPU PLE n-gram gather, and pure-JIT fused routed+shared MoE decode/verify kernels (`data/perf/`, `internal/benchmarks/`). [`metal_keep_alive.py`](../../../src/heylook_llm/providers/common/metal_keep_alive.py) (`engine.settings.metal_keep_alive`) keeps Metal clocks warm for a bounded post-activity window (`HEYLOOK_MLX_METAL_KEEP_ALIVE_S`, default `120s`, `0` disables).
  - *Mistral 5 (`models/mistral5/`, `_primitives/{gdp,sparse_attention}.py`):* GDP speculative verify snapshot slice rollback (`HEYLOOK_GDP_SNAPSHOT_ROLLBACK` off-switch, reusing `return_all_states=True` to slice owned `mx.contiguous` conv and recurrent states on partial accept instead of re-running the full GDP block), fused prefill `indexed_attention` on `SparseMQAAttention` (`HEYLOOK_SPARSE_ATTN_KERNEL` off-switch, gated at `q_len >= _SPARSE_MQA_FUSED_MIN_Q_LEN`), shapeless-compiled `head_sum` and bounded-memory `DSALightningIndexer.blocked_topk`, and `skip_vision` text-only weight stripping (omitting `vision_tower` and `multi_modal_projector.`).
  - *Muse-Glimmer 1.5 (`models/muse_glimmer/`):* FP32-scale `CenteredRMSNorm`, load-time 4-way `q_proj+k_proj+v_proj+gate_proj` and 2-way MLP `gate_proj+up_proj` fusion using direct `mx.quantized_matmul` (`FusedQuantizedLinears.project`) and native `mx.argmax(lm_head(hidden), axis=-1)` on speculative verify (see `internal/log/log_2026-12-19.md`), `BufferedRotatingKVCache` with native Metal `window_size` SDPA, fused vision SDPA (`head_dim=96 -> 128`) with eagerly materialized `_inv_freq`, and bidirectional SWA `dflash2` drafting (non-causal default `runtime_block_size = 8`).
- **Per-request reporting:** `performance.speculative` reports `drafted`, `accepted`, `emitted`, `acceptance_rate` (`accepted/drafted`), `draft_share` (`accepted/emitted`), and efficiency fields (`rounds`, `block_size`, `tokens_per_round`, `rounds_per_second`, `hit_cap_rate`) on both MLX `b1_runner` and gguf; `performance.cache` reports prompt and vision reuse (`vision_feature_hits`, `vision_prefix_skipped`) plus miss causes/reasons. Each assistant message persists counts/enums in `message_stats`.

Conditions, history and the underlying figures live in `internal/research/` and in `GGUFModelConfig`'s own field comments. They are deliberately not reproduced in tracked docs: every number quoted for this subsystem has later needed a condition attached to stay true.

### 3.6. Flash Attention (`-fa`)
heylook passes `-fa on` unless a model's `flash_attn` says otherwise (owner call, 2026-10-24). The vision tower inherits the setting, so off is slower for vision encoding and model load: the [audit](../../testing/gguf_runtime_audit_2026-09-23.md) §9 and the 2026-10-24 `scripts/perf_ab.py` run measured both. Set `flash_attn = "off"` (or `"auto"`, llama-server's device probe) per model from the Chat page's load panel or the Models page.

### 3.7. Prompt Reuse and Vision Cost on gguf
- **Prompt reuse** is llama-server's own: the slot's longest common prefix, a host-RAM prompt cache (`-cram`, auto-sized at spawn from live working-set headroom when `cache_ram_mb` is unset) that restores earlier states across interleaved conversations, context checkpoints for sliding-window and hybrid models (`--ctx-checkpoints`, with `--checkpoint-min-step` auto-tightened on those architectures so turn boundaries closer than llama-server's default spacing still capture checkpoints), and KV shifting (`--cache-reuse`, auto-enabled on text-only `full_attention` models so mid-prompt edits shift and reuse suffix chunks). It covers image requests, and it depends on the template rendering history the same way it rendered it for generation. The mechanism is in [the deep dive](../gguf/parameters_and_config.md#46-prompt-reuse-across-requests); the measured behaviour, and the template defect that broke one model's multi-turn reuse, are in the [audit](../../testing/gguf_runtime_audit_2026-09-23.md) §5 and §10.
- **An image request's first token** costs the CPU decode of the image, the vision-tower encode, then ordinary prefill of the image tokens and the text. Several images in one request are encoded one after another. Every projector caps the tokens per image and resizes a larger image down before encoding, so above the cap a bigger file costs only its upload and CPU decode; below it, sending a smaller image is the direct lever.
- **Each engine resizes differently**, even for the same model family: query `POST /v1/models/{id}/image-plan` and `engine.vision` rather than coding against a static table.

---

## 4. Frontend Rendering Optimizations

### 4.1. Incremental Markdown Streaming (`MarkdownStream`)
Streaming long responses into the browser DOM can saturate the JavaScript main thread if the full message is repeatedly re-parsed.
- [`markdown-stream.js`](../../../frontend/js/markdown-stream.js) cuts only where no markdown construct can span the seam: a line after a blank line that is unindented, **not** a list marker (it would merge with the list above into one loose list) and **not** a blockquote `>`. Fence state is tracked open/close, so a cut never lands inside a fenced block.
- Two constructs instead **disable incremental rendering for the whole message**, because they reach forward past the only thing this scanner treats as a block break: link-reference / GFM footnote definitions, and CommonMark HTML blocks of types 1-5 (type 6 ends at a blank line and is deliberately excluded). That flag **latches** -- once set, every later paint re-renders the whole document. Correctness over speed, deliberately.
- **Prefix Commit**: Content prior to the boundary is parsed once, sanitized via DOMPurify, and committed to the DOM.
- **Tail Isolation**: Only the active, uncommitted tail is updated on each paint. This bounds rendering overhead to the size of the current paragraph or code block, rather than the entire document.

```mermaid
graph LR
    subgraph NaiveRendering ["Naive Re-Rendering (superlinear in document length)"]
        N1["Incoming Token"] --> N2["Re-parse entire document via marked()"]
        N2 --> N3["Re-sanitize entire HTML via DOMPurify()"]
        N3 --> N4["innerHTML assignment & full DOM rebuild"]
    end

    subgraph IncrementalRendering ["Incremental MarkdownStream (cost bounded by the tail block)"]
        I1["Incoming Token"] --> I2{"Safe Block Boundary?"}
        I2 -- Yes --> I3["Parse new block once & append permanent DOM nodes"]
        I2 -- No --> I4["Re-render the active tail only (bounded by the largest single block)"]
    end
```

### 4.2. Layout Cache Preservation
- **Pre-Mutation Measurements**: In [`applets/chat/thread.js`](../../../frontend/applets/chat/thread.js), viewport and scroll distances are read at the top of the paint cycle *before* mutating DOM nodes. This allows the browser to return cached layout geometry without triggering forced synchronous reflows.
- **Removal of `content-visibility: auto`**: a skipped row reports its `contain-intrinsic-size` estimate rather than its real height until the engine lazily decides it is relevant, so `scrollHeight` lurches and **the engine moves `scrollTop` itself** (clamping, then scroll anchoring). Every scroll decision derives from those two values, so all of them were poisoned. It was measured **on Chrome** -- this is not a WebKit quirk. The reproduction, with its figures, is in the comment at the removal site in [`app.css`](../../../frontend/css/app.css); the layout it saved was one-time and desktop-only.
- **Measure at the top of the painter, before it mutates -- both halves matter.** Before the write, the reads are cache hits (layout is still clean from the last paint) rather than a forced re-layout -- and since nothing skips off-screen rows any more, on any engine, a forced layout walks every row in the conversation. And only before the write is it *honest*: measured after, one paint appending more than the slack (a code block, a table) reads as "the reader scrolled away" and strands the view for the rest of the generation. A cached flag fed by scroll events was tried and is **wrong** -- pinning coalesces scroll events to a handful across a whole generation, so the flag goes stale exactly when the viewport changes under it, which on a phone is every keyboard open.

### 4.3. Paint Throttling
- Painters whose cost scales with the document use `ctx.throttleTime`, at the interval each applet declares. Streaming applets (Chat and Loom) use it; a per-*frame* throttle would run up to 120 times a second, which is more work than anyone can read.
- `ctx.throttle` (per-frame, via `requestAnimationFrame`) exists on the page context but currently has **no consumers** -- it is the right tool only for work cheap enough that per-frame is free.
