# Sharp edges: MLX engine

Part of [sharp_edges/](./README.md). Rules: [mlx.md](../../rules/mlx.md). Caching & speculative decoding: [mlx-caching-and-spec.md](./mlx-caching-and-spec.md).

## MLX engine

### Media placement

(v2.0.18) Media placement is per message. Pass block-form content with bare
`{"type":"image"|"video"}` markers in caller order (`vlm_inputs.content_for_template`)
so no data URI enters the template call; text-only messages stay plain strings.

`_non_user_image_roles` in `mlx_provider` refuses unsupported non-user media
roles loudly with HTTP `400` rather than letting them silently relocate.
Assistant-turn media remains gguf-only. `system`-turn media is allowed on MLX
(and gated identically on gguf) strictly when
`chat_template_files.template_supports_system_media` proves the active chat
template renders structured `{"type":"image"}` blocks inside `role == "system"`
(e.g. Qwen4, whereas Qwen3.5 and Gemma 4 treat system content as text-only);
templates that fail the probe refuse system images with `400` and never advertise
`"system_media"` or `engine.vision.supports_system_media`.

Images must also arrive in submission order: `load_images_parallel` previously
used `enumerate(as_completed(...))`, which shuffled images when an earlier image
decoded slower than a later one. Unreadable images must raise and return `400`
rather than substituting a fallback image
(`test_images_reach_the_model_in_the_order_they_were_sent` covers staggered loads).

### The template draws the image markup

Flattening structured media messages into bare image tokens strips template-native
markup (`<|vision_start|>`/`<|vision_end|>` on Qwen3.5/Qwen3-VL, causing mRoPE
position bugs; stray spaces on Gemma 4). Render structured content directly in
the template and flatten only if a template refuses list content. Conversely,
keep text-only messages as plain strings: wrapping a single text item in a list
introduces trailing-space artifacts on templates like Gemma 4.

### Vision prefill

`VLMVisionStrategy` prefills all but the last prompt token via
`get_input_embeddings` + chunked `language_model` forwards, then samples token 1
through the same loop as every subsequent token (avoiding missed stop checks,
bypassed logits processors, off-by-one `max_tokens`, and lost leading spaces on
BPE replies).

Four invariants that break if undone:

1. Pass no caller `mask` to the language model: an all-ones mask replaces
   family-specific causal/sliding/bidirectional masks.
2. Reset VLM mRoPE positions before prefill and skip resetting inside decode;
   resetting after prefill nulls `rope_deltas` (fluent, wrong output).
3. Keep `_PER_TOKEN_PREFILL_KWARGS` aligned to the exact slice length fed to
   each forward (Gemma 4's bidirectional overlay silently no-ops on mismatch).
4. Refuse the `N-1` split when the prompt ends on a media placeholder, and carry
   `prefill_progress_offset` so progress cannot step backwards.

Verify changes with `scripts/vlm_parity_probe.py`.

### No per-request state on the model

(v2.0.577) Qwen models kept the last call's `_position_ids`. Chat passes positions
explicitly and never noticed; forks of a text prompt do not, so a later prefill
chunk restarted at position 0 and the result entered the shared prefix cache.
Derive positions from the cache offset. `_rope_deltas` is still held on the model:
a runner must set it (or `None`) whenever it starts or restores a cache.

### Penalty scope

(v2.0.60, owner decision) MLX penalties count generated tokens only, enforced in
one place via `generation_core.generated_only`: at the first call nothing has
been generated yet, so the prompt length is recorded once and sliced off on
every subsequent call across normal decode, speculative decode, cache hits, and
vision paths. gguf cannot match this per request (`llama-server` penalizes over
a recent-token window including prompt tokens), so `presence_penalty` values do
not transfer between engines.

### Prompt preview and media

A preview that cannot show media must say so. `render_prompt` on MLX goes
through the text strategy (images stripped), so the preview is the text
template alone. `PromptPreviewResponse.unrendered_media` (sent, not shown) is
a different field from `dropped_media` (not sent), and both are painted.
Providers answer `render_prompt_represents_media` themselves (gguf `True`).

### Loader routing

Every MLX model loads through `models/registry.py` (`NATIVE_MODEL_SPECS`), and
`loader_routing.resolve_serves_vision` (`is_vlm`) resolves one bool from the
checkpoint's declared `modalities` and registered model support (the legacy
`loader` field and dual `mlx-lm`/`mlx-vlm` routing are retired). Both the
reported `vision` capability in `/v1/models` and the provider's 400 image guard
read that same resolver so they cannot disagree. `engine.runtime` reports `"mlx"`
(or `"llama.cpp"` on gguf) for unloaded models too. Because `config.json` is
read from disk, the admin read routes building model responses stay plain `def`.

### Logits processor shape

A logits processor receives `(tokens, logits)` with logits shaped `(1, vocab)`.
`zeros_like(logits).at[tokens]` scatters along the size-1 batch axis, and MLX
does not bounds-check a Metal scatter, causing silent memory corruption and a
poisoned process (v1.79.63, presence penalty, gemma-4-26B). Always test with
`(1, vocab)` logits, not 1-D.

### Tokenizers and stop tokens

A model's full EOS set can be split across `tokenizer_config.json`
(`added_tokens_decoder`), `tokenizer.json` (`added_tokens`), and
`generation_config.json` (Gemma 4's `<turn|>` lives only in `tokenizer.json`).
Resolve and union them once at load and check in `vlm_engine`'s loop without
mutating the shared tokenizer.

Stream through owned `models/_primitives/detokenizer.py`, primed at load with
`model_path` so it picks SPM/BPE from `tokenizer.json` rather than falling back
to quadratic `NaiveStreamingDetokenizer` (whose `text` is read-only). Only seed
continuations (`continuation_detokenizer`) when `text` is settable.

Never take `processor._tokenizer` blindly on a bare HF tokenizer: on text
models `processor._tokenizer` is the Rust backend, which resolves no EOS ids
(caught by smoke asserting one-word replies end on `end_turn`). Always pass an
explicit `enable_thinking` bool into `apply_chat_template` so templates cannot
silently inject a default.

### Reasoning parsers

`reasoning_parser.py` has six routing parsers (harmony/gemma/recipient
channels, Inkling's message frames, `<think>` markers, pass-through) that never strip anything themselves;
declared-specials stripping is one wrapper, `StripSpecials`, composed over the
selected parser by `select_reasoning_parser`, and only when the model declares
specials, so a bare parser is the no-strip case. Its rolling holdback is sized
by the strip set, not by any parser's own control tokens, and is prefix-set
based because declared specials are not all `<`-shaped (Mistral's `[INST]`
family). Behaviour is pinned by properties (`TestParserInvariants`): chunk
invariance and non-structural text preservation. Design record:
[parser_strip_unification.md](../../parser_strip_unification.md).

Inkling 2's tool call is a whole message frame
(`<|message_model|>NAME<|content_invoke_tool_json|>{...}<|end_message|>`);
preserve every token the parser module's `tool_call_start`/`tool_call_end` name
so stripping never leaks raw frame markup into text deltas.

The engine-mirroring jinja environment (`chat_template_files._engine_environment`)
must parse every tag transformers registers (e.g. `{% generation %}`): a
template that fails to compile only in the mirror fails silently with missing
`reasoning_effort` controls and `"unknown"` prefix stability.

Prefilling `<think>` templates (Qwen3.5/Qwen3.8/Qwen4) close an empty
`<think></think>` block when thinking is disabled or on non-resuming
continuations, so `select_reasoning_parser` passes `allow_open=False` to stop
literal `<think>` mentions in prose/code from reopening reasoning mid-reply,
while `strip_leading_open=True` strips a stray echoed `<think>` only at byte 0
of a freshly prefilled thinking turn. Qwen4's line-anchored XML `<tool_call>`
routes through `Qwen4ToolStreamFilter` in `tool_calling.py`.

### Template ladders

Adding a rung to a ladder invalidates every hand-written subset of it. The MLX
stop-less fallback (`read_template_info`: a template rendering none of the
model's stop tokens is refused and the other sources are walked) listed
`(TOKENIZER_CONFIG, CHAT_TEMPLATE_JSON)`, which was correct only while `JINJA`
was the top auto rung, since omitting the winner was the point. v2.0.22 put
the operator override above it and silently made that omission a bug: a
stop-less override sent the model straight past the perfectly good vendor
jinja in the same directory and installed nothing, i.e. a rejected override
cost the model its only working template. It is now `_AUTO_LADDER` minus the
source that failed, which cannot rot when a rung is added. Same class as the
reload set and the import allowlist; the tell is a tuple that enumerates a
subset of an ordered list defined elsewhere in the same file.

The operator's template override (v2.0.22, `chat_template_files.py` +
`GET/PUT/DELETE /v1/admin/models/{id}/chat-template`) is one file,
`chat_template.heylook.jinja`, in the model's own folder, discovered at load by
both ladders and beaten only by an explicit `chat_template_path` /
`chat_template_source`. It writes no config (nothing calls `update_config`),
so editing a template cannot materialize a discovered entry, and revert is
deleting one file.

The filename differs from the vendor's on purpose: on MLX `chat_template.jinja`
is usually the only copy of the template (checked 2026-09-08: of the model
dirs here none had an embedded `tokenizer_config` template and all but one had
the sidecar as the sole source), so writing through to it destroys the
original with nothing to revert to. A distinct name also survives a
re-download, since `huggingface_hub` prunes nothing while `chat_template.jinja`
is in the manifest and gets refreshed.

Three rules that are each a bug if forgotten:

- `use_sidecar_chat_template=false` must not suppress it. That flag chooses
  between the publisher's sidecar and the embedded template; applying it here
  makes the editor write a file nothing reads.
- The gguf origin phrase is the constant `HEYLOOK_OVERRIDE`, not a prettier
  spelling, because the admin view decides "is this actually in force" by
  comparing against it, and a second spelling is a comparison that never
  matches (it shipped that way for an hour and a test caught it).
- The routes must be declared above admin_api's bare `/{model_id:path}`, whose
  greedy converter otherwise eats `<id>/chat-template` and 404s a model that
  exists.

A forgotten override outranks a jinja added later (2026-09-26). The unsloth
Qwen3.8 GGUF carried an override from 2026-09-23; on 2026-09-25 the owner put
the froggeric template beside it as `chat_template.jinja`, expecting it to be
used, and the thinking levels stayed the override's. The owner's first ask was
"the jinja should always win"; the ladder was kept (letting a vendor jinja beat
the override makes the editor inert on every model that ships one) and the
stale override was deleted instead. What was missing was saying so: the Models
page lists the copies, but a list does not read as "your override is why". The
template panel now states which files the override hides, and the drawer's
Thinking note says the levels are from your override (`engine.template.origin`,
read through `settings.rowThinking`).

The MLX half needs `install_chat_template` to target the processor as well as
the tokenizer under force: the processor can carry its own
`processor.chat_template` (transformers fills it from a `chat_template.json`),
so a tokenizer-only install is read, installed, reported successful and never
used on the vision path, with every text-model check green.

Validation runs before the write (a jinja exception is a 500 from
llama-server, so a bad file breaks the model at its next load) in an
environment mirroring the engines' (`raise_exception` / `strftime_now` /
`tojson`), because a bare jinja2 environment rejects most real templates and
would refuse valid work. Both engines bind at load, so a write is not live
until a reload; `stale` on the response is the file-backed equivalent of
`stale_reload_fields` (which cannot see it, since no config field moved), and
it is null for an unloaded model, which is not the same as false.

HuggingFace's training-only `{%- generation %}` / `{%- endgeneration %}` Jinja
block extension is not part of standard Jinja2 (`chat_template_files._engine_environment()`),
so a vendor MLX `chat_template.jinja` carrying those tags fails template parse
and causes `thinking_controls.detect()` to return `None`, silently dropping
`reasoning_effort` from capabilities (observed 2026-11-23 on
`Qwen3.8-27B-MLX-8bit/chat_template.jinja`). Removing those tags in a clean
`chat_template.heylook.jinja` (or replacing the vendor copy with the upstream
inference template) restores detection; setting the template's own default
depth there (keeping `('xhigh', 'medium', 'low')` order ahead of the fallback)
also keeps the UI's `Default (<level>)` label, `/v1/models`, and API callers
omitting `reasoning_effort` aligned without duplicating defaults in
`model.heylook.toml`.

### Streaming latency checks

When live-verifying streaming or latency changes, the 31B dense gemma natively
decodes slowly enough to look identical to the old delivery cap; the MoE
`gemma-4-26B-A4B` decodes several times faster and is the discriminating model.

Perf numbers have been honest since v1.34.1: recorded tok/s is native
`generation_tps`, TTFT and tok/s exclude queue-wait (`queue_wait_ms`), and
trends are success-only.

### Gated work outside generate is counted too (v2.0.391)

Anatomy live capture ran its forwards holding only the generation gate.
Unload and router eviction wait on the active count and the gate's waiters,
never on its holder, so a chat request for another model could evict the
captured model mid-forward. `run_on_pinned_worker` can also return while a
worker it quarantined is still computing, so a count held by the route ends
too early. The capture now takes the gate, the count and the generation
stream on the worker, and writes its file there. The preset snapshot warm and
import paths had the same gap and are counted as well; `set_cot_thermostat_scale`
runs no forward and was left alone.

### Custom kernels: reach, a switch, and a test that can fail (v2.0.398, v2.0.399)

The 2026-12-11 kernel pass established each failure the kernel bar in
`docs/rules/mlx.md` now names. A previously carried gated-delta patch had been
re-verified for months on its own A/B even though real forwards made zero calls
into the patched module (`qwen3_5` carried its own packed kernel). The
Gemma 4 Experts kernel had no way to be turned off, so whether it still paid
after an MLX rebuild could not be measured until a switch was added
(`HEYLOOK_GEMMA4_EXPERTS_T1`); it paid on earlier MLX builds, and once upstream MLX caught up on non-NAX Apple Silicon (`ab_gemma-4-26B-A4B-it-8bit_20261216-123303.json`), Wave 0 retired it cleanly. Its unit test had passed with
one of four routed experts dropped (v2.0.391): a loose absolute tolerance, and
no check that the fused path ran. A single-kernel timing script could not
separate the with-states carry from upstream at verify widths, which is why the
bar asks for `perf_ab`. Two drafted Qwen4 runs then showed no gain on any
workload, and the carry was removed in v2.0.402 (owner decision). Neither run
got a formal verdict: one round of each was flagged, once by another server
starting and once by ordinary desktop GPU load (WindowServer, an IDE window)
over the 5% bar, and in both the flagged round was no slower than the clean
one. A drafted A/B on this machine needs the displays idle as well as no other
server. Records: `CURRENT.md` verification rows for v2.0.398 to v2.0.402.

### Dense prefill for quantized projections (v2.0.536)

On an M2-class GPU, MLX's quantized `qmm` is slower than its dense bf16
GEMM once a projection sees a few hundred rows, and dequantizing the weight
first costs little next to a prefill chunk. Every MLX model prefilled through
`qmm` regardless, because `nn.QuantizedLinear.__call__` has one path for every
row count. `linear_kernels.quantized_linear_matmul` now splits on
`DENSE_PREFILL_MIN_ROWS` (`2048` when `mlx.metallib` includes `mlx#5249`'s
64-row `_bm_64_bn_32` `affine_qmm_t` kernel via
`capabilities.mlx_has_bm64_affine_qmm_t()`, where `qmm_t` outruns dense GEMM up
to `M < 2048`; `512` on older 32-row `mlx.metallib` builds); decode and verify
rows stay on `quantized_matmul`,
where the dense path is several times slower.

Three things are easy to get wrong here. The two paths are not always
bit-identical: they were on every gemma-4 31B prefill shape, but on smaller
shapes a different GEMM tiling moves the last bf16 bit, so the unit test holds
them to one bf16 ulp, not to equality. The loader re-classes plain
`nn.QuantizedLinear` modules in place, so an exact-type check
(`type(m) is nn.QuantizedLinear`) stops matching anything after load. One
already existed: `moe_kernels._quantized_ok` required that exact type for the
Qwen4 shared-expert projections, and would have turned the fused MoE decode
kernel off without a word; it now accepts both classes, and the dense-prefill
unit test pins that. And `tests/unit/test_stage3_native_substrate.py`'s autouse
fixture pops every `mlx.*` submodule a test imported, so a later test's
`import mlx.nn` there is a second module with its own classes while
already-imported heylook modules still hold the first: the new test builds its
modules through `linear_kernels.nn` for that reason.

It runs only on M1/M2-class GPUs. omlx, which ships the same route for one
Gemma 3 checkpoint, measured it slower than `qmm` on an M3-class GPU (coderef/omlx
commit 6d4b7d53), and M5+ has dedicated `qmm_nax` kernels; a later generation
joins `DENSE_PREFILL_GPU_GENERATIONS` only after a `perf_ab` run on one. Records: `internal/log/log_2026-12-20.md`
and `data/perf/ab_gemma-4-31B-it-8bit_dense_prefill_20261220.json`.

### D=512 verify-width SDPA cliff (v2.0.542)

On MLX `0.34.0` (`applegpu_g14d`), `sdpa_vector_2pass` uses `group_dims=(32, gqa, q_len)`.
At Gemma 4's global `D=512, gqa=8` geometry, verify width `L=4` fills `1024`
threads/threadgroup (`32` simdgroups) and collapses sharply relative to `L<=3`
(especially as context grows past a few thousand tokens), while `L>=5` exceeds
`has_fused_kernel`'s `32`-row ceiling (`use_split` excludes `D=512`) and falls
back to unfused BF16 with large rounding error under Gemma 4's `scale=1.0`.
Chunking `mask="causal"` `D=512` verify queries in
`models._primitives.attention.scaled_dot_product_attention` so `gqa * chunk <= 24`
(`chunk=3` at `gqa=8`) stays faster than both stock MLX and `omlx`'s custom
`gemma4_verify_kernel.py` (`max_rows=2` on gen 14) with zero custom Metal code
and keeps accuracy within BF16 rounding.

Never apply this chunking to `D=256` sliding layers (stock native
`window_size` SDPA beats looping there). Records: `internal/log/log_2026-12-20.md`
and `data/perf/ab_gemma-4-31B-it-qat-4bit-g32_d512_chunk_20261220.json`.

MLX `#5205` (2026-12-22) then sent every `D=512` query longer than one token,
and single tokens over short contexts, to the unfused BF16 path, which made the
chunks slower than no chunks and lost the accuracy. The fused kernel is still
there: each launch runs inside `mx.config.scoped_update(MLX_SDPA_D512_MIN_KL=0)`
(thread-local, read when the op is built). Half precision only: the float32
kernel allows fewer threads per threadgroup and raises at the same chunk. After
an MLX update, check this route's speed as well as its output; the unit test
only sees the accuracy.

Draft size follows the target, not the drafter config
(`registry.GEMMA4_BLOCK_TOTAL_BY_TARGET_WIDTH`). An earlier sweep kept the dense
31B at a short block; it compared single sampled replies, whose text changes
with the block size. Pool acceptance by draft position over several prompts and
combine it with the median round time instead.

A script that imports an engine module before `scripts/_inproc.py` used to
measure the venv's PyPI MLX without saying so. `_inproc` now activates the
overlay on import; print `mx.__version__` in any new instrument anyway.

## Recent MLX and model invariants

### Qwen4 PLE hash constants fail-loud load guard (`v2.0.422`)

`qwen4_exp` checkpoints derive `layer_multipliers`, `ngram_heads_vocab_sizes`,
and `ngram_heads_offsets` from `config.seed` (default `1234`) and
`ngram_vocab_size_base`, which misconfigured repacks can silently overwrite.
`ple_guard.verify_qwen4_ple_constants` runs right after `MLXProvider` loads the
model and raises `ValueError` if any loaded PLE buffer diverges from the config
rebuild, preventing silent wrong-row n-gram lookups.

### Pure-MLX Wave 3A & live Metal verification invariants (`v2.0.501`–`v2.0.512`)

- **Never pass a 2D `(B, L)` processor padding `attention_mask` through as Gemma 4's causal attention mask (`models/gemma4/{model,language}.py`):** Calling `model(input_ids, pixel_values, mask=attention_mask)` with an all-ones `(1, L)` processor padding mask bypassed `_make_masks()` and treated the 2D array as a non-causal mask, producing large logit divergence on direct forward passes (caught by `scripts/vlm_parity_probe.py`). Both `Gemma4ModelWrapper.__call__` and `Gemma4TextModel.__call__` normalize 2D `(B, L)` (`L > 1`) masks to `None` so `_make_masks()` always constructs causal `full_attention` and `AND(sliding_window, OR(causal, blockwise))` SWA masks.
- **Do NOT set `MLX_SDPA_D512_MIN_KL=0` on MLX `v0.33.0` (`head_dim=512` with `T > 1`):** Setting `MLX_SDPA_D512_MIN_KL=0` bypasses MLX's `q_len == 1` guard in `scaled_dot_product_attention.cpp` and dispatches `sdpa_vector_2pass` with `1024` threads/threadgroup on a Metal kernel capped at `832` max threads, raising `RuntimeError` during Gemma 4 31B speculative verify (`T > 1`). Leave MLX's default (`1024`) intact; prefill (`qL >= 1024`) still gets `use_blocked_d512` and single-token decode still gets `sdpa_vector`.
- **Release the load-time `weights` dict before `bind_runtime_optimizations()` (`models/registry.py`, `models/{gemma4,qwen3_5}/language.py`):** Keeping the flat `weights` dict in scope across `install_model_weights(...)` and `bind_runtime_optimizations()` pins pre-fusion weights in Metal memory while QKV/GDN/MLP fusion concatenates fused copies, causing large load-time peak-RAM spikes on dense 27B–31B checkpoints. Clear and delete `weights` and call `mx.clear_cache()` immediately after installing weights, and call `mx.clear_cache()` periodically during layer fusion.
- **Pad `T in (2, 3)` to `4` on wide quantized projections (`models/_primitives/kernels/linear_kernels.py`, `models/_primitives/verify_linear.py`):** MLX `0.33.0`'s `quantized_matmul` stays on repeated single-row `qmv` until `M >= 4` before switching to tile-based `affine_qmv_mma`. Legacy hoisted 8-bit QMV (`_hoisted_8bit_qmv_kernel`) and `verify_linear.py`'s 12 affine/NVFP4 custom kernels were retired in Wave B1 (`v2.0.523`); instead, `quantized_head_logits`, `FusedQuantizedLinears.project_raw`, and `target_verify_quantized_argmax` zero-pad `T in (2, 3)` to `4` on wide matrices (`N >= 32768`) and slice back to `T`, while `quantized_head_logits` checks `isinstance(head, (nn.Embedding, nn.QuantizedEmbedding))` so unquantized tied embeddings route through `.as_linear(hidden)`. Keep exact singleton verify (`target_verify_linear`) only for opt-in `exact_speculative_verify=True` and Qwen4's exact hyper-connection oracle.
- **Skip redundant same-salt prefill boundaries on trimmable short prompts and enforce `exact_cache_min_tokens` on lookup (`providers/common/prompt_pass.py`):** Splitting a short prompt whose layers all remain trimmable (`total_len <= _min_rotating_window(prompt_cache)`) at every same-salt boundary adds extra forwards, blocking eval syncs, and BF16 tiling drift without improving reuse; and omitting `min_prefix_tokens` on `b1_cache.lookup_full` allowed unrelated prompts sharing only a tiny BOS/turn header to restore 4 tokens. Both are now enforced in `_plan_chunk_stops` and `generate_b1`.
- **Headless Chrome occlusion `rAF` stall in CDP E2E (`tests/e2e/lib/cdp.mjs`):** Modern headless Chrome on macOS can flip `document.visibilityState` to `"hidden"` after a few seconds and throttle `requestAnimationFrame` indefinitely, stalling conversation-selection helpers. Launch CDP Chrome with `--disable-backgrounding-occluded-windows`, `--disable-renderer-backgrounding`, `--disable-background-timer-throttling`, and `Page.bringToFront`.

### Muse-Glimmer 1.5 & MLX `0.33.0` DFlash-2 invariants (`v2.0.517`)

- **Honor `use_ij_pos_encoding` on Muse-Glimmer vision RoPE (`models/muse_glimmer/vision.py`):** Muse-Glimmer 1.0 and 1.5 differ in 2D vision RoPE coordinate ordering (`ij` vs `xy`), which is silent on square images and diverges on non-square aspect ratios. Always branch on `config.use_ij_pos_encoding` and eagerly evaluate hoisted `_inv_freq` at init so FastAPI worker threads never hit cross-thread MLX stream errors.
- **Bidirectional SWA DFlash-2 needs `max_size = W`, not `W - 1` (`models/_primitives/dflash.py`, `providers/common/dflash_runtime.py`):** Causal sliding-window drafters attend up to `W - 1` prior tokens, whereas bidirectional (`is_causal=False`) DFlash-2 attends symmetrically within `|q_pos - k_pos| <= W` across the full window. Keep `cap = window - 1` for causal and `cap = window` for bidirectional, and build the symmetric band mask once `ctx_len + length > window + 1`.
- **Native `mx.quantized_matmul` + `mx.argmax` replaces legacy hoisted QMV and affine/NVFP4 verify kernels on MLX `0.33.0` (`models/_primitives/kernels/linear_kernels.py`, `models/_primitives/verify_linear.py`, `models/muse_glimmer/language.py`):** Micro-profiling native shapes on MLX `0.33.0` (conditions and tables in `internal/log/log_2026-12-19.md`) showed legacy hoisted `qmv_multi` and `target_verify_quantized_argmax` custom kernels falling behind native `mx.quantized_matmul` and `mx.argmax` across speculative verify block sizes. Those legacy kernels were retired across all native families in Wave B1 (`v2.0.523`) in favor of native `mx.quantized_matmul` (`FusedQuantizedLinears.project` / `project_raw`) and `mx.argmax` with pure-MLX `T in (2, 3)` `pad4` on wide projections; re-profile against native MLX ops before introducing custom QMV/QArgmax kernels.
- **Pack Meta `fractional_q4` with BF16 `scales`/`biases`, not FP16 (`scripts/pack_muse_glimmer_int4.py`):** Tensor groups in Meta's QAD INT4 shards span shard boundaries (carry `pending_modules` across shards and assert empty at EOF). Storing `scales`/`biases` in `float16` cuts dequant error vs `bfloat16` (because `q * scale + offset * scale` rounds `offset * scale` to 7 mantissa bits), but MLX promotes `bfloat16 @ quantized(float16)` outputs to `float32`, so keep `scales`/`biases` in `bfloat16` to preserve native BF16 activations.
- **Gate `sdpa_window_size` kernel reporting truthfully (`providers/mlx_provider.py`):** Reporting `sdpa_window_size` unconditionally mislabels non-native (`HEYLOOK_NATIVE_MODELS=0`) and non-SWA models. Require `getattr(lm, "_heylook_uses_sdpa_window_size", False)` or per-attention `_heylook_sdpa_window_size > 0`, and merge `lm.observed_kernels()` when callable.
- **Preserve schema types, boolean schemas, and dotted bare tool names in ATEM tool calls (`tool_calling.py`, `tool_parsers/parsers/atem.py`):** ATEM XML/attribute tool emissions can HTML-escape names/values, omit quotes around numeric strings, emit dotted bare names (`functions.bash`, `bash.bash`, `bash.`), or target boolean JSON property schemas (`true`/`false`). `AtemToolStreamFilter` uses `html.unescape`, `_normalize_atem_tool_name`, and `SchemaParamCodec` so string-typed numeric IDs stay `str`, integer params become `int`, registered dotted names stay intact, and boolean property schemas are honored cleanly.
- **Muse-Glimmer 1.5 video pooling & fused `CenteredRMSNorm` (`models/muse_glimmer/{config,vision,processor,model,norm_kernels}.py`, `providers/common/loader_routing.py`):** Muse-Glimmer 1.5 pools spatial patches in FP32 (`(2, 4)` mean over `video_pool_factor = isqrt(video_compression_ratio)`) prior to `merge_size` pixel-shuffling, chunks temporal groups in ViT blocks of `max_patches = 16384`, and expands `<|vid_start|>Time: {t:.1f}s<|video|>...<|vid_frame_separator|>...<|vid_end|>` in `MuseGlimmerVideoProcessor`. `serves_video_for_config` requires either a `video_processor` block or `vision_config.video_compression_ratio > 1` so Glimmer 1.0 stays `supports_video=False` while Glimmer 1.5 serves video with `VisionFeatureCache` reuse. `norm_kernels.py` (`HEYLOOK_MUSE_NORM_KERNEL=0` off-switch) fuses FP32 centered RMSNorm + residual adds across `CenteredRMSNorm` and `MuseGlimmerDecoderLayer`.
- **Qwen4 QSA paired query heads, quantized sparse gather-dequant, Mistral 5 hand-off & speculative NaN safety (`models/qwen4/qsa_kernel.py`, `models/mistral5/{language,model}.py`, `providers/common/{samplers,speculative_verify}.py`):** `qsa_kernel.py` pairs adjacent GQA query heads (`float2` online softmax states sharing K/V loads when `GQA_FACTOR % 2 == 0` and `head_dim <= 256`, `HEYLOOK_QWEN4_QSA_PAIRED=0` off-switch) and gathers+dequantizes 4-bit/8-bit `group_size=64` affine QSA KV rows in one Metal pass (`gather_dequant_affine_kv_rows`, `HEYLOOK_QWEN4_QSA_QUANT_GATHER=0` off-switch) instead of falling back to dense full-context masks. `Mistral5Model` hands off cached prefill layers (`T > 256`, `mx.async_eval(streams, entry.state)`) and every 8th decode/verify layer (`mx.async_eval(streams)`, `HEYLOOK_MISTRAL5_LAYER_HANDOFF=0` off-switch), and `Mistral5ModelWrapper.encode_image` encodes multi-image batches one image at a time. All four speculative verification paths (`leviathan_verify_sparse`, `_run_dense_verify`, `block_verify_sparse`, `block_verify_dense`) explicitly reject any `NaN` in draft probabilities and fall back to the target distribution.
