# Llama-Server & GGUF: Parameter Catalog & Per-Model Config

Part of [docs/wiki/gguf/](./README.md). Prev: [build_and_spawn.md](./build_and_spawn.md).

## 4. Parameter Catalog: What it Sends, Why, and Tradeoffs

When assembling spawn arguments in [`_build_args()`](../../../src/heylook_llm/providers/llama_server_provider.py), `LlamaServerProvider` translates model configuration fields into `llama-server` command-line flags.

### 4.1. Core Server & Execution Flags

| Parameter | CLI Flag | Default / Behavior | Architectural Rationale & Engineering Tradeoffs |
| :--- | :--- | :--- | :--- |
| `model_path` | `-m <path>` | Required | Path to primary `.gguf` file. For sharded weights, points to the first shard (e.g. `*-00001-of-00004.gguf`), which llama.cpp uses to discover sibling shards. |
| `host` | `--host <ip>` | `127.0.0.1` | Localhost binding only for security. |
| `port` | `--port <num>` | Ephemeral | Dynamically assigned via `_free_port()`. |
| **Concurrency Slot** | **`-np 1`** | **Fixed** | **One execution slot**, by heylook's choice -- full context per slot, matching its serialized semantics. Note the causality: `-np 1` is what *creates* an invisible queue inside `llama-server`; what prevents a request waiting in it is heylook's own process-global FIFO gate, acquired **before** the request is forwarded. Relying on llama-server's queue instead is what once let a second request sit past the read timeout and come back as "this model is broken" for a backend that was merely busy. |
| `n_gpu_layers` | `-ngl <num>` | Field default in [`config.py`](../../../src/heylook_llm/config.py) | Layers offloaded to the Metal GPU. The default is deliberately high enough to offload every layer. |
| `--no-webui` | `--no-webui` | Fixed | Disables internal web server assets to reduce memory overhead and attack surface. |
| `ctx_size` | `--ctx-size <num>` | Absent by default | Explicit context window in tokens. If omitted, `llama-server` defaults to `-c 0` (the model's native training context, shrunk by `--fit` to available memory). |
| `n_batch` | `-b <num>` | Absent (inherits llama-server's own) | The **logical** batch: the most tokens one `llama_decode` call takes. Upstream's default already equals the auto micro-batch, and a larger value buys nothing at one slot, so this is rarely set. It exists as a field because llama.cpp **silently clamps `n_ubatch` to `n_batch`** -- `GGUFModelConfig`'s validator turns that clamp into a load-time refusal rather than a setting that reads as applied and is not. |
| `n_ubatch` | `-ub <num>` | **Auto** (see below) | Physical micro-batch for prefill. |
| `override_tensor` | `-ot <spec>` | Absent | Per-tensor buffer placement regex, for hand-tuned expert/layer offload. |
| `extra_args` | *(appended verbatim)* | Empty | Escape hatch: any additional argv appended to the end of the spawn command. |

Note that `--jinja` is **not** passed by heylook. It is on by default in the `llama-server` builds this project targets, and the provider relies on that default for the pre-split `reasoning_content` deltas -- it is not a flag in the spawn argv.

The same holds for several flags whose defaults heylook either sets by model class or inherits:
- **`-fa` (flash attention)**: always passed, and ON unless the model's `flash_attn` says otherwise (owner call, 2026-10-24). [`effective_flash_attn`](../../../src/heylook_llm/providers/llama_server_provider.py) is the one decision; the spawn and the admin row both call it. `flash_attn = "auto"` hands it to llama-server's device probe, and the admin row then shows what that resolved to (§5.3). The vision tower inherits the flag, which is where off costs most; the comparisons are the [audit](../../testing/gguf_runtime_audit_2026-09-23.md) §9 and the clean `perf_ab` re-measure (local record named in CHANGELOG 2.0.207).
- **`--cache-reuse`** (`cache_reuse`): auto-enabled on text-only `full_attention` models ([`cache_reuse_decision`](../../../src/heylook_llm/providers/llama_server_provider.py)) so mid-prompt edits shift and reuse matching KV suffix chunks. Left off (`not_applicable`) whenever an `mmproj_path` is loaded or on `hybrid_recurrent` / `sliding_window` models, where llama-server cannot shift KV memory.
- **`--reasoning-preserve`**: left at its default, on. Past reasoning stays in the rendered history, which keeps the prompt prefix stable from turn to turn (§4.6).
- **Checkpoint flags** (`--ctx-checkpoints` / `ctx_checkpoints`, `--checkpoint-min-step` / `checkpoint_min_step`): `ctx_checkpoints` inherits llama-server's default unless configured ([`ctx_checkpoints_decision`](../../../src/heylook_llm/providers/llama_server_provider.py)); `checkpoint_min_step` auto-resolves to a tighter spacing on `hybrid_recurrent` and `sliding_window` models ([`checkpoint_min_step_decision`](../../../src/heylook_llm/providers/llama_server_provider.py)) so turn-boundary checkpoints closer than llama-server's default spacing are preserved across edits and regenerations.

Each of these, with llama-server's current default and a verdict, is in the [gguf runtime audit](../../testing/gguf_runtime_audit_2026-09-23.md) §3; its §9 is the flash-attention comparison.

#### Automatic Micro-Batch Sizing (`-ub`, v2.0.13)
`n_ubatch` is unset by default and resolves **at spawn** rather than to a constant, via `_auto_ubatch()`:
- The provider sizes the model the way the admin fit panel does (`ram_fit.fit_for_config` -- weights plus sidecars against the live Metal working set) and reads the resulting `kv_headroom_gb`.
- If that headroom clears the thin-headroom threshold, the spawn takes the wide micro-batch; otherwise it inherits llama-server's own default. Both values are constants -- the threshold in [`ram_fit.py`](../../../src/heylook_llm/ram_fit.py), the wide value on the provider class.
- A stored `n_ubatch` always wins over the auto answer, in both directions, and short-circuits the sizing entirely -- which is also the escape hatch when the sizing is wrong for a model that keeps weights host-side (§2.4).
- **The spawn log names the value it resolved**, because the answer moves with `iogpu.wired_limit_mb` and with whatever else sits in the model directory -- a spawn quietly taking the narrow default would otherwise be indistinguishable from one quietly taking the wide one. (A stored value bypasses that line; the full argv in the same log is what discloses it.)

Why it is conditional rather than always-on: the wide micro-batch is a prefill win on both dense and MoE models at no generation cost, but it costs materially more compute buffer. A vision model with thin headroom *loaded* at the wide setting -- with `--fit` quietly trimming its context -- and then died in its first decode with a Metal OOM that llama.cpp's own pre-flight never saw. Raising the working set (`scripts/gpu_wired_limit.sh`; reading it needs no root, setting or persisting it does) flips the large models to the wide setting on its own.

**One hard constraint the sizing does not decide, so a second rule guards it.** Some projectors decode an image's tokens with non-causal attention, and llama.cpp asserts that such a batch fits in one micro-batch -- so an image with more tokens than the micro-batch would abort the process. `_image_token_cap()` reads the projector type from the mmproj header at spawn. For a projector in `NON_CAUSAL_IMAGE_PROJECTORS` whose default per-image maximum exceeds the effective micro-batch (`effective_ubatch()`: the stored or auto `-ub`, else llama-server's default, clamped the way llama_context does -- `-b` first limited to the context when `ctx_size` is set, then `-ub` to `-b`; the same function feeds the engine contract's `n_ubatch` report, which names the clamp when it changed the value), the spawn passes `--image-max-tokens` equal to that micro-batch, and logs the decision either way. It never raises a projector's default, it defers to an `--image-max-tokens` in `extra_args`, and for a fixed-count projector the flag cannot lower (gemma3) it warns instead. Causal projectors are never capped, since that would only cost image resolution. The table is a hand copy of llama.cpp source, pinned by a test against the built tree; why it is a table and not derived: [sharp_edges/gguf.md#gguf-non-causal-images](../../architecture/sharp_edges/gguf.md#gguf-non-causal-images).

---

### 4.2. Multimodal & Chat Template Flags

#### Multimodal Projector (`mmproj_path` -> `--mmproj <path>`)
Points to the multimodal projector sidecar containing visual/audio perception weights.
- Multi-quant GGUF releases (such as Unsloth or Google Gemma quants) ship projectors alongside model shards.
- Precision preference: `mmproj-f16.gguf` > `bf16` > `f32`.

#### The Chat Template Ladder (`--chat-template-file <path>`)
Prompt templates dictate token formatting (e.g. system prompts, user turns, `<think>` boundaries). Spawn-time resolution walks these sources in order, highest first, and every spawn logs which one won:

```mermaid
flowchart TD
    Start["Template Resolution (_resolve_chat_template)"] --> CheckExplicit{"Explicit chat_template_path configured?"}
    CheckExplicit -- Yes --> Configured["configured: --chat-template-file &lt;that path&gt;"]
    CheckExplicit -- No --> CheckOverride{"chat_template.heylook.jinja<br/>beside the weights?"}

    CheckOverride -- Yes --> Candidate["Candidate: the operator override"]
    CheckOverride -- No --> CheckFlag{"use_sidecar_chat_template?"}
    CheckFlag -- No --> Embedded["embedded in the GGUF"]
    CheckFlag -- Yes --> CheckPublisher{"chat_template.jinja<br/>beside the weights?"}
    CheckPublisher -- No --> Embedded
    CheckPublisher -- Yes --> Candidate

    Candidate --> CheckMedia{"Model served with a projector,<br/>and candidate has no media markers?"}
    CheckMedia -- No --> Win["Candidate wins (--chat-template-file)"]
    CheckMedia -- Yes --> Reject["Reject the candidate with a warning<br/>(prevents silencing vision/audio)"]
    Reject --> Embedded
```

- **Explicit `chat_template_path`**: highest precedence, and the only rung that points outside the model's own directory.
- **Operator override, `chat_template.heylook.jinja`**: what the admin template editor writes (`PUT /v1/admin/models/{id}/chat-template`). Deliberately **not** gated on `use_sidecar_chat_template` — that flag chooses between the *publisher's* sidecar and the quantizer's embedded template, and neither is a file the operator wrote. Letting it suppress the override would mean the editor writes a file nothing reads. The filename differs from the publisher's on purpose: it survives a re-download, and writing through to `chat_template.jinja` would destroy the vendor's only copy on most MLX checkpoints.
- **Publisher sidecar, `chat_template.jinja`**: quantizers bake templates into GGUF headers, which cannot be edited after the fact, while publishers update their Jinja post-release. Dropping this file beside the `.gguf` overrides the embedded template by default. `use_sidecar_chat_template = false` keeps the embedded one *without* deleting a file out of a downloaded snapshot.
- **GGUF embedded template**: lowest precedence. Whatever the quantizer baked in.

**The media guard applies to whichever candidate won**, override or publisher sidecar alike — it is not specific to the publisher's. If the model is served with a projector (`mmproj`) and the candidate carries no media markers (e.g. `part['type'] == 'image'`, `vision_start`, `image_pad`), the candidate is rejected with a warning and resolution falls through to the embedded template, so image inputs are never silently dropped.

A template can therefore change with no `heylook.toml` change at all — dropping a file beside the weights is enough — which is why the spawn log names the winning rung, and why any measurement that varies by prompt format must establish which template each arm ran against.

The log names the **rung**, not the file's provenance. A hand-placed `chat_template.jinja` is indistinguishable from a publisher's sidecar, so it wins the sidecar rung silently. Hand edits belong in `chat_template.heylook.jinja`, which survives a re-download and shows as an override with `engine.template.prefix_stable` and provenance reported on `/v1/models`.

- **Publisher Discrepancies**: Qwen3.8-27B illustrates why this ladder matters. `ggml-org` quants embed the official template, which raises a Jinja error (HTTP 500) when multiple system messages are present; `unsloth` quants embed a patched template that merges leading system messages. An override or sidecar gives full control over these behavioural differences.

---

### 4.3. Speculative Decoding Flags

Speculative decoding pairs a target base model with a smaller draft model or MTP (Multi-Token Prediction) head to accelerate inference without altering output distributions.

```
llama-server Speculative Flags:
├── -md <draft_model_path>      # Path to draft model GGUF (e.g. mtp-gemma-4-12B-it.gguf)
├── --spec-type <spec_type>     # Draft architecture. llama-server accepts a larger set than the
│                               # four the importer infers from a sidecar prefix; the field is a
│                               # free string, so any upstream value is settable.
├── --spec-draft-n-max <int>    # Max draft tokens per step (bounded by heylook's field validator)
├── --spec-draft-p-min <float>  # Minimum draft-token probability to keep (validator-bounded)
├── --spec-draft-n-min <int>    # Minimum tokens drafted before validation
└── -ngld <int>                 # GPU layers offloaded for the draft model
```

#### Default ON wherever a drafter ships
Speculative decoding is **on by default whenever a model ships a drafter** (owner decision 2026-09-24; it was per-model opt-in before, with DeepSeek-V4-Flash as the one carve-out). Discovery finds the drafter; the off switch is per model. It never changes the output, only how fast it arrives, so a pairing that does not pay costs speed and memory, not correctness: a drafter whose vocabulary does not match the target is refused by llama-server at spawn, which then serves without it.

A drafter never costs a model its load: at spawn, if the model fits in live reclaimable RAM and the model plus its drafter does not, the drafter is dropped for that spawn and the warning says by how much it was short (`_drop_drafter_if_short`). The binding limit is RAM left after everything else running, which moves; llama.cpp's own `--fit` sizes against the Metal working set and cannot see it.

Nor does a drafter the build cannot load: if llama-server exits while loading with one set, the spawn is retried once without it, and the pair is remembered for the life of the process. Discovery pairs by what a model ships, and a publisher can ship a drafter ahead of llama.cpp's support for it (a split-out MTP head with no embeddings of its own is the case seen).

Measurement discipline and cross-family speculative observations live in [performance_optimizations.md §3.5](../performance/gguf_and_frontend.md#35-speculative-decoding-mechanics--observations). Note that in `llama.cpp`, `common_set_adapter_lora` applies to `ctx_tgt` only, so a LoRA erodes speculative acceptance.

#### Drafter Packaging
Read the GGUF rather than trusting vendor documentation -- publishers currently state the opposite of what their own files contain. gemma-4 12B ships a **sidecar** `mtp-gemma-4-12B-it.gguf` with no `nextn` tensors in the main file; Qwen3.6-27B has `blk.64.nextn.*` **embedded** and no sidecar. The importer finds both kinds itself (see 5.2), because llama.cpp's own `-hf` sibling discovery does not work for local files.

---

### 4.4. Memory & Performance Optimization Flags

```
Memory & Engine Controls:
├── -fa <on|off|auto>           # Flash attention (always passed; defaults to on)
├── -ncmoe <n_cpu_moe>          # Number of MoE expert layers routed to CPU
├── -cmoe                       # Flag: offload ALL MoE expert layers to CPU
├── -ncmoed <n_cpu_moe_draft>   # Draft model MoE CPU layer count
├── -cmoed                      # Flag: offload ALL draft MoE layers to CPU
├── -ot <spec>                  # Per-tensor buffer placement override (regex)
├── -ctk <type>, -ctv <type>    # KV Cache quantization (f16, bf16, q8_0, q4_0, iq4_nl, etc.)
├── -cram <cache_ram_mb>        # Prompt cache RAM limit in MiB (-1 = unlimited, 0 = disabled)
│                               # Auto-sized at spawn from live headroom when unset
├── --ctx-checkpoints <count>   # Max recurrent/SWA context checkpoints per slot
├── --checkpoint-min-step <n>   # Min token spacing between checkpoints (auto-tightened on recurrent/SWA)
├── --cache-reuse <tokens>      # Min chunk size for KV shifting reuse (auto on text-only full_attention)
├── --sleep-idle-seconds <sec>  # Process-level model hibernation
└── -lm <mode>                  # Weight-loading strategy; accepted set is the field's Literal
```

1. **MoE Expert CPU Offloading (`-ncmoe`, `-cmoe`)**:
   - On Apple Silicon, unified memory is shared between CPU and GPU, but Metal imposes a recommended working-set ceiling below physical RAM. It is read at runtime from the device rather than hardcoded, and `iogpu.wired_limit_mb` is the one lever that raises it.
   - Offloading expert tensors to CPU moves memory out of the Metal working set, allowing massive MoE models to fit without crowding out the KV cache.
2. **KV Cache Quantization (`-ctk`, `-ctv`)**:
   - **The KV cache is `f16` by default and stays that way.** These two fields exist for headroom emergencies, not as a tuning default.
   - When headroom is the binding constraint, quantizing keys and values reduces KV memory. It is preferable to CPU expert offload for that purpose because compute remains fully on GPU.
3. **Idle Hibernation (`--sleep-idle-seconds`)**:
   - Tells `llama-server` to unload model weights and KV memory from RAM after an idle period while keeping the process running.
   - Waking from hibernation is significantly faster than a full process restart.
   - Distinct from Metal's **residency keep-alive** (`GGML_METAL_RESIDENCY_KEEP_ALIVE_S`), which heylook sets on every spawn to keep weights resident for the process lifetime until heylook's own idle unload ends it (§4.1).
4. **Prompt Cache Budget (`-cram`, `cache_ram_mb`)**:
   - Caps host RAM for the prompt cache described in §4.6. `-1` is unlimited and `0` disables it; when unset, [the auto prompt-cache sizer](../../../src/heylook_llm/providers/llama_server_provider.py) scales it at spawn from live working-set headroom up to the provider's cap when headroom clears [the thin-headroom threshold](../../../src/heylook_llm/ram_fit.py), else inherits llama-server's own default.
   - An entry is the slot's whole state, context checkpoints included, and an entry larger than the budget is **skipped, not stored** -- logged only as a warning at a level heylook discards by default. The budget is host RAM, not Metal working set.
5. **Context Checkpoints & KV Shifting (`--ctx-checkpoints`, `--checkpoint-min-step`, `--cache-reuse`)**:
   - On `hybrid_recurrent` and `sliding_window` models, llama-server cannot truncate state at an arbitrary token boundary and instead restores the latest context checkpoint at or before the divergence (§4.6). [`checkpoint_min_step_decision`](../../../src/heylook_llm/providers/llama_server_provider.py) tightens `--checkpoint-min-step` on those architectures so turn-boundary checkpoints closer than llama-server's default spacing are retained across edits and regenerations.
   - On text-only `full_attention` models, [`cache_reuse_decision`](../../../src/heylook_llm/providers/llama_server_provider.py) enables `--cache-reuse` by default so mid-prompt edits shift and reuse matching KV suffix chunks. Whenever an `mmproj_path` is present or the model uses recurrent/sliding-window state, llama-server disables KV shifting, and the engine contract reports `cache_reuse` as `not_applicable`.

---

### 4.5. Per-Request Generation Parameters

When streaming requests to `llama-server` over `/v1/chat/completions`:

1. **`max_tokens` (Mandatory)**: `llama-server`'s default `n_predict` is `-1` (unlimited). `heylookitsanllm` always sends an explicit `max_tokens` value resolved from the sampler cascade.
2. **Reasoning Content Preservation**: `ChatMessage.thinking` is serialized as **`reasoning_content`**.
3. **Continuation Echo Stripping**: When continuing an assistant message (`continue_final_message=True`), `llama-server` echoes the prefilled prompt tokens back as leading deltas. [`_continuation_echo_chars()`](../../../src/heylook_llm/providers/llama_server_provider.py) tracks exact character lengths and strips echoed characters from both text and reasoning channels.
4. **Prefill Progress Reporting**: Sends `"return_progress": True`. Prefill progress frames emitted by `llama-server` are mapped into the cross-engine progress tracking API. `"timings_per_token": True` puts the prompt, cached and generated counts on every frame, so a stopped reply keeps them; the final usage frame never comes for it.
5. **Thinking Controls Ride the Template**: `enable_thinking` and the depth are sent as `chat_template_kwargs`, the depth under the in-force template's own variable name (`thinking_controls.detect`, plan W2), so what they do is whatever that template does with them. Templates differ in the variable they read, the values they accept, the default, and whether an unknown value raises (a 500 from `llama-server`), is ignored, or is pasted into the prompt. The per-template table is the [audit](../../testing/gguf_runtime_audit_2026-09-23.md) §6; since v2.0.95 all of it is detected from the template and reported on `engine.thinking`, and a value the template does not offer is a 400 before it can become that 500. The thinking budget is not a template variable: `thinking_budget_tokens` goes out as llama-server's own `reasoning_budget_tokens` (plan W7).

#### Mid-Stream Engine Errors (v2.0.13)
A `llama-server` failure that happens *after* headers are sent does not arrive as an HTTP status -- the response was already 200 before decode ran. It arrives as a `data: {"error": {...}}` **frame** in the SSE body.

`_stream_chunks` raises `GenerationFailed` on such a frame. Before this, the frame had no `choices`, `_frame_to_chunk` returned `None`, the loop skipped it, and the stream simply ended: the client received a clean zero-token `end_turn` for what was actually a hardware failure.

`_describe_engine_error` then annotates the message. `llama-server` emits a bare `"Compute error."` for **any** fatal `llama_decode` return -- which covers both the generic failure code and the allocation-failure one, the latter being the likelier of the two here. On Metal the cause underneath is almost always the GPU working set running out -- a detail that lives in the subprocess log, which at the default observability level is kept nowhere. The raised message therefore carries the model's own working-set headroom and the `iogpu.wired_limit_mb` value that would lift it (`scripts/gpu_wired_limit.sh` persists it).

A process that dies mid-reply sends no error frame: the socket just closes. A stream that ends with neither a `finish_reason` nor `[DONE]`, and was not stopped by the client, raises `GenerationFailed` naming the exit code or signal (v2.0.579).

### 4.6. Prompt Reuse Across Requests

`llama-server` does its own prompt caching; heylook passes nothing for it and cannot see which path a request took. The mechanism, at `-np 1`:

- **The slot prefix.** The one slot keeps the previous request's tokens, prompt plus reply, and a new request reuses the longest common prefix. An image matches only if its content hash and token count match; images before the match point are not re-encoded, though every history image is still decoded and hashed on the CPU each request.
- **The RAM prompt cache (`-cram`, §4.4).** A request whose prefix the slot does not hold can restore a better-matching earlier state from host RAM. That is how a fixed system prompt stays warm across interleaved apps or conversations. It lives in the process, so it does not survive an unload, a reload or a restart. That is also the only way to clear it: `POST /v1/cache/clear` unloads a gguf model (`CACHE_CLEARED_BY_UNLOAD`).
- **Context checkpoints.** A full-attention model truncates at the divergence point and prefills the rest. A sliding-window or hybrid/recurrent model cannot roll back to an arbitrary position, so it restores the latest **checkpoint** at or before the divergence -- and checkpoints are taken only at a few positions during prompt processing (around user-message starts and just before the prompt's end). The audit found every vision model it tested to be one of these.
- **What that makes load-bearing.** On a checkpointed model, reuse depends on the next prompt matching the previous one past the last checkpoint. A template that renders a finished turn differently from how it rendered it for generation diverges just before that point, and the fallback checkpoint can precede the whole previous turn, image included. That is the failure the audit found, described under the template ladder (§4.2 above). Anything that changes near the top of the prompt re-processes everything: the system prompt, a preset, an early edit, and on some templates the thinking depth, which is written into the system message.
- **What is reported.** `llama-server` reports only the final cached count, not whether it came from the slot, the RAM cache or a checkpoint; where a restore came from is trace-level (`restored context checkpoint` and its neighbours are `SLT_TRC`). heylook's `-lv 4` prints those lines, but the cache witness does not read them; it keys on the WARN- and INFO-level cache lines below. heylook reports that count per request (`usage.cache_read_input_tokens`, `performance.cache`) and adds a `cause` when a request reused less than it could have, from the **cache witness** ([`llama_cache_witness.py`](../../../src/heylook_llm/providers/llama_cache_witness.py)), one per process:
  - It keeps a fingerprint of recent requests, one hash per wire message plus one for the render-affecting request settings (`chat_template_kwargs`). Hashes only, no text.
  - It reads the WARN- and INFO-level cache lines (printed at llama.cpp's default verbosity, so they do not depend on `-lv`) from the output pipe: a state skipped for exceeding the RAM budget, entries evicted, the budget shrinking after a failed allocation, the server going to sleep. The patterns are pinned against the build tree's own format strings.
  - A first request, or the first after a sleep, is `cold`; a request sharing no first message with any remembered one is `no_common_prefix`. Only a request that fully extends a remembered one says how much should have been reusable (that request's whole prompt); reusing well under it is `probable_template_diverged` when the slot held it, and otherwise `probable_budget_skipped` or `probable_evicted` when the log shows one since. `probable_` means inferred, not reported. Attribution is best-effort: the log is read on its own thread, so a line printed during one request can land after that request was explained and be counted against the next. The durable fix is upstream: a cache source in `timings`.

The measured behaviour on three vision models, and the full list of what forces a re-process, is the [gguf runtime audit](../../testing/gguf_runtime_audit_2026-09-23.md) §5.

---

## 5. How Settings are Configured by Model

Configuration resolves in two steps, and **the second is not a field-level merge**. Discovery derives a full config for every model under the scan folders; an explicit `[[models]]` entry then wins **wholesale** for the file it names -- `merge_discovered` skips that discovered model entirely, so the entry inherits none of discovery's derived fields. Adding one field to an entry is therefore how a vision model silently loses its projector, or a spec-decode model its drafter.

With that caveat, the shape:

```mermaid
flowchart TD
    GGUFFile["GGUF File Headers (gguf_metadata.py)"] --> AutoDetect["Auto-Discovery / Importer"]
    Sidecars["Sidecar Files (mmproj-*.gguf, mtp-*.gguf, chat_template.jinja)"] --> AutoDetect
    AutoDetect --> DefaultModelConfig["Derived Model Configuration"]
    
    DefaultModelConfig --> TomlConfig["heylook.toml Explicit [[models]] Overrides"]
    TomlConfig --> AdminAPI["Admin Reload Endpoint (POST /v1/admin/models/{id}/reload, body: load settings)"]
    AdminAPI --> RunningProcess["Spawned llama-server Process Arguments"]
```

### 5.1. Pydantic Model Schema: `GGUFModelConfig`
Defined in [`src/heylook_llm/config.py`](../../../src/heylook_llm/config.py):
- Contains explicit type constraints, default values, and effect classes.
- `extra = "forbid"` ensures invalid or mistyped configuration keys are caught at startup.

### 5.2. Automatic Discovery & Sidecar Pairing
When scanning directories (`model_importer.py`):
1. **Primary Weight File**: Identifies `.gguf` files while ignoring shards and sidecars via [`_pick_primary_gguf()`](../../../src/heylook_llm/model_importer.py).
2. **Projector Pairing (`_pick_mmproj`)**: Automatically pairs multimodal projectors, checking the model directory and parent directory (for multi-quant variant structures).
3. **Drafter Pairing (`_pick_spec`)**: a ladder, first rung wins: a drafter file (named `mtp-`, `dspark-`, `dflash-` or `eagle3-`, or any file whose header architecture is `dflash`, since LiquidAI's DSpark drafters carry no prefix; such a file is never a model of its own) beside the weights (or at the repo root for a quant-variant folder); one in an immediate subfolder such as `MTP/`; an MTP head built into the weights, found by llama.cpp's own rule (`gguf_metadata.spec_type_from_gguf`: the last block's `nextn.eh_proj.weight`, read across every split) and switched on with `spec_type = "draft-mtp"` alone; a drafter-prefixed file in a neighbouring folder whose header names the same model (`general.name`, `general.basename` or `general.base_model.0.name`, compared without case or separators). `spec_type` is pinned only where llama.cpp cannot infer it from the drafter's first split.
4. **Header Probing (`gguf_metadata.py`)**: Uses a zero-dependency binary reader to parse the initial metadata KV pairs:
   - Modalities: Checks `clip.has_vision_encoder` and `clip.has_audio_encoder`.
   - Thinking: Scans embedded `tokenizer.chat_template` for `enable_thinking`.
   - Native Context: Reads `<arch>.context_length`.

### 5.3. Admin Reload & Load Settings
The load settings (plan W1) are the config fields tagged `load_setting` (`config.load_setting_fields`; for gguf `ctx_size` and `flash_attn`). They can be changed from the Chat page's load panel and from the Models page's editor:
1. **Endpoint**: `POST /v1/admin/models/{id}/reload` with a JSON body of load settings ([`admin_api.py`](../../../src/heylook_llm/admin_api.py)). A key that is not a load setting of the model's provider is a 400 naming the ones it has.
2. **Persistence First**: each value is persisted to the model's `model.heylook.toml` via `ModelService.update_config` before reloading. `null` resets a setting to its **default**: the key is dropped, never written (`ctx_size` then means `-c 0`, `flash_attn` on).
3. **No-Op Avoidance**: the comparison is against the **stored** values, not against what the process is actually running. If every requested value matches what is stored and nothing else is stale, the warm model stays resident. The consequence is worth holding: a model running at Auto has *no* stored value, so asking for the exact size it happens to be running still counts as a change and restarts it.
4. **UI Integration**: the Chat page's [`load-panel.js`](../../../frontend/js/load-panel.js) renders one control per load setting beside the model select: [`context-select.js`](../../../frontend/js/context-select.js) for context sizes up to the model's native ceiling, and a select per other field whose first option is the default, labelled from `engine.settings.<field>.auto` ("flash attn: default (on)"; `auto` is always populated by the engine contract even when a non-default is stored so the label never degrades to a bare "default"). **Choosing a value does not reload anything** -- it reveals the Load/Reload button, and the choices are sent *with* that load when you press it.
5. **Flash attention's auto** (an explicit `flash_attn = "auto"` only): llama-server decides it at load (libllama's device probe, or forced on by a quantized V cache). The provider reads that decision off llama-server's output (`SpawnLog`, fed by the same pump as the cache witness) and reports it as the `flash_attn` setting's value, with provenance `observed`. That line is libllama INFO, which llama-server prints only at trace verbosity, so every spawn passes `-lv 4`.
