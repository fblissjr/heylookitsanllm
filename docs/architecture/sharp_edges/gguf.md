# Sharp edges: gguf and llama-server

Part of [sharp_edges/](./README.md). Rules: [gguf.md](../../rules/gguf.md).

## gguf and llama-server

### gguf chat template ladder

llama-server runs `--jinja` with reasoning pre-split by default, so the
provider's `template_info()` returns None and routes heylook's parsers to
pass-through: another engine's split output is never re-parsed.

The template is resolved as a four-rung ladder at spawn (v1.79.43, plus the
operator override in v2.0.22), and every spawn logs which rung won: an
explicit `chat_template_path` (v1.68.0, `--chat-template-file`) beats the
operator override, which beats a `chat_template.jinja` discovered beside the
.gguf, which beats the one embedded in the GGUF. Sidecar-beats-embedded is the
default because the embedded template is whatever the quantizer baked in,
while a sidecar is the file you can read, diff and edit.
`use_sidecar_chat_template = false` keeps the embedded one without deleting a
file out of a downloaded snapshot dir.

A consequence worth holding: a template can change with no `heylook.toml` change
at all. Dropping a file next to the weights is enough, which is why the spawn
log exists, and why any measurement that varies by prompt format must
establish which template each arm ran against before concluding anything
about the model.

`chat_template_source` (MLX-only, `template_info.py`) does not reach this
provider and is deliberately a different name for a different mechanism. All
of the gguf template settings are `requires_reload` because llama-server takes
the template at spawn, which is also why no per-request or per-preset form
exists. The per-request levers are the wire fields `thinking` and
`reasoning_effort`, which the provider forwards to llama-server as
`chat_template_kwargs`. That name itself was never a `/v1/messages` field:
pydantic dropped it silently, a heylook harness sent it for weeks without
ever turning thinking off, and since v2.0.86 the route refuses it (422).

Publishers differ on the same weights, and it is not cosmetic (measured live
on Qwen3.8-27B, both templates, 2026-08-17): ggml-org embeds Qwen's official
template byte-identically (8952 bytes), unsloth a patched one (9993) adding a
`developer` role and merging up to two leading system messages. Two leading
system messages render under unsloth and are a 500 under official, because a
raised jinja exception is a 500 from llama-server. Both still reject a system
message appearing mid-conversation, so "unsloth's is permissive" is false in
general: try the shape, do not assume it.

llama-server's template engine is llama.cpp's own (`common/jinja`; minja is
no longer vendored), not jinja2, and it implements a subset of Python's string
methods. A template that calls a missing one fails only on the inputs that
reach the call (2026-11-19, build b04489040): the owner's own Qwen3.8 27B
sidecar template has a block that turns a `/word` in the last user message
into a tool, and it tested the word's first letter with `.isalpha()`, which
the engine lacks. Every message with a `/word` was a 500 and every other
message rendered, so the template looked fine until a user typed a slash
command. The same template renders on MLX, where jinja2 has the method, and
the operator-override validator (`chat_template_files.py`) renders with
jinja2 too, so neither would have caught it. The fix was one line in that
file: `.lower() != .upper()` tests for a letter with methods both engines
have. To trust a template on gguf, render it through llama-server's
`/apply-template` with input that reaches each branch. Since v2.0.254 a
static scan (`chat_template_files.llama_engine_gaps`) names such calls by
line, at every spawn and on every template-editor read; it reads the syntax
tree, so the branch need not be reached. Its table of the engine's methods
is pinned to the build by a unit test.

A sidecar beside a GGUF is not necessarily the publisher's: GGUF repos embed
their template, and this one was the owner's, copied into several model
folders. The first fix took it for vendor content and wrote an operator
override, which would have silently shadowed every later edit to the owner's
file. Ask whose a sidecar is before routing a fix around it.

The same `common/jinja` engine also tracks part-level taint bits
(`COMMON_CHAT_MARK_INPUT`, `COMMON_CHAT_MARK_MEDIA`), and one-to-many string
operations such as `.split()` bitwise-AND the marks of every input part
(`common/jinja/README.md`). On `DeepSeek-V4-Flash-Vision-Exp` (2026-12-18),
Unsloth's `chat_template.heylook.jinja` called `c.split('<__media_')` inside
`dsv4_media(c)` to wrap markers in blank lines; mixing unmarked/input text with
a marked `<__media_...__>` token wiped `COMMON_CHAT_MARK_MEDIA` (and also
corrupted `<__media__>` into `<__media__>__>`), so `llama-server` rejected
every image request with HTTP 400 (`number of media markers in the prompt (0)
does not match number of media files (1)`). String content carrying llama.cpp
media markers must pass through untouched (`{{- c -}}`). The same investigation
also exposed that `chat_template_files._MEDIA_BRANCH` only matched `== 'image'`
and missed `in ['image', 'image_url']`, causing `resolve_chat_template()` to
refuse the fixed `chat_template.heylook.jinja` as media-blind and silently fall
back to the broken embedded template until `_MEDIA_BRANCH` was widened.

### gguf context allocation

(v1.79.61) `ctx_size` absent means llama-server's `-c 0`, i.e. the model's
training context, then `--fit` shrinking unset args to device memory.
DeepSeek-V4-Flash got a 1,048,576-token slot that way. The engine contract
carries `engine.context.length` (GGUF header, the ceiling) and
`engine.context.running` (`/props` at ready, what the process got), and `POST /v1/admin/models/{id}/reload?ctx_size=N`
persists through the one config writer and then loads (0 = Auto = drop the
key; unchanged + resident = plain load, no restart). This is gguf-only: MLX
has no fixed context allocation.

### gguf micro-batch and memory

Always send `max_tokens`: llama-server's default is unlimited. `-np 1` is our
choice.

Micro-batch is automatic (v2.0.13, `n_ubatch` None): the provider sizes the
model the way the fit panel does (`ram_fit`, weights + sidecars vs the live
Metal working set) and spawns `-ub 2048` only when the headroom clears
`ram_fit.THIN_HEADROOM_GB`, else inherits llama-server's 512, logging which.
2048 is a measured prefill win on dense and MoE at no generation cost, but it
is several GiB more compute buffer on DeepSeek V4, and the Vision Q4 at thin
headroom loaded at 2048 (with `--fit` quietly trimming its context) and then
died in its first decode with a Metal OOM that llama's pre-flight (which skips
the drafter) never saw. A stored value wins both ways. Raising
`iogpu.wired_limit_mb` (`scripts/gpu_wired_limit.sh`, root-only, the one lever
that enlarges the working set) flips the big models to 2048 by itself.

A llama-server error mid-stream is a `data: {"error":...}` frame after a 200.
The adapter raises on it (v2.0.13); before that it was skipped for lacking
`choices` and the run ended as a clean zero-token `end_turn`. "Compute error."
on Metal is almost always the working set running out, so the raised message
carries the model's headroom and the sysctl.

The KV cache is f16 by default and stays so; `cache_type_k/v` exist for
headroom emergencies, not as a default.

### gguf non-causal images

Some projectors' image tokens are decoded with non-causal attention
(`mtmd_decode_use_non_causal` in llama.cpp's `tools/mtmd/mtmd.cpp`), and
`llama_context::decode` asserts that a non-causal batch fits one micro-batch.
The image is split by `n_batch`, not `n_ubatch`, so an image with more tokens
than the micro-batch aborts the process (found in the 2026-09-23 audit, §7).
The provider reads `clip.projector_type` from the mmproj at spawn and, for a
listed projector whose default per-image maximum exceeds the effective
micro-batch, passes `--image-max-tokens` equal to it (v2.0.70). It only ever
lowers: llama.cpp takes a custom maximum above its default as given, so the
flag is not passed when the default already fits.

The set and the maxima are a hand-copied table
(`LlamaServerProvider.NON_CAUSAL_IMAGE_PROJECTORS`), against the repo's derive
rule, because they live in C++ with no API. Owner call 2026-09-23: a table plus
a test, not a build-time parser in `build_llama.py`, because a parser that
fails loudly on an upstream reshape could block updating llama-server for a
guard no served model needs, and a non-fatal one ends up where the table does
with more code. `test_non_causal_table_matches_the_build` reads the source of
the build the provider spawns, located through its manifest (never
`coderef/llama.cpp`, which can sit at a different commit), and skips with the
reason when there is no build or the tree has moved off the built commit.

Capping every vision model instead was rejected: qwen3vl allows several times
the micro-batch, so it would cut Qwen image resolution for a crash Qwen cannot
have. gemma4v is listed whole although its E2B/E4B text widths decode
causally; that caps those two only at a small micro-batch. gemma3 is a fixed
token count the flag cannot lower, so it gets a spawn warning, not a cap.

### gguf Metal residency keep-alive

ggml-metal keeps the weights' residency sets requested for
`GGML_METAL_RESIDENCY_KEEP_ALIVE_S` after the last GPU work (default 180 s),
then lets the pages go cold. This is llama.cpp's heartbeat, not heylook's
idle unload. On the 145 GB DeepSeek-V4-Vision the first request after a gap
past it paid a first-token delay many times the warm one; raised, the delay
was gone (audit 2026-09-23, §8). Since v2.0.70 the provider sets it at spawn
(`METAL_RESIDENCY_KEEP_ALIVE_S`), and an inherited value wins with a warning.

The plan asked for a value derived from heylook's idle-unload threshold. That
goes stale: the env is fixed at spawn, while `idle_unload_seconds` applies
live and pinning changes the answer. heylook's unload ends the process, so
"resident for the life of the process" is exactly "as long as heylook keeps
the model loaded", and cannot go stale. ggml-metal has no forever value: it
counts the keep-alive down in 5 ms ticks in an `atomic_int`, so a value past
the int range wraps negative and turns residency off, and 0 or below means
its default. The constant (`METAL_RESIDENCY_KEEP_ALIVE_S`, reasoned) sits far
inside the wrap.

The cost, measured on DeepSeek before shipping (owner condition): the thread
wakes on every tick (`time_per_loop_ms` in ggml-metal-device.m) in both cases,
and only the `requestResidency` calls continue past llama.cpp's default
keep-alive. The long keep-alive raised idle CPU, and the rise was judged
negligible. Data and conditions: `internal/claude/perf/gguf_runtime_2026-09-23.json`,
`idle_cpu`. If it ever matters, a bounded value of a few hours keeps most of
the benefit.

### gguf speculative decoding

**2026-09-24, owner decision: spec decode is on by default whenever a model
ships a drafter** (a drafter file or an MTP head built into the GGUF). This
replaces the per-model opt-in policy below, which is kept as history. The
case was the owner's examples: DeepSeek V4 Flash Vision Q8 and Qwen3.8-27B
both ship spec decode and neither ran it. Reading their files showed why, and
each reason is a gap in discovery, not a choice. Qwen3.8-27B's head is built
in (`blk.64.nextn.*` in both local GGUFs) and discovery only looks for
drafter files. The DeepSeek Vision Q8 folder has no drafter of its own, while
a drafter for the same model (`dspark-…-MXFP4.gguf`, arch `dflash`, the same
`general.name`) sits in the ggml-org quant's neighbouring folder, where
discovery never looks. And every such model had an explicit `heylook.toml`
entry, which receives no derived fields. The evidence against defaulting on
was thin all along: the paragraph on 2026-08-10 below found a wash, not a
loss. Header-based detection is planned with the registry sidecars. Neither
the built-in-head launch nor the cross-quant drafter had been run when this
was written.

A drafter is known by its header, not only its name (2026-09-27, v2.0.180).
LiquidAI ships its DSpark drafter as `LFM2.5-VL-3B-DSpark-F16.gguf`, with no
family prefix, alone in its own repo. Discovery keyed drafters on the prefix
alone, so the file imported as a chat model and every load failed
(llama-server: "dflash requires ctx_other to be set"). A `dflash`
architecture has no embeddings or LM head of its own; it borrows the
target's, so it is never servable alone and pairs only with a target of the
same hidden size and tokenizer (for this file, LFM2.5-VL-3B, per its model
card). `ModelImporter._is_drafter` now takes the header's word, so a
target downloaded beside it or into a neighbouring folder pairs it by name.

Before 2026-09-24: spec decode (`spec_type = "draft-mtp"`) was per-model
opt-in and was to stay off unless you had checked it was a win on your model
at your context.

`spec_type` is not the switch, and an unset `spec_type` does not mean spec
decode is off (found 2026-09-19; the importer's comment asserted the opposite
for a year). `draft_model_path` is the switch: the provider emits `-md` on
that field alone, and llama.cpp infers the type from the drafter's own header
whenever `--spec-type` is absent (`common_speculative_types_from_gguf`: arch
`dflash` = draft-dflash, which runs both DFlash and DSpark heads using the
loaded drafter's head to pick the driver, and a trailing
`blk.N.nextn.eh_proj.weight` = draft-mtp). `spec_type` only pins the type, and
is strictly required only for a sharded drafter, where the header read sees
the first split alone. Sharding of the target is irrelevant, which is why
DeepSeek-V4-Flash (5-shard target, single-file dspark sidecar) infers fine.

The trap is discovery: it pairs `draft_model_path` automatically and leaves
`spec_type` unset on purpose, so a model with an `mtp-`/`dspark-`/`dflash-`/
`eagle3-` sidecar beside its weights runs spec decode at llama.cpp's own
`spec_draft_*` defaults with no `heylook.toml` entry anywhere and nothing on this
side announcing it. Which models those are is derived, not listed: walk
`merge_discovered(data, discover(data))` for a config carrying
`draft_model_path`. An embedded MTP head (Qwen3.6) pairs no sidecar, so it
gets no `-md` and no spec decode at all; the packaging difference decides it.
"Default off" describes what we write, never what a paired drafter does; to
actually keep it off, the drafter must not be paired.

**No performance numbers in tracked docs.** 2026-08-10 produced a string of
figures that were each confidently wrong in turn, and the ones that survived
were spot observations, not performance testing: nothing controlled for quant
version, which llama.cpp produced the quant, build flags, thermal state,
memory pressure, or a second machine. What was left after a day of chasing
it: on the one case examined most carefully (a gemma-4 MTP model, vendor
sampling, realistic context, matched warm cache, long generation), spec on/off
is a wash, indistinguishable from noise. Every larger effect seen that day
dissolved when one more variable was controlled: a big tuning win was a
greedy artifact, a clear cost was a short-generation artifact, a dramatic
context effect was a cache-ordering mistake, and a "broken drafter" was
refuted by the drafter's own output. Default off for a new model was because it
was unproven here, not because it was known harmful (superseded 2026-09-24,
above).

Carve-out (moot since 2026-09-24, when on became the default for every model
that ships a drafter): the owner had decided the DeepSeek V4 Flash entry
keeps spec decode on, on community evidence and their own judgement rather
than anything measured here. "Default off" means do not enable it elsewhere
without checking; it does not mean disable what is already running. Nothing
above transfers to that entry anyway: it is a different spec type on a
bandwidth-bound MoE, which is the regime most likely to win and the opposite
of the cheap dense target these observations came from. Local detail,
conditions and the history: `internal/research/`.

Checking it yourself (a day of wrong answers produced these, and they are the
durable part):

- Never at temp 0. Greedy acceptance is exact argmax matching while temp > 0
  is rejection sampling, a different regime, not a quieter one. Temp 0 is fine
  for reproducibility, never for a throughput claim; the probe warns.
- Match prompt length, generation length, seed, sampling, which binary, and
  prompt-cache state across arms. An unmatched cache produced a large phantom
  that survived repeats and looked exactly like a finding.
- Tune `spec_draft_n_max` and `spec_draft_p_min` together; they interact and a
  1D sweep finds a different, wrong optimum.
- Short prompts and short generations mislead about ranking, not just
  magnitude.
- Matching every control you thought of does not make a result sound; it only
  rules out the confounds you imagined. The runs that produced the
  since-dissolved cost matched prompt, cache, seed and sampling, and were
  still measuring the wrong thing because nobody had varied generation length.

Drafter packaging (read the GGUF, do not trust vendor docs; unsloth.ai
currently states the opposite): gemma-4 12B ships a sidecar
`mtp-gemma-4-12B-it.gguf` with zero nextn tensors in the main file;
Qwen3.6-27B has `blk.64.nextn.*` embedded and no sidecar. gemma drafters are
sidecar `mtp-*.gguf`, auto-paired by the importer into `draft_model_path`;
llama's own `-hf` sibling discovery does not work for local files.

A LoRA further erodes whatever win exists: `common_set_adapter_lora` has one
call site in tools/server and applies to `ctx_tgt` only, so the drafter
proposes the base distribution while the target generates the adapted one.
That is structural, no adapter escapes it, magnitude unknown and n=1.
`--spec-type` is a spawn flag while `lora` is per-request, so one process
cannot suit both kinds of traffic, but that tradeoff only matters if spec
decode is a win at all, which is not in evidence.

### gguf raw output view (not built)

Owner decision 2026-09-25: no per-message "Raw" view (every token the model
emitted, specials included), because gguf cannot match MLX without moving
generation off the chat endpoint, and the owner's rule was parity or neither.

- MLX could show every generated token's piece with specials (the vendored
  detokenizer maps ids through `convert_ids_to_tokens`). The stop token is
  never detokenized and no `GenerationChunk` field carries it.
- On `/v1/chat/completions`, llama-server renders a token as text only if it
  is in the template's `preserved_tokens` (so `<think>` shows, EOS and role
  tokens do not), and its per-family parsers consume structure even with
  `reasoning_format: "none"`. `--special` is process-global. `verbose` and
  `return_tokens` are empty of text and ids when streaming, and streamed
  logprobs skip exactly the frames that carry no text diff: the specials.
- Only streaming `/completion` gives parity: every partial carries its token
  id, and a request-body `preserved_tokens` puts every control token in the
  text. Moving there makes heylook's parser the one reasoning splitter on
  gguf and drops what the chat layer supplies: reasoning before a
  `json_schema` grammar, `additional_stops`, `message_delimiters` (KV
  checkpoint placement), and the chat multimodal path.

Revisit only as a "one parser on both engines" decision, not as a side effect
of a toggle. Citations into llama.cpp at the build commit, and what was not
verified, are in the local `internal/claude/raw_view/`.

### llama-server binary and build

The llama-server binary is the canonical local build (a fixed dir under the
user's home, written only by `scripts/build_llama.py`): one build, one source,
owner rule 2026-08-13; update = re-run the build script. `server_binary` /
`$HEYLOOK_LLAMA_SERVER` remain as escape hatches for experiments but warn at
every spawn, naming the canonical build they shadow. The silent-rot mode (an
exported var pointing at a stale working-tree binary while a fresh canonical
build sat unused) shadowed exactly that on 2026-08-13 and is retired: the
owner's shell export is gone, and any re-introduction announces itself. Only
if no binary exists anywhere does load fail loudly.

`heylookllm import` (with its merge-preserving writer and `--fresh`, and the
admin `/scan` + `/import` routes behind the models page's one-off scan) was
retired in v2.0.72 (owner, 2026-09-23). Every model lives in a `[scan].folders`
watch folder and is served with no entry, so writing entries had no remaining
use, and each written entry froze the derived config. The scanner it shared
stays: discovery calls it. Its writer-schema guard was not re-homed, because
the one writer left, `update_config`, validates the whole entry through
`ModelConfig` before it writes.

`scripts/build_llama.py` is the only thing that clones or builds llama.cpp;
`uv sync` cannot, since it is C++, not a uv package. It builds the newest
`b<N>` release tag by default (llama.cpp's releases are those tags; `--rev`
for anything else) and never touches pyproject/uv.lock. It builds three
targets, the other two being instruments the server never calls, from the
same commit as the binary they explain: `llama-bench` and, from v2.0.19,
`llama-fit-params`. The latter is llama.cpp's own memory projector, which
prints each device's model/context/compute split from metadata, loading no
weights. It is not a llama-server flag (upstream gates `--fit-print` to that
tool's own example), which is why it looks absent from `--help`; output is one
machine-readable line per device, and it refuses `--mmproj`, so a projector is
costed separately.

Why it exists here: `ram_fit` sizes a gguf model by file bytes and reads no
placement field at all (not `n_cpu_moe`/`cpu_moe`/`override_tensor`, not even
`n_gpu_layers`), so its Metal-working-set line assumes every byte lands on the
GPU. That holds for most models and is false for an architecture that keeps
large tables host-side (measured on qwen4exp/Qwen3.8-Flash-Next: about a third
of the file stays on the host as per-layer embedding tables, and fit-params
reproduced a full load's numbers exactly). The blast radius is bounded and
worth knowing before chasing it: the reclaimable-RAM line is unaffected (host
bytes are still RAM), and over-working-set is a `warn` for gguf, never a
`fail`, so nothing is wrongly refused. What you get is an overstated GPU need,
a false thin-headroom warning, and `_auto_ubatch` picking the narrow
micro-batch when the wide one would have been safe.

Owner decision 2026-09-08: the tool ships, and `ram_fit` is not rewired to
it. Priced and declined: one model of twelve is affected, the workaround is
one `n_ubatch` line, and adopting it would restate `THIN_HEADROOM_GB` in units
its two calibrating spawns were never measured in. Revisit if expert offload
starts being used (then the panel is wrong by construction, not by
architecture) or the false warning grates; conditions in `internal/research/`.

llama.cpp is not vendored and not a submodule: the clone and build tree live
outside the repo (a fixed dir under the user's home; `dir` /
`$HEYLOOK_LLAMA_CPP_DIR` relocate), so upstream source can never be committed
or packaged and there is nothing to `submodule init`. Build flags and their
rationale (why no LTO, no OpenMP, and why `GGML_METAL_NDEBUG` stays off) are
in `scripts/README.md`.

### gguf flash attention default

Flash attention is ON by default for gguf (owner call, 2026-10-24), reversing
the temporary 2026-09-26 `off` default after a clean `scripts/perf_ab.py` A/B
on `unsloth_Qwen3.8-27B-UD-Q8_K_XL` (`internal/claude/perf/ab_unsloth_Qwen3.8-27B-UD-Q8_K_XL_20261024-184514.json`)
confirmed faster model load and faster vision TTFT with `-fa on` and no
regression on text generation. `-fa` is always passed; `effective_flash_attn`
is the one decision, called by the spawn and the engine report, and
`flash_attn_setting` always populates `setting.auto = "on"` so the frontend
load panel renders `"flash attn: default (on)"` even when a model stores
`"off"` or `"auto"`. `auto` remains an explicit value (llama-server's device
probe), and `null` on `/reload` resets to the default.

### gguf prompt cache and checkpoint defaults

llama-server's built-in prompt-cache defaults (`cache_ram_mib = 8192`,
`checkpoint_min_step = 8192`, `n_cache_reuse = 0` in `common/common.h`) are
tuned for smaller machines and cause three silent misses on large unified
memory:

1. **Host-RAM prompt cache (`-cram`, `cache_ram_mb`).** `server_prompt_cache::alloc`
   sums `state_size_tgt + state_size_dft + checkpoints_size` and skips saving
   the entire slot state if it exceeds `limit_size` (8 GiB default). On large
   hybrid/recurrent or vision models with 32 checkpoints, a single conversation
   state can exceed 8 GiB and be silently discarded. When `cache_ram_mb` is
   unset, `_auto_cache_ram_mb` sizes `-cram` at spawn from live working-set
   headroom (`int(headroom_gb // 2) * 1024` clamped to `[8192, 32768]` MiB when
   headroom clears `ram_fit.THIN_HEADROOM_GB`, else llama-server's 8192 MiB),
   keeping `_build_args` pure when `auto_cache_ram_mb=None` and reporting the
   chosen budget in `describe_observed()`.
2. **Recurrent/SWA checkpoint spacing (`--checkpoint-min-step`, `checkpoint_min_step`).**
   In `server-context.cpp`, `checkpoint_min_step = 8192` both blocks creating a
   checkpoint at a user-turn boundary within 8,192 tokens of the previous
   checkpoint and erases earlier checkpoints within 8,192 tokens when the
   32-checkpoint ring fills. Editing or regenerating an earlier turn in a
   normal chat conversation (< 8K tokens per turn) therefore fell back to the
   beginning of the conversation. `checkpoint_min_step_decision` auto-sets
   `--checkpoint-min-step 256` on `hybrid_recurrent` and `sliding_window`
   models when `checkpoint_min_step` is unset.
3. **KV cache shifting (`--cache-reuse`, `cache_reuse`).** In `server-context.cpp`,
   KV shifting reuses matching suffix chunks after a mid-prompt edit, but is
   only supported when `llama_memory_can_shift` is true (`full_attention`) and
   no projector (`mmproj_path`) is loaded; passing `--cache-reuse > 0` on
   `hybrid_recurrent` or `sliding_window` models logs a warning on every slot
   launch. `cache_reuse_decision` therefore auto-enables `--cache-reuse 256`
   only on text-only `full_attention` models and marks `cache_reuse` as
   `not_applicable` whenever `mmproj_path` is set or the header's `memory_kind`
   is `hybrid_recurrent` or `sliding_window`.

Two things found on the way, both easy to get wrong again:

- `scripts/perf_ab.py` timed gguf wrong from the start. It began the
  first-token clock at the first chunk carrying `generation_tokens`, which
  the gguf provider reports only on its final usage chunk, so every gguf
  TTFT was the whole wall time and decode rate was null. It now times from
  the first chunk carrying output. Any gguf record from before 2026-09-26 has
  the broken timing; the 2026-09-23 audit used its own harness and is not
  affected.
- There is no build-time flash attention switch on Metal. llama.cpp's FA
  options (`GGML_CUDA_FA*`) are CUDA-only; a Metal build always carries the
  `fa_*.metal` kernels, embedded by `GGML_METAL_EMBED_LIBRARY` and compiled
  at load, and the `flash-attn` Python package is CUDA-only. `-fa` is the
  whole lever; a newer upstream Metal kernel is the only other one
  (`git log <built>..origin/master -- ggml/src/ggml-metal` in the build
  checkout says whether one exists).
