# Sharp edges: the why behind the agent rules

This file holds the rationale and incident history behind the rules in the root
[AGENTS.md](../../AGENTS.md) and the per-area rule files it indexes in
`.claude/rules/`. Those state each rule in a sentence or two and link here;
this file says why the rule exists, which release introduced it, and what broke before it did. It is dated history, not a living status
document: facts here were true on the date or version they name, and the code
is the authority when they disagree. Current status and plans live in
[docs/project/](../project/); how the system works end to end is the
[wiki](../wiki/README.md). When you add a rule to one of them that has a story
behind it, put the story here under the matching subsystem heading and link
to it, so the headings stay stable as anchors.

## Contents

- gguf and llama-server: [template ladder](#gguf-chat-template-ladder),
  [context](#gguf-context-allocation), [micro-batch and memory](#gguf-micro-batch-and-memory),
  [non-causal images](#gguf-non-causal-images),
  [Metal residency](#gguf-metal-residency-keep-alive),
  [one engine contract](#one-engine-contract), [speculative decoding](#gguf-speculative-decoding), [raw output](#gguf-raw-output-view-not-built), [binary and build](#llama-server-binary-and-build), [flash attention default](#gguf-flash-attention-default)
- Thinking and sampling: [on the wire](#thinking-on-the-wire),
  [default and sampler report](#thinking-default-and-the-sampler-report),
  [depth](#thinking-depth), [vendor layer](#vendor-sampling-layer),
  [sampler registry removal](#named-sampler-registry-removal)
- Model registry and config: [discovery](#model-discovery),
  [explicit entries](#explicit-entries-get-no-derived-fields),
  [effect classes](#config-effect-classes), [toml comments](#toml-comments)
- API and store: [routers](#app-assembly-and-routers), [one wire](#one-inference-wire),
  [client URLs](#client-urls-are-dialed-at-the-address-that-was-checked-v20391),
  [login throttle](#login-throttle-behind-a-same-host-proxy-v20391),
  [Messages conformance](#messages-wire-conformance), [cancellation](#cancellation),
  [SQLite WAL store](#sqlite-wal-store-formerly-duckdb), [observability](#observability)
- Frontend: [static serving](#static-serving-no-fallback-no-catch-all),
  [generation lifecycle](#generation-lifecycle-and-stream-identity),
  [mirror and resume](#store-mirror-and-resume), [attachments](#attachments-and-paste),
  [URL schemes](#markdown-url-schemes), [streaming render](#incremental-streaming-render),
  [scroll anchoring](#scroll-anchoring), [consumed keys](#a-key-a-handler-consumes-is-prevented),
  [route arity](#api-routes-no-default-parameters-in-a-path-builder),
  [a send's home](#a-send-belongs-to-the-conversation-it-was-sent-from),
  [model switch and lost runs](#a-model-switch-leaves-the-reply-alone-and-a-lost-run-is-watched),
  [presets](#presets-and-the-system-prompt),
  [model switching](#model-switching-and-the-config-editor),
  [superseded mounts](#a-superseded-mount-ends-only-itself-v20391)
- MLX engine: [media placement](#media-placement), [vision prefill](#vision-prefill),
  [penalty scope](#penalty-scope), [preview and media](#prompt-preview-and-media),
  [loader routing](#loader-routing), [prompt cache](#prompt-cache),
  [logits shape](#logits-processor-shape), [tokenizers](#tokenizers-and-stop-tokens),
  [reasoning parsers](#reasoning-parsers),
  [template ladders](#template-ladders), [latency checks](#streaming-latency-checks),
  [MTP rejection sampling and rotating cache](#mtp-rejection-sampling-and-rotating-cache),
  [dense prefill](#dense-prefill-for-quantized-projections-v20536),
  [D=512 verify SDPA](#d512-verify-width-sdpa-cliff-v20542),
  [Qwen4 verify](#qwen4-hyper-connection-verify),
  [MLX activation & CoT steering hooks (retired)](#mlx-activation--cot-steering-hooks-retired),
  [counted gated work](#gated-work-outside-generate-is-counted-too-v20391)
- Repo conventions: [hand-copied lists](#hand-copied-constant-lists),
  [enforced rules](#enforced-rules-and-the-claude-allowlist), [docs layout](#docs-layout),
  [engine pins](#engine-pins-and-dependencies)
- Tests: [no fail-first rule](#no-make-it-fail-first-rule),
  [live smoke](#live-smoke-and-the-ram-pre-flight), [browser E2E](#browser-e2e),
  [assertions on strings](#assertions-aimed-at-strings-the-code-never-emits),
  [tolerances and reachable branches](#a-tolerance-sized-to-the-signal-a-case-that-reaches-the-branch-v20391),
  [MLX mocks](#mlx-mocks-and-teardown-crashes),
  [git archive](#git-archive-is-not-isolation)

## Providers

### Provider contract

`mlx_embedding` and the `/v1/embeddings` + `/v1/hidden_states` routes were
removed in v2.0.40-41 (owner call: nothing used them). The gguf provider is
pure stdlib with no MLX import: one llama-server subprocess per loaded model,
so "loaded" means "running process" and LRU/idle-unload is spawn/SIGTERM.
Provider output is the owned, slotted `GenerationChunk` (`providers/base.py`);
new telemetry is a field there absorbed in `perf_collector.ChunkTelemetry`
rather than an attribute patch, because attribute patches were how per-chunk
scraping used to drift from what the collector read.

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

A consequence worth holding: a template can change with no models.toml change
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

### One engine contract

(v2.0.73, plan W13.) Engine facts used to be answered with per-engine
branches in `capabilities.py`, the admin routes and the frontend, and that is
where drift bugs came from: the gguf vendor sampling layer landed in the
provider while the capability report still said MLX-only. Now every engine
answers the same questions through `providers/contract.py`: a static half per
engine (`mlx_describe`, `gguf_describe`; functions over the config, so it
answers for unloaded models) and an observed half (`describe_observed()` on
the provider, read back from fields `load_model` recorded, never a call into
the process). `/v1/models` and the admin row carry one `engine` object, and
the frontend reads it through `js/engine.js`.

Every decision the static half reports is made by the SAME function the spawn
or the request path uses: `resolve_chat_template`, `binary_choice`,
`image_token_cap_decision`, `keep_alive_choice`, and the prompt-cache gates
(`cache_defaults.static_reuse_gate`, then `prompt_cache.reuse_verdict`). A
second derivation for the report is the drift this exists to end.

"Configured" is not "the entry has this key". Admin edits materialize an
entry with the whole derived config, so most models.toml entries are frozen
copies. A stored value counts as configured only when it differs from what
discovery derives for the same file (the router records both at merge time:
`written_ids`, `derived_configs`), else the schema default. An equal stored
value reads as derived, "stored ... same as derived", which is exactly what
the registry-sidecars prune removes. Checked on the live models.toml when
built: only the real overrides lit up.

The static half is cached by a stat-only stamp over every file that can
change the answer (template ladder files including the override and sidecar,
the mmproj, the drafter, the build manifest), the relevant environment, the
installed mlx-lm/mlx-vlm commits (from their install records, not uv.lock)
and a digest of the resolved config. The app lifespan warms it (and the
template probes) in a background thread after each config load
(`ModelRouter.warm_model_facts`), so the first listing after a start or
reload does not pay the cold parse. Only the lifespan turns this on: unit
tests build routers over a mocked MLX tree, where a background thread is the
teardown-crash class.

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
discovery never looks. And every such model had an explicit models.toml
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
`spec_draft_*` defaults with no models.toml entry anywhere and nothing on this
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

## Thinking and sampling

### Thinking on the wire

(v1.79.62) `ChatMessage.thinking` reaches llama-server as `reasoning_content`
(`_wire_message`). The unrenamed key was silently ignored, so every replayed
assistant turn rendered an empty think block.

llama.cpp's continuation is its own: a trailing assistant message with
`reasoning_content` and empty content resumes inside the open block
(`COMMON_CHAT_CONTINUATION_REASONING`); with content it closes the block and
continues the content. The prefill echo is on both channels, and reasoning
comes back minus its leading whitespace (measured on b10814), so
`_continuation_echo_chars` returns a pair and the reasoning strip is sized
lstripped (it can only under-strip).

The echo is not the thought alone at the other end either (v2.0.131). With
content prefilled, the thought is closed in the prompt, and llama-server's
split keeps the template's framing newline before `</think>`: Qwen3.8's echo
is the thought plus `"\n"`. That newline survived the strip as "new"
thinking, so every Save & Continue with an edited thought and a partial reply
stored the thought with a trailing newline. The gguf-arm E2E check caught it
(the MLX arm never had the echo). `_stream_chunks` now drops whitespace-only
reasoning right after the echo when both channels were prefilled; an open
thought keeps it, because a resumed thought can begin with a newline. The
trace, hop by hop, is in `internal/claude/gguf_continue/`.

MLX resumes a thought by rendering a fresh generation prompt with thinking on
and appending the trace after the family's opener (`_append_thinking_resume`:
`<think>\n`, `<|channel>thought\n`, `<|channel|>analysis<|message|>`); all
three routing parsers take `resumes_thinking` / `initial_thinking` (v1.79.63).

History thinking on MLX goes to the template the way that template takes it
(`vlm_inputs.thinking_for_template`, keyed on
`ModelTemplateInfo.reads_reasoning_content`): `reasoning_content` where the
template reads it (gemma-4's does, and renders it only for tool-call turns
while stripping channel markers from content; Qwen3.8's keeps every turn's by
default via `preserve_thinking`), reconstructed `<think>` tags for a marker
template that does not, and nothing for a family with neither. Baking
`<think>` text into a gemma prompt was the v1.79.62 regression.

Preview is `provider.render_prompt()` (gguf `/apply-template`, MLX the same
`build_prompt` generation uses) behind `POST /v1/conversations/{id}/prompt`,
which renders resident models only: a preview must never load one.

A content continuation on MLX used `continue_final_message` alone, which
re-renders the partial reply as a HISTORY turn. gemma-4 with thinking off
opens and closes an empty thought channel in its generation prompt that its
history render omits, so Continue asked the model to extend a turn shaped
unlike the one it wrote, and the continuation degraded into repetition. A
fixed-seed A/B in mlx-vlm alone settled the cause (record in
`internal/claude/w2/`). Since v2.0.85 `vlm_inputs.continue_from_generation_prompt`
continues from the generation prompt plus the reply's text whenever that
prompt extends what the continuation render put before the text, on the text
and vision paths alike; the Qwen families' history render already matches
and is unchanged. The same question on gguf (llama-server's own prefill
render) is open, filed in `TODO.md`.

### Thinking default and the sampler report

(v1.79.62) The cascade resolves request > models.toml `enable_thinking` > the
thinking capability, passed in as `thinking_capable=` by every caller
(providers pass `self.thinking_capable`, admin passes `"thinking" in caps`).
From v1.50.0 unset meant off everywhere, a choice made when the UI could only
send true-or-absent. `MLXModelConfig.enable_thinking` is Optional (None =
follow capability).

`samplers.thinking_default()` is the admin row's `thinking_default` and must
stay the cascade's own answer, never a re-derivation.
`samplers.sampler_defaults()` (v2.0.21) is its sibling under the same rule and
reports every key on the admin row and `/v1/models`, which v3 prints as the
placeholder in a blank sampler field so "auto" stops hiding the number in
force.

It has been one flat bag since v2.0.33, and its `enable_thinking` equals
`thinking_default` by construction: one cascade call feeds both, so a second
code path cannot drift from it. It used to be `{"off": ..., "on": ...}`, and
that nesting was earned while the anti-loop overlay moved `presence_penalty`
off the thinking switch: the panel's thinking control is live, so reporting
one state while the user had selected the other put a wrong number on screen.
v2.0.32 removed the overlay, the halves became identical in every key but
`enable_thinking`, and `settings.js`'s `thinkingOn()` resolver (cap gate and
all) was picking between two identical objects. Both went in v2.0.33, which
also retired one of the two copies of the thinking resolver (`chat.js
effectiveThinking` is the survivor).

The report takes each engine's vendor layer exactly where that engine's
provider takes it. Since v2.0.74 each engine's describer says where
(`mlx_describe.vendor_sampling`: generation_config.json via
`load_vendor_sampling`; `gguf_describe.vendor_sampling`: the header's
`general.sampling.*`), and `capabilities._vendor_sampling_pairs` stays the one
cached entry point that dispatches to them, per row. temperature/top_p/top_k are the vendor
keys, so an engine present in its provider and absent there reports the
global floor while generation uses the vendor values; gemma and Qwen3.6 must
each report their own header top-k, not the floor's. That drifted within one
commit (gguf gained its layer in v2.0.22, the gate still said mlx), which is
why the pairing now has a test rather than a comment
(`test_vendor_layer_reaches_the_report_on_every_engine`). Header floats are
rounded at the reader: float32 widening gives a publisher's short decimal a
long expansion tail, harmless to the sampler and not harmless as the
placeholder of a `step=0.01` field.

The panel marks an overridden key (accent label + border) and shows a
per-field reset, where "overridden" is `key in samplerParams(caps)` and not
`cache[key] != null`. Those disagree, because `samplerParams` drops every
capability-gated key (and, until v2.0.145, a `top_k`/`presence_penalty` of
0), so the naive test made the panel claim a value the model never receives.
That zero drop predated `KNOBS_OFF`: once 0 meant an explicit off that beats
a GGUF header's top_k, dropping it sent the notebook to the model's default
while chat's stored params sent the 0. The reset hides by
visibility, keeping its box so a row cannot jog sideways as you edit it.

The `hidden` attribute is the trap that class of control used to fall into:
an author `display` beats the UA's `[hidden]{display:none}`, which un-hid
every reset button and kept `.chat__ctx` on screen for models its own code
believed it hid. A DOM check reading `el.hidden` sees neither; a screenshot
sees both. `app.css` now carries one global `[hidden]{display:none!important}`
so the next `display` cannot re-open it.

### Thinking depth

`reasoning_effort` (v1.71.0) is a chat-template variable, not a sampler knob:
it rides `chat_template_kwargs` beside `enable_thinking` (gguf) /
apply_chat_template kwargs (MLX). It is sent whenever set, never gated on
`enable_thinking`: gpt-oss/harmony reads it unconditionally and has no
`enable_thinking` at all, so a gate made it unreachable for the one family the
docs name as taking low|medium|high. Its capability is separate from
`thinking` for the same reason (Qwen3.5 reads one, gpt-oss the other): MLX
probes the template file precisely, gguf rides `supports_thinking` because the
template is inside GGUF metadata.

The accepted set is per model (Qwen3.8: xhigh|medium|low, and it raises
otherwise; harmony: low|medium|high). Until v2.0.95 a wrong-for-this-model
value reached the template, where llama-server turned the raised jinja
exception into a 500; since then `thinking_controls.check_depth` refuses a
value the in-force template does not offer with a 400 naming its values,
before any engine sees it. Absent = send nothing, leaving the template
default (xhigh on Qwen3.8, which is why the field exists).

In MLX it must not ride `base_kwargs`: the TypeError retry re-passes those
verbatim and strips only the explicitly-named kwargs, so a narrow
TokenizerWrapper has to be able to lose it the same way it loses
`enable_thinking`.

Naming a level (v2.0.143). Detection groups every word that renders the same
prompt, and one word must name the group. Picking the first quoted occurrence
anywhere in the body named a level `false` on a Qwen3.8 override, because
`enable_thinking != 'false'` sits above the effort block; and an `ignored`
template's own default (`medium`, which an unknown word also falls to) was
dropped as noise, so the one level the template assigns itself was missing.
The word the template normalizes to (`set effort = 'low'`) now names its
group, positions count from the variable's first mention, and the
unknown-word group survives only when the template names it that way.
Which template the levels come from is the engine's own ladder, reported as
`engine.thinking.template`: a jinja beside a GGUF decides over the embedded
one, never a merge of the two.

A stored depth with thinking off (v2.0.391). v2.0.316 dropped an inherited
`reasoning_effort` whenever thinking resolved off on a model with a switch,
so a stored default could not break a thinking-off call on Qwen4, whose
template raises on depth with `enable_thinking=false`. `check_depth` already
reports that conflict from the rendered template (`off_rejects_depth`), so
the special case also dropped values templates without that rule accept.
The cascade now asks `check_depth` alone; a stored value held back only
because thinking is off is dropped at debug level, and one the template does
not offer at all still warns.

### Vendor sampling layer

The vendor layer is the per-model answer and should normally win (v2.0.23,
promoted in v2.0.30 when the named-sampler layers were deleted). The floor
beneath it is deliberately small: two fallback values (`FALLBACK_TEMPERATURE`
1.0, `FALLBACK_TOP_P` 0.95) that apply only where the model's own metadata is
silent, one safety stop (`DEFAULT_MAX_TOKENS`, because llama-server's
`n_predict` default is unlimited), and four `KNOBS_OFF` identity values. Those
last are load-bearing for a reason easy to miss: the engines' defaults are not
neutral (llama.cpp ships `top_k = 40`), so dropping them would hand each engine
its own taste back and let the two diverge on identical input. The vendor
layer sits directly above `GLOBAL_SAMPLER_FLOOR`, so models.toml fields and
request fields all still win.

Each engine reads the same values from where its models keep them: MLX from
the model dir's `generation_config.json` (`samplers.load_vendor_sampling`),
gguf from the GGUF header's `general.sampling.*`
(`gguf_metadata.vendor_sampling`), which converters write from that same
generation_config.json. gguf went without it until v2.0.23 on the stated
reasoning that a gguf dir ships no generation_config.json. That was true, and
the wrong conclusion: the values had moved into the header, and because
heylook sends every sampler key explicitly on every request, llama.cpp's own
read of that block (`common_init_sampler_from_model`, which fills any key not
set on the CLI) was overridden every time. The server was sending `top_k 0` at
models whose own files ask for 20 (Qwen3.6) and 64 (gemma-4).

Only the three keys the layer takes are read. The spec also defines min_p,
xtc, penalties, mirostat and a sampler `sequence`, but real files carry none
of them because generation_config.json has no such fields. So a publisher's
documented min_p or repeat penalty reaches nothing automatically, and neither
does a thinking-vs-instruct split, since a GGUF holds one set of values and
publishers document two.

### Named-sampler registry removal

The bundled sampler registry is gone (v2.0.30): `data/samplers/*.toml`,
`SamplerRegistry`, `ChatRequest.sampler`, models.toml `default_sampler`,
`/v1/admin/models/samplers`, `/v1/capabilities.samplers`, the
`bulk-default-sampler` route, `request_guards.py` and the `--sampler` /
`--preset` / `--profile` CLI arguments. It shipped generic guesses applied to
every model, which is the opposite of what the vendor layer does. Most of its
entries had no consumer at all, `thinking` was provably a no-op because the
cascade hardcoded the same constant as a fallback, and `balanced` (the import
default) carried `temperature = 0.7`, the value the owner had overturned when
raising the floor to 1.0. The frontend never touched any of it: no JS ever
sent `sampler`, no JS read either roster endpoint, and the e2e suite asserts
the generate wire stays sampler-free. A request still sending `sampler` or
`preset` gets a 422 naming the removal (the guard is on
`MessageCreateRequest`; on `ChatRequest` it would be dead, since nothing binds
that as a request body), pinned through the route in `test_messages.py`.

Presets are client-expanded, so a preset reaches the wire as explicit sampler
fields and needs no server-side layer. Which preset a document is running is
`applied_preset_id` on conversations/notebooks (schema v6), written on explicit
Apply/Update/Save-as-new only. A document whose state merely matches a preset
is labelled by live client-side matching and never stamped, because storing a
derived association can bind stale state to the wrong document.

## Model registry and config

### Model discovery

(v1.69.0, `model_registry.py`) models.toml is override-only: anything under
`[scan].folders` is served with derived defaults, so a new download needs no
import, no symlink, no edit. The merge is load-time (`ModelRouter._load_config`,
so startup and reload both get it) and never writes models.toml; a
`[[models]]` entry is served exactly as written and always wins, and discovery
can only add.

Matching is the resolved `model_path` (`.resolve()` follows symlinks), never
the id. An id is derived from the directory name, so a hand-renamed entry
stops matching itself, and vendor symlinks in a model folder make one file
reachable by two spellings sharing no prefix. That pair silently duplicated a
Muse-Glimmer entry (with a wrong `supports_thinking`) on 2026-08-17, which is
also why the importer now dedups on resolved path. Discovery is best-effort: a
failing scan is logged and dropped, never fatal.

Admin edits materialize an entry on write (`update_config` /
`toggle_enabled`) because editing is the override; reads never do, or browsing
the models page would grow the file. `remove_config` deliberately does not
materialize: the next scan would serve it back, and a "removed" model that
reappears is worse than a clear no.

The router keeps `max_loaded_models=1` by default (LRU evict + pin +
idle-unload via `idle_unload_seconds` / `unload_after_idle_seconds`).

### Explicit entries get no derived fields

An explicit entry receives none of discovery's derived fields, and that is the
sharp edge of "served exactly as written": `merge_discovered` skips a
discovered model whose resolved path an entry already names, so nothing
re-derives for it ever again. Adding one field means hand-writing every other
field that model needs.

It bit twice on 2026-09-06 in two different mechanisms. Materialization wrote
a thin entry (identity + `model_path`) on the stated reasoning that the rest
was "re-derived at load", so a `reload?ctx_size=` cost a vision model its
`mmproj_path`, and the next spawn had no `--mmproj` with the projector sitting
unreferenced beside the weights (fixed v2.0.8: materialization now writes the
whole derived config, and the comment claiming otherwise went with it). And
enabling `spec_type` on a text model required writing `draft_model_path` out
longhand, because the drafter the importer would have auto-paired is not
contributed to an entry that exists.

### Config effect classes

Every provider-config field declares when a change takes effect
(`json_schema_extra={"effect": ...}`, the classes in `config.EFFECT_CLASSES`).
The reload set and `/v1/admin/model-options` derive from it (the import
allowlist did too, until import was retired in v2.0.72), because hand-written
second copies drifted; a new field must be classified or `config.py` refuses
to import.

Invariants (v1.55-56; current reference: [backend_core.md §4](../wiki/backend_core.md#4-configuration-engine--toml-comment-preservation)):
`reload_config()` pushes per_request defaults into loaded providers, which are
construction-time snapshots otherwise ("applies immediately" was a lie before
this). Admin responses serialize config with `exclude_unset`, since absent is
the default's spelling; a validator that assigns derived fields must restore
`__pydantic_fields_set__` or they leak back as "stored". `stale_reload_fields`
on admin responses is the server-derived "saved but the process runs the old
value" truth, never rebuilt client-side.

### toml comments

models.toml comments survive admin writes (v1.58.0, `toml_comments.py`), but
only while their anchor is unchanged, so a note can never outlive what it
describes. A comment on a top-level key needs that key's value unchanged;
every comment inside a `[[models]]` entry needs that whole model
byte-identical (normalized through `tomli_w`, so old hand-formatting does not
pin anything); a block sitting above a `[[models]]` header additionally needs
that following model unchanged and still next. Consequence: a comment on the
value you are patching is deliberately dropped, so provenance for a value you
are changing belongs in the agent rules, this file, or `internal/`, not next to the
value.

Mechanism invariants: `tomli_w` stays authoritative for values, layout and
order; tomlkit is used strictly read-only for comment extraction, and comments
are injected as lines into the fresh render, gated on the merged text parsing
to exactly the fresh render's values. Any doubt degrades to a comment-less
write, never a refusal. Never graft comments into a tomlkit-parsed document
instead: mutating any item of a parsed array-of-tables (even comment trivia)
makes `tomlkit.dumps` re-render the AoT as an inline array, which is malformed
for nested tables. That is the failure mode that sank the first attempt
against `test_import_reimport.py`.

## API and store

### App assembly and routers

`api.py` has been app assembly only since v1.79.67 (lifespan, the MODEL_BUSY
handler, router mounting; CORS until v2.0.123). Every route is a `*_api.py`
router (`rlm.py` carried its own until RLM was removed in v2.0.123), the
OpenAPI narrative is `openapi_doc.py`, and
the static frontend is `frontend_static.py` (extracted v1.79.77). Root is gone
(v1.79.76: the frontend serves `/`). The shared inference-route guards lived
in `request_guards.py` until v2.0.30 removed it with the named-sampler
system; what remains of that concern is a wire-model validator on
`MessageCreateRequest`.

**The Host check (v2.0.137).** Removing the CORS wildcard stopped other sites
reading answers cross-origin, but not DNS rebinding: a page on another site
points its own hostname at this machine's LAN address and reads everything as
its own origin, from a browser already inside the LAN, which "LAN-only" does
not cover. The Host header is the only thing that shows it, so
`host_check.HostCheckMiddleware` answers only an IP address (rebinding always
arrives with a name), `localhost`, the machine's own names, or a name in
heylook.toml's `allowed_hosts`. Allowing every IP address is what keeps a LAN
client that uses the address from being locked out; a client that uses a
LAN DNS or VPN name needs that name listed, and the refusal says so in its
body and once in the log. `["*"]` turns the check off. Owner-agreed
2026-09-24 in the improvement loop's security findings.

**One app-wide access gate, zero IP exemptions (v2.0.263).** The v2.0.127 key
was removed because it lived on individual routers (`messages`, `load`,
`requests`) and left `conversations`, `notebooks`, `presets`, and static assets
wide open -- looking like authentication without being it. `AccessGateMiddleware`
(`src/heylook_llm/auth.py`) sits as a pure ASGI middleware directly inside
`HostCheckMiddleware`, so every route, static asset, SSE stream, and future
router shares one gate, and `tests/contract/test_access_gate.py` walks
`app.routes` (recursing through `_IncludedRouter`) to fail CI if any route
outside `EXEMPT_ROUTES` answers anything other than 401 without credentials.
Three traps shaped its design:
- **Never store the key in `heylook.toml`**: `/v1/admin/config` reads and writes
  `heylook.toml`, so `AppConfig` and `SettingsSchema` explicitly reject `api_key`.
  The key comes only from `HEYLOOK_API_KEY` or a mode-600 `~/.heylook/api_key`
  (`$HEYLOOK_API_KEY_FILE`), failing closed (`503`) if group/other bits are set.
- **Never exempt loopback or LAN IPs**: reverse proxies on another LAN host and
  loopback forwarders (`tailscale serve`) hide real client addresses behind a
  LAN IP or `127.0.0.1`; exempting either exempts everyone.
- **Always-on Origin, `Sec-Fetch-Site`, and `frame-ancestors 'self'` (v2.0.264)**:
  even when no API key is configured, an unrelated web page open in the local
  machine's browser can `POST` to `http://127.0.0.1:<port>/v1/data/clear`,
  model load/unload, cache clear, or reload without triggering a CORS preflight
  (and the frontend never sends `X-Heylook-Admin-Token`, so setting that token
  breaks its admin views). Likewise, `SameSite=Strict` alone does not stop
  sibling subdomains (`same-site`) or other loopback ports. `AccessGateMiddleware`
  therefore unconditionally sends `Content-Security-Policy: frame-ancestors 'self'`
  (`+ X-Frame-Options: SAMEORIGIN`) on every HTTP response and rejects every
  state-changing request (`POST`/`PUT`/`PATCH`/`DELETE` and WebSockets) whose
  `Sec-Fetch-Site` is not `same-origin`/`none` or whose `Origin` does not match
  `Host` (or a recognized `X-Forwarded-Host` in `own_names`/`allowed_hosts` for
  `tailscale serve`, which rewrites `Host` to loopback), while non-browser CLI
  and SDK clients omit both headers and pass. Cookie-authenticated state changes
  additionally require at least one of `Origin` or `Sec-Fetch-Site` to be
  present, while omitting `Secure` on plain HTTP loopback so Safari still stores
  the cookie locally.

The OpenAPI drift guard (`generated-api.ts`, `scripts/check_openapi_sync.sh`,
the pre-commit block, `/openapi-regen`) was retired 2026-07-09 with the legacy
React app that consumed the generated TS types; v3 hand-writes `api.js`.

### Client URLs are dialed at the address that was checked (v2.0.391)

The image guard (v2.0.319) resolved the host, refused non-public addresses,
then handed the URL to `requests`, which resolved it again to connect. A name
that answers a public address first and loopback second passed the check and
reached the loopback service. Two more paths never had the guard:
`embedding.py` and the speech route's `ref_audio` called `urlopen` on the
client's URL directly, following redirects to anywhere. `utils._download_remote_media`
now resolves once in a urllib3 connection override, refuses the fetch if any
address is non-public, and connects to the address it checked; the hostname
stays on the connection, so TLS, SNI, certificate checks and `Host` are
unchanged (a wrong-host certificate still fails). Environment proxies are
ignored, since a proxy would make its own resolution. Every client-URL fetch
goes through it. v2.0.392: the first version dialed only the first checked
address, which lost the fallback `socket.create_connection` gives a dual-stack
name (an unreachable AAAA answer ended the fetch); it now tries every checked
address in resolver order. `requests`' `timeout` bounds each socket read, not
the download, so a server dripping a byte just inside it held a worker thread
indefinitely; since v2.0.393 the whole download, redirects included, ends at
`utils.REMOTE_MEDIA_DEADLINE_S`. 100.64.0.0/10 (carrier-grade NAT, which Tailscale uses) is
neither private nor global to `ipaddress`, so the `is_private` predicate let it
through; since v2.0.392 `_is_disallowed_ip` also refuses anything not
`is_global`, and a tailnet host is refused like a LAN one (owner decision). The
older predicates stay, because `is_global` is true for multicast.

### Login throttle behind a same-host proxy (v2.0.391)

`POST /login` throttled per socket peer with uvicorn's `proxy_headers` off.
Behind Caddy or `tailscale serve` on the same host every client arrives from
loopback, so one stranger's failed logins locked the owner out too.
`auth.login_throttle_key` reads `X-Forwarded-For` only when the peer is
loopback, and takes the last entry: the one the local proxy appended, which a
client cannot choose. A LAN client talking to the port directly cannot spoof
a key, because a non-loopback peer's header is never read. Whether
`tailscale serve` sets the header was not checked on this host; if it does
not, its clients still share one key.

### One inference wire

(v1.79.66) The inference wire is `/v1/messages` (Anthropic Messages-conformant
plus the documented heylook extensions) and the conversation generate route
that shares its grammar. The OpenAI-compatible `/v1/chat/completions` +
`/v1/batch/chat/completions` routes, the route-level batch processor (and in
v2.0.57 the batch internals behind it: `mlx_batch_text.py`, `schema/batch.py`,
`create_batch_chat_completion`; `batch_vision.py` is parallel image loading
and stays), the server-side image resize and the `: keepalive` SSE comment
were removed. Owner call: v3 and the owner's other project speak Messages, and
nothing else that matters spoke OpenAI.

`ChatRequest` stays: it is the internal request every provider takes and still
speaks OpenAI's vocabulary (content parts, `finish_reason`); the rename to
Anthropic's happens once, at the Messages boundary (`converters`).

A consequence worth holding: nothing binds `ChatRequest` as a request body any
more, so a validator on it cannot see a client. A guard refusing a removed or
renamed field belongs on `MessageCreateRequest`, the wire model. Pydantic's
default `extra` policy is ignore, so a field the wire model does not declare
is dropped in silence and the request succeeds. v1.79.74 put the `logprobs`
refusal on `ChatRequest` and shipped green, because its test constructed a
`ChatRequest` directly (the one caller shape no wire produces) while
`POST /v1/messages {"logprobs":true}` answered a normal 200 (fixed v1.79.79;
the `preset` rename guard had been dead the same way since v1.79.66). A
model-level test passes whether or not any route binds the model it tests.

`/v1/models` keeps the OpenAI list shape because v3 and external clients read
`data`; that is a shape, not a wire. (`scripts/benchmark.py` was retired in
v2.0.455 in favor of `scripts/perf_ab.py`; `tests/eval` was ported in v2.0.71,
`apps/batch-labeler` in v2.0.154; the labeler's own suite had stayed green
against the dead route for months, which is why
`tests/contract/test_batch_labeler_wire.py` now checks its payload and parser
against the server's own classes).

### Messages wire conformance

(v1.79.39-40) `/v1/messages` was Anthropic Messages-shaped but not
Messages-conformant for three payloads, each of which failed silently for a
client written against Anthropic's spec.

- Media blocks now accept both the nested `source` object and the original
  flat `source_type` form (`content_blocks._flatten_source`, gated on
  `source_type` being absent so a flat block carrying an unrelated `source` key
  is left alone). `source` is a declared `MediaSource` field, not
  validator-only, because a `mode="before"` validator contributes nothing to
  the generated JSON Schema: `/openapi.json` advertised only the flat form
  while the docs recommended the nested one.
- Thinking blocks and `thinking_delta` carry the text under both `thinking`
  (Anthropic) and `text` (v3's `streaming.js` reads `text` in two places);
  dropping either breaks one of the two readers.
- `stop_reason` is Anthropic's vocabulary via one table,
  `converters.STOP_REASON_FROM_FINISH_REASON`. Providers speak OpenAI's
  `finish_reason` because the internal ChatRequest does, and the rename happens
  at that boundary.

There are two routes on this grammar: `/v1/messages` and
`/v1/conversations/{id}/generate` share `StreamingEventTranslator`, so block
payloads agree by construction, but each assigned `stop_reason` itself, and
fixing one left the other emitting `"length"` for a commit. The whole per-path
suite stayed green throughout: per-path behavioural tests are structurally
blind to cross-path divergence, which is why `TestStopReasonHasOneMapper`
asserts the shared mapper is the only writer rather than asserting either
path's output. v2.0.153 removed the second copy instead of policing it: both
routes stream through `messages_api.translate_stream` (the finish-reason
rename, the cancel rule, stop sequences), and
`test_every_messages_stream_runs_the_one_loop` fails when a route builds a
translator without it. Each route still owns its own ending: Messages closes
the grammar; the conversation route also persists and emits heylook_saved.

An aborted generate run reports `max_tokens`, not `end_turn`: Anthropic has no
cancellation value and `end_turn` positively asserts the model finished.
`error` is not a stop reason: it was added on an untraced claim that api.py
set it, and a non-streaming failure raises HTTPException, so no
MessageResponse exists at all. Deliberate remaining differences are enumerated
in `docs/api_integration.md`; that list is hand-maintained and has been wrong.
Asymmetry: the `/v1/conversations` store accepts only the nested `source`, so
nested is the spelling that works on every surface.

### Constrained decoding (retired, owner ruling 2026-08-30 / v2.0.478)

Grammar-constrained decoding was rejected as a general server feature on 2026-08-30 (prose quality invariant); an opt-in `response_format` path was briefly carried (v2.0.181) and retired in v2.0.478 alongside structured-output schemas. Keep ordinary generation unconstrained.

### Cancellation

(v1.79.44, `request_registry.py`) A streaming request is cancellable by
hanging up: the server is writing, so it notices the peer is gone. A
non-streaming one writes nothing until it finishes and never notices, so an
abandoned run continued to completion and blocked everything behind it.
`DELETE /v1/requests/{request_id}` sets that run's existing `AbortEvent` (the
plumbing was already there; what was missing was a way to name a running
request from outside it).

It makes a run stoppable, not self-stopping: a client that hangs up without
calling DELETE still leaves it running, and disconnect polling was
deliberately not built (owner call: an explicit endpoint cannot mistake a
proxy hiccup for a departed client and kill a live generation).

The id is client-supplied, so `/v1/messages` had to stop generating its own
and honour `X-Request-ID`, via the one shared `resolve_request_id`, which
bounds and charset-restricts it: these reach logs and JSONL, and a newline
would forge a log line. The registry maps an id to a set, because two live
requests can share an id and a single-slot map would let the second orphan the
first. A streaming body outlives its route function, so it is registered by
wrapping the generator (`tracked_stream`), never by a `with` around the
return.

### SQLite WAL store (formerly DuckDB)

`db.py` holds conversations, messages, media blobs, presets, voices, and stats
in SQLite WAL (`notebooks` and the `settings` table were retired in v2.0.364),
with a single serialized writer thread and transactional ops; `HEYLOOK_DB_PATH`
(or `HEYLOOK_DATA_DIR` via `paths.py`, v2.0.461) overrides the location. Dynamic
field names are gated by allowlists: the `_UPDATABLE_*_FIELDS` frozensets plus
`UPDATABLE_CONVERSATION_FIELDS`, which is public because the update route
pre-filters with the same set and carried a hand-written second copy of it until
v2.0.6. A `_SCHEMA_VERSION` bump drops conversation/message tables; `presets`
are drop-safe config and are not in the drop list.

DB/config policy (solo deploy, no data to preserve): never write migration
code. Dropping, recreating or truncating any store or config on a schema change
is fine and preferred.

### Observability

The spine (`observability.py`) has one ingestion path,
`record_event(type, *, tier, min_level, source, fields=<dict>)`, writing
level-gated JSONL under `logs/`: `metrics.jsonl` is content-free and
aggregatable; `events.jsonl` is correlated and may carry bounded error text
(type + message + cause chain), still never prompts, responses or token IDs.
`fields` is an explicit dict, not `**kwargs`, so caller/client keys cannot
collide with the reserved kwargs. It is best-effort and never raises
(inference must not break). `diag_event` (`diagnostic_logger.py`) delegates
here; `memory.py`'s legacy streams also write under `logs/` and are gated by
the master off switch.

Control is a single knob, `observability_level`
(off|minimal|standard|debug), an operational setting resolved DB > default,
and the default is `off`. File logging is opt-in (owner rule 2026-08-13: no
files under `logs/` unless the level is raised; `logs/` resolves CWD-relative,
so an on-by-default level sprinkled log dirs wherever the server was started).
There is no env override, because env silently beating the admin UI is a
footgun; env is bootstrap-only (`HEYLOOK_LOGS_DIR`, `HEYLOOK_DB_PATH`). `off`
is the master kill switch: it silences the spine, memory.py's streams, and the
llama-server subprocess `.log`. The gguf provider checks the level at spawn,
so capturing llama-server output needs level > off at load time, then a
reload. A failed load is the exception, and it is not a log: the error
llama-server prints while loading is quoted in the failure message and held
nowhere else (`SpawnLog`). Before that, a sidecar template a llama.cpp
rebuild started rejecting (2026-10-01) failed as `exited with code 1 --
output not captured`, and the cause was found only by re-running the spawn
argv by hand.

Settings live in the App-DB `settings` table (`db.get_setting` /
`set_setting`), the contract in `settings.py` (`SettingsSchema` +
`resolve_settings`), CRUD via `/v1/admin/config`; the level and retention are
cached in-process (`observability.configure`) and refreshed at startup and on
PUT. Rotation is file-based (size + age, hourly on the tick). The content
invariant is level-independent: `minimal` is not "content-free" (its events
carry error text); only the metrics tier is guaranteed content-free.
Redesign status and the memory.py-stream consolidation follow-ups:
`docs/project/TODO.md` and `internal/research/observability_and_config_redesign.md`.

## Frontend

### Static serving: no fallback, no catch-all

There is no SPA fallback and no catch-all. These are two separate decisions,
and both are load-bearing.

The app routes on the hash, so the server only ever sees `/` and real asset
paths. A fallback would have destroyed 404 for the whole API behind it (a
typo'd `/v1/mesages` answering 200 with a web page). But the first fix was a
`/{rest:path}` route that 404s, and that broke routing a second way: matching
every path means starlette always finds a partial match, so
`redirect_slashes` never fires and a method mismatch reports 405 instead of
404. Measured in v1.79.79: `POST /v1/messages/` went from 307 -> 200 to
405 Method Not Allowed, which breaks any client that builds URLs by
concatenation, and every unknown non-GET path answered 405.

`mount_frontend` therefore registers the tree's real shape (`/`,
`/index.html`, `/js/*`, `/css/*`) and nothing else: unknown paths 404 on every
method, `/v3` and `/v2` get their gone-answer for free, and
`frontend/DESIGN.md` stops being served at the web root.

Two more things became true only when the handlers went sync (threadpool):
the gzip cache must not be iterated while mutated (it raised
`dictionary changed size` -> 500 on a static asset under concurrent cold
load; the cache itself was removed in v2.0.168, since compression already runs
off the event loop and a revalidated asset is a 304), and `resolve()` raises `ValueError` on a NUL byte before `is_file()` can
swallow it, so `_serve` catches it (`GET /%00` was a 500). Revisit the
fallback only if the app ever moves to the History API.

Retired frontends: `apps/heylook-frontend-v2/` and its `/v2` mount were
deleted at cutover 2026-08-18 (v1.77.0); the older legacy React app on
2026-07-09. Both live in git history.

### Generation lifecycle and stream identity

Chat generates over `POST /v1/conversations/{id}/generate` (v1.65-66): the
server builds the request from the store and owns persistence, including abort
and disconnect; it speaks the Messages SSE grammar plus a final
`heylook_saved` event with the authoritative rows, and the client's
post-stream state is adoption, never position arithmetic. Notebook speaks
`/v1/messages` since v1.74.0.

A terminal path that awaits must re-check stream identity, not just
conversation identity (v2.0.5). `finishGenerate` calls `releaseStream` first,
which nulls `s.stream`, so for the whole of the resync GET that follows a run
ending without `heylook_saved`, the composer reads "Send" and `startStream`'s
`if (s.stream)` bar is down: a second run can be live when the first resumes.
That branch is reached by any ending leaving no usable saved rows, and an
abort is not required; a transport death that never delivered `heylook_saved`
lands there from an otherwise normal run. Conversation identity cannot close
the window either, because several such endings leave `activeId` untouched: a
mid-stream model switch (until v2.0.282, when a switch stopped touching the
stream at all), and `deleteConversation`, which aborts before it
clears `activeId`. The superseded run then paints its ending over the live
one. Rows were never at risk (`resyncMessages` re-checks `s.stream` after its
own await); the status line was, and the line that lands is the recovery
notice, telling the reader the generation on screen is a dead stream being
recovered. `handleStreamError` has the same shape and is safe only because
nothing in it awaits between `releaseStream` and its writes.

The composer being unbarred in that same window is correct, not a second bug.
It was re-raised as one on 2026-09-06 after a read of `finishGenerate` alone.
`refuseWhileStreaming` bars a send on `s.stream` or `remoteGenerating`, and
both are false across the resync GET; the server is the arbiter instead.
`conversation_api._refuse_while_generating` 409s every message write while an
`_ACTIVE` claim is held (the claim is taken before the row snapshot precisely
so a later write 409s rather than being destroyed by the positional commit),
and chat's send catch restores the typed text and the staged attachments on
that 409 (2026-08-13 review finding). So the two outcomes are: run still
live -> 409, composer restored, live run untouched; run genuinely finished ->
the send is legitimate and the `s.stream` re-check above stops the old run
painting over it. A client-side bar would have to guess which, and guessing
wrong blocks a send that should have worked.

### Store mirror and resume

Chat takes image (and gguf audio) input and renders image content blocks out
of the SQLite store. The page is a mirror of the store with exactly two
invalidation points: document select, and resume (`ctx.onResume` ->
`refreshAfterResume`, v1.79.2). Nothing polls (one exception since v2.0.282:
a run the page is not subscribed to, below), and re-clicking the active
conversation deliberately does not refetch. Resume exists because iOS Safari
brings a backgrounded tab back with the heap it had, and every write the page
makes is whole-value from that mirror (prompt keystroke PUT, params PUT,
preset Save snapshot), so a stale mirror re-plays old state over newer edits.

The lifecycle edges are `createPage`'s `ctx.onHide` / `ctx.onResume`, each of
which binds both event spellings. Every debounced writer owns its hide flush
the way it owns its teardown flush (prompt-section, `bindDocumentParams` via
its `onHide` arg, notebook's `scheduleSave`); a consumer that has to remember
it is how one shipped without. Hide flushes send with `keepalive` and are
dispatched ahead of the PUT chain, because a request queued behind an
in-flight PUT is never sent if the page unloads. A prompt section's hide hook
lives as long as the section; detached is not dead (notebook keeps one through
every drawer close), and chat, which builds one per drawer render,
`release()`s the one it replaces.

Resume fetches the conversation body only when the list's `updated_at` moved,
and commits the new stamp only after everything it covers is adopted (else one
failed fetch is a permanent "unchanged", since nothing else ever refetches the
active conversation). It adopts via the same `adoptConversationMeta` select
uses, and never touches a live stream's rows, the prompt while its box is
being typed in (only that field; every other drawer field commits on change),
or the sidebar during a rename.

### Attachments and paste

Three attach inputs (picker, paste, drop; v1.72.0) funnel through one
`addFiles` -> `addPendingFiles` routine, which is where the cap gate, the count
cap and the aria-live announcement live. Paste was image-only for exactly as
long as it had its own copy. Only the picker has an `accept` list, so that
routine is also the backstop for everything that has no accept list to
respect.

Paste listens on `document`, not on the page root, and that is not a
preference: clicking a message leaves focus on `document.body`, which is an
ancestor of the chat root, so a root-scoped listener never sees the event. It
only ever fired when a field or an in-thread selection held focus, i.e. the
case that already worked. Any "paste anywhere" feature has this shape; verify
the target rather than the listener. A synthetic event dispatched at a
convenient node proves nothing, which is how v1.72.0 shipped this broken with
a passing check. Document scope is also why the other-editable guard is
load-bearing: the drawer's system-prompt box is a body child outside `#app`.
And `preventDefault` waits until something will really stage: a clipboard
payload carries text and an image, so cancelling on a refusal eats the text
too.

Capability-gated chrome (attach button, picker accept list, thinking toggle,
drop-overlay label) is refreshed after `modelSelect.value` moves, never
before: it all reads `currentCaps()` off that select, and `selectConversation`
had the order backwards, so every one of them described the conversation
being left. Drag/drop is desktop-only on purpose and is not a DESIGN.md §7
violation: it duplicates paths that exist on the phone rather than being the
sole route to anything.

### Markdown URL schemes

(v1.79.73) URL schemes are checked at the renderer. marked does not filter
them: verified on 18.0.11, it emits `<a href="javascript:...">` for four
markdown spellings (inline link, image, autolink, reference link), so
DOMPurify was the sole guard despite markdown.js's comment calling it a
backstop. `markdown.js` now allowlists schemes in the `link` / `image`
renderer overrides, and DOMPurify is genuinely the second layer.

It decodes HTML entities first, and that is the whole correctness argument:
the browser resolves the decoded attribute, so a check on the raw text checks
a different string. The first version tested for entities only before a
literal colon and so missed `javascript&colon;alert(1)`: no literal colon at
all, it took the "relative, therefore safe" early return, was emitted
verbatim, and executed in real Chrome (v1.79.79). Decoding once matches the
parser, so `&amp;#58;` correctly stays literal text. A regex for
`javascript:` passes on `href="javascript&colon;..."`, which is how the first
check was vacuous for exactly the vectors it was added for.

A renderer returning `false` falls back to marked's own implementation;
returning `''` does not (it drops the content silently), so the accept path is
the one a wrong answer breaks quietly.

The vendored libs are pinned by `js/vendor/vendor.json` +
`scripts/vendor_frontend.py` (offline integrity in pre-commit, staleness
reported at release). They have no lockfile entry, and sat a major version
behind for five months before v1.79.72.

### The API reference page loaded its script from a CDN (v2.0.532)

A review of the server behind a reverse proxy grepped `frontend/` and `apps/`
for CDN tags and found none. The one external script was not in this tree at
all: FastAPI's built-in `/docs` and `/redoc` pages load Swagger UI and ReDoc
from a public CDN, on a floating major-version tag with no integrity hash, and
the URLs live in the installed `fastapi/openapi/docs.py`. Because that page
also starts from an inline `<script>`, `auth.py` carried a path exemption
(`_CSP_DOCS_PATHS`) that gave those routes a Content-Security-Policy of
`frame-ancestors 'self'` alone. So the one page that ran somebody else's
script ran it with no script policy, on this server's origin, with the
signed-in session.

`/docs` is now `frontend/docs.html` over a vendored Swagger UI, started by
`js/swagger-init.js`, and the exemption is deleted: one policy, every route.
`/redoc` is gone (a second viewer of the same schema, a second CDN script).
Two more things only a browser showed, both fixed in the init script:

- Swagger UI's default `validatorUrl` asks a public validator for a badge
  whenever the page is not on localhost, and the request carries the address
  of the schema.
- "Try it out" sent requests to the schema's `servers` entry, which names
  localhost on the default port. Opened through a proxy or on another port,
  that is a different machine. The page now sends to the origin it was loaded
  from. The schema's own `servers` entry is unchanged.

`tests/contract/test_frontend_mounts.py` holds the page's shape (built-ins
off, no inline script, no absolute URL, the app's CSP); the `/docs` check in
`tests/e2e/run.mjs` holds what only a browser can see (no CSP violation, no
request leaving the origin, a live request reaching this server).

### Incremental streaming render

A streaming message is rendered incrementally (`markdown-stream.js`, v1.79.9),
and this is load-bearing, not a micro-optimization. The painter used to
re-parse the whole accumulated response through marked + DOMPurify into
`innerHTML` every animation frame, and marked's parse is superlinear in
length, so per-frame cost grew with the response and a long generation
saturated the main thread. On a phone that is heat and battery, and no check
that renders a finished document can see it.

MarkdownStream cuts at a boundary no markdown construct can span (not inside a
fence; at column 0 after a blank line; never a list marker or `>`, which would
merge with a block above), renders each segment once into a committed prefix
whose nodes are never touched again, and re-renders only the tail. A
link-reference/footnote definition disables splitting for that message
because it reaches forward arbitrarily far. The boundary rule is a property,
not a set of examples: `tests/e2e/run.mjs` grows generated documents one
chunk at a time and diffs against a whole-document render, the same technique
and the same reason as the backend's `TestParserInvariants`.

Painters whose cost scales with the document use `ctx.throttleTime` (about
15/s), never `ctx.throttle` (per-frame, correct only for cheap work like a
token strip).

Scroll-follow is measured at the top of the painter, before it mutates, and
both halves of that are load-bearing. Before the write, the reads are cache
hits (layout is still clean from the last paint) rather than a forced
re-layout. That matters most on iOS, where nothing skips off-screen rows, so a
forced layout walks every row. (content-visibility was removed in v1.79.18: it
moved `scrollTop` behind the app's back on every engine, not just WebKit,
stranding the tail-follow and opening conversations thousands of px above
their end; the layout it saved was one-time and desktop-only.) And only
before the write is the measurement honest: measured after, one paint
appending more than the slack (a code block, a table) reads as "the reader
scrolled away" and strands the view for the rest of the generation. A purely
scroll-event-driven cached flag was tried and is wrong: pinning coalesces
scroll events to a handful across a whole generation, so the flag goes stale
exactly when the viewport changes under it, which on a phone is every keyboard
open (the render suite resized mid-stream and was shown red against it; that
check went with the suite in v2.0.281 and has not been ported).

To stop iOS WebKit from fighting a reader trying to scroll up during 66 ms
streaming paint ticks (where a 100 px slack and `scrollTop == pinnedTop`
snapped the thread right back to the bottom before the swipe could clear the
slack or commit scroll offsets), `bindScrollIntent` adds a passive
input-intent detachment latch (`scrollTouchActive` + `scrollUserDetached`)
layered in front of the layout check. Any active touch (`touchstart`..`touchend`/`touchcancel`)
suspends auto-pinning immediately; pulling downward (`dy > 8 px`), upward wheel
(`deltaY < 0`), or an upward `scrollTop` jump past `pinnedTop - 8 px` sets
`scrollUserDetached` and clears `pinnedTop`, and only re-engages once the
reader is no longer touching and returns within `24 px` of the bottom (or on a
forced `scrollMessages(ctx, true)`). Because neither a keyboard open nor a
viewport shrink fires touch/wheel or moves `scrollTop` upward, `pinnedTop`
stays intact and `Math.abs(el.scrollTop - s.pinnedTop) < 2` still preserves
mid-stream tail-following across viewport resizes.

### Scroll anchoring

`overflow-anchor: none` on a scroller reaches that scroller and nothing nested
inside another one. The message list has carried the declaration since Safari
27 turned anchoring on (commit `d2e05e04`), but an edit box past its height cap
is a scroller of its own, and `#main` and the document sit above the list, so
all of those kept the engine default. `app.css` sets it on `html`, `#main` and
every `textarea` as well (v2.0.279).

The reason is an owner report (2026-11-24): on an iPhone, in a very long
conversation, focusing an in-place message editor made the view scroll up
without stopping until Send was tapped. Nothing in the app can drive that. It
has no scroll, resize, focus or viewport listener and no observer or interval
(`git grep -nE "setInterval|Observer|visualViewport" -- frontend/js ':!frontend/js/vendor'`),
and Send with an empty composer returns on its first check. So the movement is
WebKit's, and so is whatever a tap on Send does to stop it. Safari 27's
anchoring has a tracked regression in scrolled textareas (WebKit bug 330015),
and an older WebKit fix (bug 267440) describes anchoring fighting the scroll
that reveals a focused field above the keyboard. That makes anchoring the
leading suspect and this declaration a trial of it, not a confirmed fix:
whether the runaway stopped is tracked in `docs/project/TODO.md`, and the
other candidates and the on-device capture that separates them are in the
local review report (`internal/reports/2026-11-24_frontend_review.md`).

Keep `.thinking__body` out of nested vertical scrolling (`max-height` +
`overflow-y: auto` + `overscroll-behavior: contain`). Wave F4 (`v2.0.521`) added
a `45dvh` coarse-pointer scroll cap on `.thinking__body`, which on iPhone iOS
Safari created a nested scroll trap inside `.chat__messages`: `overscroll-behavior:
contain` blocked momentum chaining back to the thread, inner touch swipes bubbled
up to `bindScrollIntent` and detached thread tail-follow, live streaming thinking
tokens grew invisibly below the clipped bottom border because `pinToTail` scrolls
`.chat__messages` only, and `45dvh` resized with Safari's toolbar/keyboard.
Removed in `v2.0.533`; expanded thinking flows naturally in `.chat__messages` on
both desktop and touch, and users collapse it from the 44 px `<summary>` header.

In `v2.0.534`, the same class was closed across the entire frontend with
`tests/unit/test_frontend_css_invariants.py`: only allowlisted pane/dialog
scrollers and textareas may scroll vertically (and non-textarea scrollers must
set `overflow-anchor: none`), every `:hover` rule sits inside `@media (hover:
hover)` so iOS taps never stick, and `primitives.css` enforces the 44 px
`@media (pointer: coarse), (hover: none)` floor on base interactive controls.
Chat and Loom share `frontend/js/tail-follow.js` (`createTailFollower`) so
diagonal horizontal drags inside code/tables never detach tail-follow and short
upward iOS flicks are honored during a 180 ms momentum grace window.
Chat's thinking button is now icon-only inside a non-wrapping
`.chat__composer-actions` row so long reasoning-effort names never wrap or
overflow the mobile composer.

### A key a handler consumes is prevented

The page hotkeys (`hotkeys.js`) listen on `document` and skip an event that is
already `defaultPrevented`. Nothing else keeps one keypress from doing two
jobs, so a handler that acts on Escape calls `preventDefault()`.

The settings drawer did not, from the release that added `hotkeys.js`
(v2.0.218) until v2.0.279. Its listener is registered at boot and so runs
first; `close()` drops the open class; the page hotkey's "is a modal open" test
then finds no modal. The Escape that closed the drawer also ran the page's own
Escape action, which in chat stops a running generation and on Presets cancels
an open editor and its typed edits. The comment above the drawer's listener
still said page handlers were bound to their page roots, which had stopped
being true, and that stale comment is what made the listener read as safe. The
rename boxes in chat and on Presets had the same shape.

Cmd/Ctrl+Enter is scoped in chat for the same reason: with focus in another
field (an open message editor, the rename box) it is not "send whatever the
composer holds".

### API routes: no default parameters in a path builder

`api.js` splits a call's arguments by the path builder's declared arity (path
arguments, then the body, then options), and `Function.length` stops counting
at the first default parameter. `adminGetLogs` was written
`(stream = 'events', limit = 50) =>`, which reads as arity 0: the stream name
landed in the options slot, the abort signal was dropped, and the Perf page's
metrics tab showed the events stream from the day it shipped. The e2e stub
branched on `stream=metrics` and no check asserted on it. The loader now
refuses a builder with a default parameter at import (`pathArity`), which is
loud on every page at once.

### A send belongs to the conversation it was sent from

`send` records the conversation its message belongs to (`home`) before its
first await, because `s.activeId` read after an await can be a different
conversation. The failure path used to put the text and staged attachments
back into the composer on screen, which after a switch is another
conversation's composer, so the next Send would have posted them there: the
wrong action per-conversation drafts exist to prevent. The text now returns to
its own conversation's draft and the attachments are dropped with a line that
says so. The success path had the mirror gap: a message saved after a switch
gets no reply, because generation starts from the open conversation, and
nothing said so. It now does.

Kept media in the message editor is matched by fingerprint, never by object
identity (`editedContentBlocks`). A resync replaces every row object, and an
editor rebuilt after one (a model switch changes its signature) carries
entries made from the old objects. Matched by identity nothing was found, the
save went out as text only, and the store's GC deleted the picture.

### A model switch leaves the reply alone, and a lost run is watched

Two halves of one owner decision (2026-11-24: the simplest thing that is
reliable, that never kills a generation and never starts a second one).

A model switch does not touch a reply in flight. `commitModelSwitch` used to
abort the stream "so the old model stops generating", and it never did: an
abort ends the page's subscription, and the server's run carries on and
commits (`conversation_generate_api._Run`). What the abort did do was drop the
partial reply from view, resync, find the run still going, and latch the page
on "still generating on the server" with Send refusing, for a run it had been
watching a moment earlier. The request names its model when it launches, so
the reply now finishes on screen on the model that started it and the switch
applies to the next message. `ABANDON.MODEL`, its status prefix and the note
carried on the stream went with the abort. Load is refused while a reply is
being generated, because loading or restarting a model can evict or kill the
one that is generating.

The other half is the state that latch exposed. A run the page is not
subscribed to (the phone locked and the fetch was dropped; the conversation
was opened mid-run) put "still generating" on screen, and nothing would ever
say it had ended: the mirror's two invalidation points are select and resume,
and neither is "the run finished". The status line said to press Stop or
wait, and waiting never ended. `watchRemoteRun` is the one place the page now
waits on the server: while that state holds, and only then, it asks
`GET /v1/conversations/{id}/generate` (one small answer, no store read) with a
growing delay, and fetches the conversation once when the answer turns false.
It stops when the tab is hidden, when another conversation opens, when a local
stream takes over and on teardown. The alternative was a re-subscribe
endpoint; that needs the server to buffer and replay a run nobody is reading,
which is more machinery on the path that must not fail.

Three smaller fixes rode along. The row a stream owned drops its streaming
class when the stream is released, on every ending, so the caret cannot blink
on over a dead stream whose resync never lands. A conversation select in
flight refuses Send and the row actions (`s.loadingId`): the rows on screen
are still the previous conversation's, and a Send in that window was posted
and then wiped from view by the select's own response. And the switch-model
warning has its own element; inside the status line, any status write deleted
it and its Cancel.

### Presets and the system prompt

Chat has a per-document system-prompt editor and a preset section: two
shared drawer sections, `prompt-section.js` + `preset-bar.js`, used by chat
and notebook. Presets themselves are managed on their own page
(`pages/presets.js`).

Nothing in the drawer can be aimed at a stored preset (owner, 2026-10-05,
dark mode phase 3b). The drawer section used to carry a preset select, a
preview, Save, Save as new, Delete and a drift line beside the document's own
prompt box, and every incident below is a reading failure of that mix: which
prompt is this, and which preset does this button write to. The 35k-character
loss of 2026-08-28 and the two presets that lost their prompts were each
answered with another guard on the same section. Phase 3b split the jobs
instead. The drawer holds what the document runs on and one provenance line
("No preset", "From preset X", "X, modified: ..."), with two verbs: Apply
copies preset to document, Save writes the document to a new preset or, only
while the document is stamped with X and differs from it, back to X. That
"Overwrite X" is the one write from the drawer to an existing preset and its
target is the document's stamp: there is no select and no name box that can
feed it, which is the property the 2026-08-28 write lacked. Do not give it a
way to choose a target, and do not add a second overwrite. It refuses when
X's row moved since the drawer read it.

It also arms on every press, and that took one more loss to learn. It first
shipped as "Update X", the first option in the Save sheet, firing on one
press: the reasoning was that a button naming the preset it writes to needs
no confirmation, and that an arm on the ordinary iterate loop trains
click-through. On 2026-10-05, the day it shipped, a press on the way to "Save
as a new preset" wrote a conversation's prompt over a stored one. A named
target says where a write goes; it does not ask whether you meant it. The
create is first now, the overwrite is under it, labelled as an overwrite, and
it arms then fires like every other destructive action. The iterate loop
costs a second press.
Edit, rename, duplicate and delete are the Presets page's, where the thing
edited is the thing on screen. The page's knob editor is bound to the preset's
own bag and must not reuse the drawer's sampler panel: that panel is a view of
the cache chat and notebook share, so a preset edited through it would leak
into the next document.

The paragraphs below are the history that led there. The controls they name
(Save, Update, the select, the preview, the drift line) are gone from the
drawer; the rules they taught are kept.

The system prompt is an override box (owner rule, v1.62.3). A preset owns a
prompt and carries it, but a preset with an empty one makes no claim and
leaves the document's prompt alone. Empty never means "set it to empty",
which is what turned one blank Save into two presets losing their prompts.
Only a carrying preset can arm "Replace prompt?" or count as drift.

Both directions are armed (v1.79.20). Apply overwrites the document
(recoverable: re-apply the preset); Save overwrites the stored preset with an
update that keeps no history, so Save is the one "only loss gates" actually
names. It was the bare one, and the select pre-fills the save-as name box, so
picking a preset to look at it armed that preset as Save's target: one click
wrote the document's prompt over a 35k-char stored one on 2026-08-28.

Save's guard was an ordered set of questions in `wouldOverwritePresetPrompt`
(removed with the drawer's Save in phase 3b; `git log -S` finds it). The
shape: only a save onto a preset the document is not running arms, so the apply/edit/save-back iterate loop stays one click.
v1.79.20 armed all of them and thereby charged the loop for the accident, the
same click-through failure the rule exists to prevent, reintroduced by the fix
for it. Blanking always arms, because a null write leaves an override-box
preset present but inert ("my preset disappeared").

Enter in the name box goes straight to Save as new, which is correct now and
was not before: that rule existed because a second entry point past an arm is
the same hole with a keyboard on it, and Save as new has no arm to get past,
since it cannot overwrite anything. Update, which can, is reachable only by
its own button.

An arm is a promise about one action, and that is enforced in the primitive:
`armedConfirm` takes a `target()` describing destination + payload, captures
it at arm time and re-reads it on the confirming click, re-arming instead of
firing if it moved. It cannot live in consumer wiring: Save's payload is the
document prompt, edited in a different drawer section the bar gets no events
from, so "arm, clear the prompt box, confirm" blanked a preset straight past
the blanking guard, and no `disarm()` call in the bar could have seen it.
`disarm()` stays for visible honesty (a button still reading "Overwrite
prompt?" while aimed elsewhere is a lie even once clicking it is safe), and
each control disarms only what it re-aims: the select is the only control
that re-aims, so it is the only one that disarms, and the name box disarms
nothing because it feeds Save as new.

The reason that click happened at all is structural: the drawer renders the
preset section directly above the per-document prompt box, which shows the
document's prompt whatever the select says, so every preset looked like it
held the same text. The section now carries a read-only preview of the
selected preset's own prompt, and the document's box names its owner (`label`
on createPromptSection's adapter). The select also follows the document's
`applied_preset_id` until an explicit pick, and a pick is remembered against
the document it was made on.

A prompt typed before any conversation exists is parked in localStorage until
a conversation adopts it (it was page-state-only, so a reload ate it while the
sampler params beside it survived), and `.chat__sysprompt-chip` states what is
in force, including the "No system prompt" case, which is rendered, not
hidden.

New documents and the draft (owner report, 2026-09-26: "settings leak
across", and no way to clear a prompt). Three paths each seeded a new document
differently. New from an open conversation with no preset copied the open
one's panel, so its sampler values spread into every new chat. With nothing
open, the panel held whatever chat or notebook last hydrated (one module
cache), and the first send took a selected-but-unapplied preset's prompt
whenever the box was empty, so emptying the box could not mean "no prompt".
The rule now: from an open document, a new one starts as its preset or blank
(`presetForNewDoc` answers null with no document open); with none open, the
drawer IS the next document and it is created from exactly what it shows,
with Apply as the only way a preset gets in (it stamps the draft). Pages clear
the panel and the stamp whenever they enter the no-document state, which is
also what lets `promptState` trust a draft stamp. The prompt box's Clear
writes null (armed, since it is typed work); the override-box rule for
presets is unchanged.

Owner follow-up (`v2.0.546`): starting a new document from an open document now
carries **reconciled sampler overrides only** via the shared primitive
`carrySamplerParamsForNewDoc()` in `frontend/js/settings.js` (scoped to
`bag.samplerParams(model)` through `withoutInapplicable`, unified across Chat
`newConversation`, Loom `onNewWeave`, and future applets). Because silent
carryover was the 2026-09-26 failure mode, whenever any carried key differs
from the stamped preset's base `params` (or `{}` when un-stamped),
`createCarriedBar()` renders a compact 1-line `Carried: … [Reset]` bar that
resets to the base in one tap and auto-clears on send/fork, document switch, or
manual sampler edit. Unsaved ad-hoc system prompts and system media still never
carry across from an open document, and entering the no-document state still
clears the panel, stamp, and carried bar.

The thinking control offered "Model default", "On" and the default level as
three choices that render one prompt, and the budget row, a bare number beside
it, was read as a level (a cap of 3 tokens, typed as "level 3"). "On" now
appears only where there is no default level, and the cap is a sub-row that
names its unit and hides while thinking is off.

### A typed value and a debounced write each belong to one moment

Two losses with one shape: state read later than the moment it was true.

A sampler value typed and not blurred was not in the panel. The number fields
committed on `change`, which fires when a field blurs, and WebKit does not
move focus to a button when it is tapped or clicked. On an iPhone (and in
desktop Safari), typing a temperature and then tapping Save in the same drawer
wrote the preset, and the conversation, without it (owner report, 2026-10-05).
Chrome focuses the button, so nothing on a desktop Chrome or in the e2e suites
showed it. The drawer's close path already blurred the focused field for this
reason, which covered leaving the drawer and nothing inside it. The fields now
commit on every `input` event (`commitAsTyped` in `settings.js`). A field
whose text does not parse yet ("1." on the way to "1.3") commits nothing
rather than clearing the value. The check drives the WebKit sequence by hand:
real keystrokes, then the button's handler with focus left in the field.

A debounced settings write went to the wrong document. The original
`bindDocumentParams` helper (now `SettingsBag` in `frontend/js/settings.js`)
scheduled a write on each change and, when the timer fired, asked which
document was open and what the panel held. Both can move inside the window:
New or a conversation switch changes the active document, and the panel is
then silently re-hydrated from it. Apply followed at once by New left the old
conversation with the preset's stamp and prompt (written immediately) and none
of its settings, and sent those settings to the new one. The write now carries
the document id and the bag captured when the change was made, and a change on
another document flushes the one still owed. Any new debounced writer captures
its target and its payload when it schedules, never when it fires.

Known boundary, same family: a change made in the gap between a conversation
becoming active and its stored settings arriving is taken from the previous
conversation's panel, then replaced on screen by the hydrate. The e2e helper
`newFreshConversation` waits that gap out; the page does not close it.

### Settings a model cannot use are removed, not kept

Plan W2 kept a thinking depth the selected model did not offer: the value
stayed on the document and in the panel cache, was left off the request, and
came back when you switched to a model that did offer it. The server did the
same for anything in `params`, which accepted any JSON object. On 2026-09-27
that produced a report of thinking levels "totally broken": after a template
change one qwen3.8 27b gguf offered no `none` level and defaulted to xhigh, so
a conversation or preset carrying `none` read Off and ran at xhigh, and the
only sign was a greyed "(not offered by this model)" option. Presets saved
every cached value, including ones no row showed on the model they were saved
on, so they carried settings the owner could neither see nor clear. And a
wrong-typed value written through the API was stored and then failed every
generation on that document.

The owner chose one invariant over switch-back restore: stored, shown and sent
are the same bag. Writes are validated (`schema/sampler_params.py`, from
`ChatRequest`'s fields); the page removes what the selected model cannot use
(`settingsBag.reconcile`, one predicate `inapplicable`) at document load,
model switch, preset apply and resume, and names each removal; a preset save
keeps only what the panel shows. The generate route's send-time drop stays as
the safety net for other clients. The cost is deliberate: switching back does
not restore a removed level.

### Model switching and the config editor

Since v1.54-1.57 the models page edits per-model config (`js/model-config.js`,
schema-driven off `/v1/admin/model-options`, so a new backend config field
appears in the UI with no frontend change; `ui:"hidden"` on a field is what
keeps it out), and chat switches models mid-conversation honestly. History
media the current model cannot take is dropped at the wire with a per-message
disclosure, while staged attachments still block (a deliberate asymmetry,
commented at both sites). Since v1.72.0 the cap is checked at staging time
too, so that send-side block's only remaining case is media staged on a
capable model and then switched away. A drop or paste onto a model without the
cap now refuses immediately and stages nothing, because a staged blob the user
must later hunt down and clear is worse than a straight no.

Chat also consumes `/v1/admin/models` (residency) and `load?warm=true` (its
Load button). Only loss gates a switch: load cost is disclosed, never
confirmed (owner call, v1.62.3). Residency dots, the Load button and a live
pre-first-token status say what is happening. Choosing a model is choosing to
pay for it, so a confirm there only trains click-through; the one removed
fired hardest with nothing resident, where its "may evict the resident model"
was false.

### Browser storage: one wrapper, eviction, one sweep

All browser-local persistence in `frontend/js/` lives behind a single module,
`frontend/js/storage.js` (owner decision, 2026-11-04, enforced by
`tests/unit/test_frontend_storage_guard.py`):

- **One wrapper and one registry (`STORAGE_REGISTRY`):** `lsRead`/`lsWrite`
  manage `localStorage` under `heylook.`. Before v2.0.240, `utils.js` owned
  `localStorage` while `embed-kit.js` opened its own `embed-kit:media-finder`
  IndexedDB database outside the sweep and status accounting.
- **Eviction and origin scope:** Safari throws in private mode, quota is finite,
  and iOS evicts script-writable storage (`localStorage` and `IndexedDB`) for an
  origin the user has not visited recently. Everything stored in the browser is
  scoped to that browser and address (`host:port`) and is either a convenience
  with a clean fallback (`chat.last-conversation`) or a short-lived bridge
  before document creation (`chat.draft-prompt`).
- **One startup sweep, no migration:** `sweepRetiredStorage()` moves renamed
  keys (`MOVED_KEYS`), deletes retired `localStorage` keys (`RETIRED_KEYS`), and
  deletes retired IndexedDB databases (`RETIRED_DATABASES`, including
  `embed-kit:media-finder` and `heylook` now that browser Media Finder is retired).

### A superseded mount ends only itself (v2.0.391)

An applet instance is a module singleton, and `createApplet` kept one
`current` mount. Navigating A -> B -> A while the first A's setup was still
pending left the shell's stale-token cleanup calling `instance.unmount()`,
which ended the current mount: the second, live A. Its signal aborted and
`ctx.alive` went false under a pane still on screen. Each mount now hands its
own disposer to the host before setup awaits, the shell keeps it on the entry
and calls it, and `unmount()` only ever disposes the current mount. Related:
a keepAlive applet suspended while a mic permission prompt was open stayed
`alive`, and its suspend hook had already run, so the recorder started in a
hidden pane with nothing to stop it; the start sites check `ctx.active` too.
Two more edges of the same race closed in v2.0.393: an entry left before its
`mount` was ever called fell back to `instance.unmount()`, which reached
whatever mount was current, so it now disposes nothing; and a keepAlive
entry's teardown deleted `mountedEntries[id]` unconditionally, evicting a
newer mount of the same applet that had cached itself meanwhile, so it now
deletes only its own entry.

### Dialog viewport height, wake sync, and idle animation hygiene (v2.0.535)

- **Full-height dialogs must use `var(--vvh, 100dvh)`, not bare `100dvh`.** On
  iOS Safari, `100dvh` does not shrink when the virtual keyboard opens, which
  traps the lower scroll region of `.switcher-sheet`, `dialog.drawer`, and
  `.preset-picker-dialog` behind the keyboard. `core/shell.js` maintains `--vvh`
  once on `:root`; widgets should consume it in CSS instead of attaching
  duplicate `visualViewport` listeners (`prompt-section.js` and `thread.js`
  dropped theirs).
- **Brief visibility wakes must not force uncached refetches or duplicate emits.**
  On iOS, Notification Center, share sheets, and fast app switches emit
  `visibilitychange -> visible`. `core/server.js` skips forced wake refreshes
  under `RESUME_STALE_MS` (15 s) when both caches are warm (unless `pageshow`
  reports `persisted`), and suppresses `'models'`/`'admin'` emits when the
  serialized payload signature is unchanged.
- **Avoid continuous smooth infinite animations during streaming.** Smooth
  composited animations like Loom's old `loom-edge-pulse` keep ProMotion
  displays paced at 120 Hz for the full run; keep streaming edges static
  (dashed accent) and gate Chat's streaming cursor on
  `.message-content:not(:empty)::after` so cold loads and thinking-only phases
  do not blink an orphan cursor.

## MLX engine

### Media placement

(v2.0.18) Media placement is per message, and MLX puts it on user turns only.
mlx-vlm attributes media by counting explicit `{"type":"image"}` markers in
block-form content (`_content_media_count`) and dumps whatever it cannot
attribute onto the last user turn. So passing flattened strings plus a bare
`num_images=` total, which is what `vlm_inputs` did until v2.0.18, attributed
nothing and moved every image to the final user message. Text-only messages
still travel as a plain string, so that is the blast radius. The marker is
bare so no data URI enters the template call. Until mlx-vlm 990a0287, mlx-vlm
re-derived each message's content from text + count in the model's own order
(llava appended, qwen prepended). Since #2362 it keeps explicit markers in
place, so heylook's images-then-text order is what renders, on every family.
Compared across mlx-vlm's model table on 2026-09-25: 14 of the families that
used to append now prepend; none of them is served here (qwen3_5, qwen3_vl
and gemma4 already prepended). The same change would let heylook send a
user's real text/image interleaving; it does not yet (TODO.md). Verified at
the rendered prompt on gemma4 + qwen3_vl in v2.0.18: identical token multiset
before and after, only the marker's turn moves.

The role gate is upstream and triple-layered (`_content_media_count` skips
non-user, the surplus reallocates, and `_format_list_with_image` re-tests
`role == "user"`), so an assistant-turn or system-turn image does not error
there; it moves, silently. `_non_user_image_roles` in `mlx_provider` refuses
unsupported non-user roles instead. Owner decision 2026-09-07 (still in force):
never fork `mlx-vlm` for this, and assistant-turn media remains gguf-only.
Owner decision 2026-12-09 (v2.0.347): `system`-turn media IS allowed on MLX
(and gated identically on gguf) strictly when `chat_template_files.template_supports_system_media`
proves the active chat template renders structured `{"type":"image"}` blocks
inside `role == "system"` (e.g. Qwen4's chat template, whereas Qwen3.5 and
Gemma 4 treat system content as text-only). When `has_system_media` is true and
every image has an explicit marker, `vlm_apply_chat_template` calls
`tokenizer.apply_chat_template` directly instead of `mlx_vlm`'s user-only
relocator; templates that fail the probe refuse system images loudly with HTTP
`400` and never advertise `"system_media"` in `capabilities` or
`engine.vision.supports_system_media`.

The images themselves had to arrive in that same order, and until 2026-09-24
they did not: `BatchVisionProcessor.load_images_parallel` sorted its results by
`enumerate(as_completed(...))`, which is completion order, so a request whose
first image decoded slowest handed the model its images shuffled against the
markers (found by the improvement loop's request-path review; [measured] live,
a large red image followed by a small blue one read as two reds at
temperature 0: internal/claude/improve/harness/probe_image_order.py).
Results are now collected in submission order. In the same path every
unreadable image used to become a small red image and the request succeeded;
`utils.load_image` now raises and `prepare_vlm_inputs_parallel` turns it into
a 400 naming the problem. The unit tests had mocked the loader, which is why
neither was ever seen; `test_images_reach_the_model_in_the_order_they_were_sent`
runs the real one with staggered load times.

### The template draws the image markup

(v2.0.100) Since March 2026 heylook flattened mlx-vlm's structured message
content to a string, substituting a bare image token for each image marker,
because mistral3/pixtral templates cannot render list content. Every other
template lost its own image markup with it: Qwen3.5 and Qwen3-VL prompts
carried a bare `<|image_pad|>` with no `<|vision_start|>`/`<|vision_end|>`
(and their mRoPE counts images by `vision_start`, so image tokens took text
positions), and gemma-4 prompts carried a stray space after `<|image|>`.
mlx-vlm's own rendering had neither. Answers stayed mostly right, which is
why nothing noticed; `vlm_parity_probe` could not see it because it replays
heylook's own captured inputs into mlx-vlm. The template now renders the
structured content and only a template that refuses it is flattened, and the
probe compares heylook's prompt with mlx-vlm's own rendering of the same
request.

A message with no image is NOT rendered in list form. mlx-vlm turns every
message into a list, and a list of one text item picked up template artifacts
the plain string never had: gemma-4 renders a space after each item, so a
system prompt became `Be brief. <turn|>`. That alone emptied gemma-4 replies
in three E2E chat checks (v2.0.103). Text-only messages go back to their plain
string; only messages carrying media stay structured.

### Vision prefill

(v2.0.55) The vision path prefills all but the last prompt token and hands
mlx-lm the rest, mirroring mlx-vlm's own loop (`generate/ar.py`):
`get_input_embeddings` once, then `model.language_model` over embedding
chunks, then `run_generation(prompt_tokens=[last_token], pre_filled_cache=)`.
So the first generated token is sampled by the same code as every other.

Until then `VLMVisionStrategy` ran the full VLM forward and sampled token one
itself, which cost it the stop check (continuing a finished answer ran past
end-of-turn), the logits processors, an exact `max_tokens`, and the
detokenizer. The last is why every BPE (Qwen) image reply lost the space after
its first word ("Astylized") until v2.0.51 papered over it.

Five things that are each a bug if undone:

1. No `mask` goes to the language model. A caller's mask replaces the family's
   own causal/sliding/bidirectional masks where it is honoured, and the int32
   ones mask heylook used to pass is "no mask", i.e. non-causal: inert on qwen,
   live on gemma-4/gemma3/pixtral/llava_next.
2. `_reset_vlm_positions` runs before the prefill and stays skipped inside
   `run_generation`. Direct language-model calls never clear mRoPE state, and a
   reset after the prefill nulls the rope delta the decode steps read: fluent,
   wrong output.
3. Unchunked, the `_PER_TOKEN_PREFILL_KWARGS` allowlist is cut to N-1
   (gemma-4's bidirectional overlay silently no-ops on a length mismatch),
   while chunked they go whole, as upstream passes them.
4. The split is refused when the prompt ends on a media placeholder.
5. `run_generation` takes `prefill_progress_offset` so mlx-lm's own `(0,1)`
   cannot paint progress going backwards after the strategy's `(k,N)` frames.

It leans on two upstream-private pieces (`_chunked_prefill_enabled`, the
`n_to_process` kwarg), pinned by `TestChunkedPrefillSurface`.

The instrument is `scripts/vlm_parity_probe.py`: it replays the exact tensors
heylook built through mlx-vlm's `generate_step` and compares token ids at
greedy. Read a near-tie there as drift: the old all-N prefill diverged from
upstream only at one-quantum bf16 margins, and once both sides prefill
the same way the match is exact, multi-chunk included. Continuation with image
history was never an mlx-vlm limit: `vlm_apply_chat_template` always took
`continue_final_message`, and the strategy did not pass it.

### Penalty scope

(v2.0.60, owner decision) A penalty counts generated tokens only on MLX,
enforced in one place: `run_generation` wraps every logits processor in
`generation_core.generated_only`. mlx-lm hands a processor whatever prompt
tokens it prefilled plus the reply, so the scope used to be an accident of the
path: the whole prompt (system prompt, earlier turns, their end-of-turn
tokens) on a cold text request, only the uncached suffix on a prompt-cache
hit, nothing but the reply on an image request. The same request could sample
differently depending on what ran before it.

The wrapper assumes no token count: at the first processor call nothing has
been generated, so the history's length there is the prompt part. It is
recorded once and sliced off every call, which is why it holds for the normal
loop, the speculative loop, a cache hit and the vision path without knowing
which is running. A processor added later gets this for free; one called bare
(a test, a script) penalises whatever it is handed.

gguf is not aligned and cannot be by request: llama.cpp's server feeds every
prompt token to its sampler and penalises over a recent-token window. So
`presence_penalty` is not the same knob on the two engines, and a value tuned
on one does not transfer.

### Prompt preview and media

A preview that cannot show media must say so. `render_prompt` on MLX goes
through the text strategy (images stripped), so the preview is the text
template alone. `PromptPreviewResponse.unrendered_media` (sent, not shown) is
a different field from `dropped_media` (not sent), and both are painted: a
panel headed "what the model will see" that quietly omits the picture reads as
the image having been lost, which is the opposite of the truth. Providers
answer `render_prompt_represents_media` themselves (gguf True) rather than the
route switching on a provider name.

### Loader routing

Until plan W10 this picked a library: `MLXProvider.effective_loader`
(`providers/common/loader_routing.py`) resolved `"mlx-vlm"` or `"mlx-lm"`
from the config's `modalities` + `loader` fields. Every MLX model now loads
with mlx-vlm, the `loader` field is retired, and since v2.0.89 the answer is
one bool, `resolve_serves_vision` (`is_vlm`): vision iff the model declares
it and mlx-vlm registers the `model_type` (it degrades only on positive
non-support). The raw `vision` bool is a derived mirror of `"vision" in
modalities`. Modality description
(`model_importer.detect_modalities`: config `*_config` blocks +
`image_token_id` / `image_token_index` / `audio_token_id`...) is deliberately
separate from this library-aware routing.

The reported `vision` capability derives from it too (v1.79.43,
capabilities.py): the provider's image guard reads `is_vlm`, so reading the
checkpoint's declaration instead let `/v1/models` advertise images that a 400
then refused. One resolver for both surfaces is what makes them agree by
construction. `modalities` still carries the declaration; description and
served capability are different fields on purpose.

The library is on the wire as `engine.runtime` (v2.0.73; `effective_loader`
on the admin row from v1.79.31), and served vision as the `vision`
capability, derived via `serves_vision_for_config` so both answer for
unloaded models, which is what a live harness picking its arms needs. For
gguf the runtime reads `llama.cpp`, so one field names the engine on every
row.
Because it reads each model dir's `config.json`, the two admin read routes
that build a model response are plain `def` (threadpool), not `async def`.

### Prompt cache

(v1.75.0, Q7; the radix tree is deleted) The prompt cache is a per-model
single slot of immutable (state, meta_state) snapshots: extension continues,
divergence goes through mlx-lm's `trim_prompt_cache`, and non-trimmable layers
(hybrid ArraysCache, rotated windows) re-prefill rather than slice, so hybrids
are now correct, not "limited". Never store or hand out live cache objects:
arrays are immutable, objects are not, and a quarantined zombie generator
keeps mutating its own (that was live-verified process-poisoning). See
[providers_architecture.md](../wiki/providers_architecture.md) and the
[postmortems](./postmortems/).

The two engines' cache classes do not share a contract. mlx-lm folded
`meta_state` into `state` (#1778), and for a while the slot kept `state` alone
on that basis. mlx-vlm vendors its own cache module, whose `RotatingKVCache`
keeps offset and write index only in `meta_state`, so every gemma-4
sliding-window layer restored at offset 0: each follow-up's trim was refused
and reported as `trim_refused` (found through W5's cause field, 2026-09-23;
fixed v2.0.84, `_Slot.metas`). An extension on that restore would have
continued from the wrong position. Check both engines' cache classes before
trusting a round-trip, and prove it with the greedy chain probe
(`scripts/chain_probe.py`), not a unit test on one engine's class.
The wrong-position extension was not reachable in practice: on the pre-fix
code every chat flow (append, follow-up, continue, regenerate, thinking on and
off) diverged inside the stored tail and took the trim path, which refused, so
the cost was lost reuse, never a reply decoded from a wrong position.

The vision feature cache is keyed by the request's whole image list in order,
so adding one image to a conversation re-encodes every image in it. A
per-image key is part of W10 of
`plan_runtime_visibility.md` (retired, in git history). Two
things it got wrong until 2026-09-25 (v2.0.135):
- **It never ran for qwen3_5, the owner's daily vision family.** heylook
  cached features only for models with `encode_image()`, which qwen3_5 lacks,
  so every turn of an image conversation re-ran its tower while every test of
  the cache stayed green on gemma4. qwen3_5 now gets the cache as mlx-vlm's
  `vision_cache`/`_image_key` kwargs, and so does every other model
  (v2.0.141). v2.0.135 kept heylook's `encode_image` branch on a claim from
  the 2026-09-24 TODO that lfm2_vl, mimo_v2, minimax_m3_vl, molmo, molmo2
  and sam3 have `encode_image()` without reading `vision_cache`. An
  independent review's census of the pinned mlx-vlm (2026-09-25) showed the
  claim was read off method names, not the `Model` classes: only four models
  have `Model.encode_image`. gemma4, gemma4_unified and deepseek_v4 read the
  kwargs themselves, and heylook's pixels-only call was wrong for three of
  the four (deepseek_v4 takes patches plus a grid, minimax_m3_vl needs
  `image_grid_thw`, gemma4_unified needs `image_position_ids`). Check a
  census against the class the call site uses, not a grep for a name.
- **The key was the image URL.** A web link keeps its URL when the file behind
  it changes, so a URL key served the old picture's features. The key is now
  a hash of each loaded image's pixels (`image_content_key`).
The kwargs route has one cost: qwen3_5 syncs (`mx.eval`) on its tower output
before storing it, so an image-adding turn on a small model starts slightly
later; each follow-up turn then skips the tower. Record:
`internal/claude/vision_cache/`.

- **Historical `BatchGenerator` / `APCManager` path (v2.0.86–v2.0.468, retired).** Before MLX runtime decoupling, heylook ran `mlx-vlm`'s `BatchGenerator` and `APCCoordinator` with custom capture policies, `APC_MEMORY_SHARE` budget overrides, and carried monkeypatches (`PATCH_2356`, `PATCH_RESTORE_BATCH`, `PATCH_STORE_CHECKPOINT`, `PATCH_MTP_B1_WALK`, `PATCH_MTP_LEFT_PADDING`, `PATCH_QWEN4_MOE_MTP`). Those were retired in `v2.0.462`–`v2.0.478` in favor of `b1_runner` + `PrefixCacheStore`; only `bind_mtp_drafter` remains in `mlx_vlm_patches.py`.
- **The detokenizer.** mlx-vlm's BPE streaming detokenizer flushes only on a
  token that starts with a space, so a count, code or CJK text arrived in one
  lump at the end; the engine streams through mlx-lm's (vendored in stage 3
  as `providers/common/lm_detokenizer.py`, when mlx-lm left the dependency
  set). The smoke walk-away
  check caught it, as a false "truncated" verdict: the whole answer had been
  delivered in the final flush.
- **B=1 runner, CoW slice isolation, and deferred post-gen storage (`b1_runner.py`, `prefix_cache.py`, `v2.0.258` - `v2.0.261`).**
  - MLX slice views (`a[...]` and `a[..., :k, :]`) allocate no backing tensor copies and trigger Copy-on-Write isolation on future `__setitem__` updates, whereas bare Python aliasing (`b = a`) shares the mutated buffer in place. Calling `store()` on `KVCache` before generation bumps its refcount, so decode step 1's `__setitem__` CoW-duplicates the entire full-attention KV buffer across every layer and leaves two copies pinned (`prefill` + `post-gen`). `b1_runner` therefore defers non-recurrent snapshot storage to `finally:` (`cache_trim_tail = cur_off - n` for the prompt beside `trim_tail = 0` for `[prompt + gen]`), aligns `BufferedRotatingKVCache` headroom to `RotatingKVCache.step` (`_buffer_rotating_size`: `256` default via `_should_use_buffered_rotating`, keeping undrafted `gpt-oss` / `gemma3` and `0.32.4` on `RotatingKVCache`), monitors rotating layers lazily via `capture_rotating_fallbacks_before_evict` right before `_planned_drop` or wraparound (avoiding eager CoW snapshots under large `max_tokens` budgets), and compacts oversized chunk-prefill rotating views plus standalone oversized `KVCache` slices (e.g. aborted long generations, `allow_kv_compact=True`) on `_generation_stream()` via `compact_pending()` while leaving shared `[prompt]`/`[prompt + gen]` siblings zero-copy (`allow_kv_compact=False`).
  - **MTP natural-EOS post-gen commit (`v2.0.261`)**: `MTPBatch.step()` always commits `[prev_bonus, *raw_toks[:-1]]` into `prompt_cache` before returning `raw_toks`. Setting `stopped_mid_mtp_round = True` on every `round_finish == "stop"` silently skipped caching `[prompt + gen]` on every normal EOS-terminated MTP reply (missed by `max_tokens=64` benchmarks). `b1_runner` now records `stop_idx` inside `raw_toks`: bonus-token EOS commits with `postgen_cache_trim_tail = 0`, and mid-round draft EOS commits `[prev_bonus, *raw_toks[:stop_idx]]` with `postgen_cache_trim_tail = (len(raw_toks) - 1) - stop_idx` on non-recurrent caches.
  - **`PrefixCacheStore` headroom reserve (`v2.0.261`)**: `memory_reserve_bytes` was stored on `__init__` and unused in `v2.0.258`–`v2.0.259`; `_make_room_locked` now checks live Metal working-set headroom (`working_set - active_memory`) against `memory_reserve_bytes` and evicts oldest entries under pressure (incrementing `memory_evictions`). `b1_runner` also unions `model.config.eos_token_id` / `lm.config.eos_token_id` into its stop set (matching `BatchGenerator`) and guards `max_tokens <= 0`.
  - Because Gemma 4's template emits `<|thought>\n<thought|>` on the current open turn and strips it from closed assistant history, a multi-turn follow-up diverges several tokens before `N` (`min_match_len` past `sliding_window`). Retaining `_ROTATING_SLACK_TOKENS` pre-window tokens in rotating snapshots allows trimmed restores down to `min_match_len` without dropping to an earlier interior boundary. Hybrid recurrent `ArraysCache` layers (`min_match_len = N`) cannot trim backward, and templates such as Qwen3.5 likewise strip their `<think>\n\n</think>\n\n` open-turn suffix from historical assistant turns (`LCP < N - 1`), so `b1_runner._plan_chunk_stops` routes `has_recurrent` requests through `vlm_engine.capture_lengths` for near-end interval checkpoints alongside splitting the final token (`N - 1` + `1`).
  - `b1_runner` looks up `PrefixCacheStore` before calling `get_input_embeddings` so warm text-only prompts without extra kwargs or `get_rope_index` can embed `suffix_ids` alone when `to_dict()` contains only `inputs_embeds` / `per_layer_inputs`, and on Qwen 3.5 / Qwen4 (`_heylook_qwen3_5_suffix_embed` / `_heylook_qwen4_suffix_embed`) also skips full-sequence `get_input_embeddings` and `get_rope_index` on media-bearing prompts whose image/video spans all end inside the restored prefix (`qwen_media_suffix_only`, reusing `restored_rd` while keeping `vision_cached_images` telemetry exact). Per-request `mx.clear_cache()` in `mlx_provider.py` stays enabled: controlled pause tests showed the multi-turn idle TTFT cliff on macOS Apple Silicon occurs identically with or without `mx.clear_cache()` and even with pre-load `mx.set_wired_limit(working_set)` because macOS drops idle Metal clocks/residency after a few seconds of GPU inactivity (the same mechanism `llama.cpp` addresses with `GGML_METAL_RESIDENCY_KEEP_ALIVE_S`). `providers/common/metal_keep_alive.py` (`MetalKeepAlive`, `HEYLOOK_MLX_METAL_KEEP_ALIVE_S`) closes that gap on MLX with a bounded post-activity non-blocking `GenerationGate.try_acquire()` micro-pulse on a single persistent daemon thread (never exiting while the process lives, zero wakeups once the window expires or the model unloads). Short recurrent suffixes (`rem_len <= interval`) also skip periodic interval snaps in `_plan_chunk_stops` while preserving explicit system/media boundaries and `N - 1`/`N` snapshots, and `PrefixCacheStore` preserves complete `QSAKVCache.index_block_keys` slices across store, partial-prefix restore, compaction, and snapshot round-trips (`v2.0.354`, local measurements in `internal/log/log_2026-12-09.md`).
  - `BatchGenerator` + `APCManager` + `HEYLOOK_B1_RUNNER=0` + `kv_bits` were retired in Wave 1 of MLX runtime decoupling: every autoregressive MLX request runs on `b1_runner` + `PrefixCacheStore` (with `_OffsetStubCache` + Rank 0->1 sync on `PrefixCacheStore`, `AttentionSinkKVCache` + `RotatingKVCache(keep > 0)` support, `make_cache()` synthesis, graceful uncached B=1 when a model uses an unknown cache class, and fail-closed rejection of unsupported drafters in `MLXProvider._load_drafter()`). `MLXProvider.describe_observed()` reports `decoding.runner = "b1_runner"` and `cache.reuse_mode` (`cow_prefix` / `cow_prefix_recurrent` / `uncached`). Generic `mlx_vlm` imports are isolated behind `providers/common/mlx_vlm_adapter.py` (enforced by `tests/unit/test_mlx_decoupling_boundary.py`), and `generation_stream` / `wired_limit` are owned in `providers/common/mlx_stream.py`.
- **Qwen4: the chain probe's premise does not hold, and the reason is upstream's (v2.0.300).**
  `chain_probe.py` on the 35B came back with one hop diverging, with the
  restored run picking a token a fresh forward ranks below its top two by
  more than the one-quantum margin. That reads as a restore defect, and the
  QSA snapshot code was new that day. It was not one: the same token
  sequence fed through `language_model` with mlx-vlm's own `make_cache()`,
  no heylook runner and no prefix cache, gives final logits that move with
  the chunking (one chunk, `(N-1)+1`, token by token), far enough to flip
  the top token, and the hop diverges at the same token on the
  `BatchGenerator` fallback too. A restore resumes from state a
  token-by-token decode built, while a fresh run prefills in chunks, so the
  two are different chunkings before any cache code runs. The cause was
  then localized, and it is not a wrong path: it is rounding noise amplified
  by expert routing. Two prefill chunkings feed each MoE block inputs that
  agree to rounding, until one position where the router's margin between
  the last expert picked and the first one left out is a near-tie; the two
  runs pick different experts there and everything downstream parts. In
  float32 that first flip is many layers in and the outcomes collapse to a
  few discrete ones (one chunking equals token-by-token decode exactly, which
  also shows upstream's separate decode implementation agrees with its
  prefill path); in bf16, as shipped, the router's probabilities tie exactly
  at the boundary from the first layer on and most picks differ. So a greedy
  reply on this model is not unique, each variant is a legitimate output,
  and no amount of cache correctness makes fresh and restored text agree.
  A quantized linear's row output depending on how many rows share the call
  (bf16 only) is one source of the rounding difference, not the cause:
  forcing singleton arithmetic everywhere does not remove the sensitivity.
  Not compared: whether the Qwen 3.5 MoE models do the same at a smaller
  scale.
  What certifies a restore on this class is a comparison with the chunking
  held fixed: store the live cache, take it back, and compare every array
  and every following step's logits against a cache that just kept going.
  Run that way the QSA restore is exact under the indexer budget, past it,
  crossing it, after the stored cache kept decoding, on repeated restores
  and after compaction, with a control arm (one token moved between chunks)
  that differs. Records and the probes: the local, unversioned
  `internal/claude/qwen4/` (`chunking_q4.log`, `localize_q4.log`,
  `routing_q4.log`, `restore_exact_q4.log`, `restore_cow_q4.log`). The image
  case was checked for text equality only.
- **Prefix-scoped media salting (`PrefixMediaSalt`).** Single-hash image salting previously forced a full re-prefill whenever a turn added a new image. `PrefixMediaSalt` now salts each prefix length by the media spans ending within that prefix, so a turn adding a new image reuses the shared prefix up to the new image while still preventing collisions between different images behind identical placeholder tokens.

### Logits processor shape

A logits processor receives `(tokens, logits)` with logits shaped
`(1, vocab)`: mlx-lm passed `logits[:, -1, :]`, batch axis kept, and
mlx-vlm's engine passes the same shape.
`zeros_like(logits).at[tokens]` scatters along the size-1 batch axis, and MLX
does not bounds-check a Metal scatter, so it is silent memory corruption
followed by a mid-generation Metal fault and a poisoned process (v1.79.63,
presence penalty, gemma-4-26B). Unit tests with 1-D logits stayed green
against it.

### Tokenizers and stop tokens

Stop-token/eos resolution has the same dual-source trap as chat templates: a
model's full eos set can be split across tokenizer_config.json's
`added_tokens_decoder` and tokenizer.json's `added_tokens` (gemma-4's
`<turn|>` terminator lives only in the latter). Raw HF tokenizers also do not
absorb `generation_config.json`'s eos list, and mlx-lm's `stream_generate`
auto-wraps a raw tokenizer with only the single `eos_token_id`, which is why
`run_generation` wraps it itself (`ensure_gen_tokenizer`) with the full
resolved stop set; otherwise a model generates past its own end-of-turn.

(v1.79.66) MLX has two tokenizer shapes at generation time. mlx-lm's `load`
hands the text path a `TokenizerWrapper` whose streaming detokenizer (SPM/BPE)
was chosen from tokenizer.json; mlx-vlm's processor hands the vision path a
raw HF tokenizer (its own detokenizer sits unused on
`processor.detokenizer`). `run_generation` wraps the raw one via
`ensure_gen_tokenizer`, and a wrapper built without `model_path` takes
mlx-lm's default, `NaiveStreamingDetokenizer`: quadratic per line (it
re-decodes the current line on every token), and `text` is a read-only
property. `MLXProvider.load_model` therefore primes the wrapper with
`model_path` (mlx-lm's own loader picks the class), and
`continuation_detokenizer` seeds only a class with a settable `text`
(`_seedable`). v1.79.64 seeded unconditionally and raised inside the first
`next()` of every continuation on every mlx-vlm-routed model, behind a 48/48
browser run whose resume check had a legal early exit that reported green.

(v2.0.88) Since plan W10 there is one tokenizer shape: every model loads with
mlx-vlm, and the tokenizer is its raw HF one. The wrapper is gone with
mlx-lm. `generation_core.detokenizer_source` builds the vendored class
`lm_detokenizer.detokenizer_class_for` picks from tokenizer.json on that
tokenizer, primed at load with `model_path`, and the stop set is the
provider's own, resolved once at load and checked in `vlm_engine`'s loop. The
Naive-default and `_seedable` lessons above still hold for that source.

(v2.0.88) `BaseProvider.get_tokenizer` took `processor._tokenizer` first, a
branch for mlx-lm's wrapper (whose `_tokenizer` was the HF tokenizer). Under
mlx-vlm a text model's "processor" IS the HF tokenizer, and its `_tokenizer`
is the Rust backend, which resolves no eos ids: from v2.0.86 Qwen3-0.6B ran
every reply to its budget. Nothing noticed because every smoke check
accepted `max_tokens` as an ending, and the population run checked "loads
and answers". Smoke now asserts a one-word reply ends on `end_turn`.

mlx-lm's `TokenizerWrapper.apply_chat_template` silently injects
`enable_thinking=True` when the kwarg is absent. The kwarg is the cross-model
thinking control: transformers forwards extra apply_chat_template kwargs as
template variables (Qwen3 renders `<think>`, gemma-4 renders thought channels;
others ignore it), and "template references enable_thinking" is the
thinking-capability signal.

### Reasoning parsers

`reasoning_parser.py` has six routing parsers (harmony/gemma/recipient
channels, Inkling's message frames, `<think>` markers, pass-through) that never strip anything themselves;
declared-specials stripping is one wrapper, `StripSpecials`, composed over the
selected parser by `select_reasoning_parser`, and only when the model declares
specials, so a bare parser is the no-strip case. Its rolling holdback is sized
by the strip set, not by any parser's own control tokens, and is prefix-set
based because declared specials are not all `<`-shaped (Mistral's `[INST]`
family). Behaviour is pinned by properties, not just examples
(`TestParserInvariants`): output is invariant to how the stream was chunked,
and text carrying no structural tokens survives intact. Both 2026-07-23 parser
bugs were violations of those two properties. Design record:
[parser_strip_unification.md](../parser_strip_unification.md).

Inkling 2's tool call is a whole message frame
(`<|message_model|>NAME<|content_invoke_tool_json|>{...}<|end_message|>`), and
mlx-vlm's `inkling` extractor finds a call by the frame's open and end tokens.
On first load (v2.0.285) the strip removed both, because the preserve set kept
only `<|content_invoke_tool_json|>`, so the call reached the user as
`get_weather<|content_invoke_tool_json|>{...}` text with `stop_reason:
end_turn`. A preserve set has to hold every token the parser module's own
`tool_call_start`/`tool_call_end` name, not only the marker the template
detection keys on.

The engine-mirroring jinja environment (`chat_template_files._engine_environment`)
has to parse every tag the engines register. transformers registers
`{% generation %}`; without it, Inkling 2's template did not compile in the
mirror, so thinking-depth detection reported no depth control (the
`reasoning_effort` capability went missing) and prefix stability read
"unknown", while the model itself rendered fine in mlx-vlm. A template
that fails only in the mirror fails silently: every reporter treats "does
not compile" as "no controls".

Prefilling `<think>` templates (Qwen3.5/Qwen3.8/Qwen4) already close an empty
`<think></think>` block when thinking is disabled or on non-resuming
continuations, so `select_reasoning_parser` passes `allow_open=False` to
`HybridThinkingParser` to stop literal `<think>` mentions in prose/code from
reopening reasoning mid-reply, while `strip_leading_open=True` strips a stray
echoed `<think>` only at byte 0 of a freshly prefilled thinking turn. Qwen4's
line-anchored XML `<tool_call>` format routes through `Qwen4ToolStreamFilter`
in `tool_calling.py` so partial tags and malformed tool blocks never leak raw
markup into text deltas.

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
the tokenizer under force: mlx-vlm's `get_chat_template` reads
`processor.chat_template` first (transformers fills it from a
`chat_template.json`), so a tokenizer-only install is read, installed,
reported successful and never used on the vision path, with every text-model
check green.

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

Perf numbers have been honest since v1.34.1: recorded tok/s is native mlx-lm
`generation_tps`, TTFT and tok/s exclude queue-wait (its own `queue_wait_ms`
field), and trends are success-only.

### MTP rejection sampling and rotating cache

Three non-obvious failure modes surfaced while profiling Gemma 4 MTP speculative
decoding across dense and MoE targets (`v2.0.249`, `gemma4_runtime.py`,
`mlx_vlm_patches.py`, `samplers.py`):

- **Batched `(N, V)` categorical sampling breaks per-token RNG and exact matching
  collapses non-greedy acceptance.** Passing 2D logprobs `(N, V)` to a single-row
  `mlx_lm` sampler evaluates `mx.random.categorical` once over row vectors instead
  of sequential draws, desyncing acceptance whenever `temperature > 0`; meanwhile
  exact `x_draft == x_target` rejection throws away valid high-probability drafts
  even when draft distribution `q` agrees closely with target distribution `p`.
  `samplers.build` therefore exposes `_heylook_greedy` and `_heylook_spec_probs`
  (temperature -> `top_p` -> `min_p` -> `top_k` -> softmax, shared with
  `sampler` via `_scale_and_truncate`), `_HeylookGemma4DraftModel.draft_block`
  always clears stale `_heylook_pending_draft` on entry before attaching fresh
  `(draft_tokens, q_probs)`, and the stateless `speculative_verify.py` core
  (`verify_speculative_round`, extracted in `v2.0.462` replacing `PATCH_MTP_B1_WALK`)
  runs fused Leviathan rejection sampling
  (`(u * q_sel) >= p_sel` with residual `max(p - q, 0)`), falling back to
  sequential per-position `sampler(logprobs[pos:pos+1])` whenever `q_probs` are
  absent on non-greedy requests.
- **Rotating KV transaction deep-copies and commit kernels scale linearly past
  `sliding_window`.** Upstream `_RotatingCacheTransaction` copied full
  `BatchRotatingKVCache` key/value buffers before every verify pass and launched
  upstream's `commit_rotating_prefix` copy kernel on partial acceptance once
  `offset > max_size`. For single-row unpadded `B=1` verification with a single
  append step of length `length`, `_FastB1RotatingTransaction`
  (`_bind_speculative_verify_hidden` in `gemma4_runtime.py`) clones only
  non-KV scalar/padding attributes up front and commits `1 <= keep <= length` via
  O(1) tail slice (`cache.keys[..., :new_idx, :]` + index updates), aborting and
  replaying the saved prefix only on `keep == 0`, ragged batches, or multi-step
  updates.
- **Contiguous-output assumption when fusing QKV.** Splitting a concatenated QKV
  projection along trailing axis `-1` produces non-contiguous strided views that
  force implicit Metal copy kernels before `.reshape(B, T, H, D)`, adding overhead
  rather than saving memory traffic. Keep separate Q/K/V projections unless the
  kernel writes disjoint contiguous head slices directly.
- **MLX sampling applies temperature before `top_p` / `min_p` / `top_k` (`v2.0.287`).**
  `mlx_vlm.sample_utils.make_sampler` runs `apply_top_p` and `apply_min_p` at
  unscaled `T=1.0` before `categorical_sampling` divides by `temp`. On peaked
  logits where the top token already holds `>= top_p` mass (such as Inkling 2
  Mini under `GLOBAL_SAMPLER_FLOOR`'s `top_p = 0.95`), `apply_top_p` masked
  every alternative to `-inf` and turned any higher `temperature` into a no-op;
  it also left raw-logit drafter callers (`dspark.py`) vulnerable to float32
  `exp()` overflow inside `apply_top_p`. `providers/common/samplers.build`
  therefore runs `_scale_and_truncate` (`float32` scaling by `1 / temp`, then
  `logsumexp` normalization before `apply_top_p`, then `apply_min_p` and
  `apply_top_k`) for both `sampler` and `_heylook_spec_probs`, matching
  `mlx_vlm.sample_utils.top_p_sampling`, HuggingFace transformers, and vLLM
  while preserving coupled Gumbel-max RNG sync across raw-logit drafters and
  logprob target verification.
- **Cross-family `bind_mtp_drafter` and `_seed_token` capture.** Non-Gemma MTP
  drafters (`qwen3_5_mtp`, `glm_moe_dsa_mtp`, `ernie5_5_mtp`, `inkling_mtp`) do
  not use `_HeylookGemma4DraftModel`. `mlx_vlm_patches.bind_mtp_drafter` wraps
  each loaded `kind == "mtp"` drafter instance via a cached dynamic subclass so
  `prefill_from_target_hidden`, `accept_verified_tokens`,
  `accept_verified_tokens_batch`, and `draft_block` capture `_seed_token` and
  per-step draft distributions into `_heylook_pending_draft`, enabling universal
  single-row `speculative_verify.verify_speculative_round` Leviathan rejection
  sampling across all MTP architectures even without `_heylook_gemma4_runtime`.
- **Per-position stateless MTP penalties (`_heylook_mtp_safe`) vs. stateful
  blocking.** Because `SpeculativeGenerationBatch` takes no `logits_processors`,
  forwarding `repetition_penalty` and `presence_penalty` (`_heylook_mtp_safe`,
  preserved through `generation_core.generated_only`) requires evaluating each
  penalty sequentially against `gen_history + draft_list[:pos]` at every verify
  and resampling position `pos` inside `speculative_verify.apply_mtp_penalties`
  (with `bg_kwargs["greedy_sampling"] = False` while `_heylook_greedy` keeps
  greedy semantics intact). Stateful or structured processors (grammars, JSON
  schemas, regexes, logit biases) and non-MTP drafters remain gated off by
  `vlm_engine.drafting_blocker`.
- **Axis-2 slack buffering on `BatchRotatingKVCache` regresses SDPA and triggers
  CoW.** Extending `BatchRotatingKVCache` past `sliding_window` with an
  in-memory slack tail so `keys[..., win_start:_idx, :]` slices inside attention
  forces implicit contiguous copies in `mx.fast.scaled_dot_product_attention`
  across sliding and drafter layers and triggers MLX copy-on-write copies when
  `shared_kv_sink` views alias the buffer, losing to `_FastB1RotatingTransaction`'s
  O(1) tail-slice prefix commits (measurement in
  `internal/claude/perf/gemma4_mtp_v20250_2026-11-16.md`).
- **Default `draft_block_size = 4` stays optimal on MoE (`gemma-4-26B-A4B-it-8bit`).**
  Raising `block_size` into `5..7` crosses the 4-row `SwitchGLU` `gather_qmm`
  tiling boundary across MoE layers, slowing short and medium prompts without
  offsetting acceptance gains (sweep recorded locally in
  `internal/claude/perf/gemma4_mtp_v20250_2026-11-16.md`).

- **`BufferedRotatingKVCache` inherits from `RotatingKVCache` (`gemma4_runtime.py`, `gemma4_vision.py`, `v2.0.258`).**
  Upstream `BufferedRotatingKVCache` subclasses `RotatingKVCache`, so `isinstance(c, cs.RotatingKVCache)` in `_bind_speculative_verify_hidden` caught it and wrapped it in `_RotatingCacheTransaction`, whose `commit_rotating_prefix` returns `False` for subclasses and falls back to buffer copies/replay. Checking `not (isinstance(c, BufferedRotatingKVCache) and getattr(c, "keep", 0) == 0)` routes `BufferedRotatingKVCache` (`keep == 0`) to `SpeculativeCacheTransaction`'s O(1) `trim()` rollback while keeping plain `RotatingKVCache` on `_RotatingCacheTransaction`. In `gemma4_make_masks`, `use_bidirectional_attention` (`unpadded_b1`) must still gate `is_buf_rot and n == 1`, while keeping `not is_rotated` out of `native_window_bound` because both `RotatingKVCache._update_concat` and `BatchRotatingKVCache._update_concat` restore chronological order via `_temporal_order()` before SDPA runs on `N > 1` verification past `sliding_window`.

### Qwen4 hyper-connection verify

- **A two-position verify cost nearly two decode steps, and the MoE experts
  were not why (`qwen3_5_runtime.py`, `bind_qwen4_hc_verify`, v2.0.302).**
  Drafting on Qwen4 35B-A3B was slower than not drafting, and the first
  reading blamed fan-out across the experts. Timing one verify by component
  put nearly all of the jump from one position to two in the hyper-connection
  step, with almost nothing added from two positions to four: a fixed cost,
  not one that grows with tokens. Upstream's verifier sends every projection
  through exact-arithmetic kernels once there is more than one position, so
  that a verify reproduces sequential decode. The hyper-connection has three
  small projections; two of them fail the shape guard of upstream's fast
  kernel and take its singleton `gather_qmm` route, and the per-call overhead
  is paid on every hyper-connection of every layer.
- **MLX's own quantized matmul is already row-exact there, and upstream's
  dispatch was the one that drifted.** With the three projections left on the
  layer's own call, a verify matched sequential single-token decode bit for
  bit: hidden states, greedy tokens and the cache left behind, at every
  verify width, on short contexts and past the sparse-attention budget, and
  on every captured projection call. Upstream's dispatch did not always: on
  one reply it left hidden states off sequential decode at two positions
  (same greedy tokens there), and the drafted reply parted from the undrafted
  one later, as the chunking entry under Prompt cache says any rounding
  difference on this model can.
- **Why the guard is a measurement and not a rule about widths.** Which Metal
  kernel MLX picks for a quantized matmul depends on the row count, the
  layer's shape and bit width, and the GPU generation (`dispatch_qmm_t` in
  MLX's `backend/metal/quantized.cpp`); a per-row kernel is row-exact and the
  others are not. A parallel session's first guard was a fixed row limit read
  off the result; the source says the limit moves with the machine and the
  build. So `_qwen4_hc_exact_rows` checks every hyper-connection module of the
  loaded model, each row through upstream's single-token path against the
  rows together through the plain path, and stamps the widest width that
  passed. The wrapper takes the plain path only for a stamped module, one
  batch row, at a width within the stamp; anything else, an unquantized
  checkpoint included, stays on upstream's dispatch. Sending every projection
  of the forward through the plain path is faster still and is not exact from
  four positions up, which is why the binding stops at the hyper-connection.
- **Qwen4 MoE stacked-expert command-buffer flushes, QSA short-skip, and DFlash2 vs. fused-MoE MTP (`qwen4_moe_kernels.py`, `qwen3_5_runtime.py`, `dflash_runtime.py`, `speculative_session.py`).**
  - Passing full stacked `(E, ...)` expert tensors to custom Metal kernels crosses MLX's command-buffer byte threshold twice per MoE layer and triggers synchronous flushes mid-forward. Passing verified offset-0 single-expert views (`_verified_one_expert_view` in `gemma4_runtime.py`, verified for `buffer_offset == 0` / zero-copy aliasing before binding) lets `qwen4_moe_kernels.py` fuse routed + shared MoE decode and verify (`1..16` rows) into 2-3 row-exact launches without flushing; `MTPBlockSizer` (`HEYLOOK_MTP_ADAPTIVE_BLOCK`) was retired in Wave 0 after `perf_ab` showed fixed `bs=3` beat adaptive `bs=4` / `bs=1` probing on short Qwen4 MTP decode (`internal/claude/perf/qwen4_track2_ab_2026-12-12.json`).
  - On `Qwen4-35B-A3B` with causal sliding-window `DFlash2` (`dflash_runtime.py`), target captures must read the next layer's `attn_hyper_connection` mixed input after any optional PLE (`next_attn`, matching SGLang training) across multi-token prefill, 1-token prefill tails (temporarily bypassing `_batch_invariant_decode`), and `_heylook_verify_dflash`, while keeping `self.model._position_ids = None` cleared on every step and resetting `BufferedRotatingKVCache` state when a chunk exceeds the sliding window. In `perf_ab` (`internal/claude/perf/qwen4_dflash2_ab_2026-12-12.json`), 4-bit linear quantization (`HEYLOOK_DFLASH_QUANT=4`) and `_DFLASH2_CONV_KERNEL` both improved DFlash2 speed and memory, and `bs=4` avoided Qwen4's `T=5` dense verify SDPA fallback on long prompts (`_heylook_qsa_sdpa_rows` covers up to `T=4`), while fused-MoE MTP (`bs=3`) remained faster overall on open-ended stochastic prose because its per-round draft+verify cost is lower; DFlash2 stays supported on `b1_runner` as an opt-in drafter while MTP remains Qwen4's default.
- Records (local, unversioned): `internal/claude/qwen4/` `step_profile_q4.log`,
  `hc_linear_bench_q4.log`, `verify_variants_q4.log`, `hc_exactness_q4.log`,
  `drafted_divergence_q4.log`, `bound_q4.log`, plus
  `internal/claude/perf/qwen4_track2_ab_2026-12-12.json`,
  `internal/claude/perf/qwen4_dflash2_ab_2026-12-12.json`, and
  `internal/claude/perf/gemma4_experts_view_ab_2026-12-12.json`.

### Loop Contrastive Decoding (`loop_cd.py`, `v2.0.288`–`v2.0.292`)

- **Post-coda contrast vs. pre-coda on SparseMoE codas.** Extrapolating hidden states before a looped model's coda layers works on dense codas, but Inkling 2 Mini's six coda layers are 128-expert SparseMoE + `AttentionResidual` + `ShortConv`; perturbing `h` before the coda switches discrete experts and scrambles the induced logit shift (near-zero or negative cosine against orthogonal LoopCD-Logits; lab record in `internal/research/inkling_loop_lab/`). Running the reference pass (`R - 1`) through the coda layers and contrasting afterwards recovers orthogonal alignment while Eq. 4 top-2 margin gating plus the `alpha` plausibility floor prevent multilingual vocab tail leaks and thinking starvation.
- **Evaluate `href` inside `start_speculative_cache` before `abort()`.** `forward_loop_contrast` runs the reference pass against the live pass-`R` coda caches inside `start_speculative_cache(coda_caches, seq_len)` so no parallel coda cache is maintained and cross-request prefix caching (CoW/APC) stays bit-identical to native pass `R`. `mx.eval(href)` must run *before* the context manager exits and calls `abort()` so lazy buffers cannot be invalidated by a cache whose rollback mutates state in place.
- **Batch `[h3_last, hr_last]` into one `_logits_from_norm` call.** Inkling's `_logits_from_norm` caches a wide FP32 projection and takes its fast path whenever `B * T <= 15`. Calling it twice per decode step streams the entire unembedding matrix twice; concatenating `[h3_last, hr_last]` along the sequence axis (`T = 2`) computes both logit vectors in one bandwidth pass with identical math.
- **Exempt special control tokens from contrastive adjustment.** Contrasting special message-frame and EOS tokens (derived from the tokenizer's `all_special_ids`, `added_tokens_decoder`, and `eos_token_id` via `collect_control_token_ids`) can suppress or distort turn-ending transitions when pass `R - 1` assigns different logits to structural tokens. `forward_loop_contrast` keeps native pass-`R` logits on those IDs while still applying the `alpha` plausibility mask.

### MLX activation & CoT steering hooks (retired)

`weight_patch.py`, `cot_thermostat.py`, and LLM `steering_axes.py` were retired in `v2.0.403` after blind held-out evaluations stayed flat against plain `presence_penalty`, `temperature`, and graceful `thinking_budget_tokens` (`ThinkingPhaseSession` / `make_phase_session` moved to `layer_cd.py`; `/v1/messages` `steering` returns `422`). TTS `prosody` steering (`/v1/audio/speech`) and `#/anatomy` remain active.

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

The 2026-12-11 kernel pass found each failure the kernel bar in
`.claude/rules/mlx.md` now names. `PATCH_GDN_PACKED` had been re-verified and
kept for months on the strength of its own A/B, but it patched the shared
`mlx_vlm.models.gated_delta` module, and every registered gated-delta model
(Qwen 3.5, 3.8, 4) runs the `qwen3_5` module, which had carried its own packed
kernel since mlx-vlm `d13bd3cc`. A real forward made zero calls into it. The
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
`DENSE_PREFILL_MIN_ROWS`; decode and verify rows stay on `quantized_matmul`,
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

Two traps to avoid repeating: never apply this chunking to `D=256` sliding
layers (stock native `window_size` SDPA beats looping there), and note that
`Gemma4AssistantDraftModel` intentionally leaves `prefer_requested_block_size`
unset so `effective_mtp_block_size` keeps `block_size=4` unless acceptance hits
the cap-hit threshold (fixed wider blocks regressed short decode in the
unclamped sweep). On PyPI MLX `0.33.0` without `#5155`, `D=512` at short
context stays unfused regardless of chunking, so the unit test gates its BF16
error assertion on MLX `>= 0.34`. Records: `internal/log/log_2026-12-20.md`
and `data/perf/ab_gemma-4-31B-it-qat-4bit-g32_d512_chunk_20261220.json`.

## Repo conventions

### Hand-copied constant lists

A hand-copied constant list is a defect with a delay, not a style issue. This
repo already derives rather than copies: the reload set, the import allowlist
and `/v1/admin/model-options` all come off `effect` metadata precisely because
a hand-written second copy drifted. Three more copies drifted in one session
(2026-08-17): `conversation_generate_api._SAMPLER_KEYS` was a copy of
`samplers.REQUEST_SAMPLER_FIELDS` and silently dropped `reasoning_effort` on
the only surface that generates server-side; the resolved-path identity rule
existed in three places; and the reasoning-effort `Literal` union in three
more. The failure is silent in every case.

### Enforced rules and the .claude allowlist

`.claude/` is local by default with a per-file tracked allowlist (2026-07-26,
pruned 2026-09-23). A bare directory negation in `.gitignore` would silently
publish future files, which is why tracking a new file needs both the
negation and the pre-commit hook's `ALLOWED_PATHS` entry. Files inside a
tracked skill dir track by default; that is the publish-intent boundary, and
deliberate. As of 2026-09-23 the tracked files were `.claude/settings.json`
and the dev-server and eval-ab skills.

Repo rules are enforced, not reminded (2026-09-23). hookify is retired: its
plugin had been disabled and all four of its rules were silently dead, which
let eight positional `Field` defaults back in. A reminder nobody can see
failing is not a control.

### Docs layout

CLAUDE.md carries mechanisms; status lines there rot into being actively
wrong. The perf-distrust note did exactly that within a day. The release
bookkeeping rule (bump `__version__` with the CHANGELOG entry) exists because
the version was hardcoded-stale for weeks before 2026-07-20.

### Engine pins and dependencies

Root venv: plain `uv sync` has been the whole story since v1.39.17. uvloop and
cachetools are core deps; questionary was retired 2026-07-28 with config_tui;
pyturbojpeg and xxhash were dropped 2026-08-18 (both only flipped a status
flag, never called); build/twine were dropped 2026-08-18 (`uv build` /
`uv publish` cover both).

The MLX engines are committed git pins (owner decision 2026-09-05, v1.79.69):
`[tool.uv.sources]` pins mlx-lm and mlx-vlm to exact upstream SHAs. `rev =`,
never `branch =`, because a branch pin moves under a plain
`uv lock --upgrade` and the manifest stops saying what it depends on. The
reason is that mlx-lm is release-starved (PyPI's newest was five months old,
with the behaviour the server is written against sitting unreleased on main),
and the ecosystem posture has said "SHA-pin rather than wait" all along.
`scripts/guard_stable_channel.sh` originally blocked every git pin by default so
a trying-things `branch = "main"` pin in the working tree could never land by
accident. On 2026-11-15 (v2.0.247), the guard was briefly relaxed for exact
40-hex `rev` git pins, and on 2026-11-20 (v2.0.261, owner decision) public
`pyproject.toml` and `uv.lock` moved back to clean PyPI releases (`mlx>=0.32.3`,
`mlx-vlm>=0.8.0`, zero external git SHAs in public git history). Local
bleeding-edge upstream tracking for all three engines now lives outside the repo
under `~/.heylook/` (`build_llama.py` -> `~/.heylook/llama.cpp`,
`build_mlx.py` -> `~/.heylook/mlx/overlay` and `~/.heylook/overlays/<pkg>`
(`sync_overlay.py` was folded into `build_mlx.py` in `v2.0.270`), auto-discovered by
`mlx_overlay.activate_all_overlays()`
with automatic stand-down once `.venv` PyPI is strictly newer. `guard_stable_channel.sh`
once again blocks external git sources in staged `pyproject.toml`/`uv.lock`
unless `HEYLOOK_ALLOW_CHANNEL_COMMIT=1` is set (`tests/unit/test_guard_stable_channel.py`).

"Up to date" is not "it compiles" (2026-12-09, v2.0.369). v2.0.367 marked the
`MetalToolchain` item done after `build_mlx.py` ran, but the recorded mlx
revision had not moved, so `mlx_is_up_to_date` skipped the C++ build and no
Metal kernel was compiled; only `xcrun metal -v` had run. `--rebuild` would
not have settled it either: it reused the incremental CMake tree (unchanged
objects and `mlx.metallib` were not rebuilt; v2.0.441 changed that, below) and it
re-stages over the overlay a running server has loaded. `--clean` forces a full
compile but also re-stages.
`--verify-compile` builds the recorded rev (or `--rev`/`--pr`) in a throwaway
`git worktree` with an empty build tree, imports the wheel from a temp dir, and
deletes it, so a toolchain claim rests on a real compile and the live overlay,
manifest, checkout and `.venv` are left as they were.

A toolchain update never reaches the kernels in an existing build tree
(2026-12-14, v2.0.441). After the macOS and Xcode 27.3 update, a bare
`xcodebuild -downloadComponent metaltoolchain` installed the toolchain for the
previous Xcode build; the active Xcode reported its own as uninstalled and
`xcrun metal` refused to run. The download pinned with `-buildVersion <Xcode
build>` fixed it. The owner's next `build_mlx.py --rebuild` recompiled the C++
but kept every `.air` and `mlx.metallib` from an older Metal compiler: MLX's
kernel build steps depend on their `.metal` sources and headers only
(`mlx/backend/metal/kernels/CMakeLists.txt`), so neither a new compiler nor a
new SDK reruns them. The kernels still matched the CPU on the GPU, so this was
a provenance gap, not a wrong result. `build_mlx.py` now records the Xcode
build, Metal compiler version and SDK in the manifest and treats a change as
out of date, building from a fresh tree; `--rebuild` always builds from a fresh
tree (wheels kept); and `metal_toolchain()` stops before any compile with the
pinned download command when `xcrun metal` cannot run. `scripts/setup.py`
offered (and could auto-run) the same bare download; since v2.0.442 it imports
`build_mlx.metal_toolchain_download_cmd` and pins it to the build of the Xcode
its fix makes active, or asks for a rerun when that build cannot be read yet.

The CoreAI worker shipped with code-coverage instrumentation (2026-12-14,
v2.0.443). Checking the post-27.3 rebuild of `heylook-coreai-worker` found
`__llvm_prf_*` and `__llvm_cov*` sections: every target, dependencies
included, compiled with `-fprofile-instr-generate -fcoverage-mapping`, and the
worker wrote `default.profraw` into its cwd on exit (the server runs it in a
temp work dir it removes, so nothing piled up). No scheme or manifest asked for
it: `heylookitsanllm-macos` has a test target, and Xcode's auto-generated
package scheme then builds a plain Release `xcodebuild build` with coverage. A
one-file package reproduces it with a test target and not without.
`-enableCodeCoverage NO` is refused outside `test` and
`CLANG_ENABLE_CODE_COVERAGE=NO` changes nothing; `CLANG_COVERAGE_MAPPING=NO`
removes it, and `build_coreai_worker.py` now passes it and refuses to stage a
binary that still has those sections. The same check found the worker's
LC_BUILD_VERSION reading `sdk 27.2` under Xcode 27.3: the Swift driver's link
step calls clang without `SDKROOT`, so clang records the deployment target as
the SDK version. The compile and link used the 27.3 SDK; only the label is
wrong, and it is not ours to fix.

(v2.0.88) mlx-lm is no longer a dependency: plan W10 moved every MLX model
onto mlx-vlm's engine. Its streaming detokenizer is vendored, because
mlx-vlm's BPE one holds space-free text. Samplers come from mlx-vlm's
`sample_utils`, which gave identical results to mlx-lm's on seeded runs of
every knob heylook sends. mlx-vlm is the one pinned engine. protobuf left the
lock with mlx-lm: every MLX model here ships a `tokenizer.json`, and a
sentencepiece-only checkpoint would now fail at load with transformers naming
protobuf.

Carried upstream fixes (v2.0.185–v2.0.468, mostly retired). Earlier `BatchGenerator` carries (`PATCH_2356`, `PATCH_RESTORE_BATCH`, `PATCH_STORE_CHECKPOINT`, `PATCH_MTP_B1_WALK`, `PATCH_MTP_LEFT_PADDING`) and `PATCH_QWEN4_MOE_MTP` were retired in `v2.0.462`–`v2.0.468` (native in `mlx-vlm 0.8.5` + `b1_runner`), leaving only `bind_mtp_drafter` in `providers/common/mlx_vlm_patches.py`. The durable lesson from those carries: any carry wrapping an upstream site needs a test asserting the upstream site still calls the wrapped method, so upstream refactors cannot silently orphan it.

MLX speculative decoding (v2.0.187+): `b1_runner` supports native MTP and DFlash drafters (`MLXProvider._load_drafter()` fails closed on unsupported drafter types before quantization or target binding, `v2.0.496`). A round delivers several tokens per step, so stop-token checks must inspect every token in the round rather than only the last token, and `laguna` is both a real `mlx-vlm` model and a key in the drafter map, so drafter detection cannot rely solely on `model_type`.

Distributed MLX pipeline `B=1` undrafted contract & chunked-prefill `Recv` anchor (v2.0.497): `mlx_pipeline.py` runs strictly `B=1` and undrafted when `world_size > 1` (`MLXProvider._load_drafter()` sets `drafter_skipped`, and `vlm_engine.drafting_blocker_info` returns `"pipeline_parallel"`), pruning cross-rank speculative opcodes and dead `BatchGenerator` stub methods. During `b1_runner` chunked prefill, `logits` is discarded and only `[c.state for c in prompt_cache]` is evaluated; because Rank 0's final layer slot holds a zero-byte `_OffsetStubCache` (`state == []`), `_FinalStageRecvWrapper` must anchor `Recv(h)` onto Rank 0's last owned layer cache (`caches[end_layer - 1]`) via `weakref` (and `_coordinated_call` must re-anchor `_pending_recv` after `PrefixCacheStore.lookup_full()` restores a fresh stub) or MLX dead-code-eliminates `Recv(h)` and deadlocks the ring. Post-init `load_model()` failures send `CMD_UNLOAD_MODEL` so Rank 1 unwinds cleanly, and control-port transfers use bounded timeouts (`CONTROL_STREAM_TIMEOUT_S`).

Nested VLM configs and media boundaries (v2.0.247): on nested VLM checkpoints such as Gemma 4, `image_token_id` and `audio_token_id` live on outer `model.config` and `processor`, not on `language_model.config` (`TextConfig`), so media-token discovery must inspect all three to avoid splitting a contiguous bidirectional image span across a prefix-cache boundary.

The `optloop-lib` bench (itself retired in `v2.0.453`) existed because the
app-level optloop (retired 2026-07-06) bypassed the server code it claimed to
measure.

Out-of-repo MLX source builds (2026-11-19, updated v2.0.260). `pyproject.toml` and `uv.lock` keep
PyPI `mlx` and `mlx-metal` pins intact, while `scripts/build_mlx.py` (mirroring
`scripts/build_llama.py`) clones `ml-explore/mlx` to `~/.heylook/mlx`, checks out
a pinned rev plus optional `--pr` merges, builds a self-contained wheel containing
`mlx.metallib` / `libmlx.dylib`, and verifies `mlx.__version__` and Metal load
inside the canonical unpacked overlay at `~/.heylook/mlx/overlay`. Starting in
v2.0.260, `src/heylook_llm/mlx_overlay.py` runs in `server.py` and
`scripts/mlx_pipeline_worker.py` BEFORE first `import mlx` (so `server.py`
keeps `ModelRouter` lazy inside `main()`), picks up `~/.heylook/mlx/overlay`
(`$HEYLOOK_MLX_DIR/overlay`) automatically with zero config, honors
`$HEYLOOK_MLX_OVERLAY` overrides or `0`/`off`/`pypi` disable values, respects an
explicit `$PYTHONPATH` containing `mlx`, and automatically stands down to `.venv`
PyPI `mlx` on Python ABI mismatch or whenever `.venv` carries a strictly newer
PyPI release. Prefer `--overlay` when another `heylookllm` process or `pytest`
uses `.venv`; when `--install` is used intentionally, plain `uv run` auto-syncs
`.venv` back to `uv.lock` unless `--no-sync` or `.venv/bin/python` is used.

## Tests

### No make-it-fail-first rule

It was asked for twice (2026-08-17, 2026-08-28); the second time the ask was
explicitly "entirely", carve-outs included, because the habit had been
codified into CLAUDE.md, `tests/e2e/README.md`, `render.mjs` and
`plan_chat_orchestration.md` after being rejected, and then justified itself
on every read. The `/test-suite` skill that wrapped the backend run was
removed 2026-08-17; the legacy React app that carried a frontend unit suite
was deleted 2026-07-09.

The unit suites cannot certify templates, parsers, stop tokens or vision: the
2026-07-20 turn-overrun and thinking-leak bugs passed 1000+ of them, which is
why the behavioural eval bank exists.

### Live smoke and the RAM pre-flight

The browser suite drives the real frontend against a stubbed `/v1`, which
left the store's own rules and the generation lifecycle unverified; live
smoke talks to a real server and no stub at all. "Covered mlx" is a claim
about a config value, since `"mlx"` routes to two separate upstream repos
(mlx-lm text / mlx-vlm vision, separate release trains). "Served but not run"
prints differently from "no model of this engine exists", because the first
is the quiet one.

(v2.0.88) With mlx-lm gone, every MLX model's runtime reads mlx-vlm, and
classifying by runtime alone left an mlx-lm arm that was empty on every run:
a permanent UNCOVERED that people learn to skim past. The arms are now
mlx-text / mlx-vision / gguf. The MLX split is the served `vision`
capability, which is exact now that the retired `loader` field can no longer
make it disagree with `is_vlm`. The older-server fallbacks and their
"unconfirmable" bookkeeping went with it; a row with no runtime is
unclassified.

`scripts/dev_server.sh`'s RAM pre-flight sizes through `scripts/ram_report.py`,
which resolves a model through the same `discover()` / `merge_discovered()` the
router uses, so a discovered model sizes like an explicit one. It did not
until v1.79.44: it read models.toml alone, which is override-only, so
`--model <discovered-id>` refused to start with "not in models.toml?" on a
model the server serves. The related trap is worth more than the fix:
`ram_fit` returns 0.0 GiB for a path it cannot read, and 0 GiB clears every
ceiling, so a broken `model_path` printed `RAM pre-flight OK: ~0 GiB` and
exited 0, the gate waving through the exact case it exists to refuse. An
unsizeable model is now exit 2 with a reason, distinct from a memory refusal.
The same hole in the `/v1/admin/{id}/fit` route was closed in v1.79.56 (it now
422s through the shared `unsizeable_reason` predicate).

The release coverage standard is a Phase 4 standard, not a CI gate: there is
no CI here, and a gate nobody can run is worse than a rule somebody follows.
The standing Phase 3 gap, thinking depth on both MLX arms, exists because (as
of this writing) the only served MLX model advertising `reasoning_effort` is
gpt-oss-120b.

eval reports how many tasks ran on no model because its
`required_capabilities <= model_caps` filter is how a text-only `--models`
list ran zero vision tasks under a full green. `tests/helpers/engines.py`
replaced eval's own `fetch_models`.

### Browser E2E

The harness has no dependencies since v2.0.281. `tests/e2e/lib/cdp.mjs` starts
system Chrome and speaks the DevTools protocol with node's own `fetch` and
`WebSocket`, and a check is written against two primitives: run this function
in the page, and send this protocol call. The reason is an outage, not taste.
The suites were written against puppeteer's page object; v2.0.240 removed
`puppeteer-core` from `tests/e2e/` and left `launchBrowser()` throwing, and for
three weeks no browser check could start while `AGENTS.md`, the rules file and
two READMEs still named those suites as the frontend's checks. Two vendored
`marked`/DOMPurify updates landed in that window without the property check
that exists for them, and a frontend review (2026-11-24) found bugs the suites
could not have been run against. Keeping the suites would have meant a
puppeteer-shaped shim over the protocol (about thirty methods, request
interception, element handles), which is the same dependency rebuilt by hand,
so the owner chose to remove them and write checks natively. What was ported
and what was not is in `tests/e2e/README.md`; the paragraphs below this one
describe the removed suites and are kept as the record of why their checks
existed.

The E2E harness refuses to start when anything already listens on `E2E_PORT`
(v2.0.2), and that guard is load-bearing rather than tidy. The spawned child
loses the bind and exits, but that takes seconds, while readiness polls
`/v1/models` immediately: a stranger on the port answers, lists the model, and
every suite runs against it. Teardown then makes it self-perpetuating
(`stop()` returns early because our own child really did exit), so the
squatter captures the next run too. An orphan four releases stale was found
holding that port on 2026-09-06, and nothing in the output said so. A bind
test races the child for the port, which is why the probe connects.

The legacy `puppeteer-core` suites were retired in `v2.0.281` in favor of `tests/e2e/run.mjs` (dependency-free `node` + CDP) and `tests/e2e/ios-sim.mjs` (Mobile Safari via `safaridriver`, because Chrome emulation cannot reproduce iOS visual-viewport keyboard resizing). Keyed chat message-list reconciliation (ensuring open inline editors and drafts survive re-renders) was restored into `tests/e2e/run.mjs` in `v2.0.480`.

### Assertions aimed at strings the code never emits

An assertion aimed at a string the code never emits is indistinguishable from
a fixed bug, and it is the most-repeated own-goal in this repo. v1.79.79's URL
check matched `javascript:` against rendered HTML that says
`javascript&colon;`; v2.0.5's superseded-stream check matched the completion
line when the recovery line is what lands; v2.0.6 found the same check still
missing `MODEL_SWITCH_PREFIX` entirely and matching `still generating`
lowercase against a capital-S constant. The author of the code is the
worst-placed person to spot this in their own check, which is the argument
for an independent review pass rather than more self-checking.

Until the 2026-09-23 rewrite, CLAUDE.md's E2E paragraph also said "run it red
first -- a green here means nothing until you have seen it fail". That
sentence contradicted the standing owner rule that there is no make-it-fail-first
rule, carve-outs included (see [No make-it-fail-first rule](#no-make-it-fail-first-rule)),
so the rewrite states the lesson as "read the constant it is supposed to
match". The owner confirmed the same day that a self-administered red "never
works" here, and the optional-tool carve-out was removed as well. The remedy
for a check that asserts on the wrong string is an independent review pass.

### A tolerance sized to the signal, a case that reaches the branch (v2.0.391)

The Gemma 4 fused Experts check compared against upstream with an absolute
`5e-3` on outputs whose own magnitude was about twice that; a kernel that
dropped a routed expert moved the output by less than the tolerance and
passed. It now bounds the error in bf16 ulps of the output's magnitude and
counts fused-kernel launches, so a guard change that silently falls back to
upstream also fails. The sparse Leviathan check used one position where draft
and target agreed (no residual) and one where their supports were disjoint
(residual equals the target), so subtracting nothing from the residual passed
both. A case with overlapping supports now fixes the only valid bonus token.
Both were confirmed red under the matching mutation.

### MLX mocks and teardown crashes

A module-level `.start()` of an MLX `sys.modules` mock leaks mocks across the
whole session and fakes about 50 "Metal context" failures; that bug produced
the old pre-existing-failure allowlist.

The `gilstate_tss_set` interpreter-teardown crash needs the MagicMock MLX
tree, and reproduces model-free and pytest-free in a bare interpreter:
`import heylook_llm.api` under `patch.dict(sys.modules,
create_mlx_module_mocks())` aborts at finalization, while the same import with
real MLX exits 0, and the mock tree without that import exits 0. No stray
Python thread survives the import, so the foreign thread doing it was not
identified (timeboxed). Contract runs on Apple hardware no longer hit it at
all since `mlx_mocks` stopped patching there (v1.77.1); it remains a residual
on the mocked path.

Real-MLX failure poisoning: one `RuntimeError: [read] Unable to read from
file` inside the (since-deleted) embedding-provider test also took down an
unrelated test in another file, which passed the moment the first was fixed.
Its cause is worth knowing generally: `mx.load` is lazy/mmap-backed, so
`mx.save_safetensors` back over the same path without `mx.eval`-ing the loaded
arrays first corrupts them. It was latent in that test until mlx 0.32.1
surfaced it.

Invocation order used to be load-bearing (fixed v1.77.1, verified on Apple
hardware in both directions and each directory alone):
`tests/contract/conftest.py`'s session-scoped `sys.modules` MLX mock tore down
only at the end of the whole run, so contract-first left every later unit test
looking at MagicMock arrays (about 57 failures + 8 collection errors that all
passed in isolation). The fix is that `mlx_mocks` skips the patch when real
MLX imports (`helpers.mlx_mock.real_mlx_available`), because contract tests
drive FakeProvider and only ever needed the mock so imports would succeed
where MLX is absent. Narrowing the fixture's scope would not have sufficed: a
heylook module first-imported under the patch binds MagicMocks into its own
namespace permanently, since the module object outlives the patch. Where MLX
is genuinely absent, the session mock still applies and that residual
order-sensitivity stands, untestable from here.

Mocking optional probe paths breaks absent-dependency tests: mocking
`mlx_vlm.generate.diffusion` turned `_detect_diffusion`'s
returns-False-when-unavailable test from green to red.

### git archive is not isolation

The package is installed editable (`__editable__.*.pth` in site-packages), so
`import heylook_llm` resolves to this repo's own `src/` from any cwd.
Exporting a commit to a temp dir and running pytest there with the repo venv
therefore gives you that commit's tests against the working tree's source:
neither commit nor tree, and worse than either because it looks like the
strictest option available. It produced a confident "HEAD is green" and a
confident "HEAD is broken" ten minutes apart on an unchanged HEAD
(2026-09-08), where the failures actually belonged to a third session's
uncommitted work, and nearly stopped a push over a break that did not exist.
It is a live hazard here because parallel sessions are normal and someone
else's half-finished work is what gets imported.

The print of `heylook_llm.__file__` is not optional, and the second-order
failure is why: the setup step can fail silently. A sandboxed `mktemp -d` is
blocked, the `tar`/`cp` after it fails, and the probe still prints a confident
answer about the wrong tree. Verified in both directions.

## Embedding load: private MLX buffers cross threads too

The first live EmbeddingGemma 2 text request failed with “There is no Stream(gpu,
1) in current thread” even though load evaluated `model.parameters()`. Upstream's
rotary frequencies are private module state and are excluded from `parameters()`.
Loading and inference leased different persistent workers, exposing the remaining
lazy graph. The embedding loader now materializes all arrays in `model.state` on
the loading worker. This is an ownership boundary, not a replacement architecture
or an upstream model patch. A real-Metal cross-worker check uses a private lazy
buffer so a parameters-only implementation fails.

## Windowed video embeddings: short-clip frame budgets at 4 fps

`providers/video_windows.py` decodes a video once at `4 * fps` (`4 fps` for
EmbeddingGemma 2, whose `video_processor` specifies `fps = 1` and
`max_frames = 32`) when `sampling="content"` is requested, so outlier selection
has sub-second candidates between 1 fps anchors. Before `v2.0.243`,
`pick_content` began with `if len(idx) <= max_frames: return idx` using the full
`32`-frame ceiling regardless of window duration. Any clip or trailing window up
to `8` seconds (`<= 32` decoded frames at `4 fps`) bypassed content selection
entirely and fed all `4 fps` frames into a processor calibrated for `1 fps`
(`4x` temporal density, `4x` vision soft tokens, and shifted window vectors vs.
whole-video embeddings). `pick_content` now scales the per-window budget to the
window's duration (`min(max_frames, max(2, ceil((hi - lo) * fps)))`), falls back
to all candidate frames in the window when a short window has `< 3` anchors, and
`VideoWindows.sampling` defaults to `"fps"` so window vectors match the model's
training frame rate unless `"content"` outlier selection is explicitly chosen.

## CoW prefix slice views and AnyIO stream teardown across workers

Hit live on `gemma-4-26B-A4B-it-8bit` (`v2.0.266` -> fixed in `v2.0.267`) with
`RuntimeError: There is no Stream(gpu, 4) in current thread` at
`b1_runner.py:774` and `:1067` on every request following a client disconnect.
Two bugs compounded:

1. **False 1 ms worker quarantine under Starlette/AnyIO `CancelScope`**: when a
   streaming client disconnected mid-generation, AnyIO cancelled the response
   scope. In `streaming_utils.async_generator_with_abort`'s `finally:`, the
   unshielded `await asyncio.wait_for(close_future, timeout=30)` immediately
   raised `CancelledError` (`BaseException`, bypassing `except Exception:`) in
   1 ms, quarantining a healthy `mlx-stream` worker (`Stream(gpu, 4)`) while
   `sync_gen.close()` continued running `b1_runner`'s `finally:` on that still-alive
   thread. `_await_worker_shielded` now signals `abort_event`, shields
   `close_future` inside `anyio.CancelScope(shield=True)` (absorbing pending
   task cancellations and re-applying them on exit), and tracks OS-thread
   completion via `worker_idle` so only genuinely wedged workers are quarantined.
   Non-streaming `/v1/messages` also moved off `asyncio.to_thread` onto
   `run_on_pinned_worker`.
2. **Unevaluated `Slice` views in `PrefixCacheStore`**: even after `mx.eval` on
   `prompt_cache`, slicing `c.keys[..., :end, :]` or `rope_deltas[...]` inside
   `with mx.stream(generation_stream):` creates a lazy `Slice` primitive bound
   to that thread's `new_thread_local_stream` (`Stream(gpu, 4)`). Because the
   quarantined worker stayed alive, `Stream(gpu, 4)` stayed owned by that thread
   and poisoned the cached entry for every subsequent worker. Calling `mx.eval`
   on snapshot views before storing (`_materialize_snapshots` in
   `prefix_cache.py`, plus `VisionFeatureCache.put` and `_HeylookGemma4Router`)
   detaches the `Slice` op with zero extra GPU bytes so any worker thread can
   restore and extend the snapshot safely.

## Qwen3-TTS CustomVoice cloning and post-prefix prosody traps

- **1-DoF radial shell rescale (`A1a`), never 9-speaker Procrustes (`v2.0.351`)**:
  `Base.speaker_encoder` and `CustomVoice.codec_embedding` speaker rows already
  share the same coordinate basis and differ only in radial L2 norm
  (`_derive_target_speaker_norm` in `src/heylook_llm/audio_runtime.py`). Fitting
  a full-rank rotation matrix on the handful of built-in speakers leaves almost
  the entire embedding space unconstrained, scrambling unseen cloned voices in
  the nullspace.
- **Consistent `x_vector_only` across neutral and emotional clauses (`v2.0.351`)**:
  registered cloned voices often carry `.txt` `ref_text`, and neutral
  conversational turns send empty `instruct`. Flipping `CustomVoice` between ICL
  (`ref_codes`) when `instruct` is empty and `x_vector_only` when `instruct` is
  non-empty causes an audible room-tone/cadence jump between turns and
  invalidates `TalkerPrefixCache`. `audio_worker.py` therefore routes cloned
  voices on `CustomVoice` consistently through shell-rescaled `x_vector_only`
  (`_heylook_speaker_embed_cache`), leaving `Base` as the pure ICL checkpoint.
- **Why 1-token pooled `instruct_embed` fails and why `instruct` is omitted when
  opposing `prosody` steers (`v2.0.353`, `v2.0.358`)**: `CustomVoice` consumes
  `instruct` as a multi-token causal sequence; mean-pooling it into a single
  vector collapses delivery back to neutral and still busts `TalkerPrefixCache`
  on every mood change. Post-prefix mid-layer residual steering (`prosody` and
  intra-clause `prosody_end` trajectories in `audio_runtime.py`) leaves the
  prompt prefix untouched so mood transitions stay `TalkerPrefixCache` hits
  (`X-Audio-Voice-Cache: prefix_hit`). However, a cached cheerful text
  `instruct` prefix still pulls against an opposing post-prefix axis (such as
  `whisper` or `stern`), so clients (`frontend/js/audio-client.js`,
  `talking-head`) omit `instruct` (or encode baseline persona warmth inside
  `prosody`) whenever `prosody` or `prosody_end` is active on non-VoiceDesign
  models.
- **Non-streaming `Base` ICL `speech_tokenizer.decode` transpose (`v2.0.351`)**:
  heylook's own copy of the ICL loop (`_generate_icl_cached` in
  `audio_runtime.py`) concatenated the `[B, Q, T]` reference codes onto the
  generated codes without transposing them, while `speech_tokenizer.decode`
  expects `[B, T, Q]` (unlike streaming `decode_streaming`), corrupting
  `stream=False` ICL WAV synthesis until v2.0.351 transposed them. Upstream
  mlx-audio's `generate_icl` transposes first, at the version heylook copied
  (0.6.10): the bug was in the copy. When a copied upstream loop misbehaves,
  diff it against upstream before blaming upstream.
- **Keep `tts_eos` unsteered and cap decode horizon when `prosody` is active (`v2.0.373`)**:
  steering `tts_eos` (`out[:, -2:-1, :]`) during suffix prefill, keeping a long
  cubic decay horizon (`frames_per_text_token`), and leaving `max_tokens` at
  upstream's unconstrained default allow stochastic sampling on sensitive
  speakers (such as `ryan`) to miss `codec_eos` and loop into trailing
  chuckle/breath frames when correlated slow axes (e.g. `amused` + `warm` or
  `amused` + `energetic`) stack. `_ProsodySteeredLayer` now leaves `tts_eos`
  untouched (`0.0` delta), `_load_safetensors_prosody_pack` clamps
  `frames_per_text_token` to `DEFAULT_PROSODY_FRAMES_PER_TEXT_TOKEN` (`2.2`,
  even for older sidecars written with `3.2`), and `_prosody_safe_max_tokens`
  applies a generous text-scaled frame ceiling whenever `prosody` is active.
- **Runtime capability truthfulness on unbound overlay / failed graft / missing prosody pack (`v2.0.411`)**:
  static sidecar discovery in `audio_models.audio_info` runs before a TTS model loads. If
  `bind_qwen3_tts_runtime` fails to bind, `speaker_encoder` fails to graft, or the prosody
  pack fails to load, falling through to stock `model.generate(**gen_kwargs)` used to
  silently drop `prosody` with HTTP 200 or return a misleading client `422` on `ref_audio`.
  `audio_worker.py` now derives `runtime_caps` from the live loaded model, refuses unbound
  `CustomVoice`/`VoiceDesign` cloning or `prosody` requests with `AudioCapabilityUnavailableError`
  (HTTP `503`), and propagates `runtime_caps` through `AudioRouter.get_observed_audio_caps`
  into `audio_models.effective_audio_info` so `/v1/models` drops capabilities that did not
  actually bind once loaded.

## Audio worker: a reader that stopped reading held every audio request (v2.0.391)

The worker sends streamed PCM while holding `_infer_lock`, which every STT and
TTS request takes. `sendall` on a socket whose reader stopped blocks forever,
and a cancel only set a flag the loop read between chunks. One stalled speech
client therefore stalled all audio. `send_frame_cancellable` sends in polled
slices, gives up on the cancel flag, and drops a reader that accepts nothing
for `TTS_CLIENT_STALL_TIMEOUT_S`. The other half: a stream that ended without
a DONE frame (worker death, a dropped reader) returned normally from the
router and a worker error was logged and swallowed by the route, so the HTTP
body ended with a clean terminating chunk and the client kept truncated audio
as if it were whole. Both now raise, which aborts the chunked body.

## Worker routers: a worker start held the lock the event loop takes (v2.0.393)

`AudioRouter` and `CoreAIRouter` each kept one `threading.Lock` for their
state and held it across spawning the worker and polling it for readiness,
up to `ready_timeout_s`. The spawn ran in a thread, but model status
(`get_loaded_model_ids`), unload, voice invalidation and the abort callback
behind `DELETE /v1/requests/{id}` (`cancel_request_sync`) take that lock on
the event loop, so a status poll during a worker start froze every SSE stream
until the worker answered. Each router now has a separate `_spawn_lock` that
serializes starts and is the only lock held across the wait; it is only taken
off the loop. The socket path or port is published only once the worker
answers, so a reader in the meantime sees no worker rather than one that
cannot answer. Related, on CoreAI: using a model the running worker was not
started with restarts it, and the restart killed any embedding or
transcription in flight. A request is now counted under `_spawn_lock` together
with getting the worker's URL (`_start_counted`), and a restart waits for the
count to drain (503 if it does not within `ready_timeout_s`). Two gaps stayed
open in v2.0.393 and closed in v2.0.400: stopping a worker waited up to seven
seconds for the old process to exit while holding `_lock` (CoreAI's
`unload_model` did that on the event loop itself), and a CoreAI model load
was not counted, so a restart for another model could kill the worker under
it. Stopping is now two steps, `_detach_locked` under `_lock` and
`_stop_detached` outside it, and a load counts like a request.

## transformers >= 5.0 `_resolve_subprocessors` vs `EmbeddingGemma2Processor`

In `transformers >= 5.0`, `ProcessorMixin.from_pretrained` switched from calling
`cls._get_arguments_from_pretrained` to `cls._resolve_subprocessors` ->
`AutoImageProcessor.from_pretrained`, causing `mlx_vlm.load` on `EmbeddingGemma 2`
checkpoints to fail with `ValueError: Unrecognized image processor` (`v2.0.363`).
`_load_embedding_gemma2_tf5` in `src/heylook_llm/providers/mlx_embeddings.py`
loads the model via `mlx_vlm.utils.load_model` and constructs
`EmbeddingGemma2Processor` through its own `get_processor_dict` and
`_get_arguments_from_pretrained` methods without mutating upstream classes
(`.claude/rules/mlx.md`), gating on `hasattr(ProcessorMixin, "_resolve_subprocessors")`
and `"from_pretrained" not in EmbeddingGemma2Processor.__dict__` so it stands
down automatically once upstream `mlx-vlm` defines either hook.

## CoreML ANE multi-bucket text transformers: Multi-Function MLProgram vs `EnumeratedShapes`

Exporting `EmbeddingGemma2TextANE` with CoreML `ct.EnumeratedShapes` over the
sequence dimension (`[1, T, 513]`) causes Apple's Neural Engine compiler
(`ANEC`) to reject the entire transformer graph to CPU (`MLComputePlan` reports
zero ANE ops) and triggers FP16 instability on CPU fallback, even when RoPE
slicing and sliding masks are stripped out of the traced graph (`v2.0.372`).
Merging separate static-shape per-bucket functions (`seq_128`, `seq_256`,
`seq_512`, `seq_1024`, `seq_2048`) into a single deduplicated CoreML
Multi-Function MLProgram (`ct.utils.MultiFunctionDescriptor` +
`ct.utils.save_multifunction`, built by `scripts/build_ane_embeddings.py`;
Apple's coreai-models EmbeddingGemma 2 export already did the same with static
`len{L}_b{B}` functions in `b3376e2`, 2026-11-04, before `v2.0.372`)
shares one FP16 weight blob on disk, keeps every function on the ANE with zero
GPU or CPU fallback, omits the sliding-window band mask whenever `T <= 512`,
and applies the exact inclusive `|i - j| <= 512` local-window mask on
`sliding_attention` layers for `T > 512`. Both
`embedding_models._ane_text_max_tokens` and `heylookitsanllm-macos`'s
`ANETowerInspector` / `ANECoreMLRuntime` read Multi-Function `metadata.json`
(`functions: [{name, inputSchema}]`) and route each request via
`MLModelConfiguration.functionName` (falling back to legacy `enumeratedShapes`
or single fixed `shape` bundles). Run `scripts/build_ane_embeddings.py` with
`uv run --script` (never `uv run --python 3.12` inside the project) so its
PEP 723 Python 3.12 environment never touches the repo's `.venv`.

## Next-turn recurrent checkpoints vs redundant `N - 1` prefill splits (`v2.0.422`)

Adding a template-probed next-turn checkpoint (`turn_checkpoints.next_turn_checkpoint_positions`,
`common_prefix - 1`) on hybrid recurrent models (`Qwen3.5`, `Qwen4`) lands a few
tokens before `N` (right before `<|im_start|>assistant\n<think>\n`). Without a
near-end guard in `b1_runner.py`, prefill runs three forwards instead of two and
stores two recurrent snapshots (`turn_pos` and `N - 1`) for one turn, regressing
short-prompt TTFT and peak memory (`ab_Qwen3.5-0.8B-MLX-8bit_20261212-173728.json`).
Skipping the redundant `N - 1` snapshot whenever `pos in snapped_stops and tail_len <= 16 and pos >= 32`
keeps prefill at two forwards and one snapshot while preserving the exact
next-turn boundary (`ab_Qwen3.5-0.8B-MLX-8bit_20261212-173900.json`).

## Qwen4 PLE hash constants fail-loud load guard (`v2.0.422`)

`qwen4_exp` checkpoints derive `layer_multipliers`, `ngram_heads_vocab_sizes`,
and `ngram_heads_offsets` from `config.seed` (default `1234`) and
`ngram_vocab_size_base`, but `mlx-vlm` overwrites those buffers during weight
load without checking agreement against the config. `ple_guard.verify_qwen4_ple_constants`
runs right after `MLXProvider` loads a non-diffusion model and raises `ValueError`
if any loaded PLE buffer diverges from the config rebuild, preventing silent
wrong-row n-gram lookups on misconfigured community repacks.

## Audit remediation invariants (`v2.0.483`–`v2.0.492`)

- **Never bind strong `self` closures onto model or cache instances (`weak_binding.py`):** Patching a method onto a live model with a closure capturing `model` (or `model.blank_id` in `audio_runtime.bind_parakeet_runtime`) creates a reference cycle that pins multi-GB Metal weights until cyclic GC runs. Use `WeakBoundMethod` / `unwrap_upstream` and capture scalar attributes outside closures, verified with `gc.disable()` weakref teardown tests.
- **Never run synchronous drain `shutdown()` on the asyncio event loop (`api.py`):** `CoreAIRouter.shutdown()` and `AudioRouter.shutdown()` hold `_spawn_lock` while waiting on `_inflight_cv` for `_requests_active == 0`; calling them directly in async lifespan shutdown starves the event-loop `finally:` callbacks that decrement `_requests_active`. Always offload via `await asyncio.to_thread(...)`, and pair `asyncio.to_thread(_start_counted, ...)` with an `_inflight_lock`-guarded `abort_box` so `CancelledError` cannot leak active counts.
- **Capture instance `_gen_gate` before `del provider` (`router.py`):** `_gen_gate` is an instance attribute on `MLXProvider`, not a class attribute. Reading `MLXProvider._gen_gate` raises `AttributeError` and silently bypasses the gate guard around `mx.clear_cache()`.
- **Pre-register audio worker cancel events once and pass them through (`audio_worker.py`):** Registering a cancel event in `_AudioRequestHandler` before submitting to `_mlx_executor` and then registering a second event inside `transcribe`/`synthesize_to_socket` strands queued cancellations on the first event. Pass `cancel_ev` into the engine method so one `threading.Event` owns the request.
- **Enforce `PixelBudget` lazily before `.convert("RGB")` (`utils.py`, `batch_vision.py`, `video_input.py`):** Summing image pixels only after parallel decode lets a multi-image/video-frame pixel bomb allocate gigabytes of RGB buffers before rejection. Reserve header `width * height` under a shared `PixelBudget` right after `Image.open()`.
- **Keep API-key failure throttling independent of `Authorization` scheme (`auth.py`):** Setting `failure_reason = "unsupported_authorization_scheme"` on a paired `Authorization: Basic` header overwrote `"invalid_api_key"` and bypassed `record_failure()`. Track `failed_api_cred` separately, and unwrap `ip.ipv4_mapped` before matching proxy CIDRs.
- **Never revive terminal `ThinkingState.DONE` or let non-thought `<channel|>` trip `DONE` (`thinking_budget.py`, `b1_runner.py`, `layer_cd.py`):** Standby `end_thinking_criteria` must advance through `observe_standby_token()` (never `in_thinking = True`), Gemma 4 `<channel|>` closing a non-thought channel (`call:`) in `BEFORE_THINK` must stay in `BEFORE_THINK`, and consecutive `<|channel><|channel>thought` tokens must stay in `AWAITING_CHANNEL` until the channel name arrives.

## Pure-MLX Wave 3A & live Metal verification invariants (`v2.0.501`–`v2.0.512`)

- **Never pass a 2D `(B, L)` processor padding `attention_mask` through as Gemma 4's causal attention mask (`models/gemma4/{model,language}.py`):** Calling `model(input_ids, pixel_values, mask=attention_mask)` with an all-ones `(1, L)` processor padding mask bypassed `_make_masks()` and treated the 2D array as a non-causal mask, producing large logit divergence on direct forward passes (caught by `scripts/vlm_parity_probe.py`). Both `Gemma4ModelWrapper.__call__` and `Gemma4TextModel.__call__` normalize 2D `(B, L)` (`L > 1`) masks to `None` so `_make_masks()` always constructs causal `full_attention` and `AND(sliding_window, OR(causal, blockwise))` SWA masks.
- **Do NOT set `MLX_SDPA_D512_MIN_KL=0` on MLX `v0.33.0` (`head_dim=512` with `T > 1`):** Setting `MLX_SDPA_D512_MIN_KL=0` bypasses MLX's `q_len == 1` guard in `scaled_dot_product_attention.cpp` and dispatches `sdpa_vector_2pass` with `1024` threads/threadgroup on a Metal kernel capped at `832` max threads, raising `RuntimeError` during Gemma 4 31B speculative verify (`T > 1`). Leave MLX's default (`1024`) intact; prefill (`qL >= 1024`) still gets `use_blocked_d512` and single-token decode still gets `sdpa_vector`.
- **Release the load-time `weights` dict before `bind_runtime_optimizations()` (`models/registry.py`, `models/{gemma4,qwen3_5}/language.py`):** Keeping the flat `weights` dict in scope across `install_model_weights(...)` and `bind_runtime_optimizations()` pins pre-fusion weights in Metal memory while QKV/GDN/MLP fusion concatenates fused copies, causing large load-time peak-RAM spikes on dense 27B–31B checkpoints. Clear and delete `weights` and call `mx.clear_cache()` immediately after installing weights, and call `mx.clear_cache()` periodically during layer fusion.
- **Pad `T in (2, 3)` to `4` on wide quantized projections (`models/_primitives/kernels/linear_kernels.py`, `models/_primitives/verify_linear.py`):** MLX `0.33.0`'s `quantized_matmul` stays on repeated single-row `qmv` until `M >= 4` before switching to tile-based `affine_qmv_mma`. Legacy hoisted 8-bit QMV (`_hoisted_8bit_qmv_kernel`) and `verify_linear.py`'s 12 affine/NVFP4 custom kernels were retired in Wave B1 (`v2.0.523`); instead, `quantized_head_logits`, `FusedQuantizedLinears.project_raw`, and `target_verify_quantized_argmax` zero-pad `T in (2, 3)` to `4` on wide matrices (`N >= 32768`) and slice back to `T`, while `quantized_head_logits` checks `isinstance(head, (nn.Embedding, nn.QuantizedEmbedding))` so unquantized tied embeddings route through `.as_linear(hidden)`. Keep exact singleton verify (`target_verify_linear`) only for opt-in `exact_speculative_verify=True` and Qwen4's exact hyper-connection oracle.
- **Skip redundant same-salt prefill boundaries on trimmable short prompts and enforce `exact_cache_min_tokens` on lookup (`providers/common/b1_runner.py`):** Splitting a short prompt whose layers all remain trimmable (`total_len <= _min_rotating_window(prompt_cache)`) at every same-salt boundary adds extra forwards, blocking eval syncs, and BF16 tiling drift without improving reuse; and omitting `min_prefix_tokens` on `b1_cache.lookup_full` allowed unrelated prompts sharing only a tiny BOS/turn header to restore 4 tokens. Both are now enforced in `_plan_chunk_stops` and `generate_b1`.
- **Headless Chrome occlusion `rAF` stall in CDP E2E (`tests/e2e/lib/cdp.mjs`):** Modern headless Chrome on macOS can flip `document.visibilityState` to `"hidden"` after a few seconds and throttle `requestAnimationFrame` indefinitely, stalling conversation-selection helpers. Launch CDP Chrome with `--disable-backgrounding-occluded-windows`, `--disable-renderer-backgrounding`, `--disable-background-timer-throttling`, and `Page.bringToFront`.

## Muse-Glimmer 1.5 & MLX `0.33.0` DFlash-2 invariants (`v2.0.517`)

- **Honor `use_ij_pos_encoding` on Muse-Glimmer vision RoPE (`models/muse_glimmer/vision.py`):** Muse-Glimmer 1.0 and 1.5 differ in 2D vision RoPE coordinate ordering (`ij` vs `xy`), which is silent on square images and diverges on non-square aspect ratios. Always branch on `config.use_ij_pos_encoding` and eagerly evaluate hoisted `_inv_freq` at init so FastAPI worker threads never hit cross-thread MLX stream errors.
- **Bidirectional SWA DFlash-2 needs `max_size = W`, not `W - 1` (`models/_primitives/dflash.py`, `providers/common/dflash_runtime.py`):** Causal sliding-window drafters attend up to `W - 1` prior tokens, whereas bidirectional (`is_causal=False`) DFlash-2 attends symmetrically within `|q_pos - k_pos| <= W` across the full window. Keep `cap = window - 1` for causal and `cap = window` for bidirectional, and build the symmetric band mask once `ctx_len + length > window + 1`.
- **Native `mx.quantized_matmul` + `mx.argmax` replaces legacy hoisted QMV and affine/NVFP4 verify kernels on MLX `0.33.0` (`models/_primitives/kernels/linear_kernels.py`, `models/_primitives/verify_linear.py`, `models/muse_glimmer/language.py`):** Micro-profiling native shapes on MLX `0.33.0` (conditions and tables in `internal/log/log_2026-12-19.md`) showed legacy hoisted `qmv_multi` and `target_verify_quantized_argmax` custom kernels falling behind native `mx.quantized_matmul` and `mx.argmax` across speculative verify block sizes. Those legacy kernels were retired across all native families in Wave B1 (`v2.0.523`) in favor of native `mx.quantized_matmul` (`FusedQuantizedLinears.project` / `project_raw`) and `mx.argmax` with pure-MLX `T in (2, 3)` `pad4` on wide projections; re-profile against native MLX ops before introducing custom QMV/QArgmax kernels.
- **Pack Meta `fractional_q4` with BF16 `scales`/`biases`, not FP16 (`scripts/pack_muse_glimmer_int4.py`):** Tensor groups in Meta's QAD INT4 shards span shard boundaries (carry `pending_modules` across shards and assert empty at EOF). Storing `scales`/`biases` in `float16` cuts dequant error vs `bfloat16` (because `q * scale + offset * scale` rounds `offset * scale` to 7 mantissa bits), but MLX promotes `bfloat16 @ quantized(float16)` outputs to `float32`, so keep `scales`/`biases` in `bfloat16` to preserve native BF16 activations.
- **Gate `sdpa_window_size` kernel reporting truthfully (`providers/mlx_provider.py`):** Reporting `sdpa_window_size` unconditionally mislabels non-native (`HEYLOOK_NATIVE_MODELS=0`) and non-SWA models. Require `getattr(lm, "_heylook_uses_sdpa_window_size", False)` or per-attention `_heylook_sdpa_window_size > 0`, and merge `lm.observed_kernels()` when callable.
- **Preserve schema types and unescape entities in ATEM tool calls (`tool_calling.py`):** ATEM XML/attribute tool emissions can HTML-escape names/values and omit quotes around numeric strings. `AtemToolStreamFilter` uses `html.unescape` and reuses `_qwen4_schema_types` / `_qwen4_matches_schema` / `_qwen4_find_function` so string-typed numeric IDs stay `str` and integer params become `int`.
- **Keep `muse_glimmer` out of `MLX_VIDEO_CHAT_MODEL_TYPES` until 1.5 video pooling is verified:** The released checkpoint ships vision tower/adapter/projection weights only, and the exact 1.5 video pooling formula is unverified; leave video chat truthfully gated off rather than guessing.




