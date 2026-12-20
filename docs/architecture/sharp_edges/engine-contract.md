# Sharp edges: engine contract, thinking, and sampling

Part of [sharp_edges/](./README.md). Rules: [engine-contract.md](../../rules/engine-contract.md).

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
entry with the whole derived config, so most `heylook.toml` entries are frozen
copies. A stored value counts as configured only when it differs from what
discovery derives for the same file (the router records both at merge time:
`written_ids`, `derived_configs`), else the schema default. An equal stored
value reads as derived, "stored ... same as derived", which is exactly what
the registry-sidecars prune removes. Checked on the live config when
built: only the real overrides lit up.

The static half is cached by a stat-only stamp over every file that can
change the answer (template ladder files including the override and sidecar,
the mmproj, the drafter, the build manifest), the relevant environment, the
installed MLX overlay / package revision
and a digest of the resolved config. The app lifespan warms it (and the
template probes) in a background thread after each config load
(`ModelRouter.warm_model_facts`), so the first listing after a start or
reload does not pay the cold parse. Only the lifespan turns this on: unit
tests build routers over a mocked MLX tree, where a background thread is the
teardown-crash class.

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
unlike the one it wrote, and the continuation degraded into repetition.
Since v2.0.85 `vlm_inputs.continue_from_generation_prompt`
continues from the generation prompt plus the reply's text whenever that
prompt extends what the continuation render put before the text, on the text
and vision paths alike; the Qwen families' history render already matches
and is unchanged. The same question on gguf (llama-server's own prefill
render) is open, filed in `TODO.md`.

### Thinking default and the sampler report

(v1.79.62) The cascade resolves request > `heylook.toml` `enable_thinking` > the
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
layer sits directly above `GLOBAL_SAMPLER_FLOOR`, so `heylook.toml` fields and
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
`SamplerRegistry`, `ChatRequest.sampler`, `heylook.toml` `default_sampler`,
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
