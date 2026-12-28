# API Integration: Calling `/v1/messages`

Part of [docs/api_integration.md](../api_integration.md). Authoritative contract: [docs/api_contract.md](../api_contract.md).

## 3. The call

```http
POST /v1/messages
Content-Type: application/json
```

```json
{
  "model": "some-id-from-/v1/models",
  "system": "You write prompts for a video model.",
  "messages": [
    { "role": "user", "content": [
      { "type": "text", "text": "Describe this shot as a video prompt." },
      { "type": "image", "source": { "type": "base64",
        "media_type": "image/jpeg", "data": "<base64, no data: prefix>" } }
    ]}
  ],
  "max_tokens": 1024,
  "temperature": 0.7,
  "stream": true
}
```

Response (non-streaming):

```json
{ "id": "msg_...", "type": "message", "role": "assistant", "model": "...",
  "content": [ { "type": "thinking", "thinking": "...", "text": "..." },
                { "type": "text", "text": "..." } ],
  "stop_reason": "end_turn" | "max_tokens" | "stop_sequence" | "tool_use",
  "usage": { "input_tokens": 0, "output_tokens": 0,
             "cache_read_input_tokens": null,
             "thinking_tokens": null, "content_tokens": null } }
```

**`usage` is Anthropic-shaped (v2.0.78).** `input_tokens` is what the request
PROCESSED; the part of the prompt reused from a previous request is
`cache_read_input_tokens`, so the whole prompt is their sum.
`cache_read_input_tokens` is null when the engine reported nothing about
reuse, never a claimed zero. `thinking_tokens` / `content_tokens` (present
when the reply had thinking) count emitted text segments, an approximate
split rather than engine tokens: markers and EOS emit no text and one segment
can hold several tokens, so they need not sum to `output_tokens`. Until v2.0.78 `input_tokens` meant different
things on different engines (processed on MLX text, the whole prompt on gguf
and MLX vision); it now means one thing everywhere.

`content` is a **list of blocks**, not a string. A thinking model returns a
`thinking` block before the `text` block. Concatenate only the `text` blocks
unless you intend to show reasoning — and never render a `thinking` block as
if it were the answer.

A thinking block carries its content under **both** `thinking` (Anthropic's
field name) and `text` (heylook's original, kept so existing readers keep
working). Read `thinking`.

**Replaying thinking blocks is accepted** (v1.79.63). Send the assistant's
`thinking` blocks back in history the way Anthropic's tool loop requires and
they reach the model as prior reasoning, rendered however the model's own
chat template renders it (Qwen3.8 keeps every turn's, gemma-4 only tool-call
turns'). Before v1.79.63 the first replayed block was a 422. A trailing
assistant message with a `thinking` block and no text continues generation
inside that thought (see the continuation notes).

**A non-streaming response also carries `performance`** — there is no flag
for it, so you cannot turn it on or off. A run that produced no tokens (an
immediate stop token, or a cancel landing before the first token) carries
the two durations and nothing else, the same as the stream's
`message_stop.performance` for that run (v2.0.183; before that the
non-streaming response answered `"performance": null` there). The response
model still declares it `Optional`, so null-check it.

It carries `prompt_tps`, `generation_tps`, `request_duration_ms`,
`generation_duration_ms`, `peak_memory_gb`, `queue_wait_ms`,
`cache` and `speculative`, plus the two phase durations. `kv_cache_bytes` was
removed in v2.0.81: it was the MLX prompt-cache store's size before the run,
not the run's KV; `performance.cache` says what a request reused.

- `cache` (v2.0.78; vision split v2.0.510): `{prompt_tokens, cached_tokens, processed_tokens,
  outcome, cause, reason, vision_cached_images?, vision_total_images?, vision_feature_hits?, vision_prefix_skipped?}`. `outcome` is `reused`, `miss` (reuse was possible but
  nothing matched) or `ineligible` (this request could not reuse; `reason`
  says why). `cause` (v2.0.80) is the same
  why as a token, null when unknown: `memory` (v2.0.116: the prefix cache holds back when
  memory headroom is low), `cold`, `new_image_set`, `cache_prompt_false` (v2.0.498), or `layout_unsupported` (v2.0.501) on MLX; `cold`, `no_common_prefix`, `cache_prompt_false`, `probable_template_diverged`,
  `probable_budget_skipped`, `probable_evicted` on gguf, where `probable_`
  marks heylook's inference (llama-server reports only the cached count).
  Best-effort: the log lines behind it are read asynchronously, so an event
  can be attributed to the request after the one it happened during.
- `speculative` (v2.0.78; round metrics v2.0.510), when a drafter ran: `{drafted, accepted, emitted,
  acceptance_rate, draft_share, rounds?, block_size?, tokens_per_round?, rounds_per_second?, hit_cap_rate?}`. Both GGUF and MLX `b1_runner` populate
  `drafted` and `acceptance_rate` (`accepted / drafted`) alongside
  `draft_share` (`accepted / emitted`). They are different quantities and are
  never merged; the old `draft_acceptance` carried either one depending on the
  engine and is gone. On MLX `b1_runner` (v2.0.421+), both `kind == "mtp"` and
  supported `kind == "dflash"` (`DFlash` / causal sliding-window `DFlash2`) run
  with Sun et al. lossless block verification, `PrefixCacheStore` /
  `/v1/cache/warm` persistence, stateless `presence_penalty` /
  `repetition_penalty`, and `thinking.budget_tokens` (`Qwen4-35B-A3B` keeps
  fused-MoE MTP as default while supporting `DFlash2` opt-in). Unsupported
  drafters fail closed at load (`engine.speculative.in_force.value == false`,
  reason in `source`; model serves undrafted).
- `decoding` (when active): optional `{thinking_loop_guard, thinking_loop_broken_at, layer_contrast, layer_contrast_ref_layer, draft_blocked}`. `thinking_loop_broken_at` (v2.0.472) is the 1-based thinking token count where `thinking_loop_guard` closed a repeating `<think>` loop cleanly.
- `sampling` (v2.0.458): `{values, sources, dropped?}` — the effective
  sampling receipt produced directly by the shared sampler cascade
  (`resolve_effective_sampling_trace`) on both MLX and gguf. `values` holds
  the exact decode settings in force for this turn; `sources` maps each key
  to the cascade layer that supplied it (`"default"` | `"vendor"` | `"model"`
  | `"request"`); optional `dropped` (`[{key, source, reason}]`) lists
  non-fatal cascade skips of stored defaults with short enum `reason`
  (`"thinking_disabled"` | `"unsupported_depth"` | `"unsupported_capability"`,
  v2.0.459+; explicit invalid request controls still fail with HTTP 400).

**As of v1.79.58 there is ONE rule, and it replaces the per-field table this
section used to carry:**

> Every field, when present, is a real measurement of exactly the thing its
> name says. Absent means this mode or engine could not measure it.

Two spellings of absent, same meaning: streaming omits the key, non-streaming
returns explicit `null` (its response goes through `PerformanceInfo`, which
materialises every declared field). Null-check either way and you are correct.
The omission covers `performance`'s own keys only: inside a nested object
(`cache`, `speculative`) a field that does not apply is an explicit `null` in
both modes, e.g. `cache.cause` and `cache.reason` on a cache hit.

**The two spans, which is the part to read if you read nothing else.**
`total_duration_ms` is GONE. It meant request-arrival in one mode and
stream-start in the other, so the same work reported tens of seconds in one
and a few in the other with nothing on the wire saying which you held. It is
replaced by two names that each mean one thing, rather than aliased to either:

- **`request_duration_ms`** — arrival to completion, INCLUDING queue wait and
  any model load. This is user-perceived latency. It is *not* a throughput
  denominator.
- **`generation_duration_ms`** — time spent generating, EXCLUDING queue wait
  and model load. This is the throughput denominator. The queue wait is
  subtracted server-side (v1.79.59): both builders start their clock before
  the generator is first advanced, and the FIFO gate is acquired on that first
  advance, so the raw span contained the wait it promises to exclude. On .58
  exactly, a request that queued 30s and generated 5 reported 35000 here.

Both modes report both spans. If you are on a server older than .58 you will
see `total_duration_ms` instead; treat it as `request_duration_ms`
non-streaming and `generation_duration_ms` streaming, which is exactly the
ambiguity the rename removed.

**Rates are the engine's own measurement or nothing.** `prompt_tps` and
`generation_tps` come from the engine's own timing around prefill and decode
(on MLX, `vlm_engine`'s; on gguf, llama-server's). If the engine did not report one, the field is absent (or null) — the
server no longer substitutes a wall-clock figure. Before .58 the non-streaming
path ran `generation_tps` through a fallback that produced a plausible number
the engine never measured, while the stream omitted it: one field name, two
guarantees, indistinguishable. If you need a rate the engine did not give you,
compute it yourself from `generation_duration_ms` — and knowing that you did
is the point.

- **`prompt_tps == 0` no longer happens.** Before .58 an unreported prefill
  rate shipped as a literal `0.0` non-streaming, which reads as an infinitely
  slow prefill. It is absent/null now. On .54–.57, treat `0` as unknown.
- **`queue_wait_ms` absent means NOT MEASURED, and `0` never appears.** The
  wait is an elapsed-counter difference, so even an idle gate reports a tiny
  nonzero float. Both engines stamp it: gguf takes the same process-wide FIFO
  gate as MLX (since v1.79.44, so a busy backend queues here in arrival order
  and can answer 503), and its provider has measured the wait at that gate
  since 2026-09-24 (`llama_server_provider.py`, `queue_wait_ms`); before that
  it was absent on gguf always. Absent now means the run produced no chunk.
  (v1.79.58 briefly published a zero on the reasoning that it rescued a
  measurement on idle servers; measurement showed the idle case was never
  zero, so the release was inverting a correct behaviour. Restored in .59.)
- **`thinking_duration_ms` and `content_duration_ms` are filled in both
  modes** (non-streaming since v2.0.64; before that it answered `null` for
  both while the stream filled them). Each is the span from that channel's
  first output to its end, so a null means the channel never opened, not
  that the mode could not measure it.
- **`peak_memory_gb` is MLX-only** (see below), so absent there means gguf,
  not "not measured this time".

Version caveats if you support older servers: `total_duration_ms` was the
only span before **v1.79.58** and is absent from newer servers — read
`request_duration_ms`/`generation_duration_ms` when present and fall back to
it when not; `peak_memory_gb` was null
non-streaming before **v1.79.50**; the rates were absent from `message_stop`
and the three telemetry keys absent from non-streaming responses before
**v1.79.54**. Treat every one of them as optional and you are correct on
every version.

**Since v1.79.55 the streaming payload cannot carry a key `PerformanceInfo`
does not declare** — the emitter filters to the model's fields and logs
anything it drops. Practically: your generated types will not silently lose a
telemetry value the way they lost three of them before .54. A new field will
appear in the schema before it appears on the wire, not after.

**`peak_memory_gb` is MLX-only**, on every path and in both modes. It is
`mx.get_peak_memory()`, reported per chunk by the MLX engine; the gguf
provider never sets it, because the generation happens inside a
`llama-server` subprocess that does not report it. So a null there means
*this model runs on the other backend*, not *this server is old* — the two
have different remedies and only one is a version question. If you see it
null on an MLX model, that is the version question.

What is not there at all is time-to-first-token: non-streaming it is
**never measured**, and nothing derives it from `request_duration_ms`
(arrival to done) or `generation_duration_ms`. If you need TTFT, stream.
`GET /v1/performance/profile/{1h|6h|24h|7d}` will not recover it either — as
of v2.0.64 that aggregate reports only what is measured on every request
(`model_load`, `token_generation`, `queue_wait`, and the remainder as
`other`); the `first_token` and `image_processing` rows it used to carry were
a mean dragged to zero by non-streaming requests and a literal `0.0`.

`stop_reason` is Anthropic's vocabulary. A non-streaming failure does not
produce a response at all — it is an HTTP 4xx/5xx — so there is no error
member and no branch to write for one.

You will see `end_turn`, `max_tokens`, and `tool_use` from both engines (the MLX engine
and llama-server both report OpenAI's `stop`/`length`, renamed at the
boundary), and `stop_sequence` when a request's `stop_sequences` matched
(v2.0.151, see [Knobs](#knobs)); the response and the `message_delta` then
also carry `stop_sequence`, the string that matched. There is no `error`
stop reason: it was a heylook invention that would have made clients write a
branch for us, and was removed.

### Image blocks

Anthropic's spelling, which is what an Anthropic SDK or anyone reading
Anthropic's docs will send:

```json
{ "type": "image", "source": { "type": "base64",
  "media_type": "image/jpeg", "data": "..." } }
```

`source.type` may be `"url"` instead, with `url` in place of `data`. Audio
blocks take the same shape with `type: "audio"` and reach only gguf models —
MLX answers 400 for audio, because audio towers are stripped at load.

heylook's older flat spelling (`source_type`/`media_type`/`data` directly on
the block) is still accepted here and normalizes to the same thing, so
existing clients keep working. New code should use the nested form — and if
you ever also write to `/v1/conversations`, that store accepts **only** the
nested shape, so it is the one that works everywhere.

`data` is raw base64 with **no `data:` URI prefix**.

**How much detail to spend on one image** (v2.0.586): put `max_tokens` beside `source`.

```json
{ "type": "image", "max_tokens": 1120, "source": { "type": "base64",
  "media_type": "image/jpeg", "data": "..." } }
```

- It is that image's own vision-token budget, a whole number from 16 to 16384 (anything
  else is a 422). It has nothing to do with the request's `max_tokens`, which limits the reply.
- **Gemma 4** takes the largest of `engine.vision.supported_soft_tokens` at or below it
  (`[70, 140, 280, 560, 1120]`). Shrinking the picture yourself saves nothing there: every
  picture is resized, up or down, to fill its step.
- **Other MLX models** shrink an image that would cost more, on their patch grid. A smaller
  one is left alone. **gguf** ignores it.
- **Left out**, the image gets the model's default (Auto): `engine.vision.max_soft_tokens`,
  which comes from the checkpoint (`280` by default on Gemma 4) or the operator's per-model
  `image_max_tokens` setting. **`engine.vision.max_soft_tokens` is only the default, never a
  ceiling on per-image `max_tokens`** — read `engine.vision.supported_soft_tokens` when
  building a detail picker so higher tiers (including `1120`) stay selectable even when Auto
  is `280` or `560`.
- Per Google's Gemma 4 vision token budget tiers: `70`/`140` suit fast classification or
  multi-image prompts, `280` (default) suits general VQA and standard photos, `560` suits
  detailed scenes and moderate text, and `1120` (~2.6 MP) suits dense OCR, small print,
  charts, and fine UI layouts.
- Send the same value for an image on every later turn. Another value is another picture to
  the cache, and the prompt is read again from there.
- To show the cost first, send `budgets` (one per size, or null) to
  `POST /v1/models/{id}/image-plan`.
- A server before v2.0.586 ignores the field and answers 200, so check `server_version` in
  `GET /v1/capabilities` before offering the choice.

**Sending the flat fields as explicit `null` alongside `source` is fine**
(v1.79.41). A client generated from `/openapi.json`, or any pydantic client
calling `model_dump()` without `exclude_none`, serializes every unset
optional rather than omitting it, so it puts `"source_type": null,
"data": null` beside the nested object. A null flat field counts as absent
and is filled from `source`. Before .41 this was a 422 telling you
`source_type` was required — on the spelling this page recommends — so if
you are pinned to an older build, either drop the nulls or send the flat
form. A flat field that is actually *set* still wins over the nested object.

Filling is **per field** as of v1.79.42; .41 suppressed the whole nested
object as soon as any flat field was set, so `{"source_type":"base64",
"source":{...,"data":"..."}}` — a reasonable thing to send — resolved the
type and then dropped the image. The nested object is ignored wholesale only
when the two spellings **disagree** about the kind of source (flat
`source_type:"url"` against nested `type:"base64"`), where merging them would
build a block you never described.

**A block with a source type and no payload is a 422** (v1.79.42), and was a
**silent drop** before it. `{"type":"image","source_type":"base64"}` with no
`data`, or a nested `source` carrying `type` and `media_type` but no `data`,
used to validate, get discarded during conversion, and return **200** with
the text parts intact — so the model answered about an image it never
received. If you support older servers, check that every image you send comes
back described rather than trusting the status code.

**Interleaved text and image blocks preserve their exact order on both
engines** (v2.0.207). You can mix `{"type":"text", ...}` and
`{"type":"image", ...}` blocks arbitrarily inside a user message (e.g.
`["Image 1:", <img1>, "Image 2:", <img2>, "Compare the two."]`), and both
`mlx` and `gguf` place each image marker at that exact position in the
rendered prompt. Before v2.0.207, the MLX adapter hoisted every image block
in a user turn ahead of the concatenated text (`[img1, img2, "Image 1:\nImage 2:..."]`).
Note that on MLX, image blocks are accepted on **user turns only** — an image
block on an assistant message answers **400** naming `gguf`.

### Paying the model load up front

**The load runs before the response begins.** The server resolves the
provider first and only then starts writing, so while a cold model is being
read off disk there is nothing on the connection at all — no headers, no
`message_start`, no keepalive. Streaming does not help: the stream has not
started yet. A non-streaming client sees one long opaque POST and cannot
tell a loading model from a hung server.

Call this first and the wait moves into a request you can label:

```http
POST /v1/models/{id}/load
```

It is the same `get_provider` the generate call makes, so it adds no work —
it relocates it. A resident model answers in a round trip, so you can send
it unconditionally and skip the residency check entirely. Unknown or
disabled id answers **400**, the same as the generate call would, one step
earlier.

**It answers 503 when the server cannot make room** — another model is
resident and generating, and at `max_loaded_models=1` there is no slot. Same
`model_overloaded` envelope and `Retry-After` as the inference routes, so
classify it the same way: back off and retry, do not touch your model
roster. Before v1.79.53 this route returned that condition as a **500** with
the identical sentence, which is a client-visible trap on an older server:
the only thing separating it from a genuine load failure is the substring
`MODEL_BUSY` in `detail`. If you support servers below .53, key on that
token rather than on the status.

`?warm=true` additionally runs a one-token generation, which pays the first
forward pass (Metal kernel JIT); adding `&warm_vision=true` (v2.0.318) also
warms a VLM's vision tower on a tiny synthetic image. That takes the server's
FIFO generation gate, so it can queue behind another request's long run — right
for a startup or model-switch readiness call, wrong for a per-request
pre-flight. Bare `/load` never touches the gate. Calling `/load` on an audio
model preloads (and with `warm=true`, warms) it inside its isolated worker
(`AudioRouter` or `CoreAIRouter`) without evicting the resident LLM or entering
the LLM FIFO gate.

**This is not an admin route** (it was until v1.79.48). It is gated like
inference, on the principle that a client which can generate can already
trigger a load and an eviction by naming a model in the body — so requiring
an admin token bought no protection and only stopped a client from doing
explicitly what it could do implicitly. `unload` and `reload` are still
admin, because those stop a model out from under other clients.

One thing this does not fix: with `max_loaded_models=1` the load may evict
whatever is resident. That is the disclosed cost of choosing a model, not an
error.

### Images: you resize, not the server

`/v1/messages` has no `resize_max` / `resize_width` / `image_quality` /
`preserve_alpha`. Server-side downscaling lived only on the removed
`/v1/chat/completions` route, so as of v1.79.66 downscaling is the client's
job on every surface: resize before sending.

Do what this repo's own frontend does (`frontend/js/image-prep.js`):
cap the longest edge around 2048px, re-encode photos as JPEG at ~0.85
quality, keep PNG as PNG (screenshots with text show JPEG ringing, and flat
UI colours compress well as PNG), and honour EXIF orientation — phone
cameras store a landscape sensor read plus a rotation flag, and a naive
decode delivers a sideways image.

How much resolution a vision model can use is a model question, not a
transport one. Dynamic-resolution towers consume what you give them and
charge you in vision tokens and prefill; fixed-input towers discard the
surplus. The lever is the pixels you send: on a Qwen-family tower the count
scales linearly with area (about a thousand tokens per megapixel), so a cap
on the client side is one control. The other is `max_tokens` on an image block
(v2.0.586): what that one picture may cost. On Gemma 4 it is the only one that
works, because the model resizes every picture to fill the same number of tokens;
`560` and `1120` unlock higher detail (dense OCR, small print, charts, fine UI)
above the `280` checkpoint default, regardless of what `image_max_tokens` sets
for Auto. There is no per-request budget
field — `vision_tokens` existed until v2.0.64 and was removed after it was
measured to do nothing on Qwen-family models (mlx-vlm drops the processor
kwarg it mapped to). Sending it is a 422 since v2.0.178 (it was silently
accepted before). Per model, `image_max_tokens` in the MLX model config (v2.0.552) sets the default budget per image: Gemma 4 takes the largest tier at or below it from `engine.vision.supported_soft_tokens` (`[70, 140, 280, 560, 1120]`, checkpoint default `280`), and the field's schema description gives the mapping for the Qwen, Muse and Mistral towers. `POST /v1/models/{id}/image-plan` answers what an image of a given size costs (exact on resident models, or static checkpoint/mmproj estimates with `estimated: true` on unloaded models since v2.0.528 without loading weights; `400` on text-only models and `409` only when unloaded without static patch geometry), and accepts an optional `max_tokens` (`16..16384`, v2.0.348) to solve patch-aligned target dimensions (`recommended`, `recommended_tokens`) against `engine.vision` geometry (`patch_align_px`, `min_pixels`, `max_pixels`, `temporal_patch_size`, `supports_system_media`, `supports_video`).

On models advertising `"system_media"` (`engine.vision.supports_system_media == true`, v2.0.347), top-level `system` also accepts an ordered list of `{type: "text", text}` and `{type: "image", source: {...}}` blocks. On MLX VLMs advertising `"video"` (`engine.vision.supports_video == true`, v2.0.349), user messages accept `{type: "video", source: {type: "frames", frames: [...], fps?: 2.0}}` (zero-MP4 frame bursts, 1..64 frames), `base64`, or SSRF-checked `url` clips (<= 64 MiB). `POST /v1/cache/warm` (v2.0.347) prefills `[system + system_media]` (`messages: []`) or an open trailing user turn (`open_final_user_turn: true`, images or videos) without generating tokens, honoring `X-Request-ID` / `DELETE /v1/requests/{id}` cancellation.

`POST /v1/messages/branches` (v2.0.556) generates 2 to 8 replies from one prefill on MLX models advertising `"shared_prefix_batch"`. The body is a `/v1/messages` body plus `branches`, a list of per-arm overrides that may set only `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`, `repetition_penalty`, `repetition_context_size`, `presence_penalty`, `seed` and `stop_sequences` (any other key is a 422; an arm without `stop_sequences` inherits the base request's). GGUF models and `layer_contrast > 0` answer 400. Non-streaming returns `{type: "message_branches", branches, usage, performance}`; streaming multiplexes the usual Anthropic events, each carrying `branch_index`, and ends with `event: branches_stop`. One `DELETE /v1/requests/{id}` cancels every arm. The `/openapi.json` schema is authoritative.

### Knobs

`max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `top_n_sigma` (v2.0.555: drops
finite logits below `max - n * std`; `<= 0.0` is off), `xtc_probability` and
`xtc_threshold` (v2.0.555, Exclude Top Choices: probability `0.0` is off and a
threshold above `0.5` excludes nothing; on MLX it is deterministic, applies to
reply tokens only and leaves speculative drafting lossless; on GGUF it is
llama-server's random XTC), `repetition_penalty`,
`repetition_context_size`, `presence_penalty`, `layer_contrast` (DoLa, MLX-only; passthrough inside
`<think>` spans, disables speculative drafting while active), `seed`
(an integer `0..4294967294`, the same on both engines: llama-server reserves
`4294967295` for a random seed; on MLX since v2.0.422, seeded requests are
isolated via stateless per-request `mx.random.key` with no global MLX RNG
mutation),
`thinking` (bool or object, see below), `reasoning_effort`, `preserve_thinking` (below), `thinking_loop_guard` (`"off" | "standard" | "strict"`, MLX-only rolling `<think>` loop breaker gated on the `"thinking_loop_guard"` capability; active value on GGUF or unsupported MLX models answers `400`, while stored model defaults drop with a `performance.sampling.dropped` receipt), `stop_sequences`,
`tools`, `tool_choice`, `cache_prompt` (`false` forces a cold prefill, v2.0.498; on MLX it skips `PrefixCacheStore` and `VisionFeatureCache` lookup/store and leaves cached entries alone, while on gguf the request still takes the single slot, replaces the live prompt, and can discard a saved one), `stream`, `metadata`. (`stream_options` was removed in
v2.0.148: a stream always carries usage in `message_delta`, so a client that
still sends `include_usage` gets what it asked for and the field is ignored.)

Every one is optional and **absent means the server's cascade decides**
(server floor, then the model's vendor `generation_config`, then its
`model.heylook.toml` / `heylook.toml` defaults — including per-model
`thinking_budget_tokens` (`>= 1`) and `repetition_context_size` (`>= 1`) across
both MLX and GGUF, while `seed` and `system_prompt` are forbidden on model
configs; `sampler_sources` on `/v1/models` says which layer won per field).
`model` is the exception: a request without one is a 400 listing the ids
(v2.0.150), because there is no default model.

**Unknown fields are ignored, not rejected** — by design, so an Anthropic SDK
sending a field heylook does not implement still works. The exceptions are
named: a removed or stateless-boundary field (`logprobs`, `top_logprobs`,
`sampler`, `preset`, `preset_id`, `show_special_tokens: true`,
`vision_tokens`, `steering`, `response_format`) and a misspelling of a real one
(`enable_thinking`, `max_new_tokens`, `system_prompt`,
`chat_template_kwargs`) each answer **422** naming the right field, the
removal, or `POST /v1/presets/resolve` (for `preset` / `preset_id`). Any other
typo in an optional field is a silent no-op, so check field names against
`/openapi.json`.

`tools` and `tool_choice` (v2.0.283+) follow Anthropic's Messages shape across
both MLX (native `tool_parsers/`) and GGUF (`llama-server`): declare function tools
(`{name, description, input_schema}`), optionally constrain selection via
`tool_choice` (`auto`, `any`, `none`, or `{type: "tool", name}`), handle
`tool_use` content blocks (SSE `input_json_delta`, `stop_reason: "tool_use"`),
and return `tool_result` blocks on the next user turn. Gate on the `"tools"`
capability in `/v1/models`; sending `tools` to a model without it answers 400.

Combining `thinking: false` (or `{"type": "disabled"}`) with a non-off
`reasoning_effort` on a template that rejects that combination answers **400**
before the stream opens (v2.0.316). From v2.0.590+, omitting `thinking` while
sending an off-value `reasoning_effort` (a word in `engine.thinking.depth.off`)
resolves `enable_thinking: false` (`performance.sampling.sources.enable_thinking = "request"`)
and drops thinking-only model defaults (`thinking_budget_tokens`, etc.).

`stop_sequences` (v2.0.151): up to 16 strings of 1-256 characters. The
reply is cut before the first match (the thinking channel is never matched),
generation ends between tokens, and `stop_reason` is `stop_sequence`.

`response_format` (grammar-constrained decoding) was REMOVED from `/v1/messages`
in v2.0.469 and now answers **422** (we do not use GBNF/llguidance constrained
decoding; specify output structure in `system` or a composable text `addon`
preset, or use Anthropic `tools`). Audio encoding `response_format` (`"pcm"` |
`"wav"`) on `POST /v1/audio/speech` is unaffected.

**A trailing assistant message is continued, not answered**: the model picks
up where that text ends (prefill), and a trailing assistant message holding
only a `thinking` block resumes the thinking.

`logprobs` and `top_logprobs` were REMOVED in v1.79.74 along with the token
explorer, the only surface that read them, and so was the
`heylook_logprobs` SSE extension. Sending either now answers **422** naming
the removal rather than dropping it silently -- if you are porting an older
integration, that is the error you will see.
`max_tokens` is deliberately optional here, unlike Anthropic's required
field — sending a client-side default silently overrides the server's
configured floor for the model. Omit what you do not have an opinion about.

(`include_performance` used to be named here too. It was removed from this
wire in v1.79.49 because it controlled nothing: Messages returns telemetry
unconditionally in both modes. Sending it is harmless — unknown fields are
ignored, not rejected — but it does nothing, and it never did.)

`presence_penalty` and `repetition_penalty` **do not count the same tokens on
the two engines**, and no request field can make them agree. On MLX (since
v2.0.60) a penalty sees only what THIS reply has generated -- never the
prompt, the system prompt or earlier turns -- which is what vendor-documented
values assume. On gguf the engine is llama.cpp: its server feeds every prompt
token into the sampler's history and penalises over a recent-token window, so
the TAIL of your prompt is counted along with the reply. A value tuned on one
engine will not behave identically on the other; on gguf in particular a long
final user message is inside the window.

`thinking` also takes Anthropic's object form: `{"type": "enabled",
"budget_tokens": 256}` caps thinking at that many tokens. Omitting
`budget_tokens` inherits any per-model `thinking_budget_tokens` default from
`model.heylook.toml` (silently dropped when thinking is off or the model lacks
`thinking_budget`), or runs uncapped when none is configured. Passing
`budget_tokens: 0` is the **explicit uncap sentinel**: it overrides any
model-level `thinking_budget_tokens` default and runs uncapped on both MLX and
GGUF. The engine enforces a positive cap (llama-server's reasoning budget; on
MLX, heylook's
`GracefulThinkingBudgetCriteria`): for budgets `>= 32` on MLX, once reasoning
reaches the final 15% of the cap, the engine closes cleanly on the next natural
line break or sentence boundary (guarding against decimals, abbreviations, and
dotted code identifiers, and avoiding duplicate newlines) before falling back to
a hard close once the count passes the budget (the token that
crosses it is still emitted, so the close comes one token over); budgets `< 32` and live
`reasoning-end` signals close immediately. Once closed, the thinking block
finishes normally and the answer follows with MTP speculative drafting intact.
It is a cap, not a quality-neutral setting. Offered on models
with the `thinking_budget` capability; on an MLX model whose thinking format
the engine cannot close (harmony) a budget is a 400. Anywhere else it is
accepted and may cap nothing: with thinking off, on a model with no thinking
format, or on a gguf model without the capability (llama-server applies it
only where it finds the template's thinking end tag). Gate on the
capability rather than on the absence of an error. Since v2.0.553 MLX also
closes Muse's recipient-channel thinking, where the close is the multi-token
hop to the reply channel; Muse on GGUF still lacks the capability.

The object form also takes `prefix` (v2.0.551, up to 4096 characters): text
placed inside the model's opening thinking block so generation starts
mid-thought. Omitting `type` with a `prefix` turns thinking on; `prefix` with
`type: "disabled"` is a 422, and it is a 400 on models without thinking, on a
trailing assistant continuation, with a `reasoning_effort` that turns the
model's thinking off (v2.0.565), and on `/v1/cache/warm` with
`open_final_user_turn: true` or unless `messages` ends with a `user` turn (so
also for `messages: []`). The stream does not repeat the prefix: the first
`thinking_delta` is the model's continuation of it. To warm the cache for a
request that carries a prefix, send the same `thinking.prefix` to
`/v1/cache/warm` with a trailing `user` message (omit it for system-only
`messages: []` warms), so the warmed prompt already ends inside the opener. Presets
and conversations can store it as `thinking_prefix` (v2.0.564);
`/v1/presets/resolve` returns it in `messages_payload.thinking.prefix`, or drops
it when thinking resolves off for that model (switch off, or an off depth).
Chat's own stream does open with it, and its saved thinking starts with it
(v2.0.565).

**Starting a reply sooner.** Reading the prompt is most of the wait on a long
conversation, and only the part before the first change is reused. A new system
prompt or a thinking toggle sits at the front on many templates, so all of it is
read again. If the app knows the next prompt before the user sends it (a setting
changed, a conversation opened, a picture attached), post the same `system`,
`messages`, `thinking`, `reasoning_effort` and `preserve_thinking` to
`/v1/cache/warm` with `background: true` and ignore the answer. End `messages`
with the last assistant turn; the next user turn then continues from there. For
pictures attached but not sent, end with a `user` message holding only those image
blocks and add `open_final_user_turn: true`; then send the text after them. It
runs only while the model is loaded and idle, and the real request takes over
and keeps what was finished (v2.0.582).

`preserve_thinking` (v2.0.541, bool) says whether earlier assistant turns'
thinking is replayed into the prompt. Absent follows the model's template
default; `/v1/cache/warm` accepts it so a warm matches the request that
follows. Rows on `/v1/models` that can honour it carry the
`"preserve_thinking"` capability.

Its cost on the next turn depends on the template. With `false`, turn 2
re-reads the previous reply. With `true`, turn 2 reuses all of turn 1 only if
the template replays the earlier thinking exactly as the model wrote it; one
extra token is enough to lose that on Gemma 4 once a turn passes its sliding
window, and then turn 2 re-reads turn 1's thinking. Gemma 4's stock template
adds such a token (a newline before `<channel|>`), but it replays thinking only
on turns that called a tool, so plain chat turns render the same with `true` or
`false`; the bundled `gemma4/01-clean-creative` replays thinking on every turn,
verbatim since v2.0.570. The chat-template endpoint's `replay_stable` reports
this per template (v2.0.573). Two-turn records
for Qwen 4 35B and Gemma 4 26B are in `data/perf/preserve_cache_*_20261221.json`.
Leaving the field unset follows each template's default, which is the cheaper
setting on both of those models (Gemma 4 `false`, Qwen 4 `true`).

`reasoning_effort` values are **the model's own**. Read them off the model's
row on `/v1/models`: `engine.thinking.depth.values` (and `aliases`), with
`default` for what "unset" means. A value the model does not offer is a 400
before any stream, naming the model's values. Where `depth.unknown` is
`verbatim` the template pastes any word in, and any value is accepted. The
server sends the value under the template's own variable name, so the same
field reaches Muse's `reasoning_strength` or MiniMax's `thinking_mode`.

---
