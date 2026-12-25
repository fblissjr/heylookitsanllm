# Backend API Contract: Messages, Inference & Image Plan

Part of [docs/api_contract.md](../api_contract.md). External integration guide: [docs/api_integration.md](../api_integration.md).

## Base URL & Browser Guards

Base: same-origin. Always-on browser guards (`AccessGateMiddleware`, v2.0.264; hardened v2.0.319 & v2.0.489): every HTTP response carries `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' data: blob:; connect-src 'self' blob: data:; object-src 'none'; base-uri 'self'; frame-ancestors 'self'; form-action 'self'` (`_CSP_APP`, the same on every route since v2.0.532: `/docs` is this server's own page over vendored Swagger UI and loads nothing from another origin; `/redoc` and `/docs/oauth2-redirect` answer `404`), `X-Frame-Options: SAMEORIGIN`, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: same-origin`, and every state-changing request (`POST`, `PUT`, `PATCH`, `DELETE`, WebSockets) is refused with `403` (`error.code = "csrf_rejected"`) whenever `Sec-Fetch-Site` is not `same-origin`/`none` or `Origin` does not match `Host` (or a recognized rightmost `X-Forwarded-Host` in `own_names`/`allowed_hosts` from a trusted proxy in top-level `trusted_proxies` in `heylook.toml`, defaulting to loopback + RFC1918 + CGNAT `100.64.0.0/10` + ULA `fc00::/7`); non-browser clients omitting both headers pass. Two opt-in auth layers (both off by default):
1. **Server-wide access gate** (`AccessGateMiddleware`, v2.0.263; API-key throttling v2.0.489/v2.0.491): turns on when `HEYLOOK_API_KEY` or a mode-600 `~/.heylook/api_key` (`$HEYLOOK_API_KEY_FILE`) is set (never in `heylook.toml`). Covers every HTTP/WebSocket route, static frontend asset, and streaming response with zero source-IP exemptions; only `/health` (`200 {"status": "ok"}`, or HTTP `503 {"status": "stalled"}` since v2.0.422 if an active generation worker stalls past `HEYLOOK_WORKER_STALL_SECONDS`, default `300s`, `<= 0` disables, idle never stalls, zero extra fields disclosed), `/login`, and `/login`'s six static assets (`/css/tokens.css`, `/css/primitives.css`, `/css/app.css`, `/js/login.js`, `/icon.svg`, `/favicon.ico`) are exempt. Accepts `x-api-key: <key>`, `Authorization: Bearer <key>`, or the `heylook_session` cookie (`POST /login` mints a random 256-bit token stored hashed in `SessionStore`, `HttpOnly; SameSite=Strict`, `Secure` over HTTPS, host-only; repeated failures on either `POST /login` (`auth.LOGIN_RATE_LIMIT_MAX_FAILURES` failures per `auth.LOGIN_RATE_LIMIT_WINDOW_SECONDS`) or invalid `x-api-key` / `Authorization: Bearer` credentials (`auth.API_KEY_RATE_LIMIT_MAX_FAILURES` in the same window; a separate count, consulted only when a request carries one of those headers) are throttled per client with `429` + `Retry-After`, keyed on the socket peer or, when the peer is loopback or listed in top-level `trusted_proxies` in `heylook.toml`, the rightmost `X-Forwarded-For` hop; `POST /logout` revokes and clears it; state-changing cookie requests additionally require at least one of `Origin` or `Sec-Fetch-Site` to be present; cookie-authenticated responses carry `X-Heylook-Session: 1` so the UI shows **Sign out**, and unauthenticated API calls return `401` `error.code = "auth_required"`).
2. **Optional admin second factor**: `HEYLOOK_ADMIN_TOKEN` (`X-Heylook-Admin-Token`) on `/v1/admin/*`, `/v1/data/clear`, and `/v1/cache/clear` (headless callers only; the web frontend never sends `X-Heylook-Admin-Token`, so setting it breaks UI admin pages).

## Shared Engine Invariants (Continuation, Errors, Defaults, Thinking)

**Chat completions** `POST /v1/chat/completions` and **Batch** `POST /v1/batch/chat/completions`:
REMOVED in v1.79.66, together with the OpenAI SSE grammar (`choices[].delta` chunks, `data: [DONE]`,
the `: keepalive` comment), `stream_options.include_usage` and the usage chunk's `timing`, the
server-side resize params (`resize_max`, `resize_width`, `resize_height`, `image_quality`,
`preserve_alpha`) and the `processing_mode` batch modes. No v3 page had called either since v1.74.0
(chat generates through `/v1/conversations/{id}/generate` since v1.66.0; notebook and explore speak
`/v1/messages`) and the owner's other project speaks `/v1/messages`, so one generation now has one
grammar. Image downscaling is the client's job everywhere (`image-prep.js`). The facts first
documented on that route that are about the ENGINES rather than the wire still hold and are kept here:
- **Continuation / prefill (`continue_final_message`, added v1.61.0; the flag was a ChatRequest field,
  reached today through the generate route's `continue` mode below, while `/v1/messages` continues a
  trailing assistant message by convention with no explicit field):**
  finish the FINAL message instead of opening a new assistant turn. Absent =
  auto: a trailing assistant message is continued (both providers; before
  v1.61.0 this convention only suppressed the generation prompt on MLX and
  the turn still rendered CLOSED -- it did not actually continue). `true` =
  continue whatever the final message is, ANY role -- user-role continuation
  is MLX-only (llama-server prefills assistant turns natively but has no
  user-turn spelling; gguf 400s). `false` = never continue (MLX opens a
  fresh assistant turn; gguf 400s on a trailing assistant message, which
  llama-server always continues). The response carries ONLY the continuation
  text on every provider (llama-server's prefill echo is stripped
  server-side; an all-text parts-list prefill is flattened with the same
  ' '-join rule as MLX and works -- v1.61.1). Image history continues on both
  providers (MLX since v2.0.51: the vision strategy leaves the final turn open
  through the same template kwarg as the text path, mid-thought resume
  included). STREAMING caveat (v1.61.1): these
  refusals fire after HTTP 200 + headers have flushed, so they surface as an
  in-band SSE error frame: an Anthropic `error` event typed `invalid_request_error` (code
  `invalid_request`) -- never `server_error`. Clients should treat that frame as a 400.
  v3's Save & Continue on the message editor is the generate route's `continue` mode: PUT the
  edit, truncate after, generate with the anchor as the final message, merge back into
  the SAME message row (both roles; the button hides for user messages on
  gguf models).
- **503 backpressure**: `{error:{code:"model_overloaded"}}` + `Retry-After`, `X-RateLimit-*` headers — v3
  should surface this as a friendly "server busy, retrying" state, not a raw error. (As built: the bounded
  retry lives in `streaming.js` itself with an `onRetryWait(seconds, attempt)` callback; pages only render
  the status line.)
- **Mid-stream generation failure (v1.31.1+)**: the backend emits an in-band `event: error` with
  `{"error":{"message":..., "type": "server_error", "code":"generation_failed"}}` — never as a content
  delta (the removed OpenAI wire spelled it as a `data:` frame followed by `[DONE]`).
  Non-streaming requests get HTTP 500 with the message in `detail`.
  `streaming.js` converts the payload to a thrown error routed to `onError`. Clients must never render
  `error.message` as assistant content.
- **Model routing failure = 400 (v1.44.5)**: an unknown/disabled `model`, or omitting `model`, returns
  HTTP 400 with the reason + the available ids in `detail`. There is no default model (v2.0.150): no
  config fallback and no "whatever is loaded" fallback, so a request naming no model is always a 400 — on `/v1/messages` (and on the removed OpenAI route). It was a 500 through v1.44.4. A failed
  model *load* (corrupt weights, unsupported architecture) is still a 500: 400 means "pick a different
  model", 500 means "this model is broken".
- **Startup loads nothing (v1.44.4)**: only an explicit `--model-id` pre-warms a model at boot, so the first request to any model pays the load. v3 must not assume a
  model is resident — the models page reflects real state.
- **Server-side defaults**: when the request and the model config are both silent, the cascade
  answers with the model's OWN published settings (generation_config.json on MLX, the GGUF header's
  `general.sampling.*` on gguf), and only where those are silent too with a two-value fallback
  (`temperature 1.0, top_p 0.95`) plus a `max_tokens 16384` stop. Named sampler bundles and
  `default_sampler` were removed in v2.0.30. The UI's null-means-cascade settings contract is
  unchanged -- and `sampler_defaults` on the admin row is what a blank field should PRINT.
- **Thinking default.** Since v1.79.62 an omitted `thinking` resolves through the cascade
  request > heylook.toml `enable_thinking` > the model's thinking capability, and the admin row's
  `thinking_default` is that cascade's own answer. History of the previous rule: **omitting
  `enable_thinking` meant OFF, on every engine (2026-08-07 through v1.79.61)**. v3's toggle was
  binary — it sends `true` or omits the key, never `false` — so what "omitted" resolves to
  IS the off state. MLX always resolved it to an explicit `False`; gguf only sent
  `chat_template_kwargs` for a non-None value, so an omitted key handed llama-server's
  `--jinja` run to the GGUF's own template default — thinking ON for gemma-4 / Qwen3.6 /
  DeepSeek-V4. One checkbox, opposite meanings per engine, and no way at all to turn
  thinking off on a gguf model. The shared cascade
  (`samplers.resolve_effective_sampling`) now materializes the effective switch
  unconditionally instead of only when the thinking overlay fires, so both providers
  send an explicit bool. A tri-state (auto/on/off) that makes the template default
  reachable again was the deferred Phase-3b design item; the v1.79.62 cascade is what landed.

## Messages (`POST /v1/messages`, Cache Warm & Cancellation)

**Messages** `POST /v1/messages` (v1.74.0: THE wire notebook and explore speak —
Phase 3b; chat uses its conversation-scoped sibling below; the OpenAI-compatible
/v1/chat/completions was removed in v1.79.66):
- Usage (v2.0.78, plan W5, owner decision): Anthropic-shaped on both modes
  and on the generate route. `input_tokens` = PROCESSED,
  `cache_read_input_tokens` = reused (null when the engine reported no cache
  count), from the provider's `CacheReport` through
  `perf_collector.usage_counts`. `performance.cache` =
  `{prompt_tokens, cached_tokens, processed_tokens, outcome:"reused"|"miss"|
  "ineligible", cause, reason, vision_cached_images?, vision_total_images?,
  vision_feature_hits?, vision_prefix_skipped?}`. `vision_cached_images`,
  `vision_total_images`, `vision_feature_hits` (served from `VisionFeatureCache`),
  and `vision_prefix_skipped` (skipped via restored KV prefix) (v2.0.346 / v2.0.509,
  omitted on text-only turns) report how many request images/videos skipped the vision tower. `cause` (v2.0.80) is the machine-readable why,
  null when none is known: `memory | cold | new_image_set` on an MLX miss (v2.0.87, native MLX
  engine: `memory` (v2.0.116) = the prefix cache is holding back for lack of memory headroom,
  because something else holds the memory; `cold` = the prefix cache was empty; `new_image_set` = no stored prefix matched before or including this request's images -- on `b1_runner` (v2.0.346), prefix-scoped media hashing reuses earlier text and pinned-image prefixes even when later turns add or swap images; MLX no longer reports
  `ineligible`), or
  `cold | no_common_prefix | probable_template_diverged |
  probable_budget_skipped | probable_evicted` (gguf, from heylook's cache witness;
  `probable_*` is inferred, not engine-reported); `reason` says it as a sentence; `performance.speculative` = `{drafted, accepted,
  emitted, acceptance_rate, draft_share, rounds?, block_size?, tokens_per_round?, rounds_per_second?, hit_cap_rate?}` (replaces `draft_acceptance`, which
  meant accepted/drafted on gguf and accepted/emitted on MLX); `performance.decoding` (v2.0.340) = `{layer_contrast?, layer_contrast_ref_layer?, draft_blocked?, thinking_loop_guard?, thinking_loop_broken_at?}` (omitted when no decoding modifier or draft-skip applied; `draft_blocked` enum includes `"pipeline_parallel"` alongside `"layer_contrast"|"logits_processor"|"max_context"`; `layer_contrast` passes through `<think>...</think>` at `0.0` when thinking is active and contrasts visible output tokens; `thinking_loop_broken_at` records the 1-based thinking token count where the online loop-breaker forced the thinking block closed); `performance.sampling` (v2.0.458) = `{values, sources, dropped?}` (effective sampler values, winning cascade layer per key `"default"|"vendor"|"model"|"request"`, and optional `dropped`: `[{key, source, reason}]` listing non-fatal stored-default drops with enum `reason`: `"thinking_disabled"|"unsupported_depth"|"unsupported_capability"` — derived directly from `resolve_effective_sampling_trace` on both MLX and gguf; persisted into `db.message_stats` and shown 1-tap deep in Chat's message stats `<details>`).
- Body: `{model?, messages:[{role:"user"|"assistant", content}], system?,
  max_tokens?, temperature?, top_p?, top_k?, min_p?, top_n_sigma?, xtc_probability?, xtc_threshold?,
  repetition_penalty?, repetition_context_size?, presence_penalty?, layer_contrast?, seed?, thinking?,
  thinking_loop_guard?, reasoning_effort?, preserve_thinking?, stream?}`. `top_n_sigma` (`0.0..10.0`, `0.0` = off; `-1.0` sentinel accepted where supported) filters finite logits below `max(z) - n * std(z)` before temperature scaling (lossless under drafting). `xtc_probability` (`0.0..1.0`) and `xtc_threshold` (`0.0..1.0`, default `0.10`; `> 0.5` disables exclusion) run deterministic expectation-averaged `SS_XTC` on MLX (reply-only, newline/control-protected, lossless under speculative verification) and coin-flip XTC on GGUF. `seed` is an integer `0..4294967294` (`config.SEED_MAX`; llama-server reserves `4294967295` for a random seed, so a seed means the same on both engines); outside it is `422`. `system` is TOP-LEVEL (no system role in the array) and accepts either a plain string or an ordered list of `{type:"text", text}` and `{type:"image", source:{...}}` blocks (`v2.0.347`, preserving exact interleaved text/image order). `system` image blocks require the `"system_media"` capability (`engine.vision.supports_system_media == true`, runtime-probed from the active chat template on both MLX and GGUF); sending system images to a model whose template does not render structured system media is a loud **400** before streaming. User messages also accept `video` content blocks (`v2.0.349`, gated on the `"video"` capability / `engine.vision.supports_video == true` on video-capable MLX VLMs): `{type:"video", source:{type:"frames", frames:[{media_type:"image/...", data:"<b64>"} | {url:"..."}], fps?:2.0}}` (zero-MP4 frame bursts, 1..64 frames, aligned cleanly to `temporal_patch_size`), `{type:"video", source:{type:"base64", media_type:"video/...", data:"<b64>", fps?}}`, or `{type:"video", source:{type:"url", url:"https://...", media_type?, fps?}}` (SSRF-validated, bounded to 64 MiB). Non-user video turns, unsupported MLX models, and GGUF models fail loudly with HTTP **400**. `thinking`
  is the Messages spelling of `enable_thinking` (same tri-state — v3 derives
  the rename in `messagesParams()`, settings.js, never a second bag). It also
  takes Anthropic's object form `{type?: "enabled"|"disabled", budget_tokens?, prefix?}`
  (v2.0.91; `prefix` added in v2.0.551): `budget_tokens` is the engine-enforced thinking cap (`thinking_budget_tokens`
  in the conversation's params bag, where it is gated on the `thinking_budget`
  capability; on MLX, `GracefulThinkingBudgetCriteria` closes budgets `>= 32`
  gracefully on a natural line break or sentence boundary inside the final 15%
  of the budget before falling back to a hard close once the count passes the
  budget: the token that crosses it is still emitted, so a hard close follows
  `budget_tokens + 1` thinking tokens), `prefix` (optional string up to 4096 chars) pre-injects text inside the model's opening thinking/thought block (`<|channel>thought\n`, ` to=self<|message|>`, `<think>\n`) so generation begins mid-thought (implicitly enables thinking when `type` is omitted; `422` with `type="disabled"`, `400` on non-thinking models, trailing assistant continuations, or `/v1/cache/warm` with `open_final_user_turn=true` or unless `messages` ends with a `user` turn (so also for `messages: []`), and since v2.0.565 with a `reasoning_effort` that turns the model's thinking off -- both engines ask the one check, `thinking_controls.thinking_prefix_refusal`; `loop_contrast` was retired in v2.0.551 and returns `422`, like every retired field (it was ignored in v2.0.563-564 only)), and an absent `type` keeps the model's default; `thinking_loop_guard`
  (`"off" | "standard" | "strict"`, v2.0.472, MLX-only, gated on the `thinking_loop_guard`
  capability; active values on GGUF or unsupported models return `400`) runs a zero-GPU-sync
  rolling token-ID repetition detector inside `<think>` blocks and triggers the same clean
  `</think>` close sequence when a loop trips (reporting `thinking_loop_broken_at` on
  `performance.decoding`); a
  request still sending `sampler` (or `preset`) gets a 422 naming the v2.0.30
  removal rather than a silent drop, one sending `chat_template_kwargs` (llama-server's
  spelling) gets a 422 naming `thinking` and `reasoning_effort` (v2.0.86), and one sending `show_special_tokens`
  gets the same treatment for the v2.0.38 removal (below), as do `vision_tokens` (removed v2.0.64,
  refused since v2.0.178; image cost is capped by the pixels sent), `steering` (LLM activation steering removed in v2.0.403; TTS `prosody` on `/v1/audio/speech` is unaffected), and `response_format` (grammar-constrained decoding removed from `/v1/messages` in v2.0.469; specify structure in `system` / composable text `addon` presets or use `tools`; `/v1/audio/speech` `response_format` is unaffected). `tools` and `tool_choice`
  (Anthropic shape: `{name, description?, input_schema}` and `{type:"auto"|"any"|"none"|"tool", name?}`)
  are supported across MLX (native `tool_parsers/`) and GGUF (`llama-server --jinja`) on models carrying
  the derived `tools` capability (v2.0.283); tool calls emit Anthropic `tool_use` content blocks
  (streaming via `input_json_delta`) with `stop_reason: "tool_use"`, and follow-up user turns accept
  `tool_result` blocks alongside replayed assistant `tool_use` blocks. `stop_sequences` (v2.0.151,
  up to 16 strings of 1-256 chars) cuts the REPLY before the first match, never the
  thinking, the same on every engine (applied at the Messages boundary,
  `stop_sequences.py`, not handed to llama-server, whose `stop` also matches reasoning):
  `stop_reason: "stop_sequence"` and `stop_sequence: "<the match>"` on the response or
  the `message_delta`, and the generation is ended between tokens. The conversation
  generate route takes the same field per request (v2.0.153) and persists the reply cut
  where the stream was; it is not a stored param. `max_tokens` is deliberately OPTIONAL unlike Anthropic's:
  absent = the server-side sampler cascade's default (a hard schema default
  here silently overrode the cascade for every client that omitted it).
  `cache_prompt` (optional `bool`, v2.0.498): `false` forces a cold prefill for
  that request — on MLX it bypasses `PrefixCacheStore` lookup/touch/store and
  `VisionFeatureCache`, leaving existing cached entries alone. On GGUF it
  forwards `cache_prompt: false` to `llama-server`, which only forces a cold
  prefill: the request still takes the single slot, replaces the live prompt,
  and can discard a saved one. Both report `performance.cache` with
  `outcome: "ineligible"` and `cause: "cache_prompt_false"` (when
  `cached_tokens == 0`). Omitted or `true` uses normal caching.
  `show_special_tokens` was REMOVED in v2.0.38 and is a 422, not a silent
  drop. It was a per-BROWSER display pref that decided what the conversation
  store PERSISTED, so the same conversation continued from two devices
  accumulated rows of two kinds with nothing on the row recording which was
  which. Declared specials are now always stripped (a future read-time strip
  design was deferred rather than built).
- **Anthropic conformance (v1.79.39-40):** media blocks accept Anthropic's
  NESTED `source` object (`{type:"image",source:{type:"base64",media_type,data}}`)
  as well as the original flat `source_type` form -- the flat one was the only
  accepted spelling before, so a correctly-formed Messages request was a 422.
  A flat field sent as an explicit `null` counts as ABSENT and is filled from
  the nested object (v1.79.41): a client generated from `/openapi.json`
  serializes every unset optional as null beside the nested `source`, and
  until .41 both the gate and its `setdefault` tested key PRESENCE, so that
  request 422'd on the spelling the docs recommend. Filling is **per field**
  (v1.79.42 — .41 still had a whole-block early return, so one set flat field
  suppressed filling of all the others). Flat values that are actually set
  still win. The nested object is ignored wholesale in exactly one case: the
  two spellings DISAGREE about the kind of source (flat `source_type:"url"`
  against nested `type:"base64"`), where merging would build a block the
  caller never described.
  A block that declares a source type and carries NO payload is a **422**
  (v1.79.42), not a silent drop: `converters.py` requires `data` for base64
  and `url` otherwise, and previously `continue`d past a payload-less block —
  so the request answered 200, the text survived, and the model never saw the
  image.
  Thinking blocks and `thinking_delta` carry the text under BOTH `thinking`
  (Anthropic's field) and `text` (v3's readers, `streaming.js`); `stop_reason`
  is now `end_turn`/`max_tokens`/`stop_sequence` rather than the provider's
  OpenAI `"stop"`/`"length"`, mapped through one table
  (`converters.STOP_REASON_FROM_FINISH_REASON`) shared with the generate
  route below. `content_block_start` opens with its content field present and
  empty (`{type:"text",text:""}`). Remaining deliberate differences from
  Anthropic are enumerated in [api_integration.md](../api_integration.md).
- Streaming: the Messages SSE grammar (`message_start` / `content_block_*` /
  `message_delta` / `message_stop`) plus the namespaced `heylook_*` extensions
  (`heylook_saved`, `heylook_progress`; `heylook_logprobs` was REMOVED in v1.79.74).
  `updated_at` is a change stamp for the WHOLE conversation: every message
  write (append, edit, delete, truncate, generate commit) bumps it, not only
  metadata PUTs. Clients may skip re-fetching the body when it is unchanged
  (v3's resume sync does, v1.79.3).
- **Prefill-only cache warm (`POST /v1/cache/warm`, added v2.0.347):**
  `{model, system?, messages?:[], tools?, tool_choice?, thinking?, reasoning_effort?, preserve_thinking?, open_final_user_turn?:false, background?:false}` -> `{status:"warmed"|"aborted"|"skipped", reason?, model, prompt_tokens, cached_tokens, processed_tokens, outcome, open_final_user_turn, vision_cached_images?, vision_total_images?, elapsed_ms, request_id}`. Prefills the prefix without emitting tokens (`max_tokens: 0`) and stores the KV/recurrent checkpoint for immediate reuse on the next `/v1/messages` turn. Supports both system-only warm (`messages: []`, `open_final_user_turn: false`) and open trailing user-turn warm (`open_final_user_turn: true`, with `messages[-1].role == "user"` e.g. a pending webcam image before speech transcription finishes, snapshotting right before `<|im_end|>` so the live `/v1/messages` turn appends text as a pure suffix restore). `thinking.prefix` returns HTTP `400` with `open_final_user_turn: true` or unless `messages` ends with a `user` turn (so omit it for `messages: []` system-only warms). Honors `X-Request-ID` and `DELETE /v1/requests/{id}` cancellation, returns immediately on exact cache hits (`PrefixCacheStore.has_exact`), and returns HTTP `400` on unsupported GGUF open-turn/empty-message shapes.
  `background: true` (v2.0.582, MLX only) makes the warm opportunistic: it never loads a model, never queues behind a request, does not count against queue capacity, and does not block a model switch or unload. Any real request, or a newer background warm, stops it within one prefill step; what it finished stays cached and the next request with that prompt continues from there. `skipped` carries `reason`: `not_loaded`, `unsupported` (gguf), `busy` or `nothing_to_warm`. `aborted` reports only `processed_tokens`.
- **Shared-prefix message branches (`POST /v1/messages/branches`, added v2.0.556):**
  `{...MessageCreateRequest fields, branches:[BranchArmParams, ...] (2..8 items)}` on MLX models advertising `"shared_prefix_batch"` (`400` on GGUF or `layer_contrast > 0`; `422` on `< 2` or `> 8` arms or forbidden per-arm fields like `system`/`thinking`). Prefills the shared prompt once at `B=1` (reusing `PrefixCacheStore` and `VisionFeatureCache`), forks the cache across arms, and decodes lockstep `(B_active, 1)` steps with active-row compaction on early EOS. `BranchArmParams` (`extra="forbid"`) overrides post-prefill sampler controls only (`max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`, `repetition_penalty`, `repetition_context_size`, `presence_penalty`, `seed`, `stop_sequences`). Non-streaming returns `{id, type:"message_branches", model, branches:[...], usage, performance}`; streaming (`stream: true`) multiplexes Anthropic SSE frames tagged with `branch_index: 0..B-1` and ends with `event: branches_stop` carrying aggregate `usage` and `performance`. Honors `X-Request-ID` and `DELETE /v1/requests/{id}` cancel-all.
- `POST /` (201) `{title,model_id?,system_prompt?,system_media?,params?,applied_preset_id?,applied_preset_ids?}` → full conv incl `messages:[]`, `system_media:[]`, `applied_preset_id`, and `applied_preset_ids:[]`.
  `applied_preset_id` (added v1.59.0) / `applied_preset_ids` (added v2.0.433) at create is the new-document preset
  inheritance: the document explicitly STARTS as that preset stack, which counts as
  an apply under the stamp rules below. When `applied_preset_ids` is sent, `applied_preset_id` mirrors its first entry (or `null` when empty); sending legacy `applied_preset_id` mirrors `[id]`.
- `GET /{id}` → conv **with** `messages:[{id,role,content,thinking,position,stats,...}]` ordered by position and `system_media:[{type:"image",source:{type:"url",url:"/v1/conversations/{id}/system-media/{media_id}",media_type,media_id}}]`.
  `stats` (v2.0.82, plan W5) is null or, on an assistant row the generate route wrote, what that
  generation measured: `heylook_saved.timing`'s fields plus `output_tokens`, with `cache.reason`
  dropped (counts, rates and enum tokens only; `message_stats` table, additive). Every route that
  returns a stored row carries it; a continuation replaces it with the latest run's.
- `PUT /{id}` `{title?,model_id?,system_prompt?,system_media?,params?,applied_preset_id?,applied_preset_ids?}` (only set fields patched; empty→400; `applied_preset_ids` and `applied_preset_id` stay bidirectionally mirrored) → updated conv
  **without messages** (asymmetric — keep your in-memory messages, don't trust PUT to return them).
- `GET /{id}/system-media/{media_id}` (v2.0.347) → immutable stored system-image bytes (`Cache-Control: immutable`), resolved back to inline bytes by `/generate` and `/prompt`: placed inside `role: "system"` when the target model advertises `"system_media"`, dynamically hoisted to the start of the first `user` turn (`system_media_placement: "first_user"`) on vision-capable models lacking native `"system_media"` (MLX and GGUF, with a post-hoist MLX prefix-cache checkpoint), or disclosed in `dropped_media.images` when the target model lacks `"vision"` (or no user turn exists). Cross-owner `/v1/(conversations|presets)/<id>/system-media/<sha>` URLs copy blobs on write so applying a preset or cloning a conversation stays self-contained.
- `POST /{id}/clone` (201) `{title?}` → full cloned conv incl messages and cloned media blobs.
- `DELETE /{id}` → `{status:"deleted",id}`.
- `POST /{id}/messages` (201) `{role,content,thinking?}` → message.
- `PUT /{id}/messages/{msgId}` `{content?,thinking?}` → message.
- **Content blocks (added v1.34.20, server-side SQLite store):** `content` accepts a plain
  string OR a Messages-style block list, e.g.
  `[{type:"image",source:{type:"base64",media_type,data}},{type:"text",text}]`.
  Every message response carries BOTH `content` (flattened text of the text
  blocks — back-compatible; render targets that only know strings keep
  working) and `content_blocks` (the full stored list — the image-rendering
  source of truth). Strings normalize to one text block. Interleaved text and
  image blocks in a user message preserve their exact sequence on both `mlx`
  and `gguf` (MLX since v2.0.207; earlier MLX builds hoisted images ahead of
  the turn's concatenated text).
- **Media by reference (v1.73.0, schema v7):** base64 media never persists
  inline. Every message WRITE relocates it into a per-conversation blob
  store (content-addressed, deduplicated) and the stored block becomes
  `{type:"image",source:{type:"url",url:"/v1/conversations/{id}/media/{media_id}",
  media_type,media_id}}` — so conversation reads are text-sized and the
  browser fetches/caches media separately. `GET /{id}/media/{media_id}` →
  the bytes (`Cache-Control: immutable`; content-addressed, safe to cache
  forever). Clients render `source.url` directly and SEND base64 as before;
  `media_id` is the server's internal marker (round-tripping a stored block
  back through a write keeps it; a foreign/dangling one is stripped). The
  generate saga resolves these blobs back to inline bytes at wire-build
  time — providers never see the internal URLs. Blobs are garbage-collected
  when the last referencing message goes; deleting a conversation deletes
  its blobs.
- **Per-message model attribution (v1.73.0, schema v7):** message rows carry
  `model_id` — which model produced an assistant row (stamped by the
  generate saga's fresh-row commits; null on user turns; a continuation
  keeps the anchor's original stamp rather than misattributing a co-written
  row). Metadata only, no content.
- **Audio input (added v1.42.0, gguf models only):** the Messages API
  accepts the block form `{type:"audio",
  source:{type:"base64"|"url", media_type?, data?|url?}}` -- or the original
  flat `{type:"audio", source_type:"base64"|"url", media_type?, data?|url?}`,
  both accepted since v1.79.39. Only models with
  the `audio` capability (gguf/llama-server) serve it — MLX models return
  400. The v3 attach affordance is capability-gated on `vision`/`audio`
  (shipped v1.43.0: gated attach button + dynamic accept list, audio chips
  in the strip, `<audio controls>` rendering; stored `audio` blocks reach
  the model through the generate route, which builds the request from the
  store).
- `DELETE /{id}/messages/{msgId}` → `{deleted:1,id}` (v1.73.0). Deletes
  exactly one message; later rows keep their positions (gaps are fine —
  ordering and appends are position-based, nothing assumes density). This is
  what the v3 Delete button calls: delete means delete, not truncate.
- `DELETE /{id}/messages?after={pos}` → deletes `position > pos`. API-level
  truncation only since v1.73.0 — the v3 client no longer calls it (the
  generate saga owns regenerate/continue truncation server-side, and message
  delete is the single-row form above).

## Thinking Depth (`reasoning_effort`) & Image Plan

`ChatRequest.reasoning_effort` is thinking DEPTH (v2.0.95, plan W2): a bounded word in the
MODEL's own template spelling. The server renders the in-force template to find its
controls and reports them as `engine.thinking` on every model row:
`{switch: "enable_thinking"|null, depth: {variable, values, aliases, default,
unknown: "raises"|"ignored"|"verbatim"|"fallback", changes_prefix, off} | null, template}` — or
null when there is no template to judge. `template` names the copy the controls were read
from, picked by the same ladder the load walks: on gguf an explicit path, the heylook
override, a `chat_template.jinja` beside the weights, then the template embedded in the
GGUF (`"embedded in the GGUF"`); on MLX the override, `chat_template.jinja`,
`tokenizer_config.json`, then `chat_template.json`. So a jinja beside the weights decides
the levels even when the GGUF's own template offers different ones, and a template with a
switch and no depth is on/off (or the model's default) only. Each `sources` entry of the
template view carries the same shape under `thinking`: what that copy would offer in force.
v3 names the source on the depth row ("Levels from ...") and on the switch row when there
is no depth ("On/off only: ... defines no thinking depth"). `values` are the distinct choices in template order;
`aliases` map other accepted spellings to them; `off` (v2.0.159) lists the values that render the same prompt as the switch set to false, which v3's single thinking control folds into its Off; `unknown: "verbatim"` means the template
pastes any word in (gpt-oss, Muse), so any value is accepted. The value is sent under the
template's OWN variable (`depth.variable`: Muse's `reasoning_strength`, MiniMax's
`thinking_mode`), whenever set and never gated on thinking being on. A value the model
does not offer is a **400 before any stream** on `/v1/messages`; the conversation generate
route drops it from stored params instead (the model runs at its default). v3 never
sends one: since v2.0.184 `reconcileSettings(model)` removes it from the document when
the document loads, the model switches or a preset is applied, and names it. The `reasoning_effort` capability means
`engine.thinking.depth` is non-null. Since v2.0.159 v3 shows ONE thinking control
(`#set-enable_thinking`): Default / Off / On / `level:<value>` for each value not in
`off`, writing the same two stored keys (`enable_thinking`, `reasoning_effort`) together.
Since v2.0.172 `on` is offered only when `depth.default` is null or folded into `off` (a
stored bare `enable_thinking: true` otherwise shows as `level:<default>`), and
`thinking_budget_tokens` is an indented sub-row of that control, hidden while thinking is
off and absent when `engine.thinking.budget.enforced` is false. Since v2.0.564
`thinking_prefix` ("Thinking opener", `#set-thinking_prefix`) is a text sub-row under the
same rule; Loom leaves it out of its panel (`omitKeys`) because its forks continue partial
replies, and the Presets editor hides it only while the preset turns Thinking off (v2.0.565;
"not set" shows it, so an opener-only add-on preset can leave the switch to the model).
Off keeps the stored level. A verbatim template with no switch keeps a text box with
suggestions (`#set-reasoning_effort`). `changes_prefix` adds the note that changing it
mid-conversation re-processes the conversation.

**Image plan** (v2.0.101, plan W4; budget solver v2.0.348; unload-safe static geometry v2.0.528) `POST /v1/models/{id}/image-plan` `{sizes:[[w,h],...], max_tokens?, budgets?}`
(1-16 sizes; optional `max_tokens` 16..16384) → `{model_id, engine, images:[{size, tokens, target, recommended?, recommended_tokens?}], max_tokens?, estimated?, source}`: what an image
of each size adds to the prompt, and the size the engine resizes it to where it says
(`target` is null on resident llama.cpp; on MLX includes Qwen grids, Gemma 4 `image_position_ids`, and 4-D pixel tensors). When `max_tokens` is provided, each row also computes a patch-aligned, aspect-preserving `recommended` size using `engine.vision` geometry and verifies `recommended_tokens` through the loaded engine (backing off once on continuous pixel-budget models if wrapper delimiter tokens push it past `max_tokens`, while stepped models with `supported_soft_tokens` keep their snapped tier). When resident, derived from the engine itself: the loaded MLX model's own
processor (`engine: "mlx"`), or the running llama-server's own token counter (`engine: "llama.cpp"`, no vision encode). When unloaded, falls back to static checkpoint / `mmproj` vision geometry (`estimated: true`, never loads weights or spawns a subprocess); returns **409** when unloaded and static patch geometry is unavailable, or **400** for a model served without images.
The same image can cost very different amounts on the two engines (llama.cpp caps image
tokens where the MLX processor does not), which is why the answer is per model, not per
family. v3 chat calls it at staging, after a model switch and after each
residency refresh, for each staged image's size and its original's size: the
thumbnail shows the staged cost, "Fit" resizes the original to the
planned `target` (a model that reports none gets no Fit), and the composer's
patch-aligned token-budget picker resizes staged images from their original in one
pass to the active model's patch grid. Since v2.0.586 the picker offers only sizes that
change something on the selected model (`imageBudgetOptions`), and sends the choice as
the image block's `max_tokens`; `budgets` (one per size, or null) prices images that carry one.

**Per-image budget** (v2.0.586): an `image` block takes `max_tokens` (16..16384), on
`/v1/messages`, `/v1/cache/warm` and conversation messages, where it is stored with the
picture. It is per picture so that a new picture's size never re-reads the earlier ones.
Gemma 4 resizes every picture, larger or smaller, to fill one step
(`engine.vision.supported_soft_tokens`), so there the budget picks the step, above or below
the default; a picture already on the patch grid at that step is left as it is. Other MLX
models shrink a picture that costs more. gguf ignores it. `system_media` stores none.
