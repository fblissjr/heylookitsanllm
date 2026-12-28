# API Integration: Streaming, Errors, Auth & Checklist

Part of [docs/api_integration.md](../api_integration.md). Authoritative contract: [docs/api_contract.md](../api_contract.md).

## 4. Streaming

Set `stream: true`. Events, in order:

```
event: message_start          data: {type, message:{id, role, model, content:[], usage}}
event: content_block_start    data: {type, index, content_block:{type:"text", text:""}}
                              data: {type, index, content_block:{type:"thinking", thinking:"", text:""}}
event: content_block_delta    data: {type, index, delta:{type:"text_delta", text}}
                              data: {type, index, delta:{type:"thinking_delta", thinking, text}}
event: content_block_stop     data: {type, index}
event: message_delta          data: {type, delta:{stop_reason}, usage}
event: message_stop           data: {type, performance:{generation_duration_ms, ...}}
```

Two more can appear at any point after `message_start`, and a conformant
Messages parser already ignores both:

```
event: ping                   data: {type:"ping"}
event: heylook_progress       data: {type, prefill:{processed, total}}
```

`ping` is the keepalive (v1.79.65; an SSE comment `: keepalive` before
that, gone from the server with the OpenAI wire in v1.79.66). It is emitted
after roughly five
seconds of silence wherever that silence falls: a long prefill, or a stall
between tokens. `heylook_progress` is prefill progress in prompt tokens,
cached prefix excluded, one event per change, from both engines; it only
ever precedes the first content block. On an MLX image request `total` is
the expanded prompt -- each image already widened to its real positions --
and the events arrive per prefill chunk (v2.0.55; before that an image
request's prefill was silent). Neither carries content, so a
client that dispatches on event type and drops what it does not know needs
no change; a client that treats an unknown event as an error does.

There is **no `data: [DONE]` terminator** — `message_stop` ends the stream.
(The removed OpenAI wire did send `[DONE]`; waiting for it is a common
port-over bug.)

Blocks open and close as the content type switches, so a thinking model emits
a `thinking` block, closes it, then opens a `text` block. Key on
`delta.type`, not on block index.

Besides `heylook_progress`, one heylook extension rides the same stream: extra
telemetry merged into `message_stop.performance` — `prompt_tps`,
`generation_tps` (both since v1.79.54), `peak_memory_gb`,
`queue_wait_ms`, `cache`, `speculative`, `decoding` (active `layer_contrast` or `draft_blocked` reason when applicable). Absent telemetry is **omitted, never
null** here at the top level of `performance` (a nested `cache` or
`speculative` object can still carry `null` fields); the non-streaming response spells the same absence as an
explicit `null`, because its fields are declared on a model. Treat missing
and null as one condition.

---

## 5. Errors

| Condition | Shape |
|---|---|
| Unknown `model`, or no `model` at all (there is no default, v2.0.150) | **400** with the reason and the available ids in `detail` |
| Input the model cannot take: an image or audio it does not serve, a prompt longer than its context, a `reasoning_effort` it does not offer, `thinking.budget_tokens` on a harmony MLX model, an unreadable image, a local file path as an MLX image source, generation sent to an embedding model | **400**, or in-band `invalid_request_error` once streaming |
| Model load failed (corrupt weights, unsupported architecture) | **500** (also on `/load` since v2.0.178, which answered some of these 400) |
| Cannot make room — another model is resident and generating | **503**, same envelope as a full queue (v1.79.53+; a **500** carrying `MODEL_BUSY` before that) |
| Generation queue full | **503**, body `{error:{code:"model_overloaded"}}`, plus `Retry-After` and `X-RateLimit-*` headers |
| Transient Metal OOM on non-streaming `/v1/messages` (v2.0.590+) | **503**, body `{"detail": "..."}` (no `Retry-After` or `model_overloaded` wrapper) |
| Misconfigured API key file (group/other permission bits or empty) | **503**, body `{error:{code:"auth_misconfigured"}}` (no `Retry-After` — fail fast, do not retry) |
| Active generation worker stalled past `HEYLOOK_WORKER_STALL_SECONDS` (`GET`/`HEAD /health`, v2.0.422) | **503**, body `{"status": "stalled"}` (unauthenticated, zero extra fields; idle never stalls) |
| Bad request body, or a removed/misspelt/unbuilt field (see [Knobs](./messages_call.md#knobs)) | **422** naming the field |
| `Host` header the server does not recognise, or mismatched `Origin` / `Sec-Fetch-Site` on a state-changing request (see [§6](#6-auth)) | **403** naming the fix or `{error:{code:"csrf_rejected"}}` |
| Image plan, prompt preview, or prefix snapshot asked of a model that is not loaded | **409** (these routes never load a model) |
| Preset `name` or `external_key` collision on create, update, or `POST /v1/presets/sync` | **409** naming the conflicting name or key |
| Too many failed `POST /login` attempts | **429** + `Retry-After` (10 failures per 60 s per peer) |
| Failure *after* the stream opened | in-band `event: error`, `data: {type:"error", error:{type, message}}` |

400 means "pick a different model"; 500 means "this model is broken".

The in-band error event is the one to get right. Once a streaming response
has flushed its headers the status code is already 200, so late refusals
arrive as an SSE `error` event typed `invalid_request_error` (treat as a 400),
`overloaded_error` (transient Metal OOM mid-stream, v2.0.590+; treat as a 503),
or `api_error` (treat as a 500). On `/v1/messages` an `error` event **ends
the generation**. Never render `error.message` as assistant content.

Handle 503 as a retry-with-backoff state, not a failure: the server is
single-user and serialises generation, so a queued request behind a long one
is normal.

---

## 6. Auth

Authentication is **opt-in and off by default**:

- **Server-wide access gate** (`HEYLOOK_API_KEY` env var or mode-600
  `~/.heylook/api_key`, v2.0.263; `heylookllm key [status|create|clear]` manages
  the plain mode-600 file directly with `--rotate` to replace an existing key,
  after which any remote client copy such as `/etc/heylook/api_key` is updated
  over SSH, v2.0.266). When a key is configured, one ASGI middleware
  (`AccessGateMiddleware`) gates **every** route, static asset, and SSE stream
  with no source-IP exemptions (only `/health` and `/login` are unauthenticated).
  Clients authenticate by configuration alone using any one of:
  - `x-api-key: <key>` — the Anthropic SDK's default (`api_key="<key>"`).
  - `Authorization: Bearer <key>` — OpenAI-style `/v1/models` discovery clients
    and the Anthropic SDK's `auth_token`.
  - Browser session cookie (`heylook_session`) — minted at `POST /login` and
    revoked at `POST /logout` (`HttpOnly; SameSite=Strict`, `Secure` over HTTPS,
    with `Origin` == `Host` CSRF enforcement on state-changing cookie requests).
  Missing or wrong credentials return **401** (`error.code = "auth_required"`;
  `/v1/*` and `/api/*` always return JSON `401`, never an HTML `/login`
  redirect, v2.0.378). If a configured key file has group/other permission bits
  or is empty, the gate fails closed with **503**
  (`error.code = "auth_misconfigured"` — fail fast rather than retrying).
  (The earlier v2.0.127 removal retired a partial router-level key that left
  conversations and presets open; v2.0.263 replaces it with one
  app-level gate.)
- **Optional admin second factor** (`HEYLOOK_ADMIN_TOKEN` → send
  `X-Heylook-Admin-Token`). Gates `/v1/admin/*`, `/v1/data/clear`, and
  `/v1/cache/clear` as an extra factor for headless admin callers; an inference
  integration never needs it, and the bundled web frontend never sends it
  (setting it breaks UI admin pages).

Three always-on browser defenses apply regardless of whether a key is set:

- **Host check** (v2.0.137, DNS-rebinding guard). A request whose `Host`
  header is not an IP address, `localhost`, one of the server machine's own
  names, or an entry in `allowed_hosts` at the top of the server's
  `heylook.toml` gets a **403** naming that fix. A client reaching the server
  by a LAN DNS name needs that name added by the operator; an IP always works.
- **State-changing Origin & Fetch-Metadata check** (v2.0.264). Every `POST`,
  `PUT`, `PATCH`, `DELETE`, or WebSocket request carrying a mismatched `Origin`
  or `Sec-Fetch-Site` (`cross-site` or `same-site`) is refused with **403**
  (`error.code = "csrf_rejected"`), blocking cross-tab browser attacks against
  loopback or `tailscale serve`. Non-browser HTTP clients omit both headers and
  are unaffected. (If using `tailscale serve`, which rewrites `Host` to
  `127.0.0.1` and passes `X-Forwarded-Host`, list your `.ts.net` hostname in
  `allowed_hosts`.)
- **No CORS & security headers** (v2.0.123 / v2.0.264 / v2.0.319). The server
  sends no CORS headers and sets one `Content-Security-Policy` for every route
  (`default-src 'self'`, `script-src 'self'`, `frame-ancestors 'self'`; the full
  value is in `api_contract.md`),
  `X-Frame-Options: SAMEORIGIN`, `X-Content-Type-Options: nosniff`, and
  `Referrer-Policy: same-origin` on every response (plus `X-Accel-Buffering: no`
  on SSE and streaming PCM routes). Repeated failed `POST /login` attempts and repeated invalid `x-api-key` / `Authorization: Bearer` credentials are rate-limited per client,
  on separate counts (`429` + `Retry-After`; wait what the header says, the thresholds are `auth.py`'s `*_RATE_LIMIT_*` constants): the socket peer, or the
  rightmost `X-Forwarded-For` hop when the peer is loopback or listed in top-level `trusted_proxies` in `heylook.toml`, and `/login` honours only safe
  same-origin `?next=` return paths (v2.0.333). Remote `http(s)` image URLs on
  `/v1/messages` refuse private/loopback/link-local IPs and embedded credentials
  across up to 3 redirects, capped at 25 MiB (v2.0.319). The address checked is
  the address dialed, and the same guard covers video clips, embedding media
  and `ref_audio` URLs (v2.0.391). Tailnet addresses (100.64.0.0/10) are
  refused like LAN ones (v2.0.392). A URL download that runs past
  `utils.REMOTE_MEDIA_DEADLINE_S` in total fails (v2.0.393). Call the API
  server-side, or serve the page from the same origin.

Send `X-Request-ID` on every request, and **make it unique per request** — a
fresh UUID each time, not one stable id per session or per client. This is
not the ordinary log-correlation habit, and the difference is destructive:
the id is the handle you cancel by, the server maps one id to a SET of live
requests, and cancelling it cancels **every** request sharing it. A client
that reuses one id and then cancels a single run kills everything it has in
flight. It is echoed back, and it is how a request is correlated in the
server's logs. Since v2.0.138 every response echoes a valid id, the busy 503
and 4xx responses included (they dropped it before), except an unhandled 500; an id outside the
allowed alphabet below is not reflected on those.

### Cancelling a request

`DELETE /v1/requests/{request_id}` stops a generation that is still running.

It needs no auth, like the rest of inference; no admin token is involved.

**The endpoint is v1.79.44.** Nothing was cancellable by id before that.
The removed OpenAI wire read `X-Request-ID` earlier, but only for log
correlation — a client that was already sending the header had no way to act
on it, so "we already send the id" is not evidence you already had
cancellation.

The id is the one **you** sent. A request that arrived without the header got
a server-generated id, and on the non-streaming path you never learn it in
time -- so sending `X-Request-ID` is the precondition for being able to cancel
at all. The server accepts `[A-Za-z0-9._:-]`, up to 128 characters; anything
else is replaced with a generated id, and the response echoes back the id
actually tracked, so compare it if a cancel unexpectedly 404s.

That echo has its own history, narrower than the endpoint's.
`/v1/messages` generated its own
id until v1.79.44, echoed it on the **streaming** path from .44, and on the
**non-streaming** path only from **v1.79.46** — which is the one path the
cancel endpoint exists for. So on a .44 or .45 server a non-streaming
Messages client cannot read back the id it was tracked under, and a rejected
header is undetectable there.

This matters most for **non-streaming** calls. A streaming request is already
cancellable by hanging up -- the server is writing chunks, so it notices the
peer is gone. A non-streaming one writes nothing until the generation
finishes, so an abandoned client is invisible and the run continues, holding
the GPU and blocking whatever is queued behind it. There is no disconnect
polling: hanging up on a non-streaming request does **not** stop it. Call
DELETE.

Responses:

- `200 {"cancelled": N, "request_id": "..."}` -- N generations were signalled.
  It is a count, not a boolean, because ids are client-supplied and two
  in-flight requests may share one; cancelling the id cancels both.
- `404` -- nothing is running under that id, most often because it already
  finished. Treat it as "too late", not as an error.
- `422` (v1.79.52) -- the id is malformed and could never have been tracked.
  This is a **client bug, not a race**: the server replaces an unusable
  `X-Request-ID` with a generated one at the request end, so an id of this
  shape was never in the registry. Before .52 this answered 404 like any
  other miss, which meant a client quietly generating bad ids saw permanent
  "too late" responses and could reasonably conclude cancellation did not
  work. If you see this, fix your id generation; retrying will not help.
  The response `detail` carries the pattern.

Cancellation is cooperative: the decode loop stops at the next token
boundary, and long prompt prefills check cancellation between prefill chunks.
On MLX `b1_runner` (v2.0.422+), cancelling mid-prefill (via
`DELETE /v1/requests/{id}` or stream disconnect) retains already-completed
prefill chunks (plus MTP/DFlash drafter prefiller state) in the prefix cache
so an immediate retry with an edited tail reuses already-prefilled KV; MLX
also snapshots automatic next-turn / agent-step prefix checkpoints
(`common_prefix - 1`) for hybrid recurrent models. A cancel sent while the
model is still loading is accepted (v2.0.182; before that it was a 404 and the
run went ahead): the load itself cannot be interrupted, and the run ends with
no tokens once it finishes.

This endpoint covers `/v1/messages`, `/v1/embeddings`,
`/v1/audio/transcriptions` (including CoreAI ANE runs), and
`/v1/audio/speech`. A conversation generate is stopped with
`DELETE /v1/conversations/{id}/generate`, which also persists the partial
reply; its `X-Request-ID` is not a cancel handle. On `/v1/messages`, the
cancelled request still returns a normal response carrying
whatever was generated, and it reports `stop_reason: "max_tokens"`. **There
is no distinct cancellation value** -- Anthropic's vocabulary has none, since
cancellation there is a dropped connection rather than an end state. So a
cancelled run is indistinguishable on the wire from a budget exhaustion:
track your own cancel, do not infer it from the response.

### Ending thinking early

`POST /v1/requests/{request_id}/reasoning-end` (v2.0.215) closes a run's open
thinking block at the next token boundary and lets it go on to the answer.
The run is not stopped: the stream closes its `thinking` block, opens a
`text` block, and ends as it would have. Same id, same rules as cancel: the
`X-Request-ID` you sent, every request sharing it is signalled, and the
responses are `200 {"signalled": N, "request_id"}`, `404` (nothing running,
usually too late) and `422` (malformed id).

It acts only where the engine can close the model's thinking format, which
is what the `thinking_budget` capability says; offer it there. Elsewhere,
and on a run whose thinking is off or already closed, it is still a 200:
MLX then does nothing, and gguf leaves it to llama-server. So a 200 means
*signalled*, not *closed*: watch the stream for the block change. It does not raise `max_tokens`; the answer gets what the
thought left. On MLX the engine forces the format's closing tokens; on gguf
the signal is forwarded to llama-server's reasoning control.

A conversation generate takes `POST /v1/conversations/{id}/generate/reasoning-end`
instead, answering `{"signalled": 1, "conversation_id"}` or a
404 when nothing is generating there.

---

## 7. Coming from Gemini

| Gemini | heylook `/v1/messages` |
|---|---|
| `systemInstruction.parts[].text` | `system` (top-level string) |
| `contents[]` | `messages[]` |
| `role: "model"` | `role: "assistant"` |
| `parts[].text` | `{ "type": "text", "text": ... }` |
| `parts[].inlineData{mimeType,data}` | `{ "type": "image", "source": { "type": "base64", "media_type": ..., "data": ... } }` |
| `generationConfig.maxOutputTokens` | `max_tokens` (optional — omit to keep the server cascade) |
| `generationConfig.temperature/topP/topK` | `temperature` / `top_p` / `top_k`, flat on the body |
| `candidates[].content.parts[].text` (stream) | `content_block_delta` → `delta.text` |
| `usageMetadata` | `usage` on `message_delta` (streaming) or on the response |
| `finishReason` | `stop_reason` |

Structural differences worth planning for rather than discovering:

- Gemini alternates `user`/`model` strictly. heylook passes messages to the
  model's own chat template, and **templates disagree about what they
  accept** — some reject a system message appearing mid-conversation, some
  reject two leading system messages. Keep to one leading system prompt via
  the top-level `system` field and strict alternation after it.
- Gemini returns one candidate with concatenated parts. heylook returns
  typed blocks where `thinking` and `text` are separate. Do not join them.
- Gemini has no equivalent of `thinking` / `reasoning_effort` gating per
  model. Read `capabilities` from `/v1/models` and only send what the model
  advertises.

---

## 8. Before you ship

This is an index, not a summary. Every line links the section that states the
rule precisely, because a checklist restating a caveat always states it more
loosely, and always in the direction of sounding safer. That has happened
repeatedly in this document — including to the `performance` line below, which
went on describing a per-field table after §3 had replaced it with one rule,
with its anchor still resolving because only the target's CONTENT moved. An
anchor checker reports that green. Link, and state the rule where it is
stated; do not restate it here.

- Offer chat models by the `chat` capability; embedding and audio models have
  none ([§1](./discovery_and_wire.md#1-discovery-three-surfaces-and-what-each-one-can-tell-you)).
- Resolve model ids at runtime, and gate features on `capabilities` **and**
  handle the refusal anyway — gating alone is correct only on MLX, only on
  new servers, and only where no `capabilities` override was hand-written.
  The refusal has two shapes and the streamed one is not a 400
  ([§1](./discovery_and_wire.md#1-discovery-three-surfaces-and-what-each-one-can-tell-you)).
- Give every request a **unique** `X-Request-ID`. One stable id per session
  is the ordinary logging habit and it is destructive here: cancelling an id
  cancels every request sharing it ([§6](#6-auth)).
- Cancel non-streaming runs explicitly. Hanging up does not stop one
  ([§6](#cancelling-a-request)).
- Null-check `performance`, and null-check every field on it. Present means
  measured; absent (streaming) or `null` (non-streaming) means this mode or
  engine could not measure it ([§3](./messages_call.md#3-the-call)).
- Resize images client-side.
- Send `max_tokens` if you need a bound, omit it if you do not.
- Treat 503 as backpressure, in-band `error` events as terminal, and
  `thinking` blocks as not-the-answer.
- The server loads nothing at startup, so the first request to a model pays
  its load, and the load happens before any bytes are written. Do not treat
  that silence as a hang — better, pay it explicitly with `POST
  /v1/models/{id}/load` (see [§3](./messages_call.md#paying-the-model-load-up-front)).
