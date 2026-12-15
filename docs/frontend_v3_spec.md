# Frontend v3 — build spec

Last updated: 2026-09-04 (§4: the OpenAI-compatible chat/completions and
batch routes are removed in v1.79.66; `/v1/messages` and the generate route
are the inference wires)

> **STATUS: BUILT.** v3 shipped at `/v3` (v1.31.0), was verified end-to-end,
> and moved to `frontend/` served at `/` in v1.79.76;
> graded done/not-done status lives in `docs/project/CURRENT.md`. This doc
> remains the contract of record: §4 is kept current as the backend moves
> (last contract updates 2026-07-06, marked "v1.31.1+" / "v1.32.0" below).

A from-scratch, MUCH-simpler rewrite of `apps/heylook-frontend-v2/`, preserving its functionality
and vision. This doc is the **complete build contract**: a fresh session should be able to build v3
from this file alone, without re-reading the ~10k lines of v2 source. Distilled by parallel extraction
agents (per-page + core + backend + pretext), each claim spot-verified against source.

## Vision (unchanged from v2)

A personal MLX inference-server frontend, served by the FastAPI backend at `/v2` (v3 can reuse that
mount or take a new one). Vanilla JS, **no framework, no bundler, no node_modules, no build step** —
a single `<script type="module">` bootstraps everything. Source of truth for conversations/notebooks is
server-side SQLite; the browser persists only sampler settings in localStorage.

### Where v3 lives (recommended default)

> SUPERSEDED 2026-09-06 (v1.79.76): the frontend now lives at `frontend/`
> in the repo root and is served at `/`. Both `/v2` and `/v3` 404. The
> paragraph below is the original build-time decision, kept as the record
> of why it was built as a sibling app first.

Build in a **new sibling directory**, `apps/heylook-frontend-v3/`, served at a **new mount, `/v3`**,
leaving `/v2` and `apps/heylook-frontend-v2/` untouched until cutover. This is reversible and lets both
run side by side during the rewrite. The `/v2` mount in `src/heylook_llm/api.py` (~line 199-213) is a
~15-line block: `GET /v2` + `GET /v2/{rest:path}` resolve against a static dir and `FileResponse` it,
falling back to `index.html` for SPA routing, with path-traversal protection via
`resolved.is_relative_to(_v2_frontend_dir)`. Duplicate this verbatim for `/v3` pointing at the new dir —
do not generalize/parameterize the existing `/v2` block to also serve v3; two small explicit blocks are
simpler than one parameterized one for a two-mount case. Update `openapi_tags`/description only if v3
introduces new endpoint groups (it doesn't — it reuses the existing backend contract in §4 as-is).
CUTOVER EXECUTED 2026-08-18 (v1.77.0): v2 and its `/v2` mount are deleted; v3 stays at `/v3`. (Historical text below predates the cutover.) Cut over was deferred until v3 was
verified end-to-end.

## What "much simpler" means here (decided)

The user's goals, in priority order:
1. **Drop pretext virtualization** — biggest single win (see §1).
2. **Reduce per-page boilerplate** — one shared page-lifecycle layer instead of every page re-implementing
   mount/teardown/state/throttle/guard ceremony (see §3).
3. **Consolidate files** — fewer, tighter modules.
4. **Trim features** — decided (§6): 5 pages (chat, models, notebook, perf-simplified, token explorer);
   batch dropped.
5. **Framework only if it adds significant value** — verdict: **no framework** (see §2).
6. **Impeccable design** — all UI goes through the impeccable plugin's workflow and quality gates (§7);
   project design context lives in root `PRODUCT.md`.

v2 is ~9,630 total lines; ~4,900 is vendored (pretext engine, marked, DOMPurify, bidi tables). Hand-written
app code is ~3,700 lines. Dropping pretext deletes **5,429 lines** outright.

---

## 1. Drop pretext (DECIDED — verified safe)

**Delete:** `js/components/pretext_chat_model.js` (906), `js/components/pretext_chat_renderer.js` (338),
all of `js/vendor/pretext/` (4,185), the `.pretext-canvas`/`.line-row`/`.code-line` CSS block (~65 lines),
and the `usePretext` branch scaffolding in chat.js (state fields, `renderMessagesPretext()`, scroll handler,
cursor positioning — ~100+ lines). **Total ≈ 5,400 lines gone.**

**Why it's safe (three independent findings converged):**
- chat.js **already ships a complete legacy render path** — `renderMessagesLegacy()` (chat.js:412) +
  `buildMessageEl()` (:434) — that runs today whenever a message is being edited. `usePretext` (:38) is a
  toggle over two functionally identical paths. Verified: both exist and are wired.
- Everything pretext computes in JS is already delivered natively: **auto-width bubbles** by CSS flexbox
  (`.message-bubble { max-width: 78% }` user / `100%` assistant — verified in css/app.css:208–226);
  **wrapping/RTL/bidi** by the browser's own text engine (pretext's bidi is an admitted "simplified" pdf.js
  port not even wired into its line-breaker).
- The only unique capability is **virtualizing thousands of DOM rows**, irrelevant at this app's scale
  (personal chat: dozens–low-hundreds of turns). `content-visibility: auto` was tried as a native
  substitute and REMOVED in v1.79.18 -- it let the engine move `scrollTop` behind the app's back, which
  broke tail-following and conversation open position. If enormous transcripts ever matter, paginate (fetch last N,
  "load earlier" on scroll-to-top via `IntersectionObserver`) — far simpler than a layout engine.

**Replacement:** standardize on the legacy path. `renderMarkdown()` (marked + DOMPurify, already vendored,
already used by batch.js) → `.message-content` inside `.message-bubble` inside `#chat-messages` with native
`overflow-y: auto`. This *completes a simplification v2 already started*.

Keep vendored `marked.esm.js` and `purify.es.mjs` — they stay.

---

## 2. No framework (DECIDED)

Against the user's "only if it adds significant value" bar, a framework does not clear it here:
- v2 is already reactive-free vanilla JS that works. The pain is **boilerplate**, not lack of a framework —
  and boilerplate is solved by §3's ~120-line shared layer, not by adding React/Vue/Svelte + a bundler
  (which would reintroduce node_modules and a build step the project deliberately avoids).
- Backend serves static files directly; "no build step" is an architectural feature (see v2 CLAUDE.md).

**Verdict: stay vanilla JS + ES modules.** The "value add" the user wants comes from a tiny disciplined
shared layer, not a framework.

---

## 3. Shared layer (the boilerplate killer)

v2's single biggest source of repeated code: **the mount/teardown/state/throttle/beforeunload/stale-guard
pattern is enforced by nothing but convention** — every page hand-reimplements it, and the extraction found
real latent bugs from that (e.g. models.js `handleToggleLoad`/`handleScan`/`handleImport` miss the
`if (!state) return` post-await guard that other handlers have; batch.js init has an unguarded async race).
A rewrite fixes this by making the pattern *the framework*.

### 3a. `createPage(spec)` lifecycle helper (~80 lines) — NEW
One implementation of the lifecycle contract every page needs. Rough shape:

```js
// pages return createPage({ setup(ctx) {...}, teardown(ctx) {...} })
// ctx provides: el (mount root), state (fresh per mount), signal (AbortSignal aborted on teardown),
//   throttle(fn) (auto-reset on teardown), guard(fn) (no-ops after teardown), onTeardown(fn)
```

- `state` is per-mount (replaces module-singleton + `freshState()`), so most `if (!state) return` guards
  vanish — a torn-down page's closures simply hold a dead `ctx`.
- `signal` (an `AbortController` per mount) is passed to `streamChat` and `fetch`; teardown aborts it,
  which kills in-flight streams and polls without manual controller bookkeeping.
- `throttle(fn)` wraps `throttleToFrame` and auto-nulls on teardown (kills the "null the throttle var, not
  just .reset()" footgun).
This single layer removes the bulk of v2's per-page ceremony and the class of teardown-race bugs.
(No page in v3 polls on an interval — perf is on-demand — so no shared polling helper is needed. `signal`
covers in-flight fetch/stream cancellation on teardown.)

### 3b. Router (`app.js`, ~40 lines) — keep, thin
Hash routes → dynamic `import()` of page modules (keeps code-splitting, no bundler). Lifecycle: teardown
previous page → `replaceChildren()` on `#main` → import route module → `mount(el, name)`. Set
`app.dataset.page = name`, toggle `.nav-item--active`. Fold the nav-active + `data-page` bookkeeping into
route registration rather than post-hoc DOM queries.

### 3c. API layer (`api.js`, ~50 lines) — keep, generate from a table
Core `request(method, path, body)`: builds `X-Request-ID` (`crypto.randomUUID` + fallback; the two
streaming paths in `streaming.js` send one too). That header became load-bearing for someone else in
v1.79.44: `/v1/messages` now HONOURS an inbound `X-Request-ID` rather than generating its own and
ignoring it, and `DELETE /v1/requests/{request_id}` cancels an in-flight generation addressed by that
exact value. **v3 needs none of it and should not grow a use for it.** The endpoint exists because a
NON-STREAMING request writes nothing until it finishes, so an abandoned client is undetectable; every
v3 generation streams, and streaming is already cancellable by hanging up (chat stops through
`DELETE /v1/conversations/{id}/generate`, notebook and explore through `controller.abort()`). v3 also
generates its id per call and never retains it, so it does not hold the handle it sends -- correct
rather than an oversight, and stated here so nobody "fixes" it. Sets
`Content-Type`, JSON-stringifies body, throws `Error(detail)` on non-ok (parse `{detail}`, fall back to
`statusText`). Generate the ~20 wrappers from a route table instead of hand-writing each. **Must also cover
the 3 endpoints v2's api.js omits** (they're called ad hoc today): streaming chat, batch, perf profile —
though streaming stays in `streaming.js`, not `api.js`.

### 3d. Streaming (`streaming.js`, ~110 lines) — keep as-is conceptually
SSE via `fetch` + `ReadableStream` (not `EventSource`). Callbacks: `onToken` (delta.content), `onThinking`
(delta.thinking), `onComplete`, `onError`. Adds
`stream: true` (the `stream_options.include_usage` opt-in belonged to the OpenAI wire, removed in
v1.79.66; Messages telemetry needs no flag). **Critical gotchas to preserve (verified against
backend):**
- Treat `AbortError` as normal completion (call `onComplete` with partial content).
- Call `reader.cancel()` in the abort/catch path — without it, GC timing causes "Failed to fetch" on the
  next request (documented v2 bug).
- **Ignore what you do not know.** Keepalive on both Messages-grammar wires is Anthropic's own
  `event: ping` (v1.79.65; an SSE comment `: keepalive` before that, gone from the server with the
  OpenAI route in v1.79.66) -- emitted after ~5s of silence wherever it falls, prefill or a mid-generation stall. It
  reaches `onEvent` like any event and the dispatch drops it, as it drops every unknown type.
  `event: heylook_progress` `data:{type,prefill:{processed,total}}` is prefill progress (both engines,
  cached prefix excluded, only before the first block) and routes to `onProgress`. MLX IMAGE requests
  report it too since v2.0.55 (the vision prefill was one opaque forward before): `total` is the
  EXPANDED prompt, image positions included, frames only move forward and end at `(total,total)`, and a
  cancel lands between prefill chunks. The same release made `max_tokens` exact on that path (it
  emitted one token more).
- Neither Messages-grammar wire sends `data: [DONE]`: `message_stop` ends a `/v1/messages` stream and
  `heylook_saved` follows it on the generate route. Telemetry rides `message_stop.performance` with no
  opt-in flag.

### 3e. Settings (`settings.js` + panel, ~200 lines) — keep contract, data-drive the panel
- 10 sampler keys, all default `null` = "use backend cascade" (floor → vendor → thinking → heylook.toml → request).
  `samplerParams()` copies only non-null keys (extra: `top_k` requires `>0`, `presence_penalty` requires
  `>0`), so omitted keys respect the backend cascade. **Preserve this exactly** — it's a real integration
  contract, not cosmetics.
- localStorage key `heylook-v2-settings` (pick a v3 key or keep for continuity), 300ms debounced write,
  synchronous in-memory cache.
- `PARAM_META` drives the panel (label/min/max/step/section/type). Data-drive control rendering off it +
  a generic "bind control to settings key" helper instead of v2's per-control `createEl` chains +
  per-param null-branching + full-panel-rebuild-on-reset.
- Params: temperature, max_tokens, top_p, top_k (core); min_p, repetition_penalty, repetition_context_size,
  presence_penalty, loop_contrast (advanced number, v2.0.288, shown only if model caps include `loop_contrast`,
  blank = off: contrasts final vs prior loop pass on looped MLX models and disables speculative drafting while
  active), layer_contrast (advanced number, shown only if model caps include `layer_contrast`, blank = off:
  adaptive DoLa contrast between final and upper-middle layers on non-looped MLX transformers and disables
  speculative drafting while active),
  seed (advanced); enable_thinking (advanced checkbox, shown only if model caps include
  `thinking`; unchecking sets `null` not `false`); reasoning_effort (advanced SELECT, v1.71.1, shown only if
  model caps include `reasoning_effort` — a capability distinct from `thinking`, because the two come apart:
  Qwen3.5's template reads enable_thinking and never reasoning_effort, gpt-oss/harmony the exact reverse.
  Empty option = send nothing, leaving the template's own default); thinking_budget_tokens (advanced number,
  v2.0.91, shown only if model caps include `thinking_budget`: a hard cap the engine enforces by forcing the
  thinking block shut; empty = no cap). `vision_tokens` was an advanced control
  here until v2.0.64; it was removed with the field (it never reached the Qwen-family processor).

### 3f. utils / markdown — keep
- `utils.js`: `createEl`, `createUnloadGuard`, `throttleToFrame`, `statCard`, `formatBytes`. (v3 folds
  beforeunload + throttle handling into `createPage`, but keep the primitives.) The refcounted
  `beforeUnloadGuard` behind it is module-private: a page takes `createUnloadGuard(ctx)` and sets a
  boolean, so the refcount stays balanced and teardown disarms without a hand-written exit.
- `markdown.js`: `renderMarkdown(text)` = `marked.parse` → `DOMPurify.sanitize`, falls back to
  `escapeHtml` on parse error. **The only sanctioned path for model/user text → HTML.** Never double-sanitize.
  `marked.use()` (not `setOptions`, removed in marked v5+). `ensureMarked()` is now a no-op — drop it.

---

## 4. Backend API contract (integration surface — verified against source)

Base: same-origin. Always-on browser guards (`AccessGateMiddleware`, v2.0.264; hardened v2.0.319): every HTTP response carries `Content-Security-Policy: frame-ancestors 'self'`, `X-Frame-Options: SAMEORIGIN`, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: same-origin`, and every state-changing request (`POST`, `PUT`, `PATCH`, `DELETE`, WebSockets) is refused with `403` (`error.code = "csrf_rejected"`) whenever `Sec-Fetch-Site` is not `same-origin`/`none` or `Origin` does not match `Host` (or a recognized `X-Forwarded-Host` in `own_names`/`allowed_hosts` for `tailscale serve`); non-browser clients omitting both headers pass. Two opt-in auth layers (both off by default):
1. **Server-wide access gate** (`AccessGateMiddleware`, v2.0.263): turns on when `HEYLOOK_API_KEY` or a mode-600 `~/.heylook/api_key` (`$HEYLOOK_API_KEY_FILE`) is set (never in `heylook.toml`). Covers every HTTP/WebSocket route, static frontend asset, and streaming response with zero source-IP exemptions; only `/health` (`200 {"status": "ok"}`, or HTTP `503 {"status": "stalled"}` since v2.0.422 if an active generation worker stalls past `HEYLOOK_WORKER_STALL_SECONDS`, default `300s`, `<= 0` disables, idle never stalls, zero extra fields disclosed), `/login`, and `/login`'s six static assets (`/css/tokens.css`, `/css/primitives.css`, `/css/app.css`, `/js/login.js`, `/icon.svg`, `/favicon.ico`) are exempt. Accepts `x-api-key: <key>`, `Authorization: Bearer <key>`, or the `heylook_session` cookie (`POST /login` mints a random 256-bit token stored hashed in `SessionStore`, `HttpOnly; SameSite=Strict`, `Secure` over HTTPS, host-only, and throttles repeated failures per client with `429` + `Retry-After`, keyed on the socket peer or, when the peer is a loopback reverse proxy, the last `X-Forwarded-For` hop; `POST /logout` revokes and clears it; state-changing cookie requests additionally require at least one of `Origin` or `Sec-Fetch-Site` to be present; cookie-authenticated responses carry `X-Heylook-Session: 1` so the UI shows **Sign out**, and unauthenticated API calls return `401` `error.code = "auth_required"`).
2. **Optional admin second factor**: `HEYLOOK_ADMIN_TOKEN` (`X-Heylook-Admin-Token`) on `/v1/admin/*`, `/v1/data/clear`, and `/v1/cache/clear` (headless callers only; the web frontend never sends `X-Heylook-Admin-Token`, so setting it breaks UI admin pages).

**Audio** `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`, `GET /v1/audio/voices`, `POST /v1/audio/voices`, `DELETE /v1/audio/voices/{name}`, and `DELETE /v1/audio/voices/{model}/{name}` (`mlx-audio`, darwin-only):
run in an isolated, non-evicting child worker subprocess (`audio_worker.py` supervised by `audio_router.py` over a private `0700` Unix Domain Socket, with MLX runtime overlays in `audio_runtime.py`), completely outside the LLM LRU cache and process-wide generation gate so streaming TTS overlaps concurrently with streaming `/v1/messages` and never evicts the resident LLM.

- `POST /v1/audio/transcriptions`: multipart form (`file` WAV `audio/wav`, `model` — `parakeet`, `nemotron_asr`, `cohere_asr` / `cohere_asr_v2`, or CoreAI / CoreML ANE `coreai_parakeet` / `coreai_whisper` / `coreai_cohere_asr_v2` STT checkpoints, optional `language`) -> `200 JSON` `{text, language, duration_s, performance: {latency_ms, rtf, model}, acoustics?: {rms_db, peak_db, voiced_s, voiced_ratio, pause_ratio, f0_median_hz, f0_iqr_st, hf_lf_db, words_per_sec}}` with `X-Request-ID` echoed. `acoustics` (`audio_acoustics.py`) extracts stateless physical signal descriptors from the uploaded WAV concurrently with worker transcription on both `mlx-audio` and `coreai-ane` (`f0_median_hz` and `f0_iqr_st` are `null` on silent or unvoiced clips such as pure whispers; `words_per_sec` scales recognized words by `max(voiced_s, 0.25)` when `voiced_s > 0`, else `0.0`). CoreAI `.aimodel` and CoreML `.mlmodelc` `speech_recognizer` bundles advertise `engine.runtime: "coreai-ane"` and `engine.audio.compute: "ane"`, and route to an isolated loopback `heylook-coreai-worker` child process (`coreai_router.py`) so ANE transcription never contends with Metal GPU LLM streaming.
- `POST /v1/audio/speech`: strict JSON (`extra="forbid"`): `{model, input, voice?, response_format?: "pcm"|"wav", stream?: bool, ref_audio?, ref_text?, instruct?, prosody?, prosody_end?, language?, temperature?, top_k?, top_p?, subtalker_temperature?, subtalker_top_k?, subtalker_top_p?, repetition_penalty?, streaming_interval?, seed?}`. `ref_audio` mirrors `AudioBlock` / `EmbeddingSource` (`{type: "base64", media_type?, data}` or `{type: "url", media_type?, url}` over HTTP/HTTPS only, fetched through the same public-address guard as image URLs; local filesystem paths are rejected with `422`). `instruct` carries optional vocal style/emotion cues on models whose `engine.audio.supports_instruct` is true (`capabilities` includes `"tts_instruct"`, e.g. `Qwen3-TTS-12Hz-1.7B-CustomVoice` and `VoiceDesign`; rejected with `422` on `Base` and `0.6B` checkpoints). `prosody` and optional `prosody_end` carry continuous mid-layer vocal-state mixing weights (`{axis: float}` within `limits.prosody_weight_min..prosody_weight_max` `[-2.0, 2.0]`, up to `limits.max_prosody_axes` axes) on `CustomVoice` / `VoiceDesign` checkpoints with a resolved prosody axis pack (`engine.audio.supports_prosody: true`, `capabilities` includes `"tts_prosody"`, `engine.audio.prosody_axes`, and `engine.audio.prosody_source`: `"sidecar"` `<model_dir>/prosody_axes/model.safetensors` or dimension-matched `"sibling"`; unknown axes, out-of-range/non-numeric weights, and unsupported models answer `422`). When `prosody_end` is provided (and differs from `prosody`; an explicit `{}` or all-zero map decays back to neutral, while omitting `prosody` with a non-empty `prosody_end` ramps from neutral), Talker mid-layer residuals interpolate smoothly from `prosody` to `prosody_end` across lexical tokens on suffix prefill and across acoustic frames along the BPE-scaled horizon while staying inside each layer's smooth `tanh` L2 ball by convexity. Because `prosody` and `prosody_end` steer post-prefix Talker layers (auto-damped when stacked with non-empty `instruct`), changing mood weights or intra-clause trajectories across clauses preserves `TalkerPrefixCache` hits without `instruct` prefix misses. `Qwen3-TTS` `CustomVoice` checkpoints with a resolved `speaker_encoder` donor (`engine.audio.speaker_encoder_source`: `"bundled"`, nested `<model_dir>/speaker_encoder/model.safetensors` `"sidecar"`, or dimension-matched `"sibling_base"`) graft only the `speaker_encoder.*` slices at load, advertise both `supports_ref_audio: true` (`"voice_cloning"`) and `supports_instruct: true` (`"tts_instruct"`), merge `<model_dir>/voices/` after built-in speakers in `engine.audio.voices` (while exposing `builtin_voices` and `registered_voices` separately), and run cloned voices (`voice` from `<model_dir>/voices/` or inline `ref_audio`) consistently via shell-normalized `x_vector_only` speaker embeddings cached per voice across clauses and `instruct` changes (never flipping between ICL `ref_codes` and `x_vector_only` when `instruct` is empty or `ref_text` exists). Optional bounded tuning fields: `language` (non-blank, `<=64` chars), `temperature` (`0.05..2.0`), `top_k` (strict int `0..2048`, `0` disables), `top_p` (`0.05..1.0`), `subtalker_temperature` (`0.0..2.0`, `0.0` = greedy Code Predictor for tighter timbre consistency), `subtalker_top_k` (strict int `0..2048`), `subtalker_top_p` (`0.05..1.0`, each `subtalker_*` knob falls back to the explicit Talker knob if set, else checkpoint `generation_config.json`, else Talker default), `repetition_penalty` (`1.0..3.0`), `streaming_interval` (`0.08..2.0`, default `0.16` s steady-state with eager `0.08` s first chunk on cached ICL streaming), and `seed` (strict integer `0..4294967294` matching `/v1/messages` `SEED_MAX`; omitted uses a fresh random draw per request, while an explicit integer drives stateless per-request `RequestRNG` keys across Talker and the compiled 15-step Code Predictor without mutating global `mx.random.state`, recompiling per seed, or invalidating `TalkerPrefixCache` / `PreparedVoiceCache`, and scopes `mx.random.seed` save/restore on the stock `model.generate` fallback). `voice` in `(null, "", "default")` resolves to `<model_dir>/voices/default.wav` (if present), else the first built-in speaker on `CustomVoice` checkpoints, else unconditioned on `Base`; unknown explicit voice names, unsupported cloning options, and `stream=true` with `response_format="wav"` answer `422`. Every `200` speech response (both `stream=true` `audio/pcm` before Chunk 1 and `stream=false` `audio/pcm` or `audio/wav`) stamps `X-Audio-Sample-Rate`, `X-Audio-Channels`, `X-Audio-Voice-Cache` (`"prefix_hit" | "prefix_miss" | "hit" | "miss" | "na"`, resolved eagerly before the initial response frame so synchronous input errors still answer `422`), and `X-Request-ID`; `stream=true` additionally carries `Cache-Control: no-store` and `X-Accel-Buffering: no`, yielding raw containerless signed 16-bit little-endian mono PCM chunks with zero RIFF/WAV headers per chunk. A worker failure after the `200` aborts the chunked body (no terminating chunk), so a client sees a truncated stream rather than finished audio; a client that stops reading for `audio_worker.TTS_CLIENT_STALL_TIMEOUT_S` is dropped and its stream aborted the same way. Once a TTS model is loaded, `/v1/models` and `engine.audio` report `supports_ref_audio`, `supports_prosody` and `prosody_axes` (and so the `"voice_cloning"` and `"tts_prosody"` tags) from what bound in the audio worker at load, not only from the model folder (v2.0.411): on `CustomVoice`, a failed `speaker_encoder` graft or a Qwen3-TTS runtime overlay that stood down (for example because the installed mlx-audio `Model` lacks a name the overlay calls, v2.0.412) turns `supports_ref_audio` false, and on `CustomVoice` / `VoiceDesign` a missing overlay or prosody pack turns `supports_prosody` false. The route still checks a request against the model folder (`422` when the folder rules it out), so a request the folder allows but the loaded runtime cannot serve answers `503` naming what did not bind, never a `200` with the option dropped.
- `GET /v1/audio/voices`, `POST /v1/audio/voices`, `DELETE /v1/audio/voices/{name}`, and `DELETE /v1/audio/voices/{model}/{name}`: model-agnostic managed voice registry backed by SQLite `voices` (`COLLATE NOCASE`, preserved across `POST /v1/data/clear` and schema resets) and content-addressed WAV files under `data/voices/<sha[:2]>/<sha>.wav` (overridable via `HEYLOOK_VOICES_DIR`; legacy `<model_dir>/voices/` retired, keeping model weight directories read-only). `GET /v1/audio/voices` (optional `?owner_app=` filter) lists `{voices: [{name, bytes, duration_s, sample_rate, has_ref_text, sha256, owner_app, acoustics, created_at, updated_at, last_used_at}], total}` with zero absolute paths. `POST` accepts `multipart/form-data` (`name` matching `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`, `file` RIFF/WAVE, optional `model`, optional `ref_text`, `overwrite=true`, optional `owner_app="user"`), rejects case-insensitive collisions with built-in speakers across all discovered TTS models (`422`), computes stateless WAV `acoustics` (`audio_acoustics.py`), writes content-addressed WAV bytes atomically, refreshes the in-memory `VoiceRegistry` snapshot overlaid on `engine.audio.{voices,registered_voices}` for cloning-capable models, invalidates cached `PreparedVoice`, speaker-embedding, and `TalkerPrefixCache` entries across all loaded TTS models in `audio_worker`, unlinks superseded unreferenced WAVs, and returns `201` (or `200` on overwrite; `409` if exists and `overwrite=false`) `{model, name, bytes, duration_s, sample_rate, has_ref_text, sha256, owner_app, acoustics}`. `DELETE` (either model-agnostic `{name}` or backward-compatible `{model}/{name}`) rejects built-in speaker names (`422`), deletes the voice globally, invalidates all loaded TTS models, unlinks the WAV only when its `sha256` refcount reaches `0`, and returns `200 {deleted: true, model, name}` (`404` if missing). Active named-voice speech requests fire-and-forget update `last_used_at` at most once per hour per voice with zero TTS hot-path DB wait.
- **Cancellation, auth, logging & discovery**: all audio routes sit behind `AccessGateMiddleware` and `HostCheckMiddleware` (inference API key, not `HEYLOOK_ADMIN_TOKEN`), register `X-Request-ID` in `request_registry` so `DELETE /v1/requests/{id}` sends an out-of-band cancel over a separate UDS connection (plus disconnect checks between streamed PCM chunks), inherit parent `--log-level` / `--file-log-level` in `audio_worker` (silent on disk when `--file-log-level` is unset), report STT/TTS timings and worker RSS under `audio` in `GET /v1/performance/profile/{time_range}` without affecting LLM TPS trends, appear in `GET /v1/models` with `capabilities` containing `"stt"` or `"tts"` (`"tts_streaming"`, `"voice_cloning"`, `"tts_instruct"`, `"tts_prosody"` as supported; never `"chat"`) and `engine.audio`, and are advertised under `endpoints.audio_transcriptions` (when either `mlx-audio` or the CoreAI ANE worker is installed) and `endpoints.audio_speech` (when `mlx-audio` is installed) in `GET /v1/capabilities`. `POST /v1/models/{id}/load?warm=true&warm_vision=true` routes audio models to the isolated audio worker without touching the LLM LRU, and on VLM checkpoints optionally runs a 1-token synthetic-image pass (`warmed_vision`, `warm_vision_ms`) to pre-compile vision Metal kernels (safe no-op on non-VLMs).

**Embeddings** `POST /v1/embeddings`: non-streaming, shared by `mlx`, `gguf`, and isolated non-evicting `coreai-ane` bundles.
The JSON body has `model`, `input`, optional `dimensions`, and optional `vision_tokens` only. `input` is a
string, a list of strings, or a list of items `{content: [...], prompt_name?: str}`.
An item's ordered content contains `{type: "text", text}` or
`{type: "image"|"audio"|"video", source: {type: "base64", media_type, data}}`;
HTTP(S) media uses `source: {type: "url", media_type, url}`. Each item yields one
joint vector. Multiple items stay independent and ordered. No role/chat template
or generation parameters are accepted. Optional `vision_tokens` (strict positive int; bool/float/`<= 0` is `422`, values outside `engine.embedding.vision_tokens` are `400`) pins the per-image soft-token budget (`[140, 280]` derived from `EmbeddingGemma2VisionANE.mlmodelc/metadata.json` on `coreai-ane`, `[70, 140, 280, 560, 1120]` on MLX `EmbeddingGemma 2`, `null` on gguf/image-less models). Video uses visual frames; its soundtrack
requires a separate audio block. A video block may add `windows: {seconds?, stride?, sampling?}`
(MLX and CoreAI ANE only; gguf answers 400): the row then also carries `windows: [{start, end,
frame_times, embedding}]`, one vector per consecutive or sliding window of at most `seconds`
(default and maximum `engine.embedding.video_windows.max_seconds`, the checkpoint's
`max_frames / fps`, clamped to the compiled text sequence bucket on CoreAI ANE) advancing by
`stride` seconds (default `seconds`; non-positive or boolean `stride` answers `422`, stopping once
a window reaches the clip end without emitting a redundant truncated tail, and answering `400`
when the resulting window count exceeds `engine.embedding.video_windows.max_windows`, `256`). `sampling` is `fps` (default: the model's own rate) or
`content` (evenly spaced anchors plus the frames least like them, from 4 fps
candidates, scaled to the window's frame budget). The
row's own `embedding` is unchanged by windows. An audio block may add symmetric
`windows: {seconds?, stride?}` (MLX and CoreAI ANE only; gguf answers `400`; passing `sampling` on audio answers `422`; default and max `engine.embedding.audio_windows.max_seconds` = `30.0`, max count `256`): each window returns `frame_times: []`, clips `<= 30s` return whole-clip `embedding` plus per-window vectors (reusing window 0 when one window covers the clip), and clips `> 30s` return the L2-normalized mean of window embeddings as the primary `embedding`. An item with windows must hold only
that video or audio block (422 otherwise); windows on an image or text block is a 422.

Standalone CoreML Apple Neural Engine (`EmbeddingGemma 2`) bundles — directories carrying
`config.json` (`model_type: "embedding_gemma2"`), `tokenizer.json`, compiled
`EmbeddingGemma2TextANE` `.mlmodelc`/`.mlpackage` assets and `embed_tokens_fp16.bin`,
with no root `*.safetensors` weights — are auto-discovered alongside MLX GPU checkpoints,
advertise `engine.runtime.value == "coreai-ane"` and `engine.embedding.compute == "ane"`
(with `modalities` gated to compiled `.mlmodelc` towers and `max_input_tokens` derived from
the compiled text tower's `metadata.json`), and route through `CoreAIRouter`
(`heylook-coreai-worker`, co-resident with CoreAI ANE STT) completely outside
`ModelRouter`'s LLM LRU cache and `GenerationGate`. `POST /v1/models/{id}/load?warm=true`
preloads and warms the ANE embedding towers without evicting the resident LLM, and
`DELETE /v1/requests/{id}` aborts in-flight ANE embedding calls (`409` on cancellation).

Discover support in `engine.embedding`: `modalities`, `dimensions`,
`native_dimensions`, `max_input_tokens`, `prompts`, `normalization`, `video_audio`,
`video_windows` (`{max_seconds, sampling, default_sampling, supports_stride, max_windows}` or null),
`audio_windows` (`{max_seconds, supports_stride, max_windows}` or null),
`vision_tokens` (sorted list of supported per-image soft-token budgets or null), `limits`
(`{items, blocks_per_item, text_chars, media_bytes: {image, audio, video},
request_media_bytes}`, the limits below, built from the schema the server enforces;
clients read caps from here rather than copying them), optional `compute` (`"ane"` on
CoreAI ANE bundles), and `provenance`. GGUF also reports its `load_profile`. These are checkpoint and
architecture facts; codecs must be installed for media decoding. The prompt map
comes from the checkpoint's `config_sentence_transformers.json`. An omitted
`prompt_name` adds no prefix. A selected prompt is applied once before content.

Limits: 16 items, 32 blocks/item, 131072 characters/text block, 32 MiB decoded
bytes per image or audio block, 256 MiB per video block and 256 MiB total media. Expanded input must fit model context;
there is no automatic truncation. EmbeddingGemma 2 supports 128/256/512/768 output
dimensions (default 768). Final vectors are truncated then L2-normalized.
Response: `{model, dimensions, data: [{index, embedding: number[], prompt_name, windows}],
input_tokens: number|null, request_id, elapsed_ms}`. Failure is atomic, never a
partial result. Unknown model = 404; unsupported model/modality/dimensions/prompt
or invalid decoded input = 400; schema violation = 422; queue saturation or transient OOM (after best-effort MLX cache clear, with `Retry-After`) = 503;
cooperative cancellation = 409. Unexpected backend failures remain 500.

`X-Request-ID` is echoed; `DELETE /v1/requests/{id}` requests cancellation, and
`POST /v1/requests/{id}/reasoning-end` (v2.0.215) requests closing an active
thinking trace early so generation transitions straight to the final reply.
It answers `{signalled: N, request_id}`, 404 when nothing runs under the id,
422 for a malformed id; a 200 means signalled, not closed (MLX ignores it on a
run whose thinking is off or already closed; gguf leaves that to llama-server).
Media and the GPU slot remain owned until the current operation actually ends.
Embeddings use the existing load/eviction policy and global inference queue.
Chat/notebook selectors exclude embedding models. On `#/embeddings`, the
**Compare** and **Embedding Lab** modes store nothing (inputs and results live
only in memory and are exported as JSON on demand); the browser Media Finder tab
was removed in v2.0.243.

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
  included). Not supported on diffusion models (400). STREAMING caveat (v1.61.1): these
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

**Messages** `POST /v1/messages` (v1.74.0: THE wire notebook and explore speak —
Phase 3b; chat uses its conversation-scoped sibling below; the OpenAI-compatible
/v1/chat/completions was removed in v1.79.66):
- Usage (v2.0.78, plan W5, owner decision): Anthropic-shaped on both modes
  and on the generate route. `input_tokens` = PROCESSED,
  `cache_read_input_tokens` = reused (null when the engine reported no cache
  count), from the provider's `CacheReport` through
  `perf_collector.usage_counts`. `performance.cache` =
  `{prompt_tokens, cached_tokens, processed_tokens, outcome:"reused"|"miss"|
  "ineligible", cause, reason, vision_cached_images?, vision_total_images?}`. `vision_cached_images` and `vision_total_images` (v2.0.346, extended to mixed image+video requests in v2.0.349, omitted on text-only turns) report how many request images/videos skipped the vision tower via per-item `VisionFeatureCache` or restored KV prefix coverage. `cause` (v2.0.80) is the machine-readable why,
  null when none is known: `memory | cold | new_image_set` on an MLX miss (v2.0.87, the mlx-vlm
  engine: `memory` (v2.0.116) = the prefix cache is holding back for lack of memory headroom,
  because something else holds the memory; `cold` = the prefix cache was empty; `new_image_set` = no stored prefix matched before or including this request's images -- on `b1_runner` (v2.0.346), prefix-scoped media hashing reuses earlier text and pinned-image prefixes even when later turns add or swap images; MLX no longer reports
  `ineligible`), or
  `cold | no_common_prefix | probable_template_diverged |
  probable_budget_skipped | probable_evicted` (gguf, from heylook's cache witness;
  `probable_*` is inferred, not engine-reported); `reason` says it as a sentence; `performance.speculative` = `{drafted, accepted,
  emitted, acceptance_rate, draft_share}` (replaces `draft_acceptance`, which
  meant accepted/drafted on gguf and accepted/emitted on MLX); `performance.decoding` (v2.0.340) = `{layer_contrast?, layer_contrast_ref_layer?, loop_contrast?, draft_blocked?}` (omitted when no decoding modifier or draft-skip applied; `layer_contrast` passes through `<think>...</think>` at `0.0` when thinking is active and contrasts visible output tokens); `performance.sampling` (v2.0.458) = `{values, sources, dropped?}` (effective sampler values, winning cascade layer per key `"default"|"vendor"|"model"|"request"`, and non-fatal stored-default drops — derived directly from `resolve_effective_sampling_trace` on both MLX and gguf; persisted into `db.message_stats` and shown 1-tap deep in Chat's message stats `<details>`).
- Body: `{model?, messages:[{role:"user"|"assistant", content}], system?,
  max_tokens?, temperature?, top_p?, top_k?, min_p?, repetition_penalty?,
  repetition_context_size?, presence_penalty?, loop_contrast?, layer_contrast?, seed?, thinking?,
  reasoning_effort?, stream?}`. `seed` is an integer `0..4294967294` (`config.SEED_MAX`; llama-server reserves `4294967295` for a random seed, so a seed means the same on both engines); outside it is `422`. `system` is TOP-LEVEL (no system role in the array) and accepts either a plain string or an ordered list of `{type:"text", text}` and `{type:"image", source:{...}}` blocks (`v2.0.347`, preserving exact interleaved text/image order). `system` image blocks require the `"system_media"` capability (`engine.vision.supports_system_media == true`, runtime-probed from the active chat template on both MLX and GGUF); sending system images to a model whose template does not render structured system media is a loud **400** before streaming. User messages also accept `video` content blocks (`v2.0.349`, gated on the `"video"` capability / `engine.vision.supports_video == true` on video-capable MLX VLMs): `{type:"video", source:{type:"frames", frames:[{media_type:"image/...", data:"<b64>"} | {url:"..."}], fps?:2.0}}` (zero-MP4 frame bursts, 1..64 frames, aligned cleanly to `temporal_patch_size`), `{type:"video", source:{type:"base64", media_type:"video/...", data:"<b64>", fps?}}`, or `{type:"video", source:{type:"url", url:"https://...", media_type?, fps?}}` (SSRF-validated, bounded to 64 MiB). Non-user video turns, unsupported MLX models, and GGUF models fail loudly with HTTP **400**. `thinking`
  is the Messages spelling of `enable_thinking` (same tri-state — v3 derives
  the rename in `messagesParams()`, settings.js, never a second bag). It also
  takes Anthropic's object form `{type?: "enabled"|"disabled", budget_tokens?}`
  (v2.0.91): `budget_tokens` is the engine-enforced thinking cap (`thinking_budget_tokens`
  in the conversation's params bag, where it is gated on the `thinking_budget`
  capability; on MLX, budgets `>= 32` close gracefully on a natural line break or
  sentence boundary inside the final 15% of the budget before falling back to a hard
  close once the count passes the budget: as in mlx-vlm's `ThinkingBudgetCriteria`,
  the token that crosses it is still emitted, so a hard close follows `budget_tokens + 1`
  thinking tokens), and an absent `type` keeps the model's default; a
  request still sending `sampler` (or `preset`) gets a 422 naming the v2.0.30
  removal rather than a silent drop, one sending `chat_template_kwargs` (llama-server's
  spelling) gets a 422 naming `thinking` and `reasoning_effort` (v2.0.86), and one sending `show_special_tokens`
  gets the same treatment for the v2.0.38 removal (below), as do `vision_tokens` (removed v2.0.64,
  refused since v2.0.178; image cost is capped by the pixels sent) and `steering` (LLM activation steering removed in v2.0.403; TTS `prosody` on `/v1/audio/speech` is unaffected). `tools` and `tool_choice`
  (Anthropic shape: `{name, description?, input_schema}` and `{type:"auto"|"any"|"none"|"tool", name?}`)
  are supported across MLX (`mlx_vlm.tools`) and GGUF (`llama-server --jinja`) on models carrying
  the derived `tools` capability (v2.0.283); tool calls emit Anthropic `tool_use` content blocks
  (streaming via `input_json_delta`) with `stop_reason: "tool_use"`, and follow-up user turns accept
  `tool_result` blocks alongside replayed assistant `tool_use` blocks. `response_format` (v2.0.155) is OpenAI's shape, which
  llama-server also takes: `{type:"json_schema", json_schema:{schema}}` makes the reply a
  JSON document matching the schema, `{type:"json_object"}` any JSON object, `{type:"text"}`
  free text. Thinking is not constrained: llama-server's chat parser admits the reasoning
  block first; MLX holds mlx-vlm's llguidance constraint back until the thinking closer.
  It is a 400 (or an in-band `invalid_request_error` once streaming) where the engine
  cannot find the start of the reply: harmony (gpt-oss), masked-diffusion models, a
  continuation. `json_schema` with named properties is the reliable form; a bare
  `json_object` on MLX can come back with odd keys. `stop_sequences` (v2.0.151,
  up to 16 strings of 1-256 chars) cuts the REPLY before the first match, never the
  thinking, the same on every engine (applied at the Messages boundary,
  `stop_sequences.py`, not handed to llama-server, whose `stop` also matches reasoning):
  `stop_reason: "stop_sequence"` and `stop_sequence: "<the match>"` on the response or
  the `message_delta`, and the generation is ended between tokens. The conversation
  generate route takes the same field per request (v2.0.153) and persists the reply cut
  where the stream was; it is not a stored param. `max_tokens` is deliberately OPTIONAL unlike Anthropic's:
  absent = the server-side sampler cascade's default (a hard schema default
  here silently overrode the cascade for every client that omitted it).
  `show_special_tokens` was REMOVED in v2.0.38 and is a 422, not a silent
  drop. It was a per-BROWSER display pref that decided what the conversation
  store PERSISTED, so the same conversation continued from two devices
  accumulated rows of two kinds with nothing on the row recording which was
  which. Declared specials are now always stripped. The design a correct
  version would take — store unstripped, strip at READ so the choice applies
  to replies that already exist — is in `docs/project/TODO.md` with its three
  traps; it was deferred, not rejected.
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
  Anthropic are enumerated in [api_integration.md](./api_integration.md).
- Streaming: the Messages SSE grammar (`message_start` / `content_block_*` /
  `message_delta` / `message_stop`) plus the namespaced `heylook_*` extensions
  (`heylook_saved`, `heylook_progress`; `heylook_logprobs` was REMOVED in v1.79.74).
  `updated_at` is a change stamp for the WHOLE conversation: every message
  write (append, edit, delete, truncate, generate commit) bumps it, not only
  metadata PUTs. Clients may skip re-fetching the body when it is unchanged
  (v3's resume sync does, v1.79.3).
- **Prefill-only cache warm (`POST /v1/cache/warm`, added v2.0.347):**
  `{model, system?, messages?:[], tools?, tool_choice?, thinking?, reasoning_effort?, open_final_user_turn?:false}` -> `{status:"warmed"|"aborted", model, prompt_tokens, cached_tokens, processed_tokens, outcome, open_final_user_turn, vision_cached_images?, vision_total_images?, elapsed_ms, request_id}`. Prefills the prefix without emitting tokens (`max_tokens: 0`) and stores the KV/recurrent checkpoint for immediate reuse on the next `/v1/messages` turn. Supports both system-only warm (`messages: []`, `open_final_user_turn: false`) and open trailing user-turn warm (`open_final_user_turn: true`, with `messages[-1].role == "user"` e.g. a pending webcam image before speech transcription finishes, snapshotting right before `<|im_end|>` so the live `/v1/messages` turn appends text as a pure suffix restore). Honors `X-Request-ID` and `DELETE /v1/requests/{id}` cancellation, returns immediately on exact cache hits (`PrefixCacheStore.has_exact`), and returns HTTP `400` on diffusion models or unsupported GGUF open-turn/empty-message shapes.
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

**Conversation-scoped generation (added v1.65.0 — plan_chat_orchestration.md
Phase 1; the server-side saga that replaces the client-orchestrated
truncate→stream→persist sequences):**
- `POST /{id}/generate` `{mode:"append"|"regenerate"|"continue",
  message_id?, user_content?, overrides?, stop_sequences?}` → SSE stream (the same
  loop as `/v1/messages`, `messages_api.translate_stream`, since v2.0.153).
  - The server builds the provider request FROM THE STORE: the conversation's
    `system_prompt`, `params` (sampler bag, cap-gated keys dropped for the
    target model), `model_id`, and message rows (media blocks the model can't
    take are dropped at the wire and counted — the server-side twin of the
    client's toWireContent).
  - `append`: optional `user_content` (string or block list) persists as a
    new user turn first, then a fresh assistant turn generates.
  - `regenerate`: `message_id` anchors — everything from the anchor onward is
    excluded from the prompt, and the truncation COMMITS atomically with the
    replacement row only. A failed/empty generation leaves the thread
    untouched.
  - `continue`: prefill semantics — the anchor rides as the final message
    (`continue_final_message:true`; user-role is MLX-only, provider 400s
    in-band otherwise) and the continuation merges back onto the anchor row,
    again committing truncation + update together. Assistant rows carry
    their `thinking` on the wire (v1.79.62; gguf spells it
    `reasoning_content`), and an anchor with thinking and NO content RESUMES
    inside the open thinking block on both engines -- the new thinking is
    appended to the row's trace, and content follows once the model closes
    it. An anchor with content continues the content (thinking rendered
    closed before it). All three MLX families resume (v1.79.63: the channel
    parsers start inside their channel); a template with no thinking
    structure at all 400s in-band with the workaround named.
  - `overrides` layers one-shot sampler values over `params` (same allowlist
    + cap gates) and may carry `model` to generate with a non-stamped model.
    Keys are the store's (`enable_thinking`, `thinking_budget_tokens`), not the
    wire's (`thinking`); an unknown or cap-gated key is dropped silently.
  - Wire: Messages SSE grammar (`message_start` / `content_block_start|delta|
    stop` / `message_delta` / `message_stop`, same translator as
    `/v1/messages` -- so it inherits the v1.79.39 conformance changes above,
    including `thinking_delta` carrying both spellings) plus ONE namespaced
    extension event, always LAST:
    `event: heylook_saved` `data: {type, conversation_id, mode,
    end_reason:"complete"|"aborted"|"error", messages:[<full stored rows>],
    dropped_media:{images,audio}, timing:<the performance object, from the
    same builder as message_stop.performance (v2.0.78): peak_memory_gb,
    queue_wait_ms, prompt_tps, cache, speculative, decoding, ...>}` —
    the client's post-stream state is
    ASSIGNMENT from `messages`, never position arithmetic. An ABORTED run also
    reports `stop_reason:"max_tokens"` on `message_delta` (v1.79.40): it used
    to say `end_turn`, positively asserting the model finished, on the same
    stream whose `heylook_saved.end_reason` said `aborted` -- Anthropic has no
    cancellation value, so the nearest honest one is "stopped early for a
    reason that is not the model's own end". As of v1.79.44 BOTH
    Messages-grammar routes do this: `/v1/messages` gained the same rule
    (streaming and non-streaming) when it became cancellable, because the
    defect reappears on any path that can stop between tokens. v3 reads
    `end_reason`, not `stop_reason`, so this changes nothing here -- it
    matters for external clients, who have only the latter. In-band typed
    `error` events precede it on failure (invalid_request_error /
    api_error, same grammar as `/v1/messages`).
  - Persistence is server-owned: completion, abort, AND client disconnect
    all persist (disconnect via a detached task — a phone locking mid-stream
    loses nothing). Errors before any output persist nothing.
  - Arbitration: one active generation per conversation — a second POST gets
    409 `{error:{code:"generation_in_progress"}}`. While one is active,
    MESSAGE mutations on the conversation (POST/PUT messages, DELETE
    ?after, conversation DELETE) also 409 (v1.67.0; the same
    `generation_in_progress` envelope since v2.0.181, a bare `detail` before): the generation's
    commit truncates by position in its own transaction, and rows appended
    mid-stream by another client would be silently destroyed at that
    commit. Metadata PUTs (title/prompt/params) stay open.
  - Declared specials are ALWAYS stripped here, from the stream and from the
    row that is persisted (v2.0.38 removed the `show_special_tokens` field that
    could keep them — see the Messages section above). Unlike the Messages
    wire this route does not 422 a client that still sends it: the field is
    simply not declared, so pydantic's default `extra="ignore"` drops it and the
    request succeeds. That is DELIBERATE and it is the opposite call from
    `/v1/messages`, for a reason worth keeping. `/v1/messages` is a public wire
    with clients nobody here ships, so being told beats being ignored. This route
    has exactly ONE client (`streamGenerate`, called only from `chat.js`), and
    the client that would still be sending the field is a TAB OPEN ACROSS THE
    UPGRADE — assets are served `no-cache` and revalidate, so stale JS does not
    come from the HTTP cache, but a backgrounded tab keeps the modules it
    already loaded (the same fact `ctx.onResume` exists for). For that tab a 422
    means every generate fails until it is reloaded; ignoring the field means
    specials stop being kept and chat keeps working. Refusing loudly is right
    where the sender can fix it; here it only breaks the one client we ship. `_strip_history_specials`
    still runs on REPLAY and is not redundant with the generation-side strip —
    `content` is user-updatable, so an edited assistant row can carry a control
    token that must not re-enter a prompt.
  - v3 sends `overrides: {model, ...panel snapshot}` on every generate
    (v1.67.0): the store is the request's BASE, but panel writes to it are
    debounced/async — overrides carry the user's live intent past that
    window. A client with no such window can omit them.
- `POST /{id}/prompt` `{mode, message_id?, user_content?, overrides?,
  edits?:{message_id?,content?,thinking?}}` → `{prompt, model_id, provider,
  mode, continuation:"thinking"|"content"|null, dropped_media, unrendered_media,
  char_count, markers}`
  (v1.79.62). `markers` (v2.0.163): the model's own added tokens (special or
  not: turn markers, `<think>`, tool tags) that occur in `prompt`, longest
  first, read from its tokenizer files (a GGUF's header: control and
  user-defined tokens). v3 highlights exactly these and nothing else. The exact string generate would feed the model, rendered by
  the model's own engine (llama-server `/apply-template`; the MLX tokenizer's
  template through the same builder generation uses). Same rows, same
  builder, same overrides; `user_content` renders as the next user turn and
  `edits` as if saved onto the row it names (v1.79.63; absent `message_id`
  = the continue anchor; an unknown id is 404) -- nothing is persisted. 409
  when the model is not resident: a preview never loads a model. MLX renders
  the text template only (images in history are not represented). v3 calls
  it from the assistant editor ("Preview prompt", continue mode from the
  live boxes) and the composer's eye button (append mode with the draft).
- `GET /{id}/generate` (v2.0.282) → `{conversation_id, generating}`: whether a
  generation is running for `{id}` right now, with no store read. The v3
  client asks it, with backoff, only while the open conversation is
  generating with no local stream (a run it lost its subscription to), and
  fetches the conversation once when the answer turns false. An unknown id
  answers `generating: false`.
- `DELETE /{id}/generate` → aborts the active generation (partial persists;
  the Stop button's server-side spelling). 404 when none is active — on
  404 the v3 client aborts its fetch locally instead (covers the
  503-retry sleep and the pre-claim dispatch window).
- `POST /{id}/generate/reasoning-end` (v2.0.215) → `{signalled: 1, conversation_id}`
  (404 when no generation is active for `{id}`). Closes the active thinking
  block mid-stream without aborting the generation: on GGUF, forwards
  `{"id": cmpl_id, "action": "reasoning_end"}` to `llama-server`'s
  `POST /v1/chat/completions/control` (`#31390`, enabled by sending
  `reasoning_control: true` on thinking-enabled requests); on MLX, arms a
  standby `ThinkingBudgetCriteria` (`budget_exceeded = True`, `thinking_budget = 0`)
  and injects the closing `</think>` sequence (`\n` then `</think>`) on the
  next decode steps. v3 renders an inline **End thinking** button (`button.thinking__end`)
  in the streaming `<details class="thinking"><summary>` header whenever the
  model has the `thinking_budget` capability and hides it as soon as assistant
  content begins streaming.

**Presets** (prefix `/v1/presets`, auth via `AccessGateMiddleware`; added v1.34.22): saved bundles, bases, composable add-ons (`kind: "addon"`), media-only packs (`kind: "media"`), sampler profiles, and reference-based recipes (`system_prompt` + optional `system_media` + `params` + optional `tags` (`list[str]`, normalized lowercase unique, max 32, added v2.0.447) + optional `external_key` / `seeded_sha256` / `prompt_mode` (`"replace"|"prepend"|"append"`, default `"replace"`) / `composition` (`list[str] | null`, added v2.0.433)). Resolved uniformly across all clients (frontend, external apps, CLI) via `POST /v1/presets/resolve`. `/v1/messages` remains strictly stateless and DB-free; a `/v1/messages` request naming `sampler`, `preset`, or `preset_id` is a `422`.
Response bodies are typed in `/openapi.json` (`Preset`, `PresetList`, `PresetDeleted`, `PresetSyncResponse`, `PresetResolveResponse`, `PresetSchemaResponse`).
- `GET /schema` (v2.0.447) → `{channels, kinds, sampler_fields}` derived from `samplers.PRESET_CHANNELS`, `db.VALID_PRESET_KINDS`, and `samplers.SAMPLER_FIELD_SPECS` + `ChatRequest` field bounds. Single machine-readable source of truth for channel merge rules, preset kinds, and every sampler key's type, bounds, provider restriction, capability requirement, and `/v1/messages` wire mapping.
- `GET /` (optional `?kind=base|addon|media|sampler|bundle|recipe&namespace=<prefix|empty>&tag=<tag>`) → `{presets:[{id,name,system_prompt,system_media,params,tags,external_key,seeded_sha256,prompt_mode,composition,kind,channels,namespace,prompt_sha256,created_at,updated_at}], total}` ordered by name. `kind` is server-derived from stored fields (`recipe` when `composition` is non-empty, `addon` when `prompt_mode` is `prepend`/`append` with text, `media` when `system_media` is non-empty without text/params, `sampler` when no text/media with `params`, `bundle` when `replace` content + `params`, else `base`); `channels` lists which orthogonal channels (`text`, `media`, `params`, `tags`) the row carries; `namespace` is derived from the `external_key` prefix before `:` (`null` for personal presets, matched by `?namespace=`). `prompt_sha256` is the server-computed SHA-256 hex digest of normalized `system_prompt` (CRLF -> LF, whitespace-only -> `null`).
- `GET /{id_or_key}` → single `Preset`, looking up internal `id` first and falling back to unique `external_key` (including slash-containing keys). Unknown → `404`.
- `POST /` (201) `{name, system_prompt?, system_media?:[], params?:{}, tags?:list[str], external_key?, seeded_sha256?, prompt_mode?, composition?:list[str]}` → preset. Duplicate `name` or non-null `external_key` → `409`; blank name, invalid `prompt_mode`, or malformed `composition`/`tags` → `400`.
- `PUT /{id}` `{name?,system_prompt?,system_media?,params?,tags?,external_key?,seeded_sha256?,prompt_mode?,composition?}` (only set fields patched — omitting `system_media` preserves existing media, `[]` clears it; `system_prompt:null` clears; `composition:[]|null` clears; `tags:[]|null` clears;
  empty→400; name or `external_key` collision→409; changing `system_prompt`, `system_media`, or `composition` auto-deletes any cached prefix snapshot for `{id}`) → updated preset.
- `POST /sync` `{presets:[{external_key?,name,system_prompt?,params?,tags?,system_media?,prompt_mode?,composition?}], mode?:"dry_run"|"apply", overwrite?:false, auto_update?:false, sync_params?:false, reset_params?:false}` → `{mode, actions:[{external_key,name,preset_id,action,prompt_changed,prompt_sha256,seeded_sha256,remote_system_prompt?,param_diffs,prompt_diff}], counts}`. Matches by `external_key` first (preserving any user-renamed `name` on update), falling back to `name` (stamping an unused `external_key` cleanly or `409` on collision). Preserves/updates `prompt_mode`, `composition`, and `tags`. 3-way `auto_update` updates changed existing presets only when `remote.seeded_sha256` is non-null and equals `remote.prompt_sha256` (leaving user-edited and manually created presets intact with `action: "skip_existing"` and `remote_system_prompt` for client-side merge); `mode: "apply"` records `seeded_sha256` on creates and updates.
- `POST /resolve` `{presets:list[str], model?:str|null, system?:str, system_override?:str, params?:SamplerParams, inline_media?:true}` and `GET /{id_or_key}/resolve[?model=<id>][&system=...][&system_override=...][&inline_media=true|false]` → `{model, messages_payload, resolved_system_prompt, resolved_system_media, system_media_placement, resolved_params, resolved_tags, system_segments, param_sources, shadowed, resolved_presets:[{id,name,external_key,prompt_mode,kind,channels,tags,namespace}], dropped:[{key,reason}]}`. Implemented as three pure stages (`compose_preset_layers` -> `fit_composed_to_model` -> `to_messages_payload`): recursively expands any recipe `composition` left-to-right (failing loud `404` on any missing ref and `400` on cycles or nesting depth > 4), composes `system_prompt` by `prompt_mode` (`replace` / `prepend` with `\n\n` / `append` with `\n\n`; empty prompt makes no claim), merges `params` left-to-right (caller `params` win last), unions `system_media` and `tags`, and emits a full resolution trace (`system_segments` in rendered order so `"\n\n".join(s.text for s in system_segments) == resolved_system_prompt`, `param_sources` mapping each key to its winning preset ID or `"caller"`, and `shadowed` recording replaced text or overridden param keys). When `model` is omitted, returns the unfitted composition + trace (`model: null`, `messages_payload: null`, `dropped: []`) so UIs and CLIs share one compiler offline without duplicating fold logic. When `model` is supplied, inspects `model` **statically** (never loads an unloaded model): translates `enable_thinking` + `thinking_budget_tokens` into Anthropic `thinking` (`{"type":"enabled"|"disabled","budget_tokens"?:N}`, preserving `0` as the explicit uncap sentinel), drops unoffered `reasoning_effort` (respecting `off_rejects_depth`), drops `thinking_budget_tokens` when lacking `thinking_budget` or thinking is off, drops `MLX_ONLY_SAMPLER_KEYS` on GGUF/unsupported MLX, and resolves blob-backed `system_media` (`inline_media: true` base64 default, `false` compact URL refs) with `system_media_placement`: `"native"`, `"first_user"`, `"dropped"`, or `null`.
- `GET /{id}/system-media/{media_id}` (v2.0.347) → immutable stored preset system-image bytes.
- `DELETE /{id}` → `{status:"deleted",id}` (also deletes any cached prefix snapshots and system media for `{id}`).
- **Preset prefix snapshots (MLX, v2.0.296):**
  - `GET /snapshots` → `{snapshots:[{preset_id,model_id,filename,tokens,layers,file_bytes,prompt_sha256,backend,cartridge,source_tokens,compression_ratio}]}` (reads safetensors headers only; `cartridge: true` plus `source_tokens` / `compression_ratio` when compiled via `heylook cartridge build`).
  - `POST /{id}/snapshot` body `{model_id}` → prefills only `{id}`'s `system_prompt` on the currently loaded MLX `model_id` (400 if no prompt or non-MLX; 409 if not loaded) and saves a managed `heylook_prefix_snapshot_v1` file under `data/prefix_snapshots/`.
  - `POST /{id}/snapshot/load` body `{model_id}` → rehydrates an existing managed snapshot for `({id}, model_id)` into the loaded MLX model's prefix cache (404 if none; 409 if unloaded or stale). Called best-effort when applying a prompt-carrying preset in Chat.
  - `DELETE /{id}/snapshot` (optional `?model_id=`) → `{status:"deleted",preset_id,removed}`.
- **`applied_preset_ids` (added v2.0.433) / `applied_preset_id` (schema v6, added v1.39.16)** — on conversations,
  the ordered preset provenance stack a document is running (with `applied_preset_id` bidirectionally mirrored to the first entry for legacy clients). Written on EXPLICIT actions
  only: Apply, Layer, and Save stamp it, Del/Clear removes it for the active document, and
  a NEW document created from the selected/stamped preset stack stamps at birth
  (v1.59.0 inheritance -- starting-as IS an apply).
  A document whose state merely *matches* a preset is labelled by live
  client-side inference and is NEVER stamped — storing an inference could
  bind stale state to the wrong document after a failed load (the v1.39.7
  lesson). A stamp naming a deleted preset is self-healing: the client
  resolves stamps against the live preset list, so a dangling id simply
  reads as "no stamp". Note this is deliberately NOT carried inside
  `params`: that object is the sampler bag and everything in it reaches the
  model, so non-sampler state may never live there.
- `params` (conversations and presets, on create and update) is validated on write
  since v2.0.184 (`schema/sampler_params.py`): the keys are the request's sampler fields
  (`samplers.REQUEST_SAMPLER_FIELDS`, which `PARAM_META` in `frontend/js/settings.js` must
  match; `test_sampler_roundtrip.py` pins it) with `ChatRequest`'s types and ranges. An unknown
  key or a bad value is a **422** naming it; a null is not stored. Whether a MODEL can use a
  key is not judged here (a document can change model): v3 removes what the selected model
  cannot use and says so, a preset save keeps only what the panel shows, and the generate
  route still drops it at send. A preset stores only the knobs it pins — absent keys stay on
  the null-means-cascade contract when applied.
  Presets survive `POST /v1/data/clear` AND store schema recreates (they're config, not data).

**Admin models** (`X-Heylook-Admin-Token`): `GET /v1/admin/models` →
`{models:[{id,provider,description?,tags,capabilities,config,loaded,source,
stale_reload_fields,engine,thinking_default,sampler_defaults,sampler_sources}], total}`.
`sampler_sources` (v2.0.163, also on `/v1/models`) names the layer each sampler default
came from: `model` (this model's own stored settings), `vendor` (its generation_config.json
or GGUF header) or `default` (heylook's floor); v3 shows it beside the value.
`source` (v1.70.0) is `"config"` (a heylook.toml `[[models]]` entry) or `"discovered"`
(found under `[scan].folders`, served with no entry). NOT derivable from `config`: a
discovered model's `config` is not empty — it carries what the scanner assigned
(`model_path`, `mmproj_path`, `modalities`, `supports_thinking`), so on the wire it looks
exactly like a hand-written entry storing those keys. The difference is that those values
are re-derived every load. Since v2.0.115 a save writes only the changed fields into the
model's own `model.heylook.toml` (no heylook.toml entry is materialised). v3 renders a
discovered model with a `no entry` token on the row and a disclosure above the config
editor saying a save writes that file. The list itself comes from the router's merged snapshot, so everything listed
is loadable -- a rescan-per-request would advertise models the loaded router cannot
serve.
`config` is the model's STORED keys only (`exclude_unset`, 2026-08-11) — absent IS how a
default is spelled in heylook.toml, and the config editor + the row's non-default summary
chip depend on telling "explicitly set" from "inherited default". The resolved dump it
used to be made every default look deliberately chosen (chip on every row,
`n_gpu_layers 999` rendered as an explicit choice). NB pydantic validators that ASSIGN
derived values must restore `__pydantic_fields_set__` or their fields leak back into
this dump as "stored" (`_resolve_modalities` does; a test pins it).
`stale_reload_fields` (2026-08-11) is SERVER-derived: the requires_reload keys whose
saved value differs from what the loaded process was built with (always `[]` when not
loaded), plus `chat_template` (v2.0.139) when the template file a respawn would use
differs from the one the process loaded -- a sidecar created, edited or deleted beside
the weights moves no config field. It's the truth behind v3's "config changed — reload to apply" row marker —
client-side bookkeeping of the same fact dies on remount and drifts on partial
failures;
`thinking_default` (v1.79.62, every provider, always a bool; also on every `/v1/models`
entry since v1.79.63, same value): what thinking resolves to
for this model when a request says nothing -- the sampling cascade's own answer for an
empty request (`config.enable_thinking`, else the thinking CAPABILITY, which is the
v1.79.62 fallback: a model that can think, thinks). A `default_sampler` rung sat between
them until v2.0.30 removed the named-sampler system.
Derived, so answered for unloaded models. v3 labels the tri-state thinking control's
"Model default (on|off)" with it and the composer's thinking button reflects it; a request
`enable_thinking: false` is the explicit off.

`sampler_defaults` (v2.0.21, every provider; also on every `/v1/models` entry, same
value): ONE FLAT OBJECT of key → value — what EVERY sampler key resolves to for a request
that says nothing, from the same cascade (`samplers.sampler_defaults`, sibling of
`thinking_default` and bound by the same never-re-derive rule). Keys are a subset of
`REQUEST_SAMPLER_FIELDS`; a key the cascade does not set is absent, and the UI falls back
to the word "auto" for it. Its `enable_thinking` equals the row's `thinking_default` BY
CONSTRUCTION — one cascade call feeds both, so they cannot drift.
It was `{"off": {...}, "on": {...}}` until v2.0.33, and that nesting was earned while the
anti-loop overlay moved `presence_penalty` off the thinking switch: the panel's thinking
control is live, so reporting one state while the user had the other selected put a wrong
number on screen. v2.0.32 removed the overlay, the two halves became identical in every key
but `enable_thinking`, and the shape was reporting a distinction the cascade no longer made.
Each engine's vendor layer is included exactly where that engine's provider includes it
— MLX from `generation_config.json`, gguf from the GGUF header's `general.sampling.*` —
so a gemma row and a Qwen3.6 gguf row each report their own top-k rather than the
global floor's. v3 uses it as the placeholder in every blank sampler field, so a
reader can see what an untouched control means without generating to find out. Both MLX and
GGUF model configs accept per-model `thinking_budget_tokens` (`>= 1`) and `repetition_context_size`
(`>= 1`) defaults (`EFFECT_PER_REQUEST`, never `seed` or `system_prompt`). Stored model-level
`thinking_budget_tokens` is silently dropped when thinking is off or the model lacks
`thinking_budget`, while an explicit request `thinking.budget_tokens: 0` (or
`thinking_budget_tokens: 0`) acts as the uncap sentinel overriding any model default (popped
before reaching MLX or `llama-server`). A field
is rendered as OVERRIDDEN whenever a non-null value survives `samplerParams(model)` — including
an explicit `top_k`, `presence_penalty`, or `thinking_budget_tokens` of `0` (kept on the wire as
explicit OFF/uncapped so a request can override a vendor or model-file default).

`engine` (v2.0.73, plan W13) is the ONE ENGINE CONTRACT, the same object on every
`/v1/models` entry (`providers/contract.py`). It replaced the top-level `effective_loader`,
`context_length` and `context_running`. Same keys on every engine:
`{runtime, context:{length, running}, template:{origin, path, sha256, running_sha256, prefix_stable},
settings:{<name>: {value, configured, auto, reason, provenance, effect}},
cache, thinking, speculative, decoding, vision, embedding, audio, image}`. (`steering`, plan W14's
slot, was removed with LLM activation steering in v2.0.403.)
- Every leaf of `runtime`, `context` and `template` is a Fact
  `{value, provenance, source}`. `provenance` is `derived | configured | observed |
  observed_cached | unknown | not_applicable`; a value whose provenance is `unknown` or
  `not_applicable` is null. `source` and `reason` are sentences for a person, ready to
  display.
- `runtime` is the library that runs the model: `mlx-vlm | llama.cpp` (since v2.0.86,
  plan W10 A2, every MLX model runs on mlx-vlm's engine; `mlx-lm` no longer appears).
  DERIVED from the provider, so it answers for unloaded models -- the set a live harness
  chooses its engine arms from.
- `context.length` is the ceiling the files declare, from the ONE resolver
  `capabilities.model_context_length` (the GGUF header's training context; MLX
  `config.json`, or the entry's own `context_length`, then `configured`) -- the number the
  provider refuses an over-length prompt against (**400**). `context.running` is what the
  resident gguf process was sized to (`/props` at ready), `unknown` until loaded, and
  `not_applicable` on MLX, which has no fixed allocation. `config.ctx_size` is what was
  ASKED; absent means llama-server chose, and `running` is what it chose.
- `template` is the ladder rung, the file (basename; null when embedded), the sha256 of
  the body the next load uses, the sha256 of the body the running process loaded,
  `prefix_stable`, and `caps` (v2.0.216: `observed` on a loaded gguf process from
  llama-server's `/props` `chat_template_caps` — `{supports_system_role, supports_tools,
  supports_parallel_tool_calls, supports_typed_content}`; `unknown` while unloaded;
  `not_applicable` on MLX).
- `settings` covers EVERY configurable field of the provider (derived from the config
  class, never listed) plus load decisions with no field: gguf `binary`,
  `image_max_tokens`, `metal_keep_alive`. `configured` is non-null
  only for a value a heylook.toml entry stores AND that differs from what discovery derives
  for that file (else the schema default): a materialized entry's copies read as
  `derived` with reason "stored ... same as derived". Sampler keys carry the cascade's
  own answer, equal to `sampler_defaults`. The micro-batch and image cap on gguf are
  `unknown` until a spawn decides them.
- `cache` (v2.0.79, plan W5) is the model's prompt-cache profile, a map of Facts whose
  keys are fixed per engine, loaded or not. gguf: `reuse_class` (`checkpointed` for a
  recurrent or sliding-window header, `truncates anywhere` for full attention; the
  header's answer, since llama.cpp decides from the memory it builds), `kv_shift`
  (v2.0.207: true when `--cache-reuse` is active — auto 256 tokens on text-only
  `full_attention` models via `cache_reuse`, or configured; false whenever a projector
  loads or on recurrent/sliding-window models), `ram_budget_mib`, `checkpoints`,
  `checkpoint_min_spacing` -- each as the spawn will get it: `extra_args`, then the
  config field (`cache_ram_mb`, `ctx_checkpoints`, `checkpoint_min_step`), then
  heylook's auto rule or llama-server's default (v2.0.207: when `cache_ram_mb` is unset,
  `ram_budget_mib` is `unknown` until load and then `observed` from `_auto_cache_ram_mb()`,
  which sizes `-cram` up to 32768 MiB from live working-set headroom; `checkpoint_min_spacing`
  auto-resolves to 256 on recurrent and sliding-window models). MLX (v2.0.86, mlx-vlm's prefix cache):
  `reuse`, `reuse_mode` (`cow_prefix` or `cow_prefix_recurrent` when heylook's B=1 runner
  is active since v2.0.261, or `checkpoints` / `blocks` on the BatchGenerator fallback),
  `image_reuse` (true on B=1 runner and on checkpoint fallback models), `checkpoint_interval`,
  `checkpoint_captures` (near-end, coarse interior, and system-prompt snapshots one request
  takes), `checkpoint_entries` (snapshots kept across requests,
  under the byte budget), `memory_budget_bytes` (`vlm_engine.APC_MEMORY_SHARE` of the
  Metal working set, v2.0.252; `APC_MEMORY_MAX_GB` in the server's environment overrides it), `disk`
  (false); `reuse_mode`, `image_reuse` and `memory_budget_bytes` are `unknown` until
  load, then `observed`. What a request actually reused is `usage` and
  `performance.cache`, not this.
- `speculative` (v2.0.120), Facts: `drafter` (basename, `built-in MTP head`, or null with the
  reason: none found, or turned off in the model's own file), `type` (pinned or inferred from
  the drafter's header), `in_force` (`unknown` until load; then `observed`: true, or false with
  why -- the fit check dropped the drafter, llama-server could not load it, or none is set).
  MLX (v2.0.187): `drafter` (the drafter folder's basename, or null with the reason), `type`
  (the drafter's config.json `model_type`), `in_force` (`unknown` until load; then `observed`:
  true, or false with why -- the drafter would not load or did not fit, or none is set). On
  `kind == "mtp"` (since v2.0.250) and `b1_runner` `kind == "dflash"` (`DFlash`/`DFlash2`, since v2.0.421), `presence_penalty` and `repetition_penalty` draft and a
  thinking budget drafts (since v2.0.223); structured output, logit bias, penalties on other non-MTP
  drafters (such as `ngram` or `BatchGenerator` `dflash`), and prompts exceeding `draft_max_context` run undrafted and carry no
  `performance.speculative`.
- `decoding` (v2.0.147), Facts: `mode` (`autoregressive`, or `diffusion` for a
  masked-diffusion checkpoint), `request_fields` (the request fields that engine path
  reads; null = every sampler field), and on loaded autoregressive MLX models
  `runner` (`b1_runner` for heylook's thin B=1 runner, or `batch_generator` with the exact
  fallback blocker reason, v2.0.261), plus optional observed `pipeline` (asymmetric distributed
  pipeline rank summary) and
  `prefix_snapshot` (preloaded `heylook_prefix_snapshot_v1` basename and token count). gguf: autoregressive, null, `derived`. MLX: `unknown`
  until load (mlx-vlm's own diffusion check on the loaded model), then `observed`; a
  diffusion model reads `temperature`, `max_tokens`, `enable_thinking` and
  `reasoning_effort` only (`mlx_provider.DIFFUSION_REQUEST_FIELDS`), and v3's sampler panel
  hides every other control for it.
- `thinking.budget` (v2.0.147): `{enforced, reason}` for a model with a thinking switch,
  else null. MLX `enforced` is heylook's own marker check (the same one behind the
  `thinking_budget` capability). gguf is `null` = unknown: llama-server finds the thinking
  end tags per request with its own chat parser and exposes no static answer, so the
  panel's budget row says the cap may not be enforced.
- `vision` (v2.0.347): derived vision capability and patch-grid geometry on served vision models (null elsewhere): `{supports_system_media, supports_video, patch_align_px, min_pixels, max_pixels, native_grid_px, temporal_patch_size, max_soft_tokens}`. Derived statically from MLX preprocessor/config files or GGUF `mmproj` `clip.vision.*` keys plus the runtime template probe (`template_supports_system_media`), matching the `"system_media"` entry in `capabilities`.
- `image` is an explicit null until W4 reports it.
- No absolute path appears anywhere in `engine` (LAN clients read `/v1/models`); paths
  are basenames. The admin row's `config` still carries full paths.
- Checked through both routes by `tests/contract/test_engine_contract.py`.
Adding it moved `GET /v1/admin/models` and `GET /v1/admin/models/{id}` off the event loop
(plain `def`): the derivation stats each served model's `config.json`.
`GET|PUT /v1/admin/models/scan-config` (v1.70.0) → `{folders,
scan_interval_seconds,models_served,warning?}` (`watch_hf_cache` retired v2.0.118). The `[scan]` table from heylook.toml --
the watch folders discovery serves from. PUT takes any subset (absent = leave alone),
writes heylook.toml (comments survive), then reloads the router, and answers with
`models_served` so the UI can name the consequence rather than say "Saved".
`scan_interval_seconds = 0` switches discovery off; other values schedule nothing
(the periodic rescan retired v2.0.118; discovery runs at load and reload). This is the
"add models" flow.
`POST /{id}/fit` (added v1.60.0) body `{config_overrides?:{key: value|null}, headroom_gb?:8}` →
`{weights_gb, headroom_gb, reclaimable_gb, working_set_gb?, max_buffer_gb?,
sysctl_wired_mb?, sysctl_suggest_mb?, kv_headroom_gb?, headroom_thin, hard_working_set,
verdict:"pass"|"warn"|"fail", lines:[{ceiling,verdict,need_gb,have_gb,note}],
sizing_notes:[]}` — the server-computed memory-fit verdict
(`heylook_llm.ram_fit`, same computation as `scripts/ram_report.py`). The UI
RENDERS this and never re-derives fit client-side. `config_overrides` are
candidate (unsaved) edits over the stored config, `null` = reset-to-default
(the PATCH spelling); read-only, ignores sizing-irrelevant keys.
`hard_working_set` carries the engine asymmetry (provider-derived: over the
Metal working set is FAIL for MLX, WARN for gguf, which loads past it and
degrades into paging). `sysctl_suggest_mb` is non-null ONLY while `iogpu.wired_limit_mb` is at its
OS default AND the working set is exceeded or `headroom_thin` is true — show
the sysctl hint iff present. `headroom_thin` (v2.0.13) = working-set headroom
under `ram_fit.THIN_HEADROOM_GB`: the gguf provider then spawns with
llama-server's own micro-batch rather than its 2048 auto value, and a
decode-time Metal OOM at full context is possible; the panel says both. 404 unknown id; 422 `{field:"model_path",...}` when
the (overridden) path does not exist. Every number is measured (file sizes,
device properties, vm_stat); the never-set `estimated` flag was removed in v2.0.151.
`POST /{id}/load[?warm=true]` → `{status:"loaded",model_id,warmed?,warm_ms?|warm_error?}` (400 unknown id, 500 load failure; `warm=true` additionally runs a 1-token generation through the real generation path -- the canonical readiness call for spawn harnesses, 2026-07-20);
`POST /{id}/reload[?warm=true]` with an optional JSON body of load settings (added v1.62.0; body v2.0.136) → unload + load(+warm) as ONE
server-owned operation, exact `load` response shape (shared body, so the warm
contract cannot fork). Reloading an unloaded model is just a load. This is
what v3's "Reload now" sends -- the old browser-driven unload-then-load pair
could strand a model unloaded if the tab died between the calls.
The body (plan W1, v2.0.136; it replaced v1.79.61's `?ctx_size=N` query) is an
object of the provider's `load_setting` fields from `/v1/admin/model-options`
(gguf: `ctx_size`, `flash_attn`; MLX has none), e.g. `{"ctx_size": 65536,
"flash_attn": null}`. Each value is the one to load with, PERSISTED as the model's
config through the one writer a PATCH uses, so the load panel and the models-page
editor read the same value; `null` = the default = drop the stored key (context
from the model fitted to memory; flash attention ON since v2.0.207 — it was off in
v2.0.176–v2.0.206). `flash_attn` takes `on`, `off` or `auto` (llama-server's device
probe); `engine.settings.flash_attn.auto` always carries `"on"` even when a non-default
is stored so `load-panel.js` always renders `flash attn: default (on)`. A key that is not a load setting of the model's provider is a 400 naming the
ones it has; a value the field refuses (`ctx_size` under 512, `flash_attn:"sometimes"`)
is a 400 naming the field. Same values + resident + nothing stale = a plain load, no
restart. This is what chat's Load/Reload button sends for a gguf model; `/load`
stays the call for everything else;
`POST /{id}/unload` →
`{status:"unloaded"|"not_loaded"}`; **409** while the model is generating. `POST /scan` and `POST /import` were retired in v2.0.72 with
`heylookllm import`: every model lives in a watch folder (`/scan-config` above) and is
served with no entry, so there is nothing to scan for or import.

`GET /v1/admin/models`'s `capabilities` is DERIVED through the same helper `/v1/models`
uses (`capabilities.py`, extracted 2026-08-07). It previously reported the stored
`ModelConfig.capabilities` OVERRIDE, which is empty on every entry that never hand-wrote
one — so the Models page listed no capabilities at all while chat, one endpoint over,
gated its entire UI on them.

`POST /v1/models/{id}/load?warm=true` is what v3's Load button sends, so "Loaded" means ready
rather than merely resident; the page renders `warm_ms` as a note and surfaces
`warm_error` without calling the load a failure (the model is loaded either way).
(`GET /{id}/status` → `{loaded, memory_mb, memory_source, context_used, context_capacity,
requests_active, requests_queued}`: one model's slice of the same `get_metrics` call that
`/v1/system/metrics` makes (v2.0.146), on every engine, so the two cannot disagree; every
field but `loaded` is null when not loaded or not known. The perf page reads
`/v1/system/metrics`; `/status` is for a client that asks about one model.
`requests_waiting` (v2.0.140) is now `requests_queued`, the metrics name.) (Backend also exposes status/validate — `/discovered` retired v2.0.118; the sampler roster and
bulk-default-sampler routes were removed in v2.0.30; out of scope unless a
trimmed feature needs them.)

**Per-model config editing** (consumed since 2026-08-11, backend v1.52-1.53):
`GET /v1/admin/model-options` → `{providers:{[provider]:{fields:[{name,effect,
description,type,default,required,minimum?,maximum?,exclusiveMinimum?,exclusiveMaximum?,
enum?,arg?,ui?,shape?,reason?,load_setting?}]}}}` — every settable heylook.toml key per provider, derived
from the provider config classes (a new backend field appears in the UI with no frontend
change). `description` is the field's own help text and the only such text published
anywhere. The provider key is the engine a field reaches (the `engines` tag that
restated it was removed in v2.0.89); `max_queue_depth` is the one field whose description
says it governs the whole server, because the generation gate is process-global.
`description` is required on every field (the backend refuses to import otherwise), so a
UI may render it unconditionally.
NOT under `/v1/admin/models` (its `{model_id:path}` catch-all would eat the path).
`effect` says WHEN a change lands and drives the editor's layout:
`per_request`/`applies_live`/`descriptive` = immediate; `requires_reload` = saved to
heylook.toml, a loaded model keeps running as-is until reloaded (the editor offers
"Reload now" = `POST /{id}/reload?warm=true` after such a save, v1.62.0); `load_time_only` = rendered
disabled with the field's `reason`; `identity` fields are never listed. `arg` is the
llama-server flag spelling (shown as a hint, pinned to the emitted argv by a backend
test); `load_setting:true` (v2.0.136) marks a field the load panel offers and `/reload`'s
body takes; `ui:"advanced"` collapses the field into an Advanced group; `ui:"hidden"` means
NO editor renders it (declared on the field — gguf's host/port/server_binary/
startup_timeout_s, mlx's derived `vision` mirror — so the hide policy has one source
instead of a name-list copied into every consumer); `shape:"flag"` marks a bare
boolean flag. Array fields edit as one element per LINE, never comma-joined —
elements legitimately contain commas (`extra_args`: `--tensor-split "3,1"`).
`PATCH /v1/admin/models/{id}` body `{config:{key: value|null}}` →
`{model, reload_required_fields, warning?}`. Values are TYPED JSON (numbers as numbers);
**null means "unset — back to the default"** and removes the key from the model's own `model.heylook.toml` for a discovered model (v2.0.115; a file left empty is deleted), or from its heylook.toml entry (absent
IS how a default is spelled on disk; this is the same null-means-cascade philosophy as
guardrail #3). `reload_required_fields` is the server's provider-aware answer — the
frontend renders it rather than re-deriving reloadiness client-side. `warning` carries a
post-save config-reload failure. A value TOML can't store returns 400, not 500.
**422 for a `file_only` field** (v2.0.123; `rpc` and `pipeline_ratios` added v2.0.208): `server_binary`, `extra_args`, `chat_template_path`, `rpc` and `pipeline_ratios` (the set is `config.FILE_ONLY_FIELDS`, flagged `file_only:true` in
`/v1/admin/model-options`, which also marks them `ui:"hidden"`) are set in the model's
`model.heylook.toml` only; a PATCH naming one is refused whole and nothing is written.
CAUTION for harnesses: the PATCH rewrites heylook.toml through `tomli_w`, which drops
every comment in the file — E2E checks must intercept it, never let it land (the E2E
server isolates only the DB, not heylook.toml).
**409 on a read-only instance** (v2.0.112): a server started with
`HEYLOOK_READONLY_MODEL_CONFIG` set (dev_server.sh, the E2E harness) refuses every
model-config write -- config PATCH/POST/DELETE, `/scan-config`, the chat-template
PUT/DELETE -- with 409 and a `detail` naming why. It still serves the same config.
`DELETE /v1/admin/models/{id}` → `{status,model_id,warning?}`: removes a heylook.toml
entry; a model under a scan folder is served again from discovery. There is no enabled
flag (retired v2.0.119: presence in a scan folder is served), so no disabled-override 409.
Every mutating admin route runs in the server's threadpool, not on the event loop: each
one re-runs the `[scan]` discovery walk (twice, counting the reload), so an `async`
handler would freeze in-flight SSE streams for its duration. Expect these calls to take
as long as a scan takes; other requests keep flowing meanwhile.

**Chat template** (v2.0.22). `GET /v1/admin/models/{id}/chat-template` →
`{model_id, provider, template, origin, override_present, override_path,
writable, inert_reason, override_template, stale, prefix_stable, prefix_note, engine_gaps, sources, notes}`. It reads FILES (and, for gguf, the GGUF header),
never a running process, so it answers for models that are NOT resident — the prompt
format a model will load with is the thing worth seeing before loading it.
`origin` is the ladder rung that won, the same phrase the load log prints.
`override_template` is the override file's OWN body, whether or not it won:
`template` is what the model RENDERS with, and the two differ exactly when an
override exists but lost the ladder. **An editor must show `override_template`**,
or a rejected template is unreadable from the surface that wrote it.
`inert_reason` is set when an override exists but something outranks it (an explicit
`chat_template_path` / `chat_template_source`, or a guard refused it): an editor whose
writes go nowhere is worse than no editor, so this is a field, not a note.
`stale` is `true` when the LOADED model renders with something other than what is on
disk now (edited since load — reload to apply), and **`null` when the model is not
loaded, which is NOT the same as `false`** — render the two differently.
`prefix_stable` (v2.0.94, plan W3's lint) says whether each turn's prompt extends the
previous one's, as a prompt cache needs; `false` means every turn re-processes history
and `prefix_note` says where, `null` means it could not be told. It is a warning, never a
refusal, and the same answer rides `engine.template.prefix_stable`.
`engine_gaps` (v2.0.254, gguf only) lists the method calls in `template` that
llama-server's own template engine does not implement, as `.isalpha() at line 92`. Each is
a 500 on any request whose input reaches it, and only then, so it is a static scan
(`chat_template_files.llama_engine_gaps`) on every read. `[]` means none found, `null`
means not a gguf model or a template that does not parse. A warning, never a refusal;
the spawn logs the same warning for whichever rung won.
`sources` (v2.0.99, plan W3) lists every copy of the template present, in ladder order:
`{source, file, sha256, in_force, provenance, download_commit, prefix_stable, prefix_note,
thinking, template}`. `provenance` is `downloaded` (the bytes still hash to huggingface_hub's
download record) | `modified since download` | `no download record` | `heylook override`
| `explicit path` | `embedded`. v3 lists them in the template panel with "Start an
override from this", which puts that copy's body in the editor as an unsaved draft; Save
is the usual validated write. The panel also shows the in-force template's
`engine.thinking` in one line. Both engines' load logs carry the in-force body's
sha256 prefix.

`PUT .../chat-template` body `{template}` writes `chat_template.heylook.jinja` beside
the weights and touches NO config; `DELETE` removes it (**404** when there is none, so a
no-op cannot read as a success). Both answer with the same resolved view the GET does,
so a client never re-fetches to learn what its write resolved to. A template that does
not parse or renders nothing is **400 with the reason** and nothing reaches disk — on
gguf a raised jinja exception is a 500 from llama-server, so a bad template on disk
breaks every request to that model at its next load. Both engines bind the template at
LOAD, so a successful write still needs a reload; that is what `stale` says.
Harnesses: this writes a real file into the model directory, so an E2E check must point
the model at a temp dir or intercept the PUT.

**Prefix snapshots (MLX, v2.0.295).** `POST /v1/admin/models/{id}/prefix-snapshot` body
`{filename?: "prefix_snapshot.safetensors", pin?: true}` →
`{filename, tokens, layers, has_drafter, file_bytes, backend, pinned, model?, warning?}`.
Exports the most recently cached prefix entry from a currently LOADED MLX model
(`PrefixCacheStore` on `b1_runner` or `APCManager` exact cache on `BatchGenerator`) to a
`heylook_prefix_snapshot_v1` `.safetensors` file inside the model directory. Refuses
non-MLX models and unsafe/non-`.safetensors` filenames (**400**), unloaded models or an
empty prefix cache (**409**, never loads a model), and readonly instances (**409** via
`refuse_if_readonly`). When `pin: true` (default), writes `prefix_snapshot_path` to the
model's `model.heylook.toml` and returns the refreshed `AdminModelResponse` in `model` so
the `#/models` panel updates in place. Turning a snapshot off is a normal
`PATCH /v1/admin/models/{id}` with `{config: {prefix_snapshot_path: null}}`.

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
off and absent when `engine.thinking.budget.enforced` is false.
Off keeps the stored level. A verbatim template with no switch keeps a text box with
suggestions (`#set-reasoning_effort`). `changes_prefix` adds the note that changing it
mid-conversation re-processes the conversation.

**Image plan** (v2.0.101, plan W4; budget solver added v2.0.348) `POST /v1/models/{id}/image-plan` `{sizes:[[w,h],...], max_tokens?}`
(1-16 sizes; optional `max_tokens` 16..16384) → `{model_id, engine, images:[{size, tokens, target, recommended?, recommended_tokens?}], max_tokens?, source}`: what an image
of each size adds to the prompt, and the size the engine resizes it to where it says
(`target` is null on llama.cpp; on MLX includes Qwen grids, Gemma 4 `image_position_ids`, and 4-D pixel tensors). When `max_tokens` is provided, each row also computes a patch-aligned, aspect-preserving `recommended` size using `engine.vision` geometry and verifies `recommended_tokens` through the loaded engine (backing off once if wrapper delimiter tokens push it past `max_tokens`). Derived from the engine itself: the loaded MLX model's own
processor, or the running llama-server's own token counter (no vision encode). **409 for a
model that is not loaded** (planning never loads one), 400 for a model served without images.
The same image can cost very different amounts on the two engines (llama.cpp caps image
tokens where the MLX processor does not), which is why the answer is per model, not per
family. v3 chat calls it at staging, after a model switch and after each
residency refresh, for each staged image's size and its original's size: the
thumbnail shows the staged cost, "Fit" resizes the original to the
planned `target` (a model that reports none gets no Fit), and the composer's
patch-aligned token-budget picker (`~128t` / `~256t` / `~512t` / `Auto`, v2.0.348)
resizes staged images from their original in one pass to the active model's patch grid.

**Models list** `GET /v1/models` → `{data:[{id,provider?,capabilities?,modalities?,thinking_default?,sampler_defaults?,engine?}]}` (enabled models only; `engine` is the contract described under Admin models). `modalities` (v1.34.43) is the model's declared capability set (`["text","vision","audio","video"]`); `capabilities` stays gated to what the server actually serves (image input) -- description != served. On gguf `vision` and `audio` need the projector (`mmproj_path`; v2.0.147): llama.cpp runs no media without one, so a declared-but-unprojected modality advertises nothing. Since v1.79.43 the MLX `vision` capability is DERIVED FROM THE LOADER ROUTER (`loader_routing.resolve_serves_vision`), the same answer `MLXProvider`'s image guard reads, so the advertised capability and the 400 cannot disagree. Before that it read the checkpoint's DECLARATION, and a hand-made text-only variant whose directory still carried vision blocks advertised `vision` and was then refused -- a client gating on `capabilities` exactly as this spec instructs got the refusal anyway. (The `loader` field that could force a dual-capable VLM to text was retired in v2.0.88.) NB `modalities` is UNCHANGED by this: the checkpoint still declares what it declares, which is why chat's history-media drop disclosure reads capabilities and not modalities. `thinking` (v1.34.60) is auto-detected from whether the model's chat template references `enable_thinking` (Qwen3 `<think>` blocks, gemma-4 thought channels) -- no `heylook.toml` flag needed; this is what shows/hides the drawer checkbox and composer icon.
**Metrics** `GET /v1/system/metrics?force_refresh?` → `{system:{ram_used_gb,ram_available_gb,ram_total_gb,
cpu_percent}, models:{[id]:{memory_mb,memory_source,context_used,context_capacity,context_percent,
requests_active,requests_queued}}}` (30s server cache). Every loaded model on both engines
(gguf since v2.0.146). Null means unknown, never zero: `context_used` is the last request's
prompt plus reply and null before the first; `memory_mb` means what `memory_source` says,
which differs by engine (gguf: its own llama-server process's resident memory, mapped weights included; MLX: the
whole server process's active Metal memory, every resident MLX model together).
`requests_queued` is the process-wide generation gate's queue.
**Perf profile** `GET /v1/performance/profile/{1h|6h|24h|7d}` → `{timing_breakdown:[{operation,avg_time_ms,
count,percentage}], trends:[{hour,response_time_ms,tokens_per_second,requests,errors,cache_share,
draft_acceptance,draft_share}], cache:[{model,requests,prompt_tokens,cached_tokens,cache_share,
outcomes:{<outcome>:n},causes:{<cause>:n}}], resource_timeline, bottlenecks}`. The three trend ratios
(v2.0.82) are token-weighted and null when no request in the hour reported them;
`draft_acceptance` = accepted/drafted (gguf only), `draft_share` = accepted/emitted (both). `cache`
counts only requests whose engine sent a cache report (in-memory ring buffer, lost on restart; 503/empty if analytics extra not installed).
**Clear** `POST /v1/data/clear` (admin) → `{conversations_deleted}` (presets and registered voices survive).
**Storage inventory & prune** (admin, `src/heylook_llm/storage_api.py`): `GET /v1/admin/storage` → `{database, voices, prefix_snapshots, research_artifacts, logs, total_managed_bytes}` with zero absolute paths, attributing voices by `owner_app` and classifying prefix snapshots (`fresh | stale_prompt | orphan_preset | orphan_model | invalid`); `POST /v1/admin/storage/prune` body `{dry_run?: true, prune_stale_snapshots?: true, prune_orphan_voice_files?: true, checkpoint_wal?: true, orphan_min_age_seconds?: 60}` (dry-run by default) removes stale/orphan snapshots and aged unreferenced `data/voices/` files (serialized with voice writes via `voice_io_lock`) and runs `PRAGMA wal_checkpoint(TRUNCATE)` outside any transaction (consumed on demand by the Storage section on `#/perf`, with dry-run preview and armed-confirm pruning).
**Operational config & observability logs** (admin, `src/heylook_llm/config_api.py`):
`GET /v1/admin/config` → `{effective, stored, access:{enabled,source,source_detail,admin_token_enabled,error?}, memory_only?, error?}` (`access` reports gate state and key source, never the key),
`PUT /v1/admin/config` body `{observability_level?, observability_retention_days?, mlx_cache_limit_gb?}` → snapshot,
`DELETE /v1/admin/config/{key}` → snapshot, and (v2.0.216) `GET /v1/admin/config/logs?stream={events|metrics}&limit={1..500}` →
`{stream, level, records:[...]}` returning the most recent JSONL telemetry records from `observability_log_dir()` newest first (consumed by the Observability section on `#/perf`).
**Capabilities** `GET /v1/capabilities`. Carried a `samplers` block — the bundled
named-sampler registry, for scripted clients — until v2.0.30 removed that system;
`/v1/presets` (saved user prompt+sampler bundles) is the surviving named-bundle
system and is what v3's preset bar uses. `server_version` reports the real package version; `endpoints.messages.supports_system_media`, `endpoints.messages.supports_video`, and `endpoints.cache_warm` advertise native system-media, video, and cache-warming routes (`v2.0.347`/`v2.0.349`).
**J-space** — REMOVED v1.79.75. The `/v1/jspace/*` routes and the page are gone;
the design docs are in `docs/archive/`.

**Model switching (added 2026-08-11, v1.57.0 -- the §15 arc of the load-options
design doc, `internal/research/expert_offload_design_frontend.md`):** the select's
option labels carry residency (`●` resident / `○` idle, from `/v1/admin/models`;
plain ids until the first successful fetch -- the UI never guesses residency;
refreshed at mount, after Load, after the first delta of a cold send, and
after each completed generation, never polled). Switching runs a PRE-switch
check for LOSS only: incompatible history media ("N images... will be
dropped") and -- only alongside a real warning -- a thinking-toggle-will-hide
note. Warnings render inline in the chat status area (never a modal) with
Cancel / Switch anyway; the switch does NOT commit (model_id write, cap
re-gating, drawer rebuild) until confirmed, Cancel reverts the select, and a
Send with the unconfirmed target selected commits it (sending is the
strongest confirmation). A compatible switch commits silently.

**Load cost is disclosed, never gated (owner call 2026-08-11, v1.62.3 --
supersedes the G3 residency confirm).** Choosing a model IS choosing to pay
for it, so there is no decision to put behind a button, and the old confirm
fired hardest on the emptiest state (nothing resident, no conversation) where
it also claimed an eviction that could not happen. Three non-blocking
disclosures replace it: the `○` in the option label, the "Load" button beside
the select (unloaded models only; same `load?warm=true` warm contract, phases
spoken by the status line), a status line on switching to an unloaded target
("... is not loaded — your first message loads it"), and a live status for
the whole pre-first-token wait on Send -- `Loading <id>…` when the target is
cold, `Waiting for the first token…` otherwise -- cleared by the first
content OR thinking delta, and by stream teardown so a zero-token completion
or a Stop mid-load cannot strand it. **History media is caps-gated at
the wire** (`toWireContent(msg, caps)`): blocks the current model cannot take
are dropped from requests -- never from the store; switch back and they ride
again -- with a per-message "N images not sent to this model" disclosure in
the transcript. DELIBERATE ASYMMETRY: staged attachments still BLOCK the send
(just chosen, trivially un-choosable), history DROPS with disclosure (work
already done; forcing its deletion punishes the wrong thing) -- commented at
both sites, do not unify. Mid-stream switch stops the stream BEFORE model_id
changes hands (an abort, not attribution -- G5 waits for messages.model_id).

**Composer image + thinking controls (added post-spec, v1.34.20 + v1.34.60-.61 --
documented here for the current build):** attach and thinking-toggle are icon
buttons (`.btn--icon`, see DESIGN.md §7) beside the textarea, not text buttons.
Attach opens a file picker (`multiple`, iPhone camera roll included) or accepts
paste; images render as a thumbnail strip capped at **8 attachments**, with an
aria-live announcement when the cap is hit and a "Remove image N" label per
thumbnail. The thinking toggle is visible only when the selected model reports
the `thinking` capability (see §4 Models list -- auto-detected from the chat
template, no `heylook.toml` flag required) and mirrors the drawer checkbox's
true/unset semantics 1:1 via `onSettingsChange`.

**Settings entry points + presets (added post-spec -- 2026-07-11 shared-drawer
extraction, presets client-side bundle v1.34.22, explicit Apply + drift v1.39.2,
shared `preset-bar.js` v1.39.3 -- documented here for the current build):**
sampler + system-prompt controls live in the app-shell shared settings drawer
(`settings-drawer.js`), not an inline per-page panel; chat additionally exposes
an in-context opener (`.chat__settings-btn` in the top bar, via
`drawer.openSettings(btn)`) onto the same singleton drawer. The system-prompt
textarea commits state per keystroke with a 400ms debounced PUT (flushed
immediately on blur) -- not save-on-blur only, which lost text when the drawer
closed under focus. The preset `<select>` is inert (records the selection and
follows the document's applied_preset_id and aims Update, never writes the document); Apply is an explicit
button, armed-confirmed ("Replace prompt?") only when it would replace a
differing non-empty prompt; a live drift line (`role="status"`) reports whether
the selected preset matches the current prompt + sampler state.

**The prompt is an OVERRIDE BOX (owner rule 2026-08-11, v1.62.3).** A preset
OWNS a system prompt and carries it onto whatever it is applied to, but a
preset whose `system_prompt` is empty/null makes NO claim about the prompt:
applying it leaves the conversation's prompt (or the model's own default)
exactly as it was, rather than blanking it. Empty means "does not speak for
the prompt", never "set it to empty". Everything downstream follows from that
one rule -- only a carrying preset can arm "Replace prompt?", and `matchesState`
ignores the prompt for a promptless preset, so drift is decided by the sampler
half alone. It also defuses a data-loss chain: a preset saved while the box was
blank is inert instead of destructive.

**The system-prompt chip** (`.chat__sysprompt-chip`, beside the applied-preset
chip) states what is in force, in four states: "No system prompt" (quiet,
dashed -- always rendered, never hidden, because an absent chip is
indistinguishable from a broken one and that ambiguity is what let a
disappearing prompt go unnoticed), "System prompt: custom", "System prompt:
&lt;preset&gt;", and "&lt;preset&gt; (modified)" once it diverges from the preset it came
from. The full text (capped at 300 chars) rides the tooltip + accessible name,
and clicking any state opens the drawer with the textarea focused and scrolled
into view. It is fed by the preset bar's `promptState()` -- deliberately
separate from `indicatorInfo()`, which answers the whole-document question:
a chip claiming to track the prompt must not flip on a temperature nudge.

**A prompt typed before any conversation exists is parked in localStorage**
(`heylook.chat.draft-prompt`, migrated from `heylook.v3.chat.draft-prompt` in `storage.js`) until a conversation adopts it, and both
create paths clear it. An
applied-preset chip (`.preset-chip`) sits in the conversation bar naming the active preset or composed stack — `"(modified)"` once a single non-recipe preset
drifts — and opens the drawer's `Prompt` tab on click. Provenance persists server-side on `conversations.applied_preset_ids` (mirrored to `applied_preset_id`) on explicit Apply/Layer/Save actions only; coincidental matches are never stamped.

### notebook (v2: 341 lines) — plain-text, no pretext, no markdown render
Multi-doc: sidebar list (new/select/delete-confirm) + editor (title input, model select, collapsible system-
prompt textarea, large auto-grow content textarea, Generate/Stop). Debounced auto-save 500ms (reads fields
live from DOM in v2 → v3 should hold them in state and drop the querySelectors). Generate: split content at
cursor, messages = optional system + user(text-before-cursor or "Continue writing."), stream tokens inserted
**at cursor** preserving text after + caret, auto-resize. flushSave on select/teardown (don't lose edits).
Content is `textarea.value` only — never innerHTML (XSS-safe by construction). The system-prompt textarea and
the preset bar above it (same shared `preset-bar.js` grammar as chat, added v1.39.3) live in the shared
settings drawer as registered sections, not inline in the editor form.

### models (v2: 250 lines) — admin
List model cards (Loaded/Idle badge, provider/capability/disabled tags, description). Per-model Load/Unload
(per-model busy flag — keep per-row granularity; **fix**: make import per-row too, v2 has a global import
flag asymmetry). Scan (`scan_hf_cache:true`) → results panel (filter `already_configured`, Import each →
removes from panel + reloads list). "Clear all conversations & notebooks" with `confirm()`. **Fix v2's
inconsistent error UX**: pick ONE surfacing strategy (v2 shows errors only on initial list load, silently
console-logs scan/load/import/clear failures). **Fix**: add the missing `if (!ctx) return` post-await guards
(free via `createPage`). Custom scan `paths` UI is a v2 gap — leave out of scope unless requested.

Added 2026-08-11: per-row **Configure** expands an inline config-editor card
(`js/model-config.js`, schema-driven off `GET /v1/admin/model-options` — see §4). Grouped
by effect class (immediate / requires-reload / advanced / fixed-with-reason); tri-state
selects for booleans and enums (`default (X)` = unset), empty input = unset, so the
null-means-default contract is honest in every control; Save PATCHes only dirty fields;
after a reload-required save on a loaded model the panel offers Reload now (unload +
warm load, same per-row busy flag), and the ROW shows a
"config changed — reload to apply" marker driven by the response's
`stale_reload_fields` — server truth, so it survives remounts/other tabs and clears
itself on the refetch after a reload or unload (the marker is what prevents "I set it
and nothing happened"). A save REBUILDS the panel (that is how the marker/chip
repaint); the outcome text survives the rebuild as a one-shot note, written into the
`role="status"` live region only after mount so it actually announces. Unsaved edits
live in a per-model draft map keyed off page state so re-renders don't lose them.
Errors go to the page's single status area.

### batch — DROPPED from v3 scope
Not included (user decision). The backend endpoint (`/v1/batch/chat/completions`) was removed in
v1.79.66 with the OpenAI route, and the batch internals behind it in v2.0.57; if batch is wanted
later it needs a server-side design first.

### perf (v2: 212 lines) — dashboard, SIMPLIFIED, no constant polling
Single-user tool — keep it very simple. Fetch `GET /v1/system/metrics` **on mount + a manual "Refresh"
button only; NO automatic interval** (the backend caches metrics 30s, so live polling bought nothing).
Show RAM/CPU stat cards + per-loaded-model cards (memory MB, context used/capacity, requests_active).
Time-range selector (1h/6h/24h/7d) fetches `GET /v1/performance/profile/{range}` on demand:
timing_breakdown table, a per-model Cache table, and last-8 trends (ratio columns only where
reported). Graceful empty state if analytics extra absent (profile null/503).
Build stable containers once and update values in place — no full-rebuild-per-refresh. This is the smallest
honest version of the page; do not add auto-refresh, websockets, or live charts.

### explore / token explorer (v2: 378 lines) — power-user

> REMOVED 2026-09-06 (v1.79.74). The page and the whole logprobs path are
> gone -- it worked on MLX and was silently useless on gguf, which emits no
> logprobs. The build spec below is kept as the record of what was built,
> not as a description of the app.
Model select, prompt, stream with `logprobs:true, top_logprobs:5`. Render each content token as an inline
chip colored by `exp(logprob)` (probability→HSL red→green via `probabilityToColor`); whitespace shown as
visible glyphs (·, ↵, →). Click a chip → detail panel: `logprob | prob%`, position, ranked bar chart of
top-5 alternatives. Keyboard nav (←/→ move selection, Esc clears). Thinking tokens in a separate section
(no color). **Simplify**: replace v2's dual incremental-vs-full render with a single RAF-throttled full
re-render; scope the keydown listener to the page container (v2 attaches to `document`). This is the only
page exposing logprobs — see trim question §6.

---

## 6. Feature scope (DECIDED)

v3 ships **5 pages**: chat, models, notebook, perf (simplified), token explorer. **Batch is dropped.**
(Historical build-time decision, kept as the record. A 6th page — j-space — was added post-build,
~v1.34.31; the live page list is in `docs/frontend_v3.md`.)

| Page | v2 lines | Verdict | Notes |
|------|---------|---------|-------|
| chat | 815 | **Keep — core** | The product. Legacy render path only. |
| models | 250 | **Keep — core** | Load/unload/scan/import + clear-data. |
| notebook | 341 | **Keep** | Plain-text, no pretext. |
| perf | 212 | **Keep — simplified** | On-demand only, no polling. See §5. |
| explore | 378 | **Keep** | Only logprobs surface; simplify render per §5. |
| batch | 219 | **DROP** | Page not built. Endpoint removed v1.79.66, server internals v2.0.57. |

---

## 7. Design quality — impeccable workflow (REQUIRED)

Design goes through the **impeccable plugin** (`/impeccable`), not ad-hoc taste. Its project context
already exists: **`PRODUCT.md` at the repo root** (register: product; personality: warm minimal; users:
single owner, desktop + iPhone Safari co-primary; pragmatic a11y floor; anti-references incl. desktop-only
layouts and SaaS-dashboard grammar). Every impeccable command reads it before working — keep it current.

How the build uses it:
- **Session setup**: invoking `/impeccable` runs its context script and loads the *product* register
  reference plus its general rules (contrast floors, typography caps, motion rules, absolute bans like
  side-stripe borders / gradient text / identical card grids / eyebrow-kickers). Those bans are hard
  constraints on all v3 UI.
- **Palette**: v3 is a fresh visual start — run the bundled `palette.mjs` for a brand seed color and
  compose bg/surface/ink/accent/muted around it in **OKLCH**. Do not inherit v2's palette by default,
  and mind impeccable's warning against the cream/sand near-white default.
- **Per-surface builds**: use `/impeccable craft <page>` (shape interview → build end-to-end) for each
  page's UI, starting with chat. `craft` owns the design flow; the functional contract stays this spec.
- **DESIGN.md**: seed via `/impeccable document` once the scaffold + first page exist, so later pages and
  variants stay on-system.
- **Gates before calling a page done**: `/impeccable audit <page>` (a11y/perf/responsive — must pass on an
  iPhone-Safari-sized viewport, not just desktop) and `/impeccable polish <page>` pre-ship. The bundled
  `detect.mjs` slop-detector can run over changed files as a cheap check between gates.
- **Iteration**: `/impeccable live` is available for in-browser variant picking once the dev server
  (the FastAPI backend serving the frontend) is running.

Still applies regardless of impeccable: single `css/app.css`, no build step; replace blocking native
`confirm()`/`alert()` (v2 uses them in models/chat/notebook) with in-app confirm affordances where cheap —
but keep a confirm step for destructive actions per repo rule. Use the `dataviz` skill for the perf stat
tiles and the explore logprob color scale specifically (chart/viz color method), inside impeccable's system.

---

## 8. Build sequence (for the build session)

1. Design system first: invoke `/impeccable` (loads `PRODUCT.md` + product register), run `palette.mjs`
   for the OKLCH brand seed, and write a fresh `css/app.css` token layer + app shell around it. Do NOT
   port v2's CSS wholesale — v2's stylesheet is a reference for what exists, not the starting point.
2. Scaffold: `index.html` shell (base href `/v3/`, `#sidebar`/`#main`/`#bottom-nav`), vendored `marked` +
   `purify`, the `/v3` mount in `api.py` (duplicate the `/v2` block).
3. Shared layer: `createPage`, router, `api.js` (table-generated), `streaming.js` (with keepalive-comment +
   reader.cancel + abort-as-complete), `settings.js` + data-driven panel, `utils.js`, `markdown.js`.
4. chat page via `/impeccable craft chat` (legacy render path only) — highest risk, do first; verify
   streaming, edit/regenerate, position truncation, stop/abort, thinking blocks. Then seed `DESIGN.md`
   (`/impeccable document`) so remaining pages stay on-system.
5. models, notebook, perf (simplified, no polling), token explorer — each through `craft`, gated by
   `audit` (incl. iPhone-Safari viewport) + `polish` per §7. (No batch page — §6.)
6. Verify against a running backend (`/run` or the `verify` skill): drive each flow, watch the network tab
   for the exact payloads in §4, confirm 503 backpressure + abort behave.

## 9. Backend co-evolution (v3 is a native frontend, not a generic client)

v3 is TIGHTLY coupled to the heylookitsanllm core engine, on purpose. It is the server's own frontend,
not an OpenAI-compatible client that happens to point here: it should freely use heylook-specific
surfaces (usage-chunk `timing` telemetry, admin routers, `/v1/capabilities`, conversation/notebook
stores) and — the important part — **when a backend change would make the frontend meaningfully simpler
or better, change the backend** rather than absorbing complexity client-side. The §4 contract is the
current state, not a frozen boundary.

When the build hits a "backend should support X" moment, use the delegation ladder (rule:
`.claude/rules/model-delegation.md`; pre-shaped agents in `.claude/agents/`):

1. **Explore (cheap, read-only)** — before deciding anything, fan out an `Explore` agent to map the
   blast radius: which routers/schema/config the change touches, existing patterns to follow, affected
   tests. Mirror the repo's removing-a-feature checklist in reverse: `api.py` (tags + include_router),
   `config.py`, `schema/`, tests, docs.
2. **Decide (main loop, strongest model)** — API shape, response-model, and compatibility calls stay
   up-tier. The backend serves v2 (React) and v3 during the transition, so changes must
   be additive/back-compatible until v2 retires.
3. **Implement (task-coder)** — hand the change as a complete spec: exact endpoint, request/response
   models, files to touch, tests to write (TDD per repo convention). Mechanical sweeps (renames,
   regenerations) go to `fast-executor`.
4. **Verify (main loop)** — `uv run pytest tests/unit/ tests/contract/` (green is the invariant; any
   failure is a regression). Update §4 of THIS spec when the contract changes, so the spec stays the
   single source of truth for the frontend contract.

Known v2-era gaps already worth this treatment if the build wants them: custom scan `paths` UI
(backend supports it, v2 never exposed it); a slimmer conversation-list payload is NOT needed (already
slim); anything where §5 says "fix" about error surfacing is frontend-only — don't touch the backend
for those.

## 10. Delegation note (how this spec was built cheaply)

Extraction was fanned out to parallel sonnet-tier subagents (one per page + core + backend + pretext), each
returning a fixed-schema distillation so the Opus main loop ingested ~1.5k lines of specs instead of ~10k
lines of source. Synthesis + the architecture decisions (drop pretext, no framework, trim) stayed in the
main loop; every load-bearing claim was spot-verified against source before landing here. The base
model-delegation rule lives at `.claude/rules/model-delegation.md`, with pre-shaped `fast-executor` and
`task-coder` agents in `.claude/agents/`, so future sessions auto-route mechanical work down-tier. The
build itself (§8) is well-specified enough to hand to a `task-coder` per page — and backend changes follow
the §9 ladder — with main-loop verification of everything that comes back.
