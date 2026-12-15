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

## 4. Backend API contract (moved)

The authoritative backend API contract has been split into standalone [docs/api_contract.md](./api_contract.md).
The sections below remain as the historical v3 build record.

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
reported). Graceful empty state when no requests have been recorded yet.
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
(Historical build-time decision, kept as the record. The live v4 applet platform is described in `frontend/DESIGN.md` and `docs/wiki/frontend_core.md`.)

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
