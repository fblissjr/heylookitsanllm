# Sharp edges: frontend

Part of [sharp_edges/](./README.md). Rules: [frontend.md](../../rules/frontend.md).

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
makes is whole-value from that mirror (prompt keystroke PUT, preset Save
snapshot; params send changed keys only), so a stale mirror re-plays old state.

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

### Unsaved work and dropped connections (v2.0.578)

- **A failed load must not be saved over.** A conversation that failed to load
  left the panel on defaults, and the next slider change PUT the whole bag over
  the stored one. The Models watch-folder box did the same to its list.
- **A dead socket can look like a live reply.** After iOS suspends the page the
  request may neither deliver nor fail. The server pings for the whole stream,
  so silence is the evidence, and the grace must stay above
  `KEEPALIVE_INTERVAL_S` or a healthy stream is dropped.
- **`keepAlive` pages stay in the DOM.** `document.querySelector` for a shared
  widget can match the hidden Presets page: scope it, in tests as well.
