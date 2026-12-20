# Core Frontend Architecture

The user interface of `heylookitsanllm` is located in [`frontend/`](../../frontend). It is served at `/` by the FastAPI backend ([`frontend_static.py`](../../src/heylook_llm/frontend_static.py)).

The frontend is built on a **zero-build, vanilla JavaScript architecture** with no bundlers, transpilers, or virtual DOMs.

---

## 1. Architectural Philosophy: Zero-Build & Strict Routing

### 1.1. No Build Step & Vendored Dependencies
- The app runs directly in any modern browser without Vite, Webpack, or npm dependencies.
- The app's external libraries are strictly limited to two: **`marked`** (markdown parsing) and **`DOMPurify`** (HTML sanitization), committed in [`frontend/js/vendor/`](../../frontend/js/vendor). A third package, **Swagger UI** (`swagger-ui-dist`: its script and its stylesheet), is vendored beside them for the `/docs` page only ([`frontend/docs.html`](../../frontend/docs.html) + [`js/swagger-init.js`](../../frontend/js/swagger-init.js)); the app never loads it. No page loads a script from another origin, so one Content-Security-Policy covers every route.
- **Version pinning & SHA-256 integrity checking.** `js/vendor/vendor.json` holds one entry per vendored file: `version`, `source`, `dest`, a full-file `sha256` digest, `banner_re` where the file carries a version banner, and `npm` where the entry's key is not the package name (two files from one package). The pre-commit hook runs [`scripts/vendor_frontend.py --verify --staged`](../../scripts/vendor_frontend.py) offline, checking the full-file SHA-256 digest, and the version banner where an entry names one, against the staged blobs. `--update` verifies npm tarball SRI `sha512` before extracting, updates the manifest, and syncs the `?v=<version>` query pins in the files listed in the script's `VENDOR_URL_TARGETS` (`frontend_static.py` serves version-matched `/js/vendor/*?v=<version>` bundles with `Cache-Control: public, max-age=31536000, immutable` while keeping `no-cache` on unversioned/app modules). `--check` queries npm freshness plus OSV security advisories (GHSA/CVE/npm).
- `--check` additionally reports what npm has published, which is the only thing that will tell you these libraries have moved: they have no lockfile entry. `marked` was a major version behind before its last bump; DOMPurify was a minor.

### 1.2. Hash Routing & The No-Catch-All Rule
Navigation occurs exclusively via the URL hash. Every link the app builds is of the form `#/chat`, `#/loom`, `#/audio`, `#/anatomy`, `#/embeddings`, `#/presets`, `#/models`, `#/perf` (supporting hash query parameters like `#/anatomy?run=...&token=...`; `/loom` and `/loom.html` redirect `307` to `/#/loom`):
- **Why No SPA Fallback?**: The backend intentionally does *not* provide a fallback route (e.g. `/{rest:path}` serving `index.html`). A catch-all destroys 404 for mistyped API routes -- a GET-only SPA fallback answers a typo'd path with 200 and a web page, and a **POST** to that same catch-all answers 405 rather than 404. The repo's contract test pins both halves.
- **The Starlette 405 Trap**: When Starlette encounters a path catch-all matching everything, `redirect_slashes` logic fails, turning trailing slash mismatches (e.g. `POST /v1/messages/`) into **405 Method Not Allowed** instead of 307 redirects.
- **Explicit Static Mounts & Manifest Discovery**: [`frontend_static.py`](../../src/heylook_llm/frontend_static.py) scans `frontend/applets/*/manifest.json` (`discover_applets()`, served at `GET /v1/ui/applets`) and registers only the tree's real shape -- `/`, `/index.html`, `/loom` & `/loom.html` (`307 -> /#/loom`), `/icon.svg` (also at `/favicon.ico`), `/manifest.json`, `/apple-touch-icon.png`, `/core/{rest:path}`, `/applets/{rest:path}`, `/js/{rest:path}`, `/css/{rest:path}` -- each `GET`/`HEAD` only. Optional applet backend routers mount under `/api/applets/<id>/*` (starting with [`applets/anatomy_api.py`](../../src/heylook_llm/applets/anatomy_api.py) + [`applets/anatomy_capture.py`](../../src/heylook_llm/applets/anatomy_capture.py) at `/api/applets/anatomy/*`, serving 0% GPU inspection plus opt-in resident-only MLX live capture, automatically gated by `AccessGateMiddleware`, host check, and CSRF). Unknown paths 404 on every method, `/v3` and `/v2` get their gone-answer for free, and `frontend/DESIGN.md` and `frontend/PRIMITIVES.md` are not served at the web root. **A new top-level asset needs a route added there; adding a new applet needs only a folder under `frontend/applets/<id>/`.**
- **Two consequences of the handlers being sync** (and therefore running on the threadpool): gzip compression runs per request off the event loop, so there is no response cache to share between threads (a revalidated asset is a 304 and compresses nothing), and `Path.resolve()` raises `ValueError` on a NUL byte *before* `is_file()` can swallow it, so `_serve` catches it. `GET /%00` was a 500 until it did.

### 1.3. Unified v4 Mobile-First Applet Shell & Layered CSS
One unified chrome serves both iPhone Safari (WebKit 27.2+) and desktop Chrome (macOS 27.x), with no separate desktop sidebar rail:
- **Shell chrome ([`core/shell.js`](../../frontend/core/shell.js), [`core/applet.js`](../../frontend/core/applet.js), [`core/switcher.js`](../../frontend/core/switcher.js), [`core/drawer.js`](../../frontend/core/drawer.js), [`core/server.js`](../../frontend/core/server.js), [`core/ui/{settings-panel,dialog,model-picker,document-settings,knob-help}.js`](../../frontend/core/ui/settings-panel.js)):** A single 48px top bar (`#shell-bar`: `heylook / <Applet> ▾` switcher pill, quiet desktop quick-nav strip at `>= 900px` derived from `/v1/ui/applets`, contextual `#shell-header-slot`, and `⚙ Settings` trigger) sits above `<main id="main">` (`container: applet / inline-size`; `view-transition-name: applet-stage` is applied transiently only during cached `keepAlive` transitions so `#main` never holds a permanent stacking context). `core/shell.js` owns the single viewport/input oracle (`isCompact`, `isPhoneLandscape`, `isTouch`, `isFinePointer`, `prefersReducedMotion`, `onLayoutChange`), and `core/applet.js` adds lifecycle-scoped `ctx.listen` and `ctx.onKey`. Opening the switcher (tap or `Cmd/Ctrl-K`) raises a swipe-native scroll-snap `<dialog>` grouped by *Create* / *Inspect* / *System*, displaying live resident-model status and capability availability from `core/server.js` (an `EventTarget` store deduplicating `/v1/models`, `/v1/admin/models`, and `/v1/presets` with zero polling). The Settings drawer is a native top-layer `<dialog class="drawer">` keyed per `appletId` (with `onOpen`/`onClose` contribution lifecycle hooks) and renders controlled, bag-bound `createSettingsPanel({ bag, ... })` controls (via `createDocumentSettings` + `drawerModelProps`) so `Chat`, `Loom`, and future workbenches never share global sampler state. Shared dialog semantics live in `core/ui/dialog.js` (`createSheetDialog` `closedby="closerequest"` vs `openModalDialog` `closedby="any"` + `wireDialogLightDismiss`), and reactive model `<select>` widgets live in `core/ui/model-picker.js`.
- **Cascade layers & `@scope` isolation:** [`tokens.css`](../../frontend/css/tokens.css) declares `@layer reset, tokens, primitives, shell, applet, overrides;` and holds all OKLCH `light-dark()` color pairs (including `--viz-1..5`). [`primitives.css`](../../frontend/css/primitives.css) owns base controls and touch/zoom overrides, [`shell.css`](../../frontend/css/shell.css) owns the unified shell and native dialogs, [`app.css`](../../frontend/css/app.css) places shared cross-applet widget styles in `@layer primitives` and body-mounted dialogs plus `@scope (.auth-page)` `/login` styles in `@layer shell` (preserving the single Access Gate exempt stylesheet in `auth.py`), and applet stylesheets (`frontend/applets/<id>/<id>.css`) load lazily on mount inside `@layer applet { @scope (.applet[data-applet="<id>"]) { ... } }`. `tests/unit/test_css_token_contrast.py` enforces zero color literals outside `tokens.css` `:root` across all core and applet CSS, and `tests/unit/test_frontend_js_invariants.py` enforces lifecycle, oracle, sampler-key, and manifest invariants with zero allowlist entries.

---

## 2. Applet Hierarchy & Lifecycles

Applets live under `frontend/applets/<id>/` with a `manifest.json`, `index.js` built on [`createApplet`](../../frontend/core/applet.js) (`keepAlive` `onSuspend`/`onActivate`, `ctx.shell`, `ctx.bus`, `ctx.server`), and a scoped `<id>.css` stylesheet:

| Applet | Entry / Controller | Primary Role & API Grammar |
| :--- | :--- | :--- |
| **Chat** (`#/chat`, `keepAlive`) | [`applets/chat/{index,model-bar,thread,attachments,voice,stream}.js`](../../frontend/applets/chat/index.js) + [`chat.css`](../../frontend/applets/chat/chat.css) | Modular `keepAlive` applet (`@scope` + `@container applet`) owning its own isolated `SettingsBag` (via `createDocumentSettings`) and reactive `ctx.server` residency (`createModelPicker` in `model-bar.js`). Full multi-turn conversation UI, system prompt editor, preset bar, multimodal attachments, thinking toggle (plus mid-stream **End thinking**), capability-gated **Chat Voice Mode** (composer STT dictation mic, per-reply streaming PCM16 `Speak`/`Stop`, Settings drawer Voice controls), **Branch in Loom** handoff on assistant turns, **Open Anatomy Explorer** shortcut in the MLX engine panel, and incoming `ctx.bus` draft handoffs (`Embeddings -> Chat`, `Anatomy -> Chat`). On reactivation (`activate()`), resyncs the conversation list and residency without dropping active streams or composer drafts. Reports activity via `ctx.shell.setBusy` and drives `POST /v1/conversations/{id}/generate`. |
| **Loom** (`#/loom`, `keepAlive`) | [`applets/loom/{index,tree-pane,weaves-io,controls,canvas,weave,substrates,runner}.js`](../../frontend/applets/loom/index.js) | Canvas-layout `keepAlive` applet ([`loom.css`](../../frontend/applets/loom/loom.css), `@scope` + `@container applet`) owning its own isolated `SettingsBag` (via `createDocumentSettings`, zero sampler crosstalk with Chat) and accepting non-destructive `ctx.bus` handoffs (`Chat -> Loom`, `Anatomy -> Loom`). Non-assistant branching continuation and multimodal weaving over stateless `POST /v1/messages` (with automatic shared-prefix batching via `POST /v1/messages/branches` through `canBatchArms` / `runForks` when the active model advertises `shared_prefix_batch`) with resizable 50/50 spatial split, Visual & Reticle Stage, **Tree** / **Canvas** (2-finger pinch-to-zoom) / **Compare** explorer (`tree-pane.js`), `Weave` / `Voices` / `Slot` modes, popover **Arm Recipe** profiles (`controls.js`), and `Write` / `Explore` phone switch. Weaves start ephemeral in memory (zero autosave), survive switching applets, support opt-in SQLite persistence (`data/loom.db` via `/api/applets/loom/weaves/*`) and `.loom.json` import/export (`weaves-io.js`); `/loom` redirects `307` to `/#/loom`. |
| **Audio** (`#/audio`, `keepAlive`) | [`applets/audio/index.js`](../../frontend/applets/audio/index.js) + [`audio.css`](../../frontend/applets/audio/audio.css) | `keepAlive` Audio Playground backed by [`audio-client.js`](../../frontend/js/audio-client.js) and `/v1/audio/*`: **Text-to-Speech** (model picker with `clone`/`instruct`/`prosody` badges, non-evicting Warm, split `builtin_voices`/`registered_voices` optgroups, `instruct` + dynamic `prosody_axes` and `prosody_end` trajectory sliders omitting text `instruct` automatically when prosody steers, streaming PCM16 playback with `X-Audio-Voice-Cache` readout and `DELETE /v1/requests/{id}` stop, WAV render/download, and Named Voices upload/mic-record/delete with built-in name guard) and **Speech-to-Text** (ANE-preferring model picker, 16 kHz mono WAV mic recorder or WAV upload, cancellation, and copyable transcript). |
| **Anatomy** (`#/anatomy`) | [`applets/anatomy/{index,charts,microscope,capture-dialog}.js`](../../frontend/applets/anatomy/index.js) + [`anatomy.css`](../../frontend/applets/anatomy/anatomy.css) | Mechanistic interpretability applet (0% GPU load on reads + opt-in resident-only live capture) backed by [`applets/anatomy_api.py`](../../src/heylook_llm/applets/anatomy_api.py) and [`applets/anatomy_capture.py`](../../src/heylook_llm/applets/anatomy_capture.py) (`/api/applets/anatomy/{runs*,status,capture}`, stat-cached metadata + gzip/ETag) inspecting, capturing, and deleting `heylook_anatomy_v1` traces in `data/anatomy/`: CoT Notepad Token Microscope (with `think_safety_audit` markers and CSS-token heatmaps) and Token Raw Inspector (`microscope.js`, plus sticky mobile quick-inspect peek bar), pure inline SVG Depth & Floor / 4-stream HC profiles, Reading vs. Writing Split & sortable Circuits table (`L#S#`, `L#E#`, `PLE`), Side-by-Side Run Diff (`charts.js`), **Send to Chat** / **Branch in Loom** handoffs, **Live Capture** modal `<dialog>` (`capture-dialog.js`; inherits the resident model's configured `enable_thinking` / `reasoning_effort` defaults unless explicitly overridden, refuses unloaded models with `409` and busy GPU `_gen_gate` with `503` so it never cold-loads or preempts generations, runs on the persistent MLX pinned worker with abort cancellation and atomic JSON write into `#/anatomy?run=<run_id>`, capturing `qwen4_full` or `mlx_generic` traces), two-tap armed **Delete** (`DELETE /api/applets/anatomy/runs/{run_id}`), Raw JSON modal, and `#/anatomy?run=...&token=...` deep links. |
| **Embeddings** (`#/embeddings`) | [`applets/embeddings/index.js`](../../frontend/applets/embeddings/index.js) + [`embeddings.css`](../../frontend/applets/embeddings/embeddings.css) | Two-mode multimodal studio backed by [`embed-kit.js`](../../frontend/js/embed-kit.js) and `POST /v1/embeddings`: **Compare** (multimodal items with inline thumbnails, task prompts, dimensions, cosine matrix, query and video-window ranking across `"fps"` fixed-rate and `"content"` 32s windows, interactive `<dialog>` window preview with sampled frame-timestamp buttons, **Send to Embedding Lab** bridge, and vector JSON export) and **Embedding Lab** (multi-configuration retrieval benchmark computing `Recall@1`, `Recall@3`, `MRR` and cosine margins on a built-in 8-case multimodal set, items imported from Compare, or a local `set.json` folder including windowed video entries). |
| **Presets** (`#/presets`) | [`applets/presets/{index,editor,io-dialogs,assist-dialog}.js`](../../frontend/applets/presets/index.js) + [`presets.css`](../../frontend/applets/presets/presets.css) | Preset catalog manager with `preset.description` and derived `Fast draft` / `Drafting off` pills, inline prompt, optional description, `Prompt mode` (`Replace`/`Prepend`/`Append`), read-only `external_key` badge, system-image (attach/paste/drop + iOS Safari clipboard `Paste image`), and sampler editors (`editor.js`, with `?` contextual knob help), rename, duplicate, delete, JSON/Markdown/ZIP import & export (`io-dialogs.js` over [`preset-io.js`](../../frontend/js/preset-io.js)) with per-preset checkboxes in the bulk diff review dialog, and streaming **Assist with AI** (`assist-dialog.js` over [`preset-assist.js`](../../frontend/js/preset-assist.js)). |
| **Models** (`#/models`) | [`applets/models/index.js`](../../frontend/applets/models/index.js) + [`models.css`](../../frontend/applets/models/models.css) | Registry browser with residency ("Loaded") state, native backend & active kernel badges (`decoding.model_backend`, `speculative.drafter_backend`, `speculative.block_size`), checkpoint `health_warnings` badges and callouts (`engine.health_warnings`), watch-folder settings (everything under a watch folder is served; a model's own settings live in its folder's `model.heylook.toml`), per-model **Configure** via the schema-driven editor, a per-row **Engine** panel rendering the engine contract through [`engine.js`](../../frontend/js/engine.js) (every setting with provenance, grouped by effect), and a danger zone. |
| **Perf** (`#/perf`) | [`applets/perf/index.js`](../../frontend/applets/perf/index.js) + [`perf.css`](../../frontend/applets/perf/perf.css) | Titled "Performance", with **System** (RAM, CPU, currently loaded models on both engines with live prefix-cache & vision-cache occupancy bars; a reading the server does not know shows as "--", never 0, and a model's memory is labelled with what it measures, which differs by engine), **Profile** (a timing breakdown by operation, a per-model **Cache** table -- share of prompt tokens reused, average prompt tok/s, vision feature hits / prefix skips, outcomes, and causes -- a per-model **Speculative** table with acceptance/draft share, tokens/round, rounds/s, and hit-cap rate, enriched **Bottlenecks**, and recent trends by hour), **Storage** (`GET /v1/admin/storage` inventory across `conversations.db`, `loom.db`, managed voices, prefix snapshots, research artifacts, and logs, plus dry-run-default `POST /v1/admin/storage/prune` with two-tap armed pruning), **Access gate** (read-only gate status, key source, and `HEYLOOK_ADMIN_TOKEN` indicator from `/v1/admin/config`, never showing the key, plus a **Sign out** control when a browser session is active), and **Observability** (live `observability_level` and `observability_retention_days` controls backed by `/v1/admin/config` plus an `events` / `metrics` JSONL log reader backed by `GET /v1/admin/config/logs`). A Refresh control and a set of time ranges sit alongside. |

```mermaid
flowchart TD
    Shell["core/shell.js (Manifest Applet Shell)"]
    Shell --> Switcher["core/switcher.js (Swipe & Cmd-K Dialog)"]
    Shell --> Drawer["core/drawer.js (Bag-Bound Modal Dialog)"]
    Shell --> Server["core/server.js (Reactive Models & Residency)"]
    Shell -->|"#/chat"| Chat["applets/chat/index.js (keepAlive)"]
    Shell -->|"#/loom"| Loom["applets/loom/index.js (keepAlive)"]
    Shell -->|"#/audio"| Audio["applets/audio/index.js (keepAlive)"]
    Shell -->|"#/anatomy"| Anatomy["applets/anatomy/index.js"]
    Shell -->|"#/embeddings"| Embed["applets/embeddings/index.js"]
    Shell -->|"#/presets"| Presets["applets/presets/index.js"]
    Shell -->|"#/models"| Models["applets/models/index.js"]
    Shell -->|"#/perf"| Perf["applets/perf/index.js"]
    Shell --> Hotkeys["js/hotkeys.js (Shared Keyboard Shortcuts)"]
    Shell --> Storage["js/storage.js (Unified Browser Storage)"]
```

### 2.1. Store Mirroring & Dual Invalidation
The frontend UI acts as an **in-memory mirror of the SQLite database**:
- The UI fetches document state on selection.
- **Strict Invalidation Points**: state is refetched only on (1) document selection change, and (2) resume from background. Re-clicking the already-active document does not refetch -- with one caveat in chat, where the guard also requires messages to be loaded, so an active conversation holding none will still fetch.

### 2.2. Mobile Safari Backgrounding & Teardown Flushes
iOS Safari brings a backgrounded tab back with the heap it had, and every write the page makes is **whole-value from that mirror** (prompt keystroke PUT, params PUT, preset Save snapshot) -- so a stale mirror re-plays old state over newer edits. That is why resume is an invalidation point at all.

- The lifecycle edges are `createApplet`'s `ctx.onHide` / `ctx.onResume`, each of which binds **both** event spellings and coalesces back-to-back Safari `visibilitychange` + `pagehide`/`pageshow` edges within a 250 ms window. `ctx.onResume` also gates on `ctx.active` by default so suspended `keepAlive` applets do not wake up and hit the network while hidden behind another applet. Never hand-wire `visibilitychange` / `pagehide` / `pageshow` in an applet.
- **Every debounced writer owns its hide flush** the way it owns its teardown flush (`prompt-section`, `settingsBag.bindDocument(...)` via its `onHide` argument). Leaving it to the consumer to remember is how one shipped without.
- **A debounced write carries its target and its payload from the moment it was scheduled.** `settingsBag.bindDocument(...)` records the document id and the settings bag when a setting changes and writes exactly those when its timer fires; a change on a different document flushes the write still owed first. Reading the open document and the panel at fire time sent a change to whichever document had become active inside the debounce window. The panel's typed fields commit on every `input` event (`commitAsTyped`), because `change` waits for a blur that WebKit does not produce when a button is tapped.
- Hide flushes send with `keepalive` **and are dispatched ahead of the PUT chain** -- a request queued behind an in-flight PUT is never sent if the page unloads.
- Resume fetches the conversation body **only when the list's `updated_at` moved**, and commits the new stamp only *after* everything it covers is adopted; otherwise one failed fetch becomes a permanent "unchanged", since nothing else ever refetches the active conversation. It never touches a live stream's rows, the prompt while its box is being typed in, or the sidebar during a rename.

### 2.3. Unified Browser Storage (`storage.js`)
All browser-local persistence in `frontend/js/` goes through [`storage.js`](../../frontend/js/storage.js) (enforced by `tests/unit/test_frontend_storage_guard.py`):
- **One registry (`STORAGE_REGISTRY`):** declares every `localStorage` key (`heylook.chat.draft-prompt`, `heylook.chat.last-conversation`, `heylook.storage.retired-sweep`), along with which feature owns it and what it holds (`heylook.notebook.draft-prompt` sits in `RETIRED_KEYS` and is swept on startup).
- **Startup sweep (`sweepRetiredStorage`):** moves renamed `localStorage` keys (`MOVED_KEYS`), removes retired `localStorage` keys (`RETIRED_KEYS`), deletes retired `IndexedDB` databases (`RETIRED_DATABASES`: `embed-kit:media-finder` and `heylook`), and stamps `heylook.storage.retired-sweep` with a signature derived from those lists so repeat cold reloads on the same origin skip waking WebKit's IndexedDB IPC.

---

## 3. The Preset & Override-Box System

A preset is a named bundle of a system prompt (optional) and sampler parameters, in one global store (`/v1/presets`). Two surfaces touch it, and the split between them is the design:

- The **settings drawer** holds what the open *conversation* runs on. Its preset section ([`preset-bar.js`](../../frontend/js/preset-bar.js)) says where that came from and offers the two moves between a conversation and the store.
- The **Presets applet** ([`applets/presets/{index,editor,io-dialogs,assist-dialog}.js`](../../frontend/applets/presets/index.js), `#/presets`) is where a preset itself is edited (including optional `description`, `Prompt mode` for `/v1/presets/resolve` chaining, and read-only `external_key` badge when synced), renamed, duplicated, imported, exported, AI-assisted, and deleted. Canonical JSON/Markdown/ZIP preset serialization and parsing live on the server in [`preset_io.py`](../../src/heylook_llm/preset_io.py) via `GET /v1/presets/export` and `POST /v1/presets/import` (`v2.0.460`, shared with `uv run heylook presets`), while [`preset-io.js`](../../frontend/js/preset-io.js) holds pure UI diffing and `planImport`; idempotent manifest/directory and server batch sync (`POST /v1/presets/sync` with rename-safe `external_key` matching and 3-way `auto_update`) live in [`preset_sync.py`](../../src/heylook_llm/preset_sync.py) and [`preset_api.py`](../../src/heylook_llm/preset_api.py) (`uv run heylook presets sync`), static model-aware chaining and wire translation live in `POST /v1/presets/resolve` (keeping `/v1/messages` stateless), and the client-side `/v1/messages` tool-calling assistant loop lives in [`preset-assist.js`](../../frontend/js/preset-assist.js) (using shared `streamTypedSSE` and feeding staged proposals directly into the before/after diff review dialog). Strictly settings-only starter presets (`system_prompt = None`, enforced by unit test so user prompts never enter tracked package data) live in [`src/heylook_llm/data/presets/`](../../src/heylook_llm/data/presets) and restore into any fresh SQLite database or running server via `uv run heylook presets sync --bundled --apply` (or `import --bundled`). Both `#/presets` and `preset-bar.js` display `preset.description` and derived `Fast draft` / `Drafting off` pills (`derivePresetDraftingPill`).

Three rules hold across both: what the model reads is one bag, the document's own prompt and samplers; a preset is a copy, never a link; an empty preset prompt makes no claim.

### 3.1. The Override-Box Rule
- A preset can define both sampler parameters and an optional system prompt.
- **Empty Means Unclaimed**: An empty prompt in a preset **never blanks the active document prompt**. It indicates that the preset makes no claim on the prompt, leaving the document's existing prompt intact.
- **Stored, shown and sent are one bag.** One predicate in [`settings.js`](../../frontend/js/settings.js), `inapplicable(values, model)`, says which settings the selected model cannot use (a missing capability, a thinking depth its template does not offer, a cap its engine cannot enforce). `settingsBag.reconcile(model)` removes them from the panel, and so from the open document, whenever the model or the values can have changed under it (document load, model switch, preset apply, resume), and `droppedNote` names each on the status line. A preset save goes through `settingsBag.samplerParams(model)`, the same rule, so a preset holds what the panel showed. The server validates every `params` write against the request's own sampler fields (`schema/sampler_params.py`) but does not judge the model, since a document can change model.

### 3.2. Provenance: one function, read everywhere
`provenance()` in `preset-bar.js` answers "which preset stack is this document running, and has it drifted?". It reads the document's ordered stamp (`applied_preset_ids`, mirrored to legacy `applied_preset_id` and written only on explicit stack changes or save) and compares the document's bag to the server-resolved stack. The drawer's first line (`.preset-provenance`), the applied-preset chip and the picker's active mark all read it, so they cannot disagree. A document that merely equals some preset is not credited to it, and stamps naming deleted presets resolve cleanly.

### 3.3. The drawer's 4-row Recipe Card & Save sheet
```mermaid
flowchart LR
    D["Document<br/>(prompt + samplers + applied_preset_ids)"]
    P["Preset store"]
    P -- "Recipe Card pickers (Base / Add-ons / Media / Knobs -> /v1/presets/resolve)" --> D
    D -- "Save… → Save as a new preset / Save stack as recipe" --> P
    D -- "Save… → Overwrite X (X = sole stamp, only when it differs; armed)" --> P
```

- **4-row Recipe Card (`Base`, `Add-ons`, `Media`, `Knobs`)** opens `<dialog class="preset-picker-dialog">` per slot and compiles the selected stack through `POST /v1/presets/resolve` (even with no model selected), surfacing shadowed overrides in `.preset-status`. Replacing a differing non-empty manual prompt arms ("Replace prompt?") before overwriting typed work.
- **Save…** offers a role selector and *Save as a new preset* first and always (plus *Save stack as recipe* when multiple presets are stacked). It creates, refuses a name in use (against a freshly fetched list, with the server's 409 as the backstop) and keeps what was typed. Enter in its name box is safe because there is no arm to get past: it cannot overwrite.
- **Save… → Overwrite X**, under the create, is the only write from the drawer to an existing preset. It exists only when a single preset X is stamped and the document differs from it, and its target is the stamp: no select and no name box feeds it. It arms on every press, and after the confirm it re-fetches and refuses when X's `updated_at` is not the one this drawer read.

### 3.4. Loss prevention
The loss this design answers was a write aimed at a preset nobody was looking at: the old section's `<select>` pre-filled the save-as name, so browsing a preset aimed Save at it, and Save wrote the document's prompt over the stored one with an update that keeps no history. Removing the select removed the aim: Overwrite's target is a property of the document (`applied_preset_ids`), and it arms on every press below the safe Create choice.

**An arm is a promise about one action**, and that is enforced in the primitive rather than in consumer wiring. `armedConfirm` takes a `target()` describing destination, payload and the stored value about to be replaced, captures it at arm time, and re-reads it on the confirming click, re-arming instead of firing if any of them moved.

On the Presets applet (`#/presets`), an editor opens on the preset's own stored text, tags, media, and knobs, and Save writes that card. It refuses a row whose `updated_at` moved after the editor opened, and arms only to empty a stored prompt. Its knob editor uses its own `createSettingsBag()` instance (never sharing sampler state with Chat or Loom).

### 3.5. Decoding Modifiers & Prefix Snapshots

The frontend separates **model-level prefix snapshots** (shared by every request to a loaded MLX checkpoint) from **per-conversation / per-preset decoding knobs** (stored in a conversation's or preset's `params` bag):

1. **Prefix Snapshot & Template Controls ([`model-config.js`](../../frontend/js/model-config.js), [`model-template-editor.js`](../../frontend/js/model-template-editor.js))**:
   - `buildPrefixSnapshotPanel` mounts in **both** `#/models` (`createModelConfigEditor`) and the bottom of the Chat settings drawer (`extras()` in [`applets/chat/index.js`](../../frontend/applets/chat/index.js)); the mobile chat-template override editor, variant picker, diff preview, and `cfg-tmpl-sheet` live in `model-template-editor.js`.
2. **Capability-Gated Contrast, Thinking & Contextual Help ([`core/ui/settings-panel.js`](../../frontend/core/ui/settings-panel.js), [`core/ui/knob-help.js`](../../frontend/core/ui/knob-help.js), [`settings.js`](../../frontend/js/settings.js))**:
   - `hydratePresetSchema()` preserves optional `spec.description` and `spec.help` defensively. `knob-help.js` renders inline `?` popovers (`popover="auto"`) on desktop and `--vvh` bottom-sheets (`openModalDialog`) on compact viewports with `summary`, `when_to_use`, 3-column `Code · General · Creative` sweet-spot chips, `watch_out`, and impact pills (`HELP_BADGE_LABELS`).
   - **Thinking & depth** (`enable_thinking` + `reasoning_effort`, rendered inside `createSettingsPanel`): reflects the template's detected depth levels and any `model.heylook.toml` `reasoning_effort` default, stripping `reasoning_effort` automatically when thinking is turned off.
   - **Layer contrast / DoLa** (`layer_contrast`, gated on the `layer_contrast` capability): lives under **Advanced** in Chat and `#/presets` (and as a per-arm substrate lens in Loom via [`applets/loom/substrates.js`](../../frontend/applets/loom/substrates.js)). When thinking is active, `layer_contrast` bypasses open reasoning spans and acts on visible output tokens. Switching to a model that lacks the capability removes the knob via `settingsBag.reconcile(model)` and announces the drop.
3. **Decoding Visibility ([`engine.js`](../../frontend/js/engine.js))**:
   - **Armed header chip (`.chat__decoding-chip`)**: `activeDecodingSummary` inspects the active model's capabilities, the conversation's `layer_contrast`, and effective thinking state. Whenever any modifier is active, the chip appears in the Chat bar (and in the phone readout line); hovering details each active modifier, and clicking opens the settings drawer and focuses the corresponding control.
   - **Per-reply audit stamps & telemetry disclosure**: `formatDecodingStats` renders immutable `stats.decoding` badges (`DoLa` and any `draft_blocked` reason) in each assistant message's footer so historical turns retain exact provenance even after knobs change, alongside a per-reply `Details` popover surfacing prompt cache reuse / miss causes, vision feature hits vs. prefix skips, and speculative efficiency (`rounds`, `block_size`, `tokens_per_round`, `rounds_per_second`, `hit_cap_rate`).
   - *(Inspection of `heylook_anatomy_v1` captures and opt-in single/2-prompt live resident-model capture run directly inside the `#/anatomy` applet on `:8000`; batch J-Lens sweeps remain in `apps/steering-lab/` via `heylookllm --steering-lab`.)*

---

## 4. Streaming Render Engine: `MarkdownStream`

Streaming long model responses with markdown and code blocks historically suffered from performance degradation.

### 4.1. The Superlinear Parsing Problem
In naive implementations, each incoming SSE token re-renders the accumulated text through `marked.parse()` and `DOMPurify.sanitize()` into `innerHTML`.
- `marked`'s parse is **superlinear in document length** -- doubling the length costs appreciably more than double, measured on a non-repeating prose/list/code document. So per-frame cost grew faster than the response did, and past a few tens of KB a single parse alone blew the frame budget *before* DOMPurify, the DOM rebuild and layout were counted. The measurement and its threshold live in the module header of [`markdown-stream.js`](../../frontend/js/markdown-stream.js). On a phone this reads as a saturated main thread for the length of a long generation -- heat and battery -- and **no check that renders a finished document can see it**.

### 4.2. Safe Boundary Chunking
[`markdown-stream.js`](../../frontend/js/markdown-stream.js) solves this through incremental boundary-based rendering:
A boundary `b` is safe only if re-parsing `[0,b)` and `[b,end)` separately yields the same HTML as parsing the whole -- i.e. no markdown construct can span it. `isHardBlockStart` requires a line that is **after a blank line** and:
- **not indented** (an indented code block, or a continuation of a list item above, spans the split);
- **not a list marker** (a marker after a blank line continues the list above as one loose list; split, it renders as two);
- **not a `>`** (same shape, for block quotes).

Fence state is tracked separately, so a cut can never land inside a fenced code block.

Two constructs **disable splitting for the whole message**, because they reach forward arbitrarily far past the only thing this scanner treats as a block break:
- **link-reference and GFM footnote definitions** (`[label]:`), which text far below can use;
- **CommonMark HTML blocks of types 1-5** (`<pre>`/`<script>`/`<style>`/`<textarea>`, `<!--`, `<?`, `<!LETTER`, `<![CDATA[`) -- these end on a closing condition, *not* on a blank line. Type 6 (`<div>` and friends) does end at a blank line and is deliberately excluded. Treating them as unsafe rather than tracking them open-to-close is the conservative half of the choice: the cost is that one message loses incremental rendering.

Given a safe boundary:
1. **One-Time Parse**: content preceding the boundary is parsed once, converted to permanent DOM nodes, and appended. Those nodes are never touched again, so the committed part of the message is never re-laid-out either.
2. **Tail Re-render**: only the uncommitted tail is re-rendered on each paint. Cost is bounded by the largest single block (one paragraph, one table, one fenced code block), not by the response.

The boundary rule is a **property, not a set of examples**: `tests/e2e/run.mjs` grows generated documents one chunk at a time and diffs against a whole-document render -- the same technique, and the same reason, as the backend's `TestParserInvariants`.

```mermaid
sequenceDiagram
    participant SSE as SSE Stream
    participant Page as Page painter (throttled)
    participant MS as MarkdownStream
    participant DOM as Document DOM Container

    SSE->>Page: deltas accumulate into the message buffer
    Page->>MS: render(entire accumulated text) -- on the paint interval, not per chunk
    MS->>MS: rescan for the latest safe boundary
    alt boundary moved
        MS->>DOM: parse + append the newly safe segment (committed, never touched again)
    end
    MS->>DOM: replace every node past the committed prefix with the re-rendered tail
```

Note the interface: `render()` takes the **whole accumulated message**, not a chunk, and is driven by the page's paint throttle rather than by delta arrival. The tail is not one node -- each paint drops every node past the committed prefix and appends the freshly rendered ones.

### 4.3. Scroll-Follow Geometry Invariants
To maintain smooth auto-scrolling during high-speed token generation:
- Scroll offsets are calculated at the **top of the paint cycle, before DOM mutations**.
- Measuring before DOM mutation hits browser layout caches without forcing synchronous reflows.
- The message list opts out of the engine's scroll anchoring (`overflow-anchor: none` on `.chat__messages`), so `applets/chat/thread.js` is the only thing that moves `scrollTop`. Every decision here is derived from `scrollTop` and `scrollHeight`, and anchoring is an engine changing one of them between two reads. The opt-out also sits on `html`, `#main` and every `textarea`, because the list's own declaration does not cover a scroller nested inside it (an edit box past its height cap) or the ones above it.
- `content-visibility: auto` was **removed**, and not because of WebKit. It was in the original scaffold as a generic "make long lists fast" pattern, never a response to a measured problem. A skipped row reports its `contain-intrinsic-size` estimate instead of its real height until the engine lazily decides it is relevant, so `scrollHeight` lurches by thousands of pixels and **the engine moves `scrollTop` on its own** (clamping, then scroll anchoring). Every scroll decision in `applets/chat/thread.js` derives from those two values, so all of them were poisoned. It was measured **on Chrome** -- this is not a WebKit quirk. The layout it saved was one-time and desktop-only.

---

## 5. Security: HTML Entity & Scheme Sanitization

URL schemes are checked **at the renderer**, in [`markdown.js`](../../frontend/js/markdown.js), and this is the **primary** guard rather than a backstop. `marked` does not filter schemes -- verified on 18.0.11, it emits `<a href="javascript:...">` for four different markdown spellings (inline link, image, autolink, reference link) -- so DOMPurify was for a time the only thing standing between the model's output and an executable href.

**Two separate allowlists**, both narrower than a single combined list would be:

| Context | Allowed schemes |
| :--- | :--- |
| Links (`SAFE_LINK_SCHEMES`) | `http:`, `https:`, `mailto:`, `tel:` |
| Images (`SAFE_IMAGE_SCHEMES`) | `http:`, `https:` |

A URL with **no** scheme is relative or a bare fragment and is accepted. Anything else is refused.

- **Entity decoding comes first, and that is the whole correctness argument.** The browser resolves the *decoded* attribute, so a check against the raw text checks a different string. An earlier version tested for entities only in the part *before* a literal colon, and so missed the case where the colon **itself** is an entity: `javascript&colon;alert(1)` has no literal colon at all, took the "no colon, therefore relative" early return, and was emitted verbatim -- the HTML parser then supplied the colon. Verified in real Chrome by review. **DOMPurify caught it**, which is exactly what a second layer is for; the problem was that the primary guard claimed to be primary and was not. Decoding uses a detached `<textarea>` (RCDATA content model: assigning `innerHTML` parses entities and executes nothing) and decodes **exactly once**, matching the HTML parser -- so `&amp;#58;` correctly stays the literal text `&#58;` and reads as relative.
- Any check on this must assert on **the protocol the browser resolves**, never on the rendered HTML string: a regex for `javascript:` passes on `href="javascript&colon;..."`, which is how one such check was vacuous for precisely the vectors it was added for.
- A renderer override returning `false` falls back to marked's own implementation; returning `''` does **not** (it silently drops the content). So the accept path is the one a wrong answer breaks quietly.
- DOMPurify is now genuinely the second layer rather than the only one.
