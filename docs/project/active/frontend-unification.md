# Frontend Unification, Modularity & Agent-Ready Primitives

- **Status:** Active (Design & Plan)
- **Started:** 2026-12-20
- **Baseline:** `v2.0.550` (`5bb276ed`), `main` (`v2.0.549` `1fb58f87` fixed body-mounted `cfg-tmpl-sheet` `@scope`, missing `carriedBar.clear()` paths, and added `test_body_mounted_dialogs_not_trapped_in_applet_scope()`; `v2.0.550` `5bb276ed` retired `.claude/` scaffolding and moved rules to `docs/rules/`).

## Goal & Done Criteria

Unify cross-applet UI, state, and lifecycle wiring across all 8 vanilla-JS applets (`chat`, `loom`, `audio`, `anatomy`, `embeddings`, `presets`, `models`, `perf`), eliminate duplicated middle-layer glue, decompose the 4 monolith files (>2,000 lines each) toward a soft ~500–700 line module ceiling, and make every frontend convention single-glance discoverable and mechanically enforced for future human and AI-agent sessions — while preserving the zero-build, zero-bundler, strict-routing architecture described in [../../wiki/frontend_core.md](../../wiki/frontend_core.md) and [../../../frontend/DESIGN.md](../../../frontend/DESIGN.md).

"Done" means:
- `frontend/PRIMITIVES.md` (single-page capability map + golden-path applet skeleton) and `tests/unit/test_frontend_js_invariants.py` are committed and green in pytest.
- `ctx.shell` exposes the single viewport/input oracle (`isCompact()`, `isPhoneLandscape()`, `isTouch()`, `isFinePointer()`, `prefersReducedMotion()`, `onLayoutChange(fn, opts)`) and `createApplet` exposes `ctx.onKey(handler, opts)` and `ctx.listen(target, type, handler, opts)` (auto-gated on `ctx.alive && ctx.active`, auto-cleaned via `ctx.signal`).
- Shared `frontend/core/ui/` primitives (`dialog.js`, `model-picker.js`, `document-settings.js`) replace duplicated per-applet wiring across Chat, Loom, Audio, Embeddings, Anatomy, Presets, and shared drawers/pickers with zero behavioral regression.
- The 4 high-value monoliths (`model-config.js`, `presets/index.js`, `anatomy/index.js`, `loom/index.js`) are decomposed into cohesive submodules with pure state/formatting helpers covered by browser-free `node --test tests/e2e/*.test.mjs`; lower-churn files (`chat/index.js`, `preset-bar.js`, `audio/index.js`) are tracked as opportunistic splits rather than exit blockers.
- `node --test tests/e2e/*.test.mjs`, `pytest tests/unit/test_frontend_*.py tests/unit/test_css_token_contrast.py tests/unit/test_docs_hygiene.py tests/contract/test_frontend_mounts.py`, `scripts/vendor_frontend.py --verify`, and live Chrome E2E (`E2E_MODEL=gemma-4-26B-A4B-it-qat-4bit-g32 node tests/e2e/run.mjs`) are all green.

## Owned Scope & Coordination

- **Owned files (across Waves 0–4):**
  - `frontend/PRIMITIVES.md` (new developer doc — like `frontend/DESIGN.md`, must NOT be mounted at web root)
  - `frontend/core/**` (`applet.js`, `shell.js`, `drawer.js`, `switcher.js`, new `ui/{dialog,model-picker,document-settings}.js`)
  - `frontend/js/**` (`model-config.js`, new `model-template-editor.js`, `preset-bar.js`, `prompt-section.js`, `hotkeys.js`)
  - `frontend/css/**` (`app.css`, `primitives.css`, `shell.css`, optional `login.css` split)
  - `frontend/applets/**` (migrations and Wave 3 submodule splits)
  - `tests/unit/test_frontend_js_invariants.py` (new)
  - `tests/e2e/document-settings.test.mjs` (new) and targeted updates to `tests/e2e/*.test.mjs` / `tests/e2e/run.mjs`
  - [../../wiki/frontend_core.md](../../wiki/frontend_core.md), [../../rules/frontend.md](../../rules/frontend.md), and [../../../frontend/DESIGN.md](../../../frontend/DESIGN.md) (synced in Wave 4)
- **Coordinate with parallel tracks:**
  - `docs/project/active/shared-prefix-batch-decode.md` owns `frontend/applets/loom/{runner,index}.js` (`canBatchArms` auto-routing). Complete `presets/` and `anatomy/` splits first and coordinate before extracting fork-dispatch code out of `loom/index.js` in Wave 3.
  - [./template-sampling-diversity.md](./template-sampling-diversity.md) may add/retire sampler fields on backend `ChatRequest` / `PARAM_META` and add `presets.description` / `spec.help`. Backend (`main`) makes only minimal data-table syncs in `frontend/js/settings.js` (`PARAM_META`), `frontend/js/preset-io.js` (`description`), and `frontend/applets/loom/substrates.js` to satisfy `test_arch_invariants.py` / `test_request_schema_parity.py`; all DOM/popover/sheet UI work runs in an isolated git worktree (`internal/worktrees/fe-unification`). Wave 2's `createDocumentSettings` plus the existing `PARAM_META` parity test in `tests/e2e/settings-bag.test.mjs` propagate keys cleanly across applets.
  - [./substrate-and-vision-hardening.md](./substrate-and-vision-hardening.md) Wave 2 updates `engine.vision.supported_soft_tokens` (Gemma 4 discrete tiers `[70..1120]`) and `image_max_tokens` parity: leave `frontend/js/image-prep.js` and `frontend/applets/chat/attachments.js` (`imageBudget`) untouched until that backend contract settles.
  - **Worktree & strict-routing invariants:** Wave 0 lands on `main` (new files only, zero overlap with in-flight sessions). Run Waves 1–4 in an isolated git worktree (`internal/worktrees/fe-unification`) branched after Session 2's `loop_contrast` commit lands. Zero backend route changes unless a new top-level web asset is added; keep developer markdown (`frontend/PRIMITIVES.md`) unserved and verify via `tests/contract/test_frontend_mounts.py`.

## Open Decisions

1. **Shared widget home (`frontend/core/ui/` vs `frontend/js/`):**
   - *Recommendation:* Establish a clear 3-layer boundary — `frontend/core/` (shell, `createApplet`, `server.js`, `drawer.js`, `switcher.js`, and reusable DOM widgets in `frontend/core/ui/`), `frontend/js/` (pure headless logic and API/SSE/audio/embed clients runnable in Node without DOM), and `frontend/applets/<id>/` (vertical slices). Place new widgets (`dialog.js`, `model-picker.js`, `document-settings.js`) in `frontend/core/ui/`, and relocate legacy UI widgets (`preset-bar.js`, `prompt-section.js`, `load-panel.js`, `model-config.js`) only opportunistically to avoid gratuitous import churn.
2. **Zero-build JSDoc contract types (`frontend/core/types.js`) — Decided: Dropped:**
   - Because nothing runs `tsc` in pre-commit, hand-maintained `@typedef` mirrors drift quickly and mislead future agents. Rely on `frontend/PRIMITIVES.md` plus `node --test` contract tests instead; never duplicate backend DTO shapes that already live canonically in Python/OpenAPI.
3. **Wave 3 monolith split ordering:**
   - *Recommendation:* Decompose `model-config.js`, `presets/index.js` (0 submodules today), and `anatomy/index.js` (0 submodules today) before `loom/index.js` so Wave 3 delivers early read/edit wins without colliding with `shared-prefix-batch-decode.md`.

## Codebase Ground Truth (2026-12-20 Verified Audit)

### 1. Solid Foundations (Preserve — Do Not Churn)

- **Lifecycle contract (`frontend/core/applet.js`):** Fresh per-mount `ctx`, `ctx.signal`, `linkedController()`, fail-safe teardown, `keepAlive` `onSuspend`/`onActivate`, coalesced `ctx.onHide`/`ctx.onResume` (handles iOS Safari `visibilitychange` + `pagehide`/`pageshow` pairs), and `ctx.throttle`/`ctx.throttleTime`. Verified **zero** rogue `visibilitychange`/`pagehide`/`pageshow` listeners anywhere outside `frontend/core/applet.js` (`123`, `126`, `145`, `148`) and `frontend/core/server.js` (`228`, `235`).
- **Reactive residency store (`frontend/core/server.js`):** Zero-polling `EventTarget` store deduplicating `/v1/models`, `/v1/admin/models`, and `/v1/presets` with wake throttling and payload-signature emit diffing.
- **CSS architecture (`frontend/css/tokens.css`, `primitives.css`, `shell.css`):** `@layer reset, tokens, primitives, shell, applet, overrides;`, OKLCH `light-dark()` tokens, `--vvh` visual viewport height, `data-compact` / `data-phone-landscape`, global coarse-pointer touch floor, and `@scope (.applet[data-applet="<id>"])`.
- **Proven shared modules:** `storage.js` (enforced by `tests/unit/test_frontend_storage_guard.py`), `tail-follow.js`, `streaming.js`, `markdown-stream.js`, `settings.js` (`PARAM_META`, `SettingsBag`, `carrySamplerParamsForNewDoc`, `createCarriedBar`), `armedConfirm`, and `createUnloadGuard`.
- **Fast automated guards already in place:** `tests/unit/test_css_token_contrast.py`, `tests/unit/test_frontend_css_invariants.py`, `tests/unit/test_frontend_storage_guard.py`, `tests/contract/test_frontend_mounts.py`, and browser-free `node --test tests/e2e/*.test.mjs`.

### 2. Verified Size Inventory (`28,765` JS lines / `7,133` CSS lines, excluding `vendor/`)

Four applet entry files exceed 2,000 lines, forcing multi-page reads per agent turn and increasing parallel-session merge collisions. By contrast, `frontend/applets/chat/` already proves the cohesive vertical-slice pattern (`thread.js`, `stream.js`, `attachments.js`, `voice.js` over a circular-import-free `ctx.chat` facade).

| Area | File | Lines | Notes |
| :--- | :--- | ---: | :--- |
| Applet JS | `frontend/applets/loom/index.js` | 2,755 | Largest file even after extracting `canvas.js` (489), `weave.js` (570), `substrates.js` (580) |
| Applet JS | `frontend/applets/presets/index.js` | 2,391 | Zero submodules; mixes list, editor, import/export dialogs, and AI assist UI |
| Applet JS | `frontend/applets/anatomy/index.js` | 2,270 | Zero submodules; mixes routing, CoT microscope, SVG charts, diff, and capture dialog |
| Applet JS | `frontend/applets/chat/index.js` | 2,037 | Remaining monolith beside `thread.js` (953), `stream.js` (561), `attachments.js` (551), `voice.js` (353) |
| Shared JS | `frontend/js/model-config.js` | 1,443 | Schema config form + full mobile Chat template editor & diff preview |
| Shared JS | `frontend/js/preset-bar.js` | 1,180 | Provenance logic, Recipe Card UI, Save/Overwrite sheet, and Role Picker dialog |
| Applet JS | `frontend/applets/audio/index.js` | 1,136 | TTS, STT, and Named Voices in one file over `audio-client.js` (983) |
| Applet JS | `frontend/applets/perf/index.js` | 933 | System, Profile, Storage, Access gate, and Observability |
| Applet JS | `frontend/applets/embeddings/index.js` | 744 | Compare + Embedding Lab over `embed-kit.js` (365) |
| Applet JS | `frontend/applets/models/index.js` | 695 | Registry browser + Engine/Configure panel orchestration |
| Core JS | `frontend/core/shell.js` | 538 | Top bar, quick nav, `--vvh`, layout flags, applet routing |
| Core JS | `frontend/core/switcher.js` | 392 | Swipe-native Cmd/Ctrl-K switcher dialog |
| Core JS | `frontend/core/ui/settings-panel.js` | 335 | Currently the sole file under `frontend/core/ui/` |
| Core JS | `frontend/core/drawer.js` | 312 | Shared top-layer modal Settings Drawer |
| CSS | `frontend/applets/loom/loom.css` | 1,771 | Largest stylesheet |
| CSS | `frontend/applets/chat/chat.css` | 1,076 | Second-largest stylesheet |
| CSS | `frontend/applets/anatomy/anatomy.css` | 977 | CoT microscope, charts, and modal styles |
| CSS | `frontend/css/app.css` | 796 | Mixes shared cross-applet widget styles + `/login` styles inside `@layer applet` |
| CSS | `frontend/css/shell.css` | 659 | Unified shell, switcher, and drawer |
| CSS | `frontend/applets/presets/presets.css` | 511 | Preset catalog and diff dialogs |
| CSS | `frontend/applets/models/models.css` | 464 | Models registry and mobile template sheet |

### 3. Verified Cross-Applet Duplication Map

| Pattern | Current Duplicated Locations | Root Cause & Target Home |
| :--- | :--- | :--- |
| **Document + Model Settings assembly** | `frontend/applets/chat/index.js` (123–185), `frontend/applets/loom/index.js` (78–130) | Each applet manually wires `createSettingsBag`, `createPresetBar`, `createPromptSection`, `createCarriedBar` + `carrySamplerParamsForNewDoc`, 6-closure `registerDrawer`, `reconcile(model)` + `droppedNote`, and `setSettingsBadge`. Consolidate in `frontend/core/ui/document-settings.js`. |
| **Reactive model picker `<select>`** | `chat/index.js` (`fillModelSelect`, 840–880; `ctx.server` at 287, 301, 386, 871), `loom/index.js` (168–197), `audio/index.js` (1005), `embeddings/index.js` (728), `presets/index.js` (295–296, 1642) | No shared `<select>` widget backed by `ctx.server`. Consolidate in `frontend/core/ui/model-picker.js` (plus `drawerModelProps(row)`). |
| **Ad-hoc `<dialog>` modals & sheets** | 13 `showModal()` sites across 11 files: `embeddings/index.js` (108), `anatomy/index.js` (712/1901, 730/2102), `presets/index.js` (1855, 2267), `loom/index.js` (835), `shell.js` (217–218), `switcher.js` (163), `drawer.js` (163), `hotkeys.js` (71), `model-config.js` (547), `prompt-section.js` (478–479), `preset-bar.js` (990–991) | Each site repeats `typeof d.showModal === 'function'`, `closedby="any"`, `wireDialogLightDismiss`, `aria-labelledby`, focus restoration, and `--vvh` height caps. Consolidate in `frontend/core/ui/dialog.js`. |
| **Fragmented `matchMedia` layout & input queries** | 12 call sites across 7 files: `core/shell.js` (110, 175, 176), `core/switcher.js` (82, 83), `chat/index.js` (516, 525, 768–769), `loom/index.js` (327 — hardcodes `(max-width: 768px)` instead of `COMPACT_LAYOUT_QUERY`), `presets/index.js` (1857), `js/model-config.js` (791), `js/preset-bar.js` (993) | `core/shell.js` already owns `COMPACT_LAYOUT_QUERY` and `PHONE_LANDSCAPE_QUERY` but does not expose query/subscription helpers on `ctx.shell`. |
| **Manual global `document` / `window` listeners** | `loom/index.js` (160 `keydown`, 164 `paste`), `presets/index.js` (204 `click`, 211 `hashchange`), `chat/attachments.js` (104 `paste`, 147–148 `dragover`/`drop`), `loom/canvas.js` (200–201 `pointerup`/`pointercancel`), `js/hotkeys.js` (64, 75, 98) | Inconsistent use of `{ signal: ctx.signal }` vs manual `onTeardown`, and inconsistent `ctx.alive && ctx.active` gating in `keepAlive` applets. Add `ctx.onKey` and `ctx.listen` to `createApplet`. |
| **Blurred `core/ui/` vs `js/` vs `css/app.css` boundaries** | `core/ui/` holds only `settings-panel.js` while DOM widgets sit in `js/`; `css/app.css` (796 lines) mixes shared widget CSS and `/login` CSS inside `@layer applet` | Makes it ambiguous for agents where new UI components and styles belong. |

See [../../architecture/sharp_edges/frontend.md](../../architecture/sharp_edges/frontend.md) for the incident rationales behind the existing lifecycle, override-box, carried-override, and WebKit rules that every refactor wave must preserve.

## Waves

### Wave 0 — Agent Golden Path & Static JS Invariants (Zero Runtime Risk)

- [x] Add `frontend/PRIMITIVES.md`: compact 1-page capability map (*"Need X -> Import Y"*), explicit 3-layer directory contract (`core/` + `core/ui/`, pure `js/`, vertical-slice `applets/<id>/`), minimal `createApplet` golden-path skeleton, and iOS/Safari checklist. Unserved at web root (like `frontend/DESIGN.md`).
- [x] Add `test_body_mounted_dialogs_not_trapped_in_applet_scope()` in `tests/unit/test_frontend_css_invariants.py` (landed in `v2.0.549` / `1fb58f87` alongside the `cfg-tmpl-sheet` `@scope` fix).
- [x] Add `tests/unit/test_frontend_js_invariants.py` (sibling to `tests/unit/test_frontend_css_invariants.py`, browser-free):
  - Forbid raw `visibilitychange`, `pagehide`, and `pageshow` listeners outside `frontend/core/applet.js` and `frontend/core/server.js`.
  - Forbid hardcoded breakpoint `matchMedia('(max-width: ...)')` / `(min-width: ...)` inside `frontend/applets/` (temporary allowlist entry for `frontend/applets/loom/index.js`, removed in Wave 1).
  - Require every `frontend/applets/<id>/` folder to have a `manifest.json` whose `id` matches `<id>`, an `index.js`, and `@scope (.applet[data-applet="<id>"])` in `<id>.css`.
  - Require `document.addEventListener` / `window.addEventListener` inside `frontend/applets/` to pass `{ signal: ... }` (temporary allowlist for `chat/attachments.js`, `loom/canvas.js`, `loom/index.js`, and `presets/index.js` entries pending Wave 1 migration).
  - **Sampler anti-drift:** Forbid local hardcoded sampler key arrays/Sets (`>= 3` canonical keys) inside `frontend/applets/` outside `frontend/js/settings.js` (temporary allowlist for `loom/substrates.js` until Wave 2A; pairing with `tests/e2e/settings-bag.test.mjs` so new sampler fields from [./template-sampling-diversity.md](./template-sampling-diversity.md) propagate automatically).
  - Assert `frontend/PRIMITIVES.md` exists and is not referenced in `src/heylook_llm/frontend_static.py`.
- **Gate:** `.venv/bin/pytest tests/unit/test_frontend_js_invariants.py tests/unit/test_frontend_css_invariants.py tests/unit/test_frontend_storage_guard.py tests/unit/test_docs_hygiene.py tests/contract/test_frontend_mounts.py -v`.

### Wave 1 — Shell Viewport Oracle & Lifecycle-Scoped `ctx.onKey` / `ctx.listen`

- [ ] Extend `frontend/core/shell.js` and `NOOP_SHELL` in `frontend/core/applet.js` with:
  - `ctx.shell.isCompact()` (reads `compactMq.matches` — single source of truth for `COMPACT_LAYOUT_QUERY`)
  - `ctx.shell.isPhoneLandscape()` (`landscapeMq.matches`)
  - `ctx.shell.isTouch()` (`(hover: none)`)
  - `ctx.shell.isFinePointer()` (`(pointer: fine)`)
  - `ctx.shell.prefersReducedMotion()` (`(prefers-reduced-motion: reduce)`)
  - `ctx.shell.onLayoutChange(fn, { signal })` (subscribes to `compactMq` and `landscapeMq` changes with automatic cleanup)
- [ ] Extend `frontend/core/applet.js` with:
  - `ctx.onKey(handler, { allowInInputs = false, whenSuspended = false } = {})` (gates on `ctx.alive && (whenSuspended || ctx.active)`, ignores editable inputs unless `allowInInputs`, binds with `{ signal: ctx.signal }`)
  - `ctx.listen(target, type, handler, opts)` (defaults `opts.signal` to `ctx.signal` so `keepAlive` applets cannot leak global listeners)
- [ ] Migrate all `matchMedia` call sites outside `core/shell.js` (`core/switcher.js`, `chat/index.js`, `loom/index.js`, `presets/index.js`, `js/model-config.js`, `js/preset-bar.js`) to the shell oracle and migrate manual global listeners (`loom/index.js:160,164`, `presets/index.js:204,211`, `chat/attachments.js:104`, `loom/canvas.js:200-201`) to `ctx.onKey` / `ctx.listen`.
- [ ] Remove the temporary Wave 0 allowlist entries from `tests/unit/test_frontend_js_invariants.py`.
- **Gate:** `node --test tests/e2e/*.test.mjs`, `pytest tests/unit/test_frontend_*.py`, and live `E2E_MODEL=gemma-4-26B-A4B-it-qat-4bit-g32 node tests/e2e/run.mjs`.

### Wave 2A — Core Unification Primitives (`frontend/core/ui/`, Unblocked)

- [ ] **`frontend/core/ui/dialog.js` (`createSheetDialog` / `openModalDialog`):**
  - Split dismiss semantics explicitly: **`createSheetDialog` defaults to `closedby="closerequest"`** for dirty/editor sheets (`cfg-tmpl-sheet`, `sysprompt-sheet`, `capture-dialog`) so accidental iPhone edge taps never lose edits; **`openModalDialog` defaults to `closedby="any"`** with `wireDialogLightDismiss` for read-only/picker modals (`preset-picker-dialog`, `raw-json-dialog`, video preview, `hotkeys-dialog`).
  - Standardize `aria-labelledby`, safe `showModal()` guard, `--vvh` mobile sheet max-height, Escape/`cancel` handling, focus restoration (respecting `ctx.shell.isFinePointer()`), and optional `signal` auto-close on teardown/`hashchange`.
  - Migrate `anatomy/index.js` (Raw JSON + Capture dialogs), `presets/index.js` (Import/Diff + Assist dialogs), `embeddings/index.js` (Video Window Preview dialog), `model-config.js` (`cfg-tmpl-sheet`), `prompt-section.js` (`sysprompt-sheet`), and `preset-bar.js` (`preset-picker-dialog`).
- [ ] **`frontend/core/ui/model-picker.js` (`createModelPicker` + `drawerModelProps(row)`):**
  - Single reactive `<select>` factory bound to `ctx.server` (`models` + `admin` residency events), supporting `filter(row)`, `showLoadedDot`, `emptyLabel`, `onChange(id, row)`, and value preservation across background refreshes.
  - Provide `drawerModelProps(row)` so `registerDrawer` derives `caps`, `thinking`, `requestFields`, `modelDefaults`, `samplerDefaults`, and `samplerSources` from one model-row callback instead of 6 repeated closures.
  - Migrate `chat/index.js` (`fillModelSelect`), `loom/index.js`, `audio/index.js`, `embeddings/index.js`, and `presets/index.js`.
- [ ] **`frontend/core/ui/document-settings.js` (`createDocumentSettings`):**
  - **Strict boundary (orchestration only):** Own only the shared orchestration — `createSettingsBag`, `createPresetBar`, `createPromptSection`, `createCarriedBar` + `carrySamplerParamsForNewDoc`, `ctx.shell.registerDrawer` (via `drawerModelProps`), `reconcile(model)` + `droppedNote`, and `ctx.shell.setSettingsBadge` — behind one adapter object. Keep **persistence** (`settingsBag.bindDocument` + `PUT /v1/conversations/{id}` + `keepalive` hide flush in Chat vs opt-in SQLite weave save in Loom) and **wire compilation** (e.g., Loom's `sanitizeParamsForModel(..., { forceNoThinking })` per-arm `/v1/messages` payloads) strictly behind the applet's `adapter` so Chat's persistence model is never forced onto Loom.
  - Preserve every `v2.0.546` carry invariant: carry reconciled sampler overrides only, never carry unsaved ad-hoc system prompts or media, render the 1-tap `Carried: … [Reset]` bar whenever carried keys differ from the preset base, auto-clear on send/fork/switch/manual edit, and clear panel + stamp + carried bar on entering the no-document state.
  - Migrate `chat/index.js` and `loom/index.js` to consume `createDocumentSettings(ctx, adapter)`.
  - Preserve `spec.help` from `GET /v1/presets/schema` inside `hydratePresetSchema()` (with unit assertion in `tests/e2e/settings-bag.test.mjs` when `help` is absent or present).
  - Add headless contract tests in `tests/e2e/document-settings.test.mjs` covering carry-on-new-doc, reset-to-base, auto-clear triggers, inapplicable-key reconciliation, and no-doc clearing.
- **Gate:** `node --test tests/e2e/*.test.mjs`, full `pytest tests/unit/ tests/contract/`, and live Chrome `E2E_MODEL=gemma-4-26B-A4B-it-qat-4bit-g32 node tests/e2e/run.mjs`.

### Wave 2B — Schema-Driven `?` Contextual Help & Preset Descriptions (After Session 2 Backend Fields Land)

- [ ] Render an inline `?` knob popover on desktop (accessible `aria-expanded`, `Escape` / light-dismiss) and a `--vvh` bottom-sheet via `core/ui/dialog.js` on compact viewports showing `summary`, 3-column `Code · General · Creative` sweet-spot chips, `watch_out`, and drafting/phase/cache impact pills, plus a 3-row quick-picker shortcut.
- [ ] Render `preset.description` and derived `Fast draft` / `Drafting off` pills in `#/presets` and `preset-bar.js` once `presets.description` lands from [./template-sampling-diversity.md](./template-sampling-diversity.md).
- **Gate:** `node --test tests/e2e/*.test.mjs`, `pytest tests/unit/test_frontend_*.py tests/unit/test_css_token_contrast.py`, and live Chrome `E2E_MODEL=gemma-4-26B-A4B-it-qat-4bit-g32 node tests/e2e/run.mjs`.

### Wave 3 — Monolith Decomposition (High-Value Splits vs Opportunistic)

Split one module per commit with zero behavior change, following `chat/`'s circular-import-free facade pattern (`ctx.<applet>` or explicit dependency injection). Pull pure formatters, differs, and selectors into Node-testable modules covered by `node --test tests/e2e/*.test.mjs`.

**Required for track exit (high-value splits):**
- [ ] `frontend/js/model-config.js` (1,443 lines) -> keep schema config form in `model-config.js` and extract `frontend/js/model-template-editor.js` (mobile template tab, variant picker, live preview + DOM-safe unified diff renderer, `cfg-tmpl-sheet` editor).
- [ ] `frontend/applets/presets/` (2,391 lines, 0 submodules) -> `index.js` (list/lifecycle), `editor.js` (inline prompt/media/knobs + `PARAM_META` controls), `io-dialogs.js` (import/export/sync diff dialogs), `assist-dialog.js` (UI over `preset-assist.js`).
- [ ] `frontend/applets/anatomy/` (2,270 lines, 0 submodules) -> `index.js` (state/routing/runs), `microscope.js` (CoT notepad + token inspector), `charts.js` (inline SVG depth/floor/HC profiles + circuits table + diff view), `capture-dialog.js` (live capture modal).
- [ ] `frontend/applets/loom/index.js` (2,755 lines — *coordinate with `shared-prefix-batch-decode.md` first*) -> extract `tree-pane.js` (Tree/Compare views + left-pane patching), `weaves-io.js` (SQLite saved weaves + `.loom.json` import/export), and `controls.js` (fork/arm recipe popovers + footer).

**Opportunistic (split when next touched; move to [../BACKLOG.md](../BACKLOG.md) at track exit if untouched):**
- [ ] `frontend/applets/chat/index.js` (2,037 lines) -> extract `sidebar.js` (conversation list, rename, delete, compact toggle) and `model-bar.js` (header, readout, engine panel, load-panel orchestration).
- [ ] `frontend/js/preset-bar.js` (1,180 lines) -> extract pure provenance and stack-resolution helpers so `node --test` exercises them without DOM.
- [ ] `frontend/applets/audio/index.js` (1,136 lines) -> `tts.js`, `stt.js`, `voices.js`, and thin `index.js` tab shell.
- **Gate (per split commit):** `node --test tests/e2e/*.test.mjs`, `pytest tests/unit/test_frontend_*.py tests/unit/test_css_token_contrast.py`, and live `tests/e2e/run.mjs`.

### Wave 4 — CSS Layer Hygiene & Docs Sync

- [ ] Split `frontend/css/app.css` (796 lines): extract `/login` styles into `frontend/css/login.css` (served under `/css/{rest:path}`, link it from `frontend/login.html`, and verify `tests/contract/test_frontend_mounts.py` if any top-level route changes — or isolate `/login` rules in a small `@scope` block to leave `app.css` consumers untouched) and relocate shared cross-applet widget styles (`settings-panel`, `carried-bar`, `preset-bar`, `sysprompt`, `sheet-dialog`) into `@layer primitives` / `@layer shell` so `@layer applet` holds only per-applet `@scope` stylesheets.
- [ ] Audit `frontend/applets/loom/loom.css` (1,771 lines) and `frontend/applets/chat/chat.css` (1,076 lines) for duplicated button/badge/dialog/empty-state rules that belong in `frontend/css/primitives.css`.
- [ ] Sync [../../wiki/frontend_core.md](../../wiki/frontend_core.md), [../../../frontend/DESIGN.md](../../../frontend/DESIGN.md), and [../../rules/frontend.md](../../rules/frontend.md) with the finalized `core/ui/*` primitives, `frontend/PRIMITIVES.md`, and `test_frontend_js_invariants.py`.
- **Gate:** `pytest tests/unit/test_css_token_contrast.py tests/unit/test_frontend_css_invariants.py tests/unit/test_frontend_js_invariants.py tests/unit/test_docs_hygiene.py tests/contract/test_frontend_mounts.py`, `scripts/vendor_frontend.py --verify`, and live `tests/e2e/run.mjs` (desktop + mobile checks).

## Exit Rule

When Waves 0–4 complete, delete this file (`git rm docs/project/active/frontend-unification.md`), remove its row from `docs/project/CURRENT.md`, move any consciously deferred items to [../BACKLOG.md](../BACKLOG.md), and record the closing summary in `CHANGELOG.md`.
