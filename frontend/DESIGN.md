# heylook Frontend Design Language & Applet Architecture (v4)

Last updated: 2026-12-20

Design system, platform architecture, and mobile-first UX invariants for `frontend/`. Product context and anti-references live in repo-root [PRODUCT.md](../PRODUCT.md) and [VISION.md](../VISION.md).

One sentence: **mobile-first, warm-minimal, zero-build applet platform for one person's local inference server—one shell on iPhone and Mac, zero framework or polyfill weight.**

---

## 0. Browser Support Policy & Technology Floor

**Target browsers (sole owner):**
- **iPhone 17 Pro — iOS Safari / WebKit 27.2+** (Safari and Home Screen standalone PWA) — **primary surface**
- **macOS 27.x — Google Chrome** — **secondary surface**

**Zero polyfills. Zero build step. Zero framework.**
- Native platform primitives are used directly without third-party polyfill packages: `<dialog>` (`closedby="any"` with lightweight Safari backdrop-click fallback), `[popover="auto"|"manual"]`, CSS Anchor Positioning (`anchor()`, `position-area`, `position-try-fallbacks`), Container Queries (`container-type: inline-size`), CSS Cascade Layers (`@layer`), CSS `@scope`, native nesting, `:has()`, `light-dark()`, OKLCH, Same-Document View Transitions (`document.startViewTransition()`), Scroll-Driven Animations (`animation-timeline: scroll()` / `view()`), CSS Scroll-Snap, `inert`, `@starting-style`, and `transition-behavior: allow-discrete`. Routing stays on native hash URLs (`#/applet`).
- Only use lightweight inline feature-detection (<= 20 lines, zero dependencies) where WebKit still diverges from Chromium (e.g. `onscrollsnapchange` -> `IntersectionObserver`, `scroll-initial-target` -> 2-rAF snap init).
- External JS dependencies remain strictly minimal and vendored under `frontend/js/vendor/` (`marked`, `DOMPurify`), pinned by `vendor.json`.
- If a future experimental applet truly requires a compiled third-party library (e.g. WebGL/graph engine), that single applet may ship a pre-built ES module inside `frontend/applets/<id>/` while the shell and core remain 100% zero-build vanilla JS.

---

## 1. Visual Tokens & CSS Layer Architecture

### 1.1. Cascade Layers & Isolation

Core styles declare an explicit layer order upfront in `frontend/css/tokens.css` (and `primitives.css`, `shell.css`):

```css
@layer reset, tokens, primitives, shell, applet, overrides;
```

- **`tokens`**: `:root` OKLCH color pairs, typography, spacing, radii, motion. Nothing else.
- **`primitives`**: Shared controls (`.btn`, `.input`, `.chip`, `.data-chip`), native overlays (`<dialog>`, `[popover]`), `@container` layout helpers, plus shared cross-applet widget styles in `frontend/css/app.css` (`settings-panel`, `knob-help`, `preset-bar`, `carried-bar`, `sysprompt-card`, `engine-panel`, `cfg-section`).
- **`shell`**: The unified top bar, swipeable Applet Switcher `<dialog>`, Settings `<dialog>` drawer, View Transition animations, safe-area padding, plus body-mounted dialog/sheet styles and `@scope (.auth-page)` `/login` rules in `frontend/css/app.css`. (Keeping `/login` rules inside `app.css` preserves the single Access Gate exempt stylesheet in `auth.py` while isolating them from app surfaces.)
- **`applet`**: Per-applet stylesheets (`frontend/applets/<id>/<id>.css`), loaded lazily on mount and wrapped in `@scope (.applet[data-applet="<id>"])` so applets cannot leak styles across boundaries and require no BEM namespace boilerplate.
- **`overrides`**: `[hidden] { display: none !important; }`, `@media (pointer: coarse)` touch-target and `max(16px, 1rem)` zoom-floor guarantees, and `@media (prefers-reduced-motion: reduce)` motion kill-switch.

No global `*` resets (they fight lower layers and web components). Prefer logical properties (`inline-size`, `block-size`, `margin-inline`, `padding-block`) where layout adapts cleanly.

### 1.2. Color Tokens (`light-dark()` + OKLCH, Lamplight Dark)

All color lives in `:root` as single-line `light-dark(light, dark)` OKLCH pairs (`color-scheme: light dark`), verified automatically by `tests/unit/test_css_token_contrast.py` across both themes and under `@media (prefers-contrast: more)`. **No color literals are allowed outside `:root` in core CSS or any applet stylesheet.**

| Role | Token | Light (Warm Paper) | Dark (Lamplight) |
| :--- | :--- | :--- | :--- |
| Page ground | `--bg` | Pure white (`#ffffff`) | Warm near-black (`#110f0c`) |
| Panels / bars | `--surface`, `--surface-2` | Warm paper (`#f8f6f1`); `-2` hover/code (`#f0eee6`) | One / two steps above `--bg` (`#191713`, `#24211c`) |
| Ink | `--ink`, `--ink-muted` | Espresso (`#2e281e`, `#666054`); `>= 4.5:1` | Warm cream (`#ebe7df`, `#afaaa0`); `>= 4.5:1` |
| Placeholders only | `--ink-faint` | `#858074` — never real body text | `#7e7a71` — `>= 3:1` non-text floor only |
| Hairlines | `--line`, `--line-strong` | `#e3dfd7` / `#908c82` (`--line-strong >= 3:1`) | `#2e2b26` / `#6d6860` |
| Selection glints | `--brand`, `--brand-tint` | Honey gold (`#f3c624`) / `#fdf3cd` | Honey gold (`#f3c624`) / `#392c07` |
| Actions / focus | `--accent`, `--accent-hover`, `--on-accent` | Deep bronze (`#795200` / `#643f00`), white (`#ffffff`) | Lit honey (`#e1b761` / `#eecd83`), deep brown (`#1d1406`) |
| Destructive | `--danger`, `--danger-tint` | `#b3241b` / `#ffece7` | `#f47c6c` / `#3b1c18` |
| Degraded / warning | `--warn`, `--warn-tint` | `#9a6500` / `#fff1d5` (never for refusals) | `#f2a359` / `#36210d` (distinct from `--accent`) |
| Overlay surfaces | `--scrim`, `--shadow-ink` | Low-alpha ink | Higher-alpha black |

- **`theme-color` metas** in `index.html` and `login.html` derive their `#rrggbb` hex directly from `--surface` (enforced by `test_css_token_contrast.py`) and sit before `<link rel="stylesheet">` so first paint never flashes white.
- **Type & rhythm:** System stack (`--font`) + `--mono` for numeric/token/telemetry values. Scale: `--text-xs 0.75rem`, `--text-sm 0.8125rem`, `--text-ui 0.875rem`, `--text-body 1rem`, `--text-lg 1.1875rem`. Control heights: `--ctrl-h-sm 28px`, `--ctrl-h 36px`, `--ctrl-h-touch 44px`. Radii: `--r-ctl 6px`, `--r-card 10px`, `--r-big 14px`. Spacing: `--space-N` (`N * 0.25rem`). Motion: `--t-fast 140ms var(--ease)`.
- **Typography wrapping:** `text-wrap: balance` on short headings (`h1, h2, h3`); `text-wrap: pretty` on body copy (`p, li`). Never on `*`.

---

## 2. Data-Strength Color System (Chips & Visualizers)

Scalar measurements (token probability, confidence, entropy, attention/PLE gate strength, MoE lift) encode magnitude via hue at fixed lightness and chroma so brightness never strobes:

```css
/* strength t in [0, 1] -> 25 = red .. 145 = green */
background: oklch(0.86 0.11 calc(25 + var(--t) * 120));
```

- **Fixed near-black chip ink** regardless of light/dark theme (data chips are data, not chrome).
- **Color is never the sole channel:** every chip carries a numeric label, accessible name, or `title`/popover inspector readout.
- **Visible whitespace glyphs** (`·`, `⏎`, `⇥`, `∅`) inside token microscopes so token boundaries remain honest.
- **Magnitude bars** (telemetry, cache share, expert share) use `--brand` via `color-mix()` rather than the hue ramp.

---

## 3. Selection, Pinning & Inspection Grammar

Shared across all analytical applets (`Anatomy`, `Embeddings`, `Loom` compare):

- **Selected datum:** `box-shadow: 0 0 0 2px var(--accent)` (never fill change—fills carry data).
- **Hover affordance:** `1px` `--line-strong` ring (pointer devices only).
- **Active list row:** `--brand-tint` background.
- **Pinned detail readout:** in-flow `--surface` inspector panel (beside data on wide containers, stacked or drill-down sheet on narrow containers). Click to pin; click again or press `Escape` to unpin.
- **Echo highlighting:** pinning a token/expert softly rings matching occurrences elsewhere in the view (`1px` reduced-alpha `--accent`), clearing with the pin.

---

## 4. The Mobile-First Applet Shell (One World, Zero Sidebar Rail)

There is **no separate desktop sidebar world and mobile tab world**. One minimal chrome serves both iPhone Safari and desktop Chrome, giving every applet (`Chat`, `Loom`, `Anatomy`, `Audio`, `Embeddings`, `Presets`, `Models`, `Perf`, and future tools) 100% horizontal viewport width.

### 4.1. Shell Geometry

```text
+--------------------------------------------------------------+
| [heylook / Chat ▾]    <applet header slot>        [●]  [ ⚙ ] |  <- 48px single-row top bar
+--------------------------------------------------------------+
|                                                              |
|                 <main id="applet-stage">                     |  <- container: applet / inline-size
|                   (100% width, flex: 1)                      |     100dvh - bar - safe areas
|                                                              |
+--------------------------------------------------------------+
```

- **Top bar (one `<header>` + `<nav>` landmark, padded by `env(safe-area-inset-top)`):**
  - **Left — Applet Switcher Trigger (`heylook / <Applet> ▾`):** 44px touch target on coarse pointers. Shows a subtle live activity dot when another background applet is actively streaming on the GPU.
  - **Center — Contextual Applet Slot (`ctx.shell.setHeader(nodes)`):** Owned by the active applet for its 1–2 primary actions (e.g. Chats + Model selector in `Chat`; `Write | Explore` in `Loom`; Run selector in `Anatomy`). Never overflows or wraps awkwardly; secondary controls belong in the applet's toolbar or drawer.
  - **Right — Resident Model / Activity Pill (optional compact dot) + Settings Trigger (`⚙`):** Opens the shared modal `<dialog>` Settings Drawer for the active applet's registered contribution.
- **Desktop enhancement without a second layout:** Pressing `Cmd-K` (or clicking the switcher pill) opens the same Applet Switcher with an auto-focused filter input and keyboard arrow selection. No persistent left rail stealing 220px from reading or canvas space.

### 4.2. Swipe-Native Applet Switcher (`<dialog>` Drawer)

- Implemented as a top-layer `<dialog>` with horizontal CSS scroll-snap (`scroll-snap-type: x mandatory`) and scroll-driven backdrop opacity (`animation-timeline: scroll()`), so swiping it away tracks the thumb natively at 120 Hz on iPhone ProMotion.
- Lists all discovered applets from `GET /v1/ui/applets` in three quiet groups:
  - **Create:** `Chat`, `Loom`, `Audio`
  - **Inspect:** `Anatomy`, `Embeddings`
  - **System:** `Presets`, `Models`, `Perf`
- Displays live badges from `core/server.js` (e.g. active loaded model name, `streaming` dot on `Chat`, dimmed state if `requiresCapabilities` has no served model).
- Dismisses via swipe, backdrop tap, Close button, or `Escape` (and closes automatically on route change).

### 4.3. Applet Manifest & Lifecycle Contract

Every applet lives in its own directory `frontend/applets/<id>/` containing `manifest.json`, `index.js`, and optional `<id>.css`. Adding a new applet requires **zero edits** to the shell, router, CSS core, or `frontend_static.py`.

```json
{
  "id": "loom",
  "title": "Loom",
  "short": "Loom",
  "group": "create",
  "order": 20,
  "entry": "./index.js",
  "styles": ["./loom.css"],
  "layout": "canvas",
  "keepAlive": true,
  "requiresCapabilities": ["chat"]
}
```

- **`layout`:**
  - `workspace` — standard padded or split app container (`Chat`, `Audio`, `Embeddings`, `Presets`, `Models`, `Perf`).
  - `canvas` — zero-padding edge-to-edge viewport (`Loom`, `Anatomy`, graph/spatial tools).
  - `document` — centered comfortable reading measure.
- **`keepAlive`:**
  - When `true` (`Chat`, `Loom`, `Audio`), navigating away suspends the applet (`hidden` + `inert`, fires `ctx.onSuspend()`) instead of destroying it, preserving live SSE streams, streaming audio playback, and unsaved spatial weaves. Returning triggers `ctx.onActivate()` and a smooth `document.startViewTransition()`.
  - When `false` (`Models`, `Perf`, `Presets`, `Anatomy`, `Embeddings`), navigating away runs full `unmount()` and aborts `ctx.signal`.
- **Backend mounting (`frontend_static.py`):**
  - Strictly **no catch-all route** (preserves 404 on mistyped API routes and Starlette `redirect_slashes`).
  - Scans `frontend/applets/*/manifest.json` at startup, exposes `GET /v1/ui/applets`, and serves explicit asset prefixes (`/core/{rest:path}`, `/applets/{rest:path}`, `/css/{rest:path}`, `/js/{rest:path}`) with `Cache-Control: no-cache`, per-encoding ETags (`304`), `Vary: accept-encoding`, sync gzip, and symlink/NUL-byte guards.
  - Optional backend workbench routes mount under `/api/applets/<id>/*` (automatically covered by `AccessGateMiddleware`, Host check, and CSRF), keeping `/v1/*` strictly for the core inference and store API.

---

## 5. Platform Core SDK (`frontend/core/`)

Shared capabilities live in small, focused, non-singleton ES modules:

1. **`core/applet.js` (`createApplet`):** Single applet lifecycle contract with `el`, `state`, `signal`, `alive`, `guard`, `throttle`, `throttleTime`, `linkedController`, `listen`, `onKey`, `onHide`, `onResume`, `onSuspend`, `onActivate`, `onTeardown`, `shell` (`setHeader`, `setBusy`, `setSettingsBadge`, `registerDrawer`, `openDrawer`, plus the viewport/input oracle `isCompact`, `isPhoneLandscape`, `isTouch`, `isFinePointer`, `prefersReducedMotion`, `onLayoutChange`), and `bus` (typed cross-applet navigation/handoff intents such as `bus.open('loom', { fromConversation, messageId })`).
2. **`core/server.js`:** Single `EventTarget`-backed reactive cache for `/v1/models`, `/v1/admin/models` residency, auth session state, and active GPU generation ownership across applets. Invalidates cleanly on `onResume` without polling.
3. **`core/ui/` shared DOM primitives:**
   - `settings-panel.js` (`createSettingsPanel`): **Pure controlled view over a caller-owned `SettingsBag`** (no module-global singleton cache) accepting `{ bag, caps, scope, modelDefaults, samplerDefaults, samplerSources, thinking, requestFields, disabled, idPrefix, presets, onApplyPreset }` so `Chat` and `Loom` mount identical capability-gated controls without colliding.
   - `dialog.js` (`createSheetDialog`, `openModalDialog`): Canonical `<dialog>` factories splitting `closedby="closerequest"` dirty editor sheets from `closedby="any"` + `wireDialogLightDismiss` read-only/picker modals, with safe `showModal()`, `--vvh` height caps, `hashchange` / `signal` auto-close, and fine-pointer focus restoration.
   - `model-picker.js` (`createModelPicker`, `drawerModelProps`): Reactive `<select>` factory backed by `ctx.server` plus single-callback drawer model-row projection.
   - `document-settings.js` (`createDocumentSettings`): Orchestration-only wrapper assembling `SettingsBag`, `createPresetBar`, `createPromptSection`, `createCarriedBar` + `carrySamplerParamsForNewDoc`, `reconcile(model)`, `setSettingsBadge`, and `registerDrawer` while keeping persistence and wire compilation in each applet's adapter.
   - `knob-help.js` (`createKnobHelpTrigger`, `buildKnobHelpBody`, `hasKnobHelp`): Schema-driven `?` contextual sampler help (`popover="auto"` anchored desktop popover + compact `--vvh` bottom-sheet via `openModalDialog`).
4. **`js/storage.js`:** Single sanctioned module for `localStorage` and `indexedDB` (enforced by `tests/unit/test_frontend_storage_guard.py`), backed by `STORAGE_REGISTRY` with startup retirement sweeps.
5. **Native UI & plain ES modules:** Use native `<button>`, `<dialog>`, `[popover]`, `<details>`, and CSS Anchor Positioning directly from plain ES module factories under `frontend/core/` and `frontend/js/`—no custom-element or shadow-DOM boilerplate required.

---

## 6. Truthful States, Content Honesty & Preset Rules

- **Honest states:** Slow GPU operations (model load, capture, 503 backpressure) disable only the conflicting trigger and speak in a `role="status"` mono status line; errors use `role="alert"`. Buttons never spin. Empty states name the exact action out.
- **Raw-token & tag honesty:**
  - Message edit mode always exposes raw text (never round-trip through a lossy stripped render).
  - `renderMarkdown` escapes raw HTML tags instead of letting DOMPurify silently delete tag names while keeping inner text; URL schemes are allowlisted after single-pass entity decoding, with DOMPurify as the second defense layer.
  - Analytical/interpretability surfaces (`Anatomy`) show special/control tokens (`<|im_start|>`, `<think>`, `</think>`, `<|im_end|>`) explicitly as mono chips so token position indices never drift from model reality.
- **Presets, composition & override-box contract:**
  - What a model runs is one bag (the document's own prompt + system media + samplers); applying/composing presets copies the resolved result via `POST /v1/presets/resolve` (never a live link).
  - Server-derived preset roles (zero manual tags): **Base** (`prompt_mode: "replace"` + prompt), **Lens** (`prompt_mode: "prepend" | "append"` + prompt), **Knobs** (samplers only), **Bundle** (prompt + samplers), and **Recipe** (reference `composition` stack expanded recursively by `/v1/presets/resolve`).
  - Empty preset prompt = unclaimed (never blanks an existing system prompt); layering a `Lens` never wipes an existing `Base` or knobs, and applying `Knobs` never overwrites a system prompt.
  - `bag.reconcile(model)` and `POST /v1/presets/resolve` strip capabilities and depths the selected model cannot honor and report what was dropped.
  - Destructive writes (`Overwrite X`, delete conversation/weave/preset) always sit below safe actions and use `armedConfirm` with target-drift re-arming. Composed multi-preset documents offer `Save as a new preset` and `Save stack as recipe` (never ambiguous overwrite).
- **Ephemeral-by-default persistence & trust contract:**
  - External inference API calls never persist data.
  - Chat conversations and Presets persist in `data/conversations.db`; Chat TTS playback and STT mic recordings are strictly ephemeral and never persisted.
  - Saved Audio voices (`POST /v1/audio/voices`) and Anatomy captures persist only on explicit user action. Loom weaves start ephemeral in memory (zero autosave) and support opt-in `data/loom.db` persistence with explicit `Scratchpad` vs. `Saved` state; Embeddings scratchpads stay ephemeral in memory.

---

## 7. Mobile-First, iOS Safari & Accessibility Invariants

Every applet inherits and must preserve these non-negotiable rules (tested via headless Chrome CDP with `touch: true` and real Mobile Safari via `tests/e2e/ios-sim.mjs`):

1. **Container queries over viewport media queries:** Every applet mounts inside `container: applet / inline-size`. Multi-pane applets switch between side-by-side split (`inline-size >= 56rem`) and single-pane stack drill-down / segmented view (`< 56rem`) based on their container width—so iPhone portrait, iPhone landscape, iPad split-screen, and narrow desktop windows all work identically.
2. **Touch targets & hover parity:** Minimum `24px` pointer / `44px` coarse-pointer (`@media (pointer: coarse), (hover: none)`) hit targets, enforced globally on base primitives (`.btn`, `.input`, `select`, `summary`, `[role="tab"]`, `.btn--icon`) in `primitives.css` `@layer overrides` (compact inline `.btn--sm` bars keep `::after` hit expansion). Gate all `:hover` rules under `@media (hover: hover)` so iOS taps never stick; any hover-revealed action MUST also reveal under `@media (hover: none)` and `:focus-within`. Never introduce a pointer-only interaction (drag/drop, hovercard, double-click) unless an equivalent tap path already exists.
3. **iOS Safari keyboard & viewport discipline:**
   - `core/shell.js` publishes `--vvh` (rAF-throttled `visualViewport.height`) on `:root` and `data-compact` / `data-phone-landscape` on `#app` and every `.applet-pane` (`:scope[data-compact]` inside `@scope` applets). Never use bottom floating FABs or fixed bottom tab bars that collide with composers or the home indicator.
   - Pad top/bottom/side shell edges with `env(safe-area-inset-*)` (`viewport-fit=cover`) so landscape Dynamic Island never clips controls.
   - On `@media (pointer: coarse)`, set root `font: -apple-system-body` (then re-apply `--font`) so Dynamic Type scales the UI, and enforce `font-size: max(16px, 1rem)` on every `input`, `select`, and `textarea` in `@layer overrides` to prevent iOS focus zoom without disabling pinch-zoom.
   - On `@media (hover: none)`, Return in multi-line composers inserts a newline; Send is an explicit 44px button.
4. **Input commit & iOS tab-freeze durability:**
   - Controls whose value another action reads commit on `input` (never `change` alone, since WebKit does not blur inputs on button tap).
   - Debounced writers capture `(targetId, payload)` at schedule time, flush via `keepalive` on `ctx.onHide()`, and resync from server `updated_at` on `ctx.onResume()`. Never hand-wire `visibilitychange`/`pagehide`/`pageshow` directly in an applet.
5. **Overlay hygiene & scroll ownership:**
   - Closed drawers/overlays leave the render tree (`display: none` via native `<dialog>` / `[popover]`) so iOS Safari never samples hidden fixed elements to tint system bars.
   - One vertical scroller per pane/dialog (enforced by `tests/unit/test_frontend_css_invariants.py`), always with `overflow-anchor: none`. Inside scrolling panes, use natural flow, `-webkit-line-clamp`, or horizontal-only scroll (`overflow-x: auto; overscroll-behavior-x: contain`).
   - Streaming message lists use incremental boundary rendering (`MarkdownStream` with open-fence text-node fast path), keyed DOM reconciliation (remove departing children first), `overflow-anchor: none`, and `createTailFollower()` pre-mutation scroll-bottom measurement. Never use `content-visibility: auto` on dynamic-height chat threads.
6. **Pragmatic accessibility floor:** Semantic landmarks, `<label for>` on every input, `aria-label` on icon buttons, `aria-current="page"` on active nav items, `aria-pressed` as the sole CSS hook for binary icon toggles, `inert` on background views during modals/drill-downs, `>= 4.5:1` text contrast in both themes, and full `prefers-reduced-motion` support.
