# The app shell and applet lifecycle

last updated: 2026-12-20

This page maps what every applet stands on: the document and how it is served, the v4 unified shell (`frontend/core/shell.js`), the `createApplet` lifecycle (`frontend/core/applet.js`), the reactive server store (`frontend/core/server.js`), the swipe-native Applet Switcher (`frontend/core/switcher.js`), the top-layer Settings Drawer (`frontend/core/drawer.js`), the JSON API layer (`frontend/js/api.js`), sign in and sign out, unified browser storage (`frontend/js/storage.js`), keyboard shortcuts (`frontend/js/hotkeys.js`), and the shared primitives in `frontend/js/utils.js`. It starts at the browser's first request for `/` and stops at each applet's `setup(ctx)`: what an applet does inside its setup, and what it contributes to the drawer, is mapped on that applet's own sheet. The overview this sits below is [frontend_core.md](../frontend_core.md); the history behind the rules is in [sharp_edges/frontend.md](../../architecture/sharp_edges/frontend.md).

## Files and what each owns

| File | Owns |
|---|---|
| `frontend/index.html` | The document: `color-scheme` and `theme-color` metas before the stylesheets, `<base href="/">`, icon, manifest and Home Screen links, layered CSS links (`tokens.css`, `primitives.css`, `shell.css`, `app.css`), `modulepreload` hints, and the empty shell (`#app` holding `header#shell-bar` with `#shell-switcher-btn`, `#shell-quick-nav`, `#shell-header-slot`, `#shell-gear-btn`, and `main#main`). Loads `js/app.js` as a module. |
| `frontend/login.html` | The sign-in document, served by the server with `<!--LOGIN_ERROR-->` replaced. Loads `tokens.css`, `primitives.css`, `app.css`, `icon.svg`, and `js/login.js` only. |
| `frontend/manifest.json` | The Home Screen app manifest: `start_url` `/#/chat`, `display` `standalone`, dark Lamplight `--surface`/`--bg` colours (verified by `test_css_token_contrast.py`), `/apple-touch-icon.png`. |
| `frontend/js/app.js` | Four-line entry point calling `mountShell()` from `core/shell.js`. |
| `frontend/core/shell.js` | `mountShell`: boot storage sweep, drawer/hotkeys/server wiring, `/v1/ui/applets` catalog fetch, desktop quick-nav (`renderQuickNav`), hash parsing (`parseHash`, `buildHash`), lazy scoped stylesheet loader (`ensureStyle`), View Transition wrapper (`runTransition`), `keepAlive` suspend/reactivate cache (`mountedEntries`), entry-scoped disposal (`disposeEntry`, `leaveEntry`), cross-applet `bus` (`open`, `navigate`, `on`, `emit`), viewport/input oracle (`isCompact`, `isPhoneLandscape`, `isTouch`, `isFinePointer`, `prefersReducedMotion`, `onLayoutChange`), `makeHost` (incl. `setHeader`, `setSettingsBadge`, and oracle methods), `navigate`, and `staleModuleHint`. |
| `frontend/core/applet.js` | `createApplet`: the single lifecycle implementation (`mount`, `suspend`, `activate`, `unmount`, per-mount `dispose`, and the `ctx` object with `el`, `state`, `signal`, `alive`, `active`, `manifest`, `intent`, `shell` (`setHeader`, `setSettingsBadge`, `openDrawer`, `registerDrawer`, `setBusy`, plus viewport/input oracle), `bus`, `server`, `onTeardown`, `onSuspend`, `onActivate`, `guard`, `throttle`, `throttleTime`, `linkedController`, `listen`, `onKey`, `onHide`, `onResume`). |
| `frontend/core/drawer.js` | Top-layer `<dialog class="drawer">` singleton: `mountDrawer`, `setActiveApplet`, `registerSettings` (keyed per `appletId` in `contributions`), `requestRebuild` (with `isEditingInDrawer` focus + open body-mounted `.sysprompt-sheet[open]`/`.preset-picker-dialog[open]` guard), `openSettings(opener, opts)` (supports `{ tab }`), `closeSettings` (respects `e.defaultPrevented` and nested open dialogs/popovers including `.knob-help-popover`), `render` (mounting either optional per-applet `tabs` with `activeTabs` memory, WAI-ARIA roving `tabindex`/arrow keys, and mounted `[hidden]` tabpanels, or flat `sections`/`createSettingsPanel` with optional starter presets, plus session `Sign out`). |
| `frontend/core/ui/{settings-panel,dialog,model-picker,document-settings,knob-help}.js` | Shared reusable DOM widgets: bag-bound `createSettingsPanel`, `<dialog>` factories (`createSheetDialog` `closedby="closerequest"` vs `openModalDialog` `closedby="any"` + `wireDialogLightDismiss`), reactive `createModelPicker` + `drawerModelProps`, orchestration-only `createDocumentSettings`, and schema-driven `?` contextual sampler help (`createKnobHelpTrigger`, `buildKnobHelpBody`, `hasKnobHelp`). |
| `frontend/core/switcher.js` | Swipe-native `<dialog id="applet-switcher">` (`createAppletSwitcher`): horizontal CSS scroll-snap with `IntersectionObserver` swipe-dismissal, `Cmd/Ctrl-K` auto-focused search filter, keyboard arrow/Enter selection across Create / Inspect / System groups, live resident-model status from `core/server.js`, busy badges, capability badges, and footer shortcuts/Sign out. |
| `frontend/core/server.js` | `createServerStore` (`server` singleton): `EventTarget`-backed reactive cache for `/v1/models` and `/v1/admin/models` (`FRESH_MS = 5000`, in-flight promise deduplication with per-caller `raceAbort`), `loadedIds`, `busyApplets`, `hasSession`, `supportsApplet`, and `startAutoSync()` on `visibilitychange`/`pageshow` with zero timer polling. |
| `frontend/js/api.js` | `request`, `httpError`, `requestId`, the route table `ROUTES` and generated `api` object (`makeCall`, `pathArity`), the session flag (`markSession`, `hasActiveSession`, `onSessionChange`), and `logoutSession`. |
| `frontend/js/storage.js` | `STORAGE_KEYS`, `STORAGE_REGISTRY`, `lsRead`, `lsWrite`, `RETIRED_KEYS`, `MOVED_KEYS`, `RETIRED_DATABASES`, `sweepRetiredStorage`. The only module allowed to touch browser storage (`tests/unit/test_frontend_storage_guard.py`). |
| `frontend/js/hotkeys.js` | The keyboard shortcuts `<dialog>` (`mountHotkeysModal`, `SHORTCUT_ROWS`) and per-applet Escape / submit chord registration (`registerPageHotkeys`, `isModalOpen`, `isEditableTarget`). |
| `frontend/js/utils.js` | `createEl`, `throttleToFrame`, `throttleToInterval`, `createUnloadGuard`, `setStatus`, `fillOptions`, `causeWords`, `formatBytes`, `formatTokens`, `debounce`, `autoGrow`, `dismissPaneOnOutsideClick`, `armedConfirm`; re-exports `lsRead`, `lsWrite`, `sweepRetiredStorage` from `storage.js`. |
| `frontend/js/login.js` | Progressive enhancement of the sign-in form: Show/Hide, error clearing, JSON submit that preserves the URL hash. |
| `src/heylook_llm/frontend_static.py` | `discover_applets` (`GET /v1/ui/applets`), `mount_frontend` (explicit routes only, `/loom` and `/loom.html` `307 -> /#/loom`, no SPA catch-all), `_serve` (path traversal and NUL-byte guard, 404), `_file_response` (`no-cache`, per-encoding ETag, sync gzip, 304). |
| `src/heylook_llm/auth.py` | `AccessGateMiddleware` (Origin/`Sec-Fetch-Site` CSRF guard, credentials, `x-heylook-session`, 401 shapes), `EXEMPT_ROUTES`, `SessionStore`, `render_login_html`, `_wants_html_login`, cookie formatting. |
| `src/heylook_llm/auth_api.py` | `GET`/`HEAD /login` (`login_page`), `POST /login` (`login_submit`), `POST /logout` (`logout_submit`), `_prefers_json`. |

## State

| Name | Where it lives | Written by | Read by | Reset when |
|---|---|---|---|---|
| `navToken` | `core/shell.js` `mountShell` closure | `navigate`, incremented on every call | `navigate`, after every `await` | Never; monotonically increases. |
| `registry` | `core/shell.js` (`Map` id -> manifest) | `mountShell` after `fetchApplets()` | `navigate`, `bus.open` | Page reload. |
| `mountedEntries` | `core/shell.js` (`Map` id -> entry) | `navigate` (after a `keepAlive` applet finishes mounting) | `navigate` (reactivation), `leaveEntry` (eviction guard) | Evicted in `leaveEntry` only when `mountedEntries.get(entry.id) === entry`. |
| `activeEntry` | `core/shell.js` | `navigate` | `makeHost` (`setHeader`), `refreshBusyDot`, `navigate` | Set null before `leaveEntry(previous)` and on mount error. |
| `pendingIntent` | `core/shell.js` | `bus.open(targetId, intent)` | `navigate` | Consumed and nulled on the next `navigate()`. |
| `loadedStyles` | `core/shell.js` module `Set` | `ensureStyle` | `ensureStyle` | Page reload. |
| `data-mounted` on `#main` | DOM | `navigate`, after mount/activate settles for the current `navToken` | `tests/e2e/run.mjs` `route` | Deleted before each new mount or reactivation. |
| `current`, `mine` (`ctx`, `controller`, `cleanups`, `suspendHooks`, `activateHooks`, `disposed`) | `core/applet.js` closure per applet | `mount`, `dispose`, `suspend`, `activate` | `dispose`, applet handlers (`ctx.alive`, `ctx.active`) | `dispose(mine)` marks `mine.disposed = true`, clears `current` only if `current === mine`, sets `ctx.active = false` and `ctx.alive = false`, aborts `controller`, runs `cleanups` in reverse, and awaits `spec.teardown`. |
| `contributions`, `activeAppletId`, `isOpen`, `lastOpener` | `core/drawer.js` module scope | `setActiveApplet`, `registerSettings`, `openSettings`, `finishClose` | `currentContribution`, `render`, `requestRebuild` | `registerSettings` returns an unsubscribe that deletes only if the same contribution is still stored; `finishClose` clears `isOpen` and restores focus to `lastOpener`. |
| `busyMap`, `activeId`, `canSwipeClose` | `core/switcher.js` closure | `setBusy`, `setActive`, `open`, `close`, `IntersectionObserver` | `renderList`, `renderServerStatus`, `hasAnyBusy` | `busyMap` clears per-applet when `setBusy(id, false)` fires; `canSwipeClose` resets on `finishClose`. |
| `models`, `adminModels`, `loadedIds`, `busyApplets`, `session` | `core/server.js` closure | `applyModels`, `applyAdminModels`, `updateAdminRow`, `setAppletBusy`, `onSessionChange` | All applets via `ctx.server`, `core/switcher.js` | Refreshed on demand (`force: true`) or on `visibilitychange`/`pageshow` resume. |
| `activeSession`, `sessionListeners` | `js/api.js` module | `markSession` (true on `x-heylook-session` response header; false on 401 `auth_required` or `logoutSession`) | `hasActiveSession` (`core/drawer.js`, `core/switcher.js`, `applets/perf/index.js`) | False at every document load. |
| `unloadGuards` | `js/utils.js` module | `createUnloadGuard` setter and teardown cleanup | `beforeunload` handler | Reaches zero when every guard is disarmed or torn down. |
| `heylook_session` cookie & `SessionStore` | Browser cookie jar (`HttpOnly`) & server memory (`auth.py`) | `POST /login` | `AccessGateMiddleware` on every request | `POST /logout`, invalid-cookie 401 (`Max-Age=0`), expiry (`SESSION_TTL_SECONDS`), eviction past `MAX_ACTIVE_SESSIONS`, key rotation, or server restart. |

## Entry points

| What the user or browser does | Handler (file, function) | Flow |
|---|---|---|
| Loads `/` | `frontend_static.py` -> `index.html` -> `js/app.js` -> `core/shell.js` `mountShell` | Cold boot |
| Loads `/loom` or `/loom.html` | `frontend_static.py` (`307 -> /#/loom`) -> `mountShell` | Cold boot |
| Changes hash, clicks switcher item, clicks quick-nav link, or calls `ctx.bus.open` | `window` `hashchange` -> `core/shell.js` `navigate` | Route change & `keepAlive` |
| Presses `Cmd/Ctrl-K` or taps `#shell-switcher-btn` | `core/switcher.js` `open` | Applet Switcher |
| Taps `#shell-gear-btn` or calls `ctx.shell.openDrawer` | `core/drawer.js` `openSettings` | Settings Drawer |
| Calls `api.*` | `js/api.js` `request` | API call & session tracking |
| Submits `/login` or clicks `Sign out` | `js/login.js` -> `auth_api.py` `login_submit` / `js/api.js` `logoutSession` | Sign in & Sign out |
| Backgrounds or resumes the tab (or bfcache `pagehide`/`pageshow`) | `core/applet.js` `onHide`/`onResume`, `core/server.js` `startAutoSync` | Hide & Resume |
| Presses `?` or `Escape` | `js/hotkeys.js` `mountHotkeysModal` / `registerPageHotkeys` | Hotkeys |

## Flows

### Cold boot & applet discovery

1. The browser requests `/`. `frontend_static.py` serves `frontend/index.html` with `Cache-Control: no-cache`, per-encoding ETag, and sync gzip. `<meta name="color-scheme">` and `<meta name="theme-color">` sit before `<link rel="stylesheet">` so first paint matches the system scheme without a light flash.
2. `js/app.js` calls `mountShell()` in `core/shell.js`.
3. `mountShell()` runs `sweepRetiredStorage()` (`js/storage.js`) to migrate renamed `localStorage` keys and delete retired keys/IndexedDB databases.
4. `mountShell()` mounts the modal Settings Drawer (`drawer.mountDrawer({ triggerBtn: gearBtn })`), mounts the `?` keyboard shortcuts dialog (`mountHotkeysModal()`), creates the Applet Switcher (`createAppletSwitcher`), and wires `server.startAutoSync()`.
5. `fetchApplets()` requests `GET /v1/ui/applets` (`cache: 'no-cache'`). On `401`, it redirects to `/login`. On success, `frontend_static.py`'s `discover_applets()` returns every `frontend/applets/*/manifest.json` sorted by group (`create` -> `inspect` -> `system`) and `order`, with `entry` and `styles` resolved to `/applets/<id>/...`.
6. `mountShell()` populates `registry`, feeds the catalog to `switcher.setApplets(applets)` and `renderQuickNav()`, wires the `hashchange` listener, awaits the initial `navigate()`, and triggers a non-blocking `server.refresh({ force: false })`.

### Route change, lazy CSS, View Transitions & `keepAlive`

1. `navigate()` parses `location.hash` (`parseHash`), defaults unknown or empty routes to `chat`, merges any `pendingIntent` from `ctx.bus.open()`, increments `navToken`, and closes the switcher instantly.
2. **Same-applet reactivation:** if `activeEntry` is already mounted for `manifest.id`, `navigate()` awaits `activeEntry.instance.activate?.(intent)` in place and re-stamps `main.dataset.mounted = manifest.id`.
3. **Leaving the previous applet (`leaveEntry`):**
   - If `previous.manifest.keepAlive && previous.mounted`: calls `previous.instance.suspend?.()`, sets `previous.pane.hidden = true` and `previous.pane.inert = true`, and keeps the pane and its live state in `mountedEntries`.
   - Otherwise: awaits `disposeEntry(previous)` (calling `previous.dispose()` handed back via `onMountHandle`, never blindly calling the singleton's `unmount()` if `mount` was never entered), removes `previous.pane`, and deletes `mountedEntries.get(previous.id)` only if it still points to `previous`.
4. `navigate()` updates `document.title`, the switcher label, active nav highlight, `drawer.setActiveApplet(manifest.id)`, and the shell busy dot.
5. **Reactivating a cached `keepAlive` applet:** if `mountedEntries.get(manifest.id)` exists and is mounted, `navigate()` clears `main.dataset.mounted`, restores `pane.hidden = false` / `pane.inert = false`, `entry.headerNodes`, and `entry.settingsBadge` inside `runTransition()`, awaits `cached.instance.activate?.(intent)`, and stamps `main.dataset.mounted = manifest.id` if `navToken` is still current.
6. **Fresh mount:**
   - Awaits `Promise.all(manifest.styles.map(ensureStyle))` so the applet's `@layer applet { @scope (.applet[data-applet="<id>"]) { ... } }` stylesheet is loaded before first paint.
   - Dynamically imports `manifest.entry` (`await import(manifest.entry)`), verifying `mod.default.mount`.
   - Creates `<div class="applet-pane applet" data-applet="<id>" data-layout="<layout>">`, appends it inside `runTransition()`, and awaits `instance.mount(pane, makeHost(entry, intent))`.
   - Checks `token !== navToken` after every `await`; if superseded mid-mount, calls `await disposeEntry(entry)` and removes `pane` without touching any newer mount of the same applet.
   - Records `entry.mounted = true`, stores `entry` in `mountedEntries` when `manifest.keepAlive`, and sets `main.dataset.mounted = manifest.id`.
   - On any thrown error, removes the failed pane and renders an inline `.error-note` (adding `staleModuleHint(err)` if the error matches a stale cached module mismatch) while leaving navigation working.

### `createApplet` lifecycle (`core/applet.js`)

1. `mount(el, host)` creates a fresh `AbortController`, `cleanups`, `suspendHooks`, `activateHooks`, and `ctx` (`alive: true`, `active: true`, `state: {}`, `signal`, `shell`, `bus`, `server`, `onTeardown`, `onSuspend`, `onActivate`, `guard`, `throttle`, `throttleTime`, `linkedController`, `onHide`, `onResume`).
2. It creates a mount record `mine` and an idempotent `disposeMine = () => dispose(mine)`, sets `current = mine`, and passes `disposeMine` to `host.onMountHandle?.(disposeMine)` **before** awaiting `spec.setup(ctx)`. If a fast `A -> B -> A` navigation supersedes `mine` while `setup` is still awaiting, `shell.js` calls `mine`'s own `disposeMine()`, which tears down only `mine` and leaves `current` alone when `current !== mine`.
3. `suspend()` flips `ctx.active = false` (while `ctx.alive` stays `true`) and runs registered `onSuspend` hooks and `spec.suspend?.(ctx)`. Any async start that can outlive a navigation tap (such as a microphone permission prompt) checks **both** `ctx.alive && ctx.active`.
4. `activate(intent)` updates `ctx.intent`, flips `ctx.active = true`, and awaits registered `onActivate` hooks and `spec.activate?.(ctx, ctx.intent, { wasActive })`.
5. `onHide(fn)` binds both `visibilitychange` (`hidden`) and `pagehide`; `onResume(fn)` binds both `visibilitychange` (`visible`) and `pageshow` (`e.persisted`). Both attach to a `linkedController()` that aborts automatically on `dispose`.

### Reactive server store (`core/server.js`)

- `getModels({ force, signal })` and `getAdminModels({ force, signal })` serve cached arrays within `FRESH_MS` (5 seconds) unless `force: true`. Concurrent callers share one in-flight promise wrapped in per-caller `raceAbort(promise, signal)` so aborting one applet's mount does not cancel another consumer's fetch.
- `startAutoSync()` subscribes to `onSessionChange` and refreshes models + admin residency on `visibilitychange` (`visible`) and `pageshow` (`e.persisted`). There is no polling interval.
- `setAppletBusy(id, busy, label)` tracks active work across applets (driving the shell's busy dot and switcher badges); `supportsApplet(manifest)` checks `requiresCapabilities` once models have loaded.

### Applet Switcher (`core/switcher.js`) & Settings Drawer (`core/drawer.js`)

- **Switcher:** a top-layer `<dialog id="applet-switcher">` containing a horizontal scroll-snap `.switcher-scroller`. On touch, swiping the sheet off to the left triggers `IntersectionObserver` (`intersectionRatio === 0`) to close cleanly without relying on `scrollsnapchange`. On desktop, `Cmd/Ctrl-K` opens and focuses `#switcher-search` for instant filtering + Arrow/Enter navigation; on coarse touch taps, focus lands on `Close` so the iOS keyboard does not pop up uninvited.
- **Settings Drawer:** a top-layer `<dialog class="drawer" closedby="any">` mounted on `document.body`. Contributions are stored in `contributions` keyed by `appletId` (so `keepAlive` applets retain their registration across switches). Contributions may declare `tabs(samplersPanel)` (rendered as a `role="tablist"` with per-applet `activeTabs` memory; all `role="tabpanel"` nodes stay mounted with `[hidden]` on inactive tabs, and `openSettings(opener, { tab })` jumps straight to a tab). `requestRebuild()` skips re-rendering while focus is inside `.drawer__body` or while a body-mounted `.sysprompt-sheet[open]` or `.preset-picker-dialog[open]` is open (`isEditingInDrawer`) unless `force: true`. `openSettings()` focuses `closeBtn` (outside `.drawer__body`) before calling `onOpen()`, preventing initial async refreshes from being blocked by the editing guard. Applets signal active overrides or presets via `ctx.shell.setSettingsBadge(active, title)` (which adds `.shell-gear-btn--active` on `#shell-gear-btn`, restored on `keepAlive` reactivation and cleared on leave). Pressing `Escape` or tapping the backdrop runs `closeSettings()`, which blurs active inputs (flushing `change` handlers), clears `.drawer__body`, closes the dialog, and restores focus to `lastOpener`.

### API layer (`js/api.js`), Access gate & Sign in / Sign out

- `request(path, opts)` sends JSON requests with `credentials: 'same-origin'`, watches the `x-heylook-session` response header to call `markSession(true)`, and converts non-2xx responses via `httpError(res)`. On `401` with `error.code === 'auth_required'`, it marks the session inactive and redirects browser navigations to `/login`.
- `login.js` progressively enhances `/login` (Show/Hide toggle, error clearing, JSON `POST /login` preserving `location.hash`). `logoutSession()` first runs every hide hook registered through `ctx.onHide` (which also registers it with `onBeforeLogout`) and waits for their writes, up to a short cap, while the session cookie still works. It then posts to `/logout`, clears `activeSession`, and navigates to `/login`.
- `AccessGateMiddleware` (`auth.py`) always enforces `frame-ancestors 'self'`, `X-Frame-Options: SAMEORIGIN`, and `Origin`/`Sec-Fetch-Site` checks on state-changing requests; when a key is configured (`HEYLOOK_API_KEY` or mode-0600 `~/.heylook/api_key`), every route except `EXEMPT_ROUTES` (`/login`, `/health`, and the login page's static assets) requires `x-api-key`, `Authorization: Bearer`, or a valid `heylook_session` cookie.

## Requests

| Route | Caller | Purpose |
|---|---|---|
| `GET /v1/ui/applets` | `core/shell.js` `fetchApplets` | Discover installed applet manifests, groups, entries, and stylesheets |
| `GET /v1/models` | `core/server.js` `getModels` | Served model roster and capabilities |
| `GET /v1/admin/models` | `core/server.js` `getAdminModels` | Residency (`loaded`), config, and engine contract |
| `POST /login` | `js/login.js` | Establish `HttpOnly` `heylook_session` cookie |
| `POST /logout` | `js/api.js` `logoutSession` | Revoke session and clear cookie |

## Invariants

- **Entry-scoped disposal:** `shell.js` tears down an applet via `entry.dispose` (`host.onMountHandle`), never `instance.unmount()` on an entry that never entered `mount`, so a superseded navigation cannot kill a newer mount of the same singleton (`tests/e2e/run.mjs` + `core/applet.js`).
- **KeepAlive eviction guard:** `leaveEntry` removes `entry.id` from `mountedEntries` only when `mountedEntries.get(entry.id) === entry`.
- **Single storage module:** all `localStorage`, `sessionStorage`, and `indexedDB` access lives in `frontend/js/storage.js` (`tests/unit/test_frontend_storage_guard.py`).
- **Zero color literals outside `tokens.css` `:root`:** enforced across all core and applet stylesheets (`tests/unit/test_css_token_contrast.py`).
- **No SPA catch-all & unserved developer docs:** unknown paths return 404 on every HTTP method, and `frontend/DESIGN.md` / `frontend/PRIMITIVES.md` are never served at `/` (`tests/contract/test_frontend_mounts.py`).
- **JS lifecycle & anti-drift invariants:** no raw `visibilitychange`/`pagehide`/`pageshow` listeners outside `core/{applet,server}.js`, no hardcoded breakpoint `matchMedia` or local sampler-key lists in applets, and global listeners pass `{ signal: ctx.signal }` (`tests/unit/test_frontend_js_invariants.py`).

## Calls into other areas

| Target | Mapped in |
|---|---|
| Chat applet (`applets/chat/*`), system prompt, preset bar, settings panel | [chat.md](chat.md) |
| Models applet & config editor (`applets/models/index.js`, `js/model-config.js`) | [models-and-config.md](models-and-config.md) |
| Presets & Perf applets (`applets/presets/index.js`, `applets/perf/index.js`) | [presets-and-perf.md](presets-and-perf.md) |
| Embeddings applet (`applets/embeddings/index.js`, `js/embed-kit.js`) | [embeddings.md](embeddings.md) |
| Architecture overview & design tokens | [frontend_core.md](../frontend_core.md), [DESIGN.md](../../../frontend/DESIGN.md) |
