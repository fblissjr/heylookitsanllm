# Frontend Primitives & Golden Path (`frontend/`)

Developer reference (not mounted at the web root — mirrors [DESIGN.md](./DESIGN.md)). Read this before adding an applet, dialog, model picker, global listener, or shared widget so new code reuses the canonical v4 primitives instead of copying legacy patterns.

Companion docs: [docs/rules/frontend.md](../docs/rules/frontend.md), [docs/wiki/frontend_core.md](../docs/wiki/frontend_core.md), and [docs/architecture/sharp_edges/frontend.md](../docs/architecture/sharp_edges/frontend.md).

## 1. Three-Layer Directory Contract

| Layer | Path | What belongs here |
| :--- | :--- | :--- |
| **Shell & shared UI** | `frontend/core/` & `frontend/core/ui/` | Applet shell (`shell.js`), lifecycle (`applet.js`), reactive residency store (`server.js`), modal drawer (`drawer.js`), switcher (`switcher.js`), and reusable DOM widgets (`core/ui/settings-panel.js`). Planned Wave 2A additions: `core/ui/{dialog,model-picker,document-settings}.js`. |
| **Headless logic & clients** | `frontend/js/` | Zero-DOM or Node-testable modules (`api.js`, `streaming.js`, `settings.js`, `storage.js`, `markdown.js`, `markdown-stream.js`, `tail-follow.js`, `preset-io.js`, `preset-assist.js`, `audio-client.js`, `embed-kit.js`, `image-prep.js`, `utils.js`). Legacy shared DOM sections (`preset-bar.js`, `prompt-section.js`, `model-config.js`, `load-panel.js`) stay here until touched. |
| **Vertical applet slice** | `frontend/applets/<id>/` | `manifest.json` (`"id": "<id>"`), `index.js` (`createApplet`), `<id>.css` wrapped in `@layer applet { @scope (.applet[data-applet="<id>"]) { ... } }`, and feature submodules wired through a circular-import-free `ctx.<id>` facade. |

## 2. Capability Map ("Need X -> Import Y")

| Need | Import / API | Module |
| :--- | :--- | :--- |
| Applet lifecycle, `keepAlive` (`onSuspend`/`onActivate`), abort signal, coalesced hide/resume, throttles | `createApplet`, `ctx.signal`, `ctx.linkedController()`, `ctx.onHide`, `ctx.onResume`, `ctx.throttle`, `ctx.throttleTime`, `ctx.onTeardown` | `core/applet.js` |
| Reactive models, `/v1/admin/models` residency, presets cache (zero polling) | `ctx.server.getModels`, `getAdminModels`, `getPresets`, `on('admin', ...)` | `core/server.js` |
| Top bar slot, busy dot, Settings drawer | `ctx.shell.setHeader`, `setBusy`, `setSettingsBadge`, `registerDrawer`, `openDrawer` | `core/shell.js` |
| Isolated per-applet sampler state, `PARAM_META`, new-doc carry & reset bar | `createSettingsBag`, `PARAM_META`, `carrySamplerParamsForNewDoc`, `createCarriedBar`, `droppedNote`, `rowModel`, `rowThinking` | `js/settings.js` |
| Settings panel controls bound to a `SettingsBag` | `createSettingsPanel` | `core/ui/settings-panel.js` |
| Preset Recipe Card, provenance, Save/Overwrite sheet | `createPresetBar`, `paintPresetChip` | `js/preset-bar.js` |
| System prompt editor & system media strip | `createPromptSection`, `createSystemMediaStrip` | `js/prompt-section.js` |
| Streaming SSE (CRLF/LF, retry, EOF flush) | `streamTypedSSE` | `js/streaming.js` |
| Safe markdown & incremental open-fence streaming | `markdown.js`, `MarkdownStream` | `js/markdown.js`, `js/markdown-stream.js` |
| Streaming tail scroll-follow (touch/momentum aware) | `createTailFollower` | `js/tail-follow.js` |
| DOM builder, 2-tap armed confirm, unload guard, dialog light-dismiss, debounce, status | `createEl`, `armedConfirm`, `createUnloadGuard`, `wireDialogLightDismiss`, `debounce`, `autoGrow`, `setStatus` | `js/utils.js` |
| Browser persistence (`localStorage` / `IndexedDB`) | `STORAGE_REGISTRY` (never call `localStorage`/`indexedDB` directly) | `js/storage.js` |
| Keyboard shortcuts modal | `hotkeys.js` | `js/hotkeys.js` |

## 3. Golden-Path Applet Skeleton

```js
import { createApplet } from '../../core/applet.js';
import { createEl } from '../../js/utils.js';

export default createApplet({
  async setup(ctx) {
    const s = ctx.state;
    s.models = [];

    const root = createEl('section', { class: 'my-applet' });
    ctx.el.replaceChildren(root);

    // Non-sampler applets explicitly hide the drawer's sampler section.
    ctx.onTeardown(ctx.shell.registerDrawer({ samplers: 'hidden' }));

    // Global listeners must carry `{ signal: ctx.signal }` so keepAlive/teardown never leaks.
    ctx.onResume(() => {
      if (!ctx.active || !ctx.alive) return;
      refresh(ctx);
    });
    ctx.onHide(() => {
      // Flush debounced writers via keepalive before the page unloads.
    });

    await refresh(ctx);
  },
});

async function refresh(ctx) {
  const models = await ctx.server.getModels({ signal: ctx.signal });
  if (!ctx.alive || !ctx.active) return;
  ctx.state.models = models;
}
```

## 4. iOS Safari, CSS & Automated Guard Checklist

- **Colors & layers:** Use OKLCH `light-dark()` tokens from `css/tokens.css` only (zero color literals elsewhere). Enforced by `tests/unit/test_css_token_contrast.py`.
- **Scrolling, hover & touch:** One allowlisted vertical scroller per pane with `overflow-anchor: none`; gate all `:hover` rules in `@media (hover: hover)`; gate 44px touch-height rules on `@media (pointer: coarse), (hover: none)`. Body-mounted `<dialog>` CSS must live in `css/app.css` or `css/shell.css`, never inside `@scope (.applet[...])`. Enforced by `tests/unit/test_frontend_css_invariants.py`.
- **Dialog dismiss safety:** Dirty/editor sheets (`cfg-tmpl-sheet`, `sysprompt-sheet`) use `closedby="closerequest"`; read-only/picker modals use `closedby="any"` + `wireDialogLightDismiss`.
- **Lifecycle & anti-drift:** Never hand-wire `visibilitychange`/`pagehide`/`pageshow`, never hardcode viewport breakpoints inside `frontend/applets/`, never re-declare local sampler key arrays/sets outside `js/settings.js`, and pass `{ signal: ctx.signal }` on global listeners. Enforced by `tests/unit/test_frontend_js_invariants.py`.
- **Storage & routes:** All browser storage goes through `js/storage.js` (`tests/unit/test_frontend_storage_guard.py`). New top-level static assets require explicit routes in `src/heylook_llm/frontend_static.py` (`tests/contract/test_frontend_mounts.py`); applets under `frontend/applets/<id>/` auto-discover from `manifest.json`.
- **Verification commands:**
  - `node --test tests/e2e/*.test.mjs` (browser-free JS unit & contract suite)
  - `.venv/bin/pytest tests/unit/test_frontend_js_invariants.py tests/unit/test_frontend_css_invariants.py tests/unit/test_css_token_contrast.py tests/unit/test_frontend_storage_guard.py tests/contract/test_frontend_mounts.py -v`
  - `E2E_MODEL=<id> node tests/e2e/run.mjs` (live Chrome CDP E2E)
