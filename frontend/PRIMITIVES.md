# Frontend Primitives & Golden Path (`frontend/`)

Developer reference (not mounted at the web root — mirrors [DESIGN.md](./DESIGN.md)). Read this before adding an applet, dialog, model picker, global listener, or shared widget so new code reuses the canonical v4 primitives instead of copying legacy patterns.

Companion docs: [docs/rules/frontend.md](../docs/rules/frontend.md), [docs/wiki/frontend_core.md](../docs/wiki/frontend_core.md), and [docs/architecture/sharp_edges/frontend.md](../docs/architecture/sharp_edges/frontend.md).

## 1. Three-Layer Directory Contract

| Layer | Path | What belongs here |
| :--- | :--- | :--- |
| **Shell & shared UI** | `frontend/core/` & `frontend/core/ui/` | Applet shell (`shell.js`), lifecycle (`applet.js`), reactive residency store (`server.js`), modal drawer (`drawer.js`), switcher (`switcher.js`), and reusable DOM widgets (`core/ui/{settings-panel,dialog,model-picker,document-settings,knob-help}.js`). Shared cross-applet widget styles live in `css/app.css` `@layer primitives`; body-mounted dialogs and `@scope (.auth-page)` `/login` styles live in `css/app.css` `@layer shell`. |
| **Headless logic & clients** | `frontend/js/` | Zero-DOM or Node-testable modules (`api.js`, `streaming.js`, `settings.js`, `storage.js`, `markdown.js`, `markdown-stream.js`, `tail-follow.js`, `preset-io.js`, `preset-bar-logic.js`, `preset-assist.js`, `audio-client.js`, `embed-kit.js`, `image-prep.js`, `utils.js`). Legacy shared DOM sections (`preset-bar.js`, `prompt-section.js`, `model-config.js`, `model-template-editor.js`, `load-panel.js`) stay here until touched. |
| **Vertical applet slice** | `frontend/applets/<id>/` | `manifest.json` (`"id": "<id>"`), `index.js` (`createApplet`), `<id>.css` wrapped in `@layer applet { @scope (.applet[data-applet="<id>"]) { ... } }`, and feature submodules wired through a circular-import-free `ctx.<id>` facade. |

## 2. Capability Map ("Need X -> Import Y")

| Need | Import / API | Module |
| :--- | :--- | :--- |
| Applet lifecycle, `keepAlive` (`onSuspend`/`onActivate`), abort signal, coalesced hide/resume, lifecycle-scoped listeners/keys, throttles | `createApplet`, `ctx.signal`, `ctx.linkedController()`, `ctx.listen`, `ctx.onKey`, `ctx.onHide`, `ctx.onResume`, `ctx.throttle`, `ctx.throttleTime`, `ctx.onTeardown` | `core/applet.js` |
| Reactive models, `/v1/admin/models` residency, presets cache (zero polling) | `ctx.server.getModels`, `getAdminModels`, `getPresets`, `on('admin', ...)` | `core/server.js` |
| Top bar slot, busy dot, Settings drawer, viewport/input oracle | `ctx.shell.setHeader`, `setBusy`, `setSettingsBadge`, `registerDrawer`, `openDrawer`, `isCompact`, `isPhoneLandscape`, `isTouch`, `isFinePointer`, `prefersReducedMotion`, `onLayoutChange` | `core/shell.js` |
| Modal sheets & dialogs (`closedby="closerequest"` dirty sheets vs `closedby="any"` pickers) | `createSheetDialog`, `openModalDialog` | `core/ui/dialog.js` |
| Reactive model `<select>` & single-callback drawer model props | `createModelPicker`, `drawerModelProps` | `core/ui/model-picker.js` |
| Shared document settings orchestration (bag, preset bar, prompt section, carried bar, drawer) | `createDocumentSettings` | `core/ui/document-settings.js` |
| Schema-driven `?` contextual sampler help (desktop popover + compact `--vvh` sheet) | `createKnobHelpTrigger`, `buildKnobHelpBody`, `hasKnobHelp` | `core/ui/knob-help.js` |
| Isolated per-applet sampler state, `PARAM_META`, schema help badges, `Drafting off` pills, new-doc carry & reset bar | `createSettingsBag`, `PARAM_META`, `HELP_BADGE_LABELS`, `formatHelpBadges`, `derivePresetDraftingPill`, `carrySamplerParamsForNewDoc`, `createCarriedBar`, `droppedNote`, `rowModel`, `rowThinking` | `js/settings.js` |
| Settings panel controls bound to a `SettingsBag` | `createSettingsPanel` | `core/ui/settings-panel.js` |
| Model config form, RAM fit meter, prefix snapshots, & mobile chat-template editor | `createModelConfigEditor`, `buildPrefixSnapshotPanel`, `buildChatTemplatePanel`, `hasUnsavedTemplate` | `js/model-config.js`, `js/model-template-editor.js` |
| Preset Recipe Card, provenance, Save/Overwrite sheet | `createPresetBar`, `paintPresetChip` (pure helpers in `js/preset-bar-logic.js`) | `js/preset-bar.js`, `js/preset-bar-logic.js` |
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

    // Prefer ctx.listen / ctx.onKey and ctx.shell viewport helpers over raw window/matchMedia wiring.
    ctx.onKey((e) => {
      if (e.key === 'Escape' && !ctx.shell.isCompact()) {
        // ...
      }
    });
    ctx.listen(window, 'resize', () => { /* auto-aborted on teardown */ });

    // Global lifecycle edges must go through ctx.onResume / ctx.onHide.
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
- **Scrolling, hover & touch:** One allowlisted vertical scroller per pane with `overflow-anchor: none`; a page-style applet's root carries `.page-scroll` (`css/app.css`): the scroller spans the pane and the applet sets `--page-measure` (centered via inline padding), never `max-width` on the scroller, which parks its scrollbar mid-window; gate all `:hover` rules in `@media (hover: hover)`; gate 44px touch-height rules on `@media (pointer: coarse), (hover: none)`. Body-mounted `<dialog>` CSS (including `.knob-help-sheet`) and `@scope (.auth-page)` `/login` rules live in `css/app.css` `@layer shell` or `css/shell.css`, never inside `@scope (.applet[...])`. Enforced by `tests/unit/test_frontend_css_invariants.py`.
- **Dialog dismiss safety:** Dirty/editor sheets (`cfg-tmpl-sheet`, `sysprompt-sheet`, `capture-dialog`) use `createSheetDialog` (`closedby="closerequest"`); read-only/picker modals (`preset-picker-dialog`, `raw-json-dialog`, video preview, `hotkeys-dialog`, `knob-help-sheet`) use `openModalDialog` (`closedby="any"` + `wireDialogLightDismiss`).
- **Lifecycle & anti-drift:** Never hand-wire `visibilitychange`/`pagehide`/`pageshow`, never hardcode viewport breakpoints inside `frontend/applets/` (use `ctx.shell`), never re-declare local sampler key arrays/sets outside `js/settings.js`, and pass `{ signal: ctx.signal }` (or use `ctx.listen`/`ctx.onKey`) on global listeners. All three allowlists in `tests/unit/test_frontend_js_invariants.py` are empty.
- **Storage & routes:** All browser storage goes through `js/storage.js` (`tests/unit/test_frontend_storage_guard.py`). New top-level static assets require explicit routes in `src/heylook_llm/frontend_static.py` (`tests/contract/test_frontend_mounts.py`); applets under `frontend/applets/<id>/` auto-discover from `manifest.json`.
- **Verification commands:**
  - `node --test tests/e2e/*.test.mjs` (browser-free JS unit & contract suite)
  - `.venv/bin/pytest tests/unit/test_frontend_js_invariants.py tests/unit/test_frontend_css_invariants.py tests/unit/test_css_token_contrast.py tests/unit/test_frontend_storage_guard.py tests/contract/test_frontend_mounts.py -v`
  - `E2E_MODEL=<id> node tests/e2e/run.mjs` (live Chrome CDP E2E)
