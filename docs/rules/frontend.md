# Frontend (`frontend/`)

Maps: [frontend_core.md](../wiki/frontend_core.md), [wiki/frontend/README.md](../wiki/frontend/README.md), [PRIMITIVES.md](../../frontend/PRIMITIVES.md), [PRODUCT.md](../../PRODUCT.md).

## Structure & lifecycle

- Vanilla JS/HTML/CSS, zero build step, served at `/`. Shell (`core/{shell,applet,drawer,switcher,server}.js`, `core/ui/{settings-panel,dialog,model-picker,document-settings,knob-help}.js`) discovers applets via `GET /v1/ui/applets` (`chat`, `loom`, `audio`, `presets` are `keepAlive`; `anatomy`, `embeddings`, `models`, `perf`). Each sampler-bearing applet owns its own `createSettingsBag()` (Chat and Loom never share sampler state). `core/server.js` centralizes residency with zero polling.
- Follow [DESIGN.md](../../frontend/DESIGN.md) and [PRIMITIVES.md](../../frontend/PRIMITIVES.md): OKLCH `light-dark()` tokens in `css/tokens.css` `:root`, `@layer` + `@scope (.applet[data-applet="<id>"])`, `css/app.css` split into `@layer primitives` (shared cross-applet widgets) and `@layer shell` (body-mounted dialogs + `@scope (.auth-page)` `/login`), `--vvh` / `data-compact` / `data-phone-landscape`, 44px touch floor in `css/primitives.css` `@layer overrides`, `@media (hover: hover)` gating on `:hover`, one vertical scroller per pane with `overflow-anchor: none` (page applets: `.page-scroll` + `--page-measure`, never `max-width` on the scroller), `@media (hover:none)` touch reveal fallbacks, native `<dialog>` switcher/drawer, and `[hidden]{display:none!important}`.
- No SPA fallback (`frontend_static.py` mounts exact paths; `/loom` -> `307 /#/loom`; applet APIs under `/api/applets/<id>/*`). New top-level assets need a route in `frontend_static.py` and a mount check in `test_frontend_mounts.py`. `_serve` catches `ValueError` on NUL bytes.
- Dispose mounts via `host.onMountHandle` (`entry.dispose`), never `instance.unmount()` (module singleton). Async starts in `keepAlive` applets check both `ctx.active` and `ctx.alive`.
- Shared sections (`prompt-section.js`, `preset-bar.js`, `model-config.js`, `model-template-editor.js`) serve multiple applets — fix bugs in the shared factory.
- **Canonical helpers:** viewport/input oracle on `ctx.shell` (`isCompact`, `isPhoneLandscape`, `isTouch`, `isFinePointer`, `prefersReducedMotion`, `onLayoutChange`), lifecycle-scoped global listeners/keys via `ctx.listen` / `ctx.onKey`, dialogs via `core/ui/dialog.js` (`createSheetDialog` `closedby="closerequest"` vs `openModalDialog` `closedby="any"`), model selects via `core/ui/model-picker.js` (`createModelPicker`, `drawerModelProps`), document settings orchestration via `core/ui/document-settings.js` (`createDocumentSettings`), SSE streaming in `frontend/js/streaming.js` (`streamTypedSSE`), dialog light-dismiss in `frontend/js/utils.js` (`wireDialogLightDismiss`), and system media strip in `frontend/js/prompt-section.js` (`createSystemMediaStrip`). Enforced by `tests/unit/test_frontend_js_invariants.py` (zero allowlist entries) and `tests/unit/test_frontend_css_invariants.py`.
- Touch (`hover: none`): Return inserts newline; Send is the button (read media query per keypress).
- Controls read by Save/Apply commit on `input` (WebKit skips blur on button tap). Debounced writers capture target + payload at schedule time (`settingsBag.bindDocument`).

## Generation & store mirror

- Chat uses `POST /v1/conversations/{id}/generate` (server persists, ends with `heylook_saved`); Loom speaks `/v1/messages`.
- Terminal paths that `await` re-check stream identity (`s.stream`), not just conversation ID. Keep composer unbarred during post-stream resync (server `409`s active runs); bar sends during load (`s.loadingId`).
- Mirror invalidates only on document select and `ctx.onResume` (`refreshAfterResume`). No polling except `watchRemoteRun` for remote runs with no local stream (stops on hide/switch/local-stream/teardown).
- Use `createApplet` `ctx.onHide`/`ctx.onResume` (no hand-wired `visibilitychange`/`pagehide`). Hide flushes use `keepalive` ahead of PUT chain. Resume refetches only when `updated_at` moved and never clobbers a live stream, prompt typing, or sidebar rename.
- Document `params` holds sampler keys only. `settingsBag.reconcile(model)` removes inapplicable keys with `droppedNote` on load, switch, preset apply, and resume.

## Attachments, switching & rendering

- All attach inputs (picker, paste, drop) funnel through `addFiles` -> `addPendingFiles`. Paste listens on `document` with an other-editable guard; call `preventDefault` only when staging succeeds.
- Refresh capability-gated chrome after `modelSelect.value` moves. Switching never aborts an in-flight reply; Load is refused while generating. Unsupported history media drops at the wire with disclosure; staged attachments block.
- Only data loss gates a switch; load cost is disclosed, never confirmed. Load/Reload uses `/v1/admin/models` + `load-panel.js` (`choicesToSend()` on `reload?warm=true`).
- `markdown.js` allowlists URL schemes after decoding HTML entities once (DOMPurify is layer 2); return `false` to fall back, never `''`. `markdown-stream.js` splits incrementally (disabled on link-ref/footnote defs). Measure scroll-follow before DOM mutation; never re-add `content-visibility`. Vendored libs are pinned by `js/vendor/vendor.json` + `scripts/vendor_frontend.py` (`VENDOR_URL_TARGETS`). `/docs` uses `docs.html` + `js/swagger-init.js` over vendored Swagger UI (no inline script, no other origin).

## Presets, storage & thinking controls

- Empty preset `system_prompt` leaves document prompt untouched.
- Drawer Recipe Card resolves via `POST /v1/presets/resolve`. "Overwrite X" targets only a single stamped preset in `applied_preset_ids`, sits below "Save as a new preset", refuses stale `updated_at`, and uses `armedConfirm` (`target()` checked inside). `provenance()` in `preset-bar.js` is stamp-only.
- All `localStorage`/`indexedDB` access goes through `frontend/js/storage.js` + `STORAGE_REGISTRY` + `sweepRetiredStorage()`.
- Sampler edits save as `params_patch` (changed keys only, `null` clears), never the whole bag. A document whose load failed is never written to: it offers Retry and refuses Send. Any form filled from the server stays disabled until loaded.
- Work the server does not hold yet (composer drafts, an unsaved weave, an open preset editor) survives navigation and re-renders; replacing it goes through `armedConfirm`.
- A held stream that goes silent past the server's ping interval is dropped and the store re-read (`chat/stream.js` `dropIfSilent`, `watchSilence`).
- New documents start from `presetForNewDoc()` (or blank) for prompt/media, carrying reconciled sampler overrides via `carrySamplerParamsForNewDoc()` + `createCarriedBar()` (`frontend/js/settings.js`). No-document state clears panel, stamp, and carried bar.
- Thinking offers `on` only when the template has no default level; hide `thinking_budget_tokens` and `thinking_loop_guard` while thinking is off (`thinking_loop_guard`, `top_p`, and `top_k` live in Advanced).
- `hydratePresetSchema()` preserves optional `spec.help` and `spec.description` defensively; `core/ui/knob-help.js` renders inline `?` popovers on desktop and `--vvh` bottom-sheets on compact viewports, while `#/presets` and `preset-bar.js` render `preset.description` and derived `Drafting off` pills only when drafting is disabled (`derivePresetDraftingPill`).

Why and history: [sharp_edges/frontend.md](../architecture/sharp_edges/frontend.md).
