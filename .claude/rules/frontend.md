---
paths:
  - "frontend/**"
  - "src/heylook_llm/frontend_static.py"
  - "src/heylook_llm/applets/**"
---

# Frontend (`frontend/`)

Subsystem map: [docs/wiki/frontend_core.md](../../docs/wiki/frontend_core.md), [docs/wiki/frontend/README.md](../../docs/wiki/frontend/README.md), and [PRODUCT.md](../../PRODUCT.md).

## Structure & lifecycle

- Vanilla JS/HTML/CSS, zero build step, served at `/`. The v4 applet shell (`core/{shell,applet,drawer,switcher,server}.js`, `core/ui/settings-panel.js`) discovers applets via `GET /v1/ui/applets` (`chat`, `loom`, `audio` are `keepAlive`; `anatomy`, `embeddings`, `presets`, `models`, `perf`). Each sampler-bearing applet owns its own `createSettingsBag()` so Chat and Loom never share sampler state; `core/server.js` centralizes model/admin residency with zero polling.
- Follow [frontend/DESIGN.md](../../frontend/DESIGN.md): OKLCH `light-dark()` tokens only in `css/tokens.css` `:root` (enforced by `test_css_token_contrast.py`), `@layer` + `@scope (.applet[data-applet="<id>"])`, `core/shell.js` `--vvh` / `data-compact` / `data-phone-landscape` (`:scope[data-compact]` inside applets), global 44px `@media (pointer: coarse), (hover: none)` base floor in `css/primitives.css` `@layer overrides`, `@media (hover: hover)` gating on all `:hover` rules, one allowlisted vertical scroller per pane with `overflow-anchor: none` (enforced by `tests/unit/test_frontend_css_invariants.py`), `@media (hover:none)` touch reveal fallbacks, native `<dialog>` switcher/drawer, and `[hidden]{display:none!important}` in `css/primitives.css` `@layer overrides`.
- No SPA fallback or catch-all route (`frontend_static.py` mounts exact paths; `/loom` -> `307 /#/loom`; applet APIs under `/api/applets/<id>/*`). New top-level assets need a route in `frontend_static.py` and a check in `tests/contract/test_frontend_mounts.py`. `_serve` must catch `ValueError` on NUL bytes.
- End applet mounts via `host.onMountHandle` (`entry.dispose`), never `instance.unmount()` (module singleton). Async starts in `keepAlive` applets must check `ctx.active` as well as `ctx.alive`.
- Shared sections (`prompt-section.js`, `preset-bar.js`, `model-config.js`) serve multiple applets — fix bugs in the shared factory.
- Touch (`hover: none`): Return in the composer inserts a newline; Send is the button (read media query per keypress).
- Controls read by Save/Apply commit on `input` (WebKit does not blur on button tap). Debounced writers capture target + payload at schedule time (`settingsBag.bindDocument`), never when firing.

## Generation & store mirror

- Chat generates via `POST /v1/conversations/{id}/generate` (server owns persistence, ending with `heylook_saved`); Loom speaks `/v1/messages`.
- Terminal paths that `await` must re-check stream identity (`s.stream`), not only conversation ID. Keep the composer unbarred during post-stream resync (server `409`s active runs and chat restores draft); DO bar sends during conversation load (`s.loadingId`).
- Mirror invalidation has two triggers: document select and `ctx.onResume` (`refreshAfterResume`). No polling except `watchRemoteRun` when the open conversation is generating remotely with no local stream (stops on hide/switch/local-stream/teardown).
- Use `createApplet`'s `ctx.onHide`/`ctx.onResume` (never hand-wired `visibilitychange`/`pagehide`). Hide flushes use `keepalive` ahead of the PUT chain. Resume refetches only when `updated_at` moved and never clobbers a live stream, active prompt typing, or sidebar rename.
- Document `params` holds sampler keys only. Stored, shown, and sent are one bag: `settingsBag.reconcile(model)` removes inapplicable keys with `droppedNote` on load, model switch, preset apply, and resume.

## Attachments, switching & rendering

- All attach inputs (picker, paste, drop) funnel through `addFiles` -> `addPendingFiles`. Paste listens on `document` with an other-editable guard (drawer prompt sits outside `#app`); call `preventDefault` only when staging succeeds.
- Refresh capability-gated chrome after `modelSelect.value` moves. A model switch never aborts an in-flight reply; Load is refused while generating. History media unsupported by a new model is dropped at the wire with per-message disclosure, while staged attachments block.
- Chat Load/Reload uses `/v1/admin/models` + `load-panel.js` (`choicesToSend()` on `reload?warm=true`). Only data loss gates a switch; load cost is disclosed, never confirmed.
- `markdown.js` allowlists URL schemes after decoding HTML entities once (DOMPurify is layer 2); return `false` to fall back, never `''`. `markdown-stream.js` splits incrementally (disabled on link-ref/footnote defs; pinned by `run.mjs`). Measure scroll-follow before DOM mutation; never re-add `content-visibility`. Vendored libs are pinned by `js/vendor/vendor.json` + `scripts/vendor_frontend.py` (one entry per file; a page that loads one is listed in `VENDOR_URL_TARGETS`). `/docs` is `docs.html` + `js/swagger-init.js` over vendored Swagger UI: no inline script, no other origin.

## Presets, storage & thinking controls

- **Override-box rule:** A preset with empty `system_prompt` leaves the document prompt untouched.
- **Drawer Recipe Card & Save sheet:** 4-row composable card (`Base`, `Add-ons`, `Media`, `Knobs`) resolving via `POST /v1/presets/resolve`. "Overwrite X" targets only a single stamped preset in `applied_preset_ids`, sits below "Save as a new preset", refuses stale `updated_at`, and arms via `armedConfirm` (which checks `target()` inside the primitive). `provenance()` in `preset-bar.js` is stamp-only.
- **One storage module (`frontend/js/storage.js`):** All `localStorage`/`indexedDB` access goes through `storage.js` + `STORAGE_REGISTRY` + `sweepRetiredStorage()` (enforced by `tests/unit/test_frontend_storage_guard.py`).
- New documents start from `presetForNewDoc()` (or blank) for system prompt and system media (never carrying unsaved ad-hoc prompts/media from the open document), while carrying reconciled sampler overrides via `carrySamplerParamsForNewDoc()` + `createCarriedBar()` in `frontend/js/settings.js` (unified across Chat, Loom, and future applets; surfaces a 1-tap `Carried: … [Reset]` bar whenever any carried key differs from the preset base and auto-clears on send/fork, switch, or manual edit). Entering the no-document state still clears the panel, stamp, and carried bar.
- Thinking control offers `on` only when the template has no default level; `thinking_budget_tokens` and `thinking_loop_guard` hide while thinking is off.

Why and history: [sharp_edges.md](../../docs/architecture/sharp_edges.md) "Frontend".
