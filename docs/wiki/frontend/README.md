# Frontend invariant & ownership maps

last updated: 2026-12-20

Concise v4 maps of what each frontend subsystem owns, its key state, the HTTP routes it calls, and the invariants it holds. They sit one level below [frontend_core.md](../frontend_core.md) (architecture overview) and alongside [docs/rules/frontend.md](../../rules/frontend.md) (rules) and [sharp_edges/frontend.md](../../architecture/sharp_edges/frontend.md) (why each rule exists).

## The pages

| Page | What it maps |
|---|---|
| [shell-and-lifecycle.md](shell-and-lifecycle.md) | Cold boot, `core/shell.js` routing, viewport oracle & `keepAlive`, `createApplet` (`ctx.listen`/`ctx.onKey`), `core/ui/{settings-panel,dialog,model-picker,document-settings,knob-help}.js`, `core/server.js`, `core/switcher.js`, `core/drawer.js`, `js/api.js`, sign in/out, `js/storage.js`, hotkeys, `js/utils.js`, and [PRIMITIVES.md](../../../frontend/PRIMITIVES.md). |
| [chat.md](chat.md) | `#/chat` (`applets/chat/{index,model-bar,sidebar,thread,stream,attachments,voice}.js`): isolated `SettingsBag` via `createDocumentSettings`, 4-row Recipe Card (`/v1/presets/resolve`), `MarkdownStream`, input-intent scroll detachment, attachments/video/budget picker, voice mode, Branch in Loom, and resume sync. |
| [models-and-config.md](models-and-config.md) | `#/models` (`applets/models/index.js`) and `js/{model-config,model-template-editor,engine,load-panel,context-select}.js`: load/warm/reload/unload, watch folders, schema-driven config editor, RAM fit meter, chat-template override, and prefix snapshots. |
| [presets-and-perf.md](presets-and-perf.md) | `#/presets` (`applets/presets/{index,editor,io-dialogs,assist-dialog}.js`, `js/{preset-io,preset-assist}.js`, server-first `/v1/presets/{export,import}`, descriptions & drafting pills, Assist with AI) and `#/perf` (`applets/perf/index.js`: System, Profile, Storage, Access gate, Observability). |
| [embeddings.md](embeddings.md) | `#/embeddings` (`applets/embeddings/index.js`, `js/embed-kit.js`): Compare, Embedding Lab, video windows, and cancellation. |

Other v4 applets — **Loom** (`#/loom`, see [docs/loom.md](../../loom.md)), **Audio** (`#/audio`), and **Anatomy** (`#/anatomy`) — are documented in [frontend_core.md](../frontend_core.md) §2.

## Keeping them true

- Keep these pages focused on **ownership, routes, and invariants** — not line-by-line JS walkthroughs that rot on every edit.
- Update the matching page in the same commit when a subsystem's ownership, routes, or invariants change (`AGENTS.md`).
- When a page and the code disagree, the code is right and the page needs the fix. Open frontend work and browser/phone defects are tracked under Active Mini-Projects in [CURRENT.md](../../project/CURRENT.md) ([active/](../../project/active/README.md)).
