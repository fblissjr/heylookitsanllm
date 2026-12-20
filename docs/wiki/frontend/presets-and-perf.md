# Presets (`#/presets`) & Perf (`#/perf`) applets

last updated: 2026-12-20

Concise v4 ownership and invariant map for `#/presets` (`frontend/applets/presets/index.js`) and `#/perf` (`frontend/applets/perf/index.js`). Sits below [frontend_core.md](../frontend_core.md) and [shell-and-lifecycle.md](shell-and-lifecycle.md); drawer-side preset application is in [chat.md](chat.md), wire payloads in [api_contract.md](../../api_contract.md).

## Files and what each owns

| File | Owns |
|---|---|
| `frontend/applets/presets/{index,editor,io-dialogs,assist-dialog}.js` | `createApplet` for `#/presets` split over a `ctx.presetsApi` facade: `index.js` (catalog with `kind`/`namespace`/`tag` filters, `preset.description` and derived `Fast draft`/`Drafting off` pills, rename/duplicate/delete, model-optional **Test resolve** trace), `editor.js` (inline prompt, optional description, `prompt_mode`, `system_media` via `createSystemMediaStrip`, `tags`, `composition` recipes, isolated `PARAM_META` knob bag with `?` contextual help triggers via `core/ui/knob-help.js`), `io-dialogs.js` (server-first Export/Import diff dialogs via `core/ui/dialog.js`), and `assist-dialog.js` (streaming **Assist with AI** modal via `core/ui/dialog.js` and `core/ui/model-picker.js`). |
| `frontend/js/preset-io.js` | Pure UI-side preset helpers with zero DOM at import time (`PRESET_KIND_LABELS`, `derivePresetKind`, `normalizePrompt`, `normalizePromptMode`, `normalizeParams`, `paramValuesEqual`, `unifiedLineDiff`, `diffPreset`, `planImport`). Canonical JSON/Markdown/ZIP serialization & parsing live on the server in `src/heylook_llm/preset_io.py` (`v2.0.460`). |
| `frontend/js/preset-assist.js` | Streaming **Assist with AI** `<dialog>` over `/v1/messages` using shared `streamTypedSSE` (`frontend/js/streaming.js`) and Anthropic tool-calling to propose new/updated presets directly into the shared before/after diff review dialog (preserving `prompt_mode`, `composition`, `tags`, `system_media`, `external_key`). |
| `frontend/applets/perf/index.js` | `createApplet` for `#/perf` (zero polling; updates only on mount or explicit Refresh/range click): **System** (RAM/CPU/loaded models), **Profile** (timing breakdown, per-model Cache table, hourly Trends), **Storage** (`conversations.db`, `loom.db`, voices, prefix snapshots, research artifacts, logs + armed Prune), **Access gate** + Sign out, **Observability** (`observability_level`, retention, JSONL log viewer), and `ctx.server` boot warnings banner. |

## Core Flows & Requests

| Applet | Route(s) | Key behavior |
|---|---|---|
| `#/presets` CRUD & test | `GET/POST/PUT/DELETE /v1/presets[/{id}]`, `POST /v1/presets/resolve` | `PUT`/`DELETE` accept internal `id` or `external_key` (including slash keys via `{preset_id:path}`). `Test resolve` works with or without a model selected. |
| `#/presets` Export | `GET /v1/presets/export?format=json\|md[&id=<id>]` | Server-first (`v2.0.460`): single `.json` (base64-inlined `system_media`), `.md`, or flat ZIP with `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`. |
| `#/presets` Import | `POST /v1/presets/import?dry_run=true`, then `POST/PUT /v1/presets` | Server parses `.json`/`.md`/`.zip` via `preset_io.py`; UI runs `planImport`/`diffPreset` for interactive per-preset diff review and confirmation before applying. |
| `#/presets` Assist | `POST /v1/messages` (`streamTypedSSE`) | Tool loop proposes edits; Escape protects dirty edits; user reviews every change in the diff modal before any write. |
| `#/perf` Metrics & Profile | `GET /v1/system/metrics[?force_refresh=true]`, `GET /v1/performance/profile/{1h\|6h\|24h\|7d}` | Unknown values render as `--`, never `0`; model rows diff by id in place. |
| `#/perf` Storage & Config | `GET /v1/admin/storage`, `POST /v1/admin/storage/prune`, `GET/PUT/DELETE /v1/admin/config`, `GET /v1/admin/config/logs` | Prune defaults to `dry_run: true` preview before two-tap `armedConfirm` execution; never displays raw access keys or absolute filesystem paths. |

## Invariants

- **A preset is a copy, never a live link:** editing or deleting a preset in `#/presets` never mutates existing conversations.
- **No stale overwrites:** Save re-fetches and refuses if `updated_at` moved since the editor opened; blanking an existing `system_prompt` arms via `armedConfirm`; omitted `prompt_mode`/`composition`/`tags: []` are never silently clobbered.
- **Single codec on the server:** `preset-io.js` never duplicates ZIP/DEFLATE/YAML/Markdown serialization or parsing (`AGENTS.md` Canonical Homes).
- **No sampler crosstalk:** `#/presets` knob editors bind to the card's own bag (model-agnostic, all knobs offered), never touching Chat or Loom's `SettingsBag`.
- **`#/perf` stays inert:** zero background timers or polling; registers `{ samplers: 'hidden' }` with the Settings Drawer; renders `ctx.server` boot warnings (e.g. `/v1/presets/schema` fetch failures) visibly at the top.

## See also

- [shell-and-lifecycle.md](shell-and-lifecycle.md), [chat.md](chat.md), [frontend_core.md](../frontend_core.md), [api_contract.md](../../api_contract.md).
