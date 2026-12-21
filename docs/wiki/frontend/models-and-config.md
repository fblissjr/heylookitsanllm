# Models applet & per-model config (`#/models`)

last updated: 2026-12-20

Concise v4 ownership and invariant map for the Models admin applet (`frontend/applets/models/index.js`) and shared model-config / engine UI components. Sits below [frontend_core.md](../frontend_core.md) and [shell-and-lifecycle.md](shell-and-lifecycle.md); wire contract in [api_contract.md](../../api_contract.md), history in [sharp_edges/frontend.md](../../architecture/sharp_edges/frontend.md) ("Model switching and the config editor").

## Files and what each owns

| File | Owns |
|---|---|
| `frontend/applets/models/index.js` | `createApplet` for `#/models`: served model list, per-row Load / Warm / Reload / Unload, watch-folder management (`[scan].folders` + reload), expandable per-model **Configure** and **Engine** panels, and danger zone (`POST /v1/data/clear`). |
| `frontend/js/model-config.js` | Schema-driven config editor (`createModelConfigEditor`, `configSummary`, re-exports `hasUnsavedTemplate`), live RAM fit meter (`POST /v1/admin/models/fit`), and shared `buildPrefixSnapshotPanel` (mounted in both `#/models` and Chat drawer). |
| `frontend/js/model-template-editor.js` | Extracted chat-template override editor (`buildChatTemplatePanel`, `hasUnsavedTemplate`, pure formatting helpers): mobile template tab, variant picker (opens on the variant the override is a byte-for-byte copy of, labelled "(applied)", with Apply hidden for it: `appliedVariant`, by sha256, v2.0.565), live preview + DOM-safe unified diff renderer, and `createSheetDialog`-backed `cfg-tmpl-sheet` editor (`chat_template.heylook.jinja`). |
| `frontend/js/engine.js` | Engine contract renderers: `renderEngine` (full provenance + effect-grouped panel in `#/models`), `renderEngineCompact` (Chat drawer summary), `engineSummary`, `contextCeiling`, `contextRunning`, `readFact`, `activeDecodingSummary`, `formatDecodingStats`. |
| `frontend/js/load-panel.js` | Compact load-setting overrides used in Chat's bar (`createLoadPanel`, derived from `/v1/admin/model-options` `load_setting` fields). |
| `frontend/js/context-select.js` | Context-length selector helper honoring `contextCeiling` and checkpoint limits. |

## Key State (`applets/models/index.js`)

- `s.models` (latest `/v1/admin/models` rows), `s.loadingIds` / `s.reloadingIds` (per-row `Set`s — unrelated rows stay interactive).
- `s.optionsSchema` / `s.optionsPromise` (lazy-fetched `/v1/admin/model-options` provider field schema).
- `s.configOpenId` (single open Configure panel), `s.disposePanel` (aborts/clears fit-meter debounce on rebuild or teardown), `s.configDrafts` (`Map` of unsaved field edits surviving re-renders), `s.engineOpenIds` (`Set` of open Engine panels).
- Page-owned unsaved chat-template draft guard (`createUnloadGuard` + `hasUnsavedTemplate`) so collapsing a panel or saving another field never silently drops an unsaved template edit.

## Requests

| Action | Route | Notes |
|---|---|---|
| List & options | `GET /v1/admin/models`, `GET /v1/admin/model-options` | `model-options` drives all provider-specific fields and effect classes (`per_request`, `requires_reload`, `file_only`). |
| Load / Reload / Unload | `POST /v1/models/{id}/load[?warm=true&warm_vision=true]`, `POST /v1/admin/models/{id}/unload` | Updates residency in `ctx.server`; `stale_reload_fields` drives Reload indicator. |
| Save config / RAM fit | `PATCH /v1/admin/models/{id}`, `POST /v1/admin/models/fit` | Writes `model.heylook.toml` (or refuses `409` under `HEYLOOK_READONLY_MODEL_CONFIG=1`). |
| Chat template override & preview | `GET/PUT/DELETE /v1/admin/models/{id}/chat-template`, `POST /v1/admin/models/{id}/chat-template/preview` | Edits `chat_template.heylook.jinja` in the model dir; `sources` also lists model-local `chat_template.heylook.<name>.jinja` variants and matching bundled library variants from `src/heylook_llm/data/chat_templates/` (`Preview`, one-click `Apply`, and `Edit copy`); `preview` CPU-renders an off/on multi-turn sample with badges, token/char deltas, and unified diff vs vendor; `stale` surfaces an inline armed `Reload now` button when resident. |
| Prefix snapshot | `POST /v1/admin/models/{id}/prefix-snapshot` | Exports resident MLX prefix cache to `.safetensors` and optionally pins `prefix_snapshot_path`. |
| Watch folders / reload / clear | `GET/PUT /v1/admin/scan-folders`, `POST /v1/admin/reload`, `POST /v1/data/clear` | Destructive clear uses two-tap `armedConfirm`. |

## Invariants

- **One top status/error slot, separate success notes:** failed actions write `.error-note` and clear on the next success; load-timing and danger-zone results live in their own elements so they are not wiped.
- **Per-row busy isolation:** `s.loadingIds` is keyed per model id so loading one model never locks unrelated rows.
- **Schema-driven fields, never hardcoded per-provider forms:** every config input, type, bound, and reload-effect badge comes from `/v1/admin/model-options` (`file_only` fields are read-only in the API and UI).
- **Panel cleanup on rebuild:** `s.disposePanel?.()` runs before every list rebuild and on teardown so debounced `/fit` requests cannot leak or paint into detached DOM.
- **Engine provenance is truthful:** unknown values render as `--`, never `0`; every setting displays its provenance source from `engine` (`providers/contract.py`).

## See also

- [shell-and-lifecycle.md](shell-and-lifecycle.md), [chat.md](chat.md), [frontend_core.md](../frontend_core.md), [api_contract.md](../../api_contract.md).
