# Chat applet (`#/chat`)

last updated: 2026-12-20

Concise v4 ownership and invariant map for the `keepAlive` Chat applet (`frontend/applets/chat/`). Sits below [frontend_core.md](../frontend_core.md) and [shell-and-lifecycle.md](shell-and-lifecycle.md); behavioral rules live in [docs/rules/frontend.md](../../rules/frontend.md), wire payloads in [api_contract.md](../../api_contract.md), and incident history in [sharp_edges/frontend.md](../../architecture/sharp_edges/frontend.md).

## Files and what each owns

| File | Owns |
|---|---|
| `frontend/applets/chat/index.js` | `createApplet` (`keepAlive`), isolated `createSettingsBag()` orchestrated via `createDocumentSettings` (`settingsBag.bindDocument(...)`), 4-tab Settings Drawer (`Prompt` / `Model` / `Params` / `Voice`), `createDocumentWriter`, prompt preview, cross-applet `ctx.bus` handoffs (`Chat -> Loom`, `Chat -> Anatomy`, `Embeddings/Anatomy -> Chat`), `paintSendBtn`/`setSendButton`, and `ctx.chat` facade. |
| `frontend/applets/chat/model-bar.js` | Header bar controls, reactive `createModelPicker` selector, `createLoadPanel`, decoding/model readout, and shared `buildPrefixSnapshotPanel` / `renderEngineCompact` orchestration over `ctx.chat`. |
| `frontend/applets/chat/sidebar.js` | Conversation list rendering/rename/new/clone/delete/select, `resyncMessages`, `mergeServerRows`, `adoptConversationMeta`, remote-generation watch lifecycle (`watchRemoteRun`/`stopRemote`), and resume sync (`refreshAfterResume`) over `ctx.chat`. |
| `frontend/applets/chat/stream.js` | `send`, `startStream`, `paintStream`, `stopStream`, `abortStream`, `finishGenerate`, `handleStreamError`, `isCold`, `ABANDON` ranking (`teardown < switch-conversation < delete`), pre-launch flush of pending prompt/params writes, `heylook_saved` adoption, and unsubscribed background-run recovery (`watchRemoteRun`). |
| `frontend/applets/chat/thread.js` | Keyed row reconciliation (`msgKey`/`msgSignature`), `MarkdownStream` incremental painter, thinking disclosure + mid-stream **End thinking**, collapsed 1-tap `performance.sampling` receipt `<details>` (`PARAM_META` key order), inline message editor (`Save`, `Save & Regenerate`, `Save & Continue`), Branch-in-Loom action, and input-intent scroll detachment (`bindScrollIntent`, `followingTail`, `scrollMessages`, `pinToTail`). |
| `frontend/applets/chat/attachments.js` | Picker/paste/drop staging (`wirePasteAttach`, `wireDropAttach`, `addFiles`, `buildContentBlocks`), iOS Safari `navigator.clipboard.read()` paste support, client-side resize + token-budget picker (`POST /v1/models/{id}/image-plan`), video `media_blobs` HTTP Range playback, and editor media round-tripping. |
| `frontend/applets/chat/voice.js` | Capability-gated Chat Voice Mode: composer STT dictation (`POST /v1/audio/transcriptions`), per-reply streaming PCM16 TTS (`POST /v1/audio/speech` via `createPcmStreamPlayer`), auto-speak, and Voice drawer controls. |
| `frontend/js/settings.js` & `frontend/core/ui/{settings-panel,document-settings,knob-help}.js` | Hydrated `PARAM_META` (incl. `spec.help`/`spec.description`) from `GET /v1/presets/schema`, isolated `createSettingsBag()`, `inapplicable()`/`reconcile()`, `toMessagesParams()`, `createDocumentSettings` orchestration, bag-bound `createSettingsPanel({ bag, ... })`, and `?` contextual knob help popovers/sheets. |
| `frontend/js/preset-bar.js`, `frontend/js/preset-bar-logic.js`, & `frontend/js/prompt-section.js` | 4-row Recipe Card (`Base`, `Add-ons`, `Media`, `Knobs`) compiled via `POST /v1/presets/resolve` (`inline_media: false`, works with no model selected), pure Node-testable provenance/drift/media-merge/filter helpers (`preset-bar-logic.js`), safe Save sheet (`Save as a new preset` / `Save stack as recipe` / armed single-stamp `Overwrite X`), `createPromptSection`, and shared `createSystemMediaStrip`. |

## Key State

- **Document mirror:** `s.conversations`, `s.activeId`, `s.messages`, `s.systemPrompt`, `s.systemMedia`, `s.appliedPresetIds` (mirrored to `applied_preset_id`), `s.composerDrafts` (keyed by conversation id or `NO_DOC`), `s.editingId`.
- **Isolated sampler state:** one `createSettingsBag()` per Chat mount (`s.settingsBag`), never shared with Loom or Presets; `s.settingsBag.bindDocument(...)` captures `{ id, params }` at schedule time and flushes on debounce, document switch, pre-launch, `ctx.onHide`, and teardown.
- **Model & residency:** `s.models`, `s.loadedIds`, `s.adminRows` (reactive via `ctx.server`, zero polling), `s.loadPanel`.
- **Live run & scroll:** `s.stream` (`controller`, `targetConvId`, `abandonReason`, `markdownStream`), `s.remoteGenerating`, `s.userDetached` / `s.pinnedTop`.

## Core Flows & Requests

| Action | Route(s) | Key behavior |
|---|---|---|
| Boot / select / CRUD | `GET/POST/PUT/DELETE /v1/conversations[/{id}]`, `POST /v1/conversations/{id}/clone` | Strict invalidation: refetch only on selection change or resume when `updated_at` moved; parked pre-doc prompt lives in `STORAGE_KEYS.CHAT_DRAFT_PROMPT`. |
| Send / Regenerate / Continue | `POST /v1/conversations/{id}/generate` (SSE via `streamTypedSSE`) | Flushes pending prompt + params writes before launch; server owns atomic tail commit; `heylook_saved` replaces optimistic rows without a blank frame. |
| Stop / End thinking | `DELETE /v1/conversations/{id}/generate`, `POST /v1/requests/{id}/reasoning-end` | Leaving a conversation aborts the browser stream (`ABANDON.CONVERSATION`) while leaving the server run alive and tracked until saved. |
| Presets (Recipe Card) | `POST /v1/presets/resolve`, `POST/PUT /v1/presets[/{id}]` | Server-first composition; empty preset prompt never clears a manual prompt; single-stamp Overwrite arms via `armedConfirm` and checks `updated_at`. |
| Warm | `POST /v1/conversations/{id}/warm` | `warm.js`: one debounced, silent call after open, a finished reply, a load, a message edit, a save that changes the prompt (`touchesPrompt`), or any change to the attached media, which it sends as `staged`. With no conversation yet it posts `draftConversation` to `/v1/conversations/warm`. A sampler-only save does not warm. |
| Attachments & preview | `POST /v1/models/{id}/image-plan`, `POST /v1/conversations/{id}/prompt`, `GET /v1/conversations/{id}/media/{media_id}` | `image-plan` runs only for loaded models (`409` unloaded); media blobs support HTTP `Range` (`<video>`). |
| Message edit / delete | `PUT /v1/conversations/{id}/messages/{msg_id}`, `DELETE /v1/conversations/{id}/messages?after=...` | Preserves kept media blocks across re-renders (`__adoptMedia`); `Save & Regenerate` / `Save & Continue` chain into `startStream`. |
| Load / Prefix snapshot | `POST /v1/models/{id}/load`, `POST /v1/admin/models/{id}/prefix-snapshot` | `loadPanel` reloads only when load-affecting fields changed; prefix snapshot panel shares `model-config.js`. |

## Invariants

- **Stored, shown, and sent are one bag:** `settingsBag.reconcile(model)` drops capabilities/depths the chosen model cannot use on load, switch, preset apply, and resume, and announces each drop via `droppedNote`.
- **Never materialize fallback constants in JS:** unset knobs stay `null`/omitted so the backend terminal cascade (`samplers.py`) resolves vendor/model defaults truthfully; per-reply receipts read `msg.stats.sampling`.
- **Debounced writes bind at schedule time:** `bindDocument` and `createPromptSection` capture target document id + payload when typed, flush ahead of PUT chains with `keepalive` on `ctx.onHide`, and never write across a conversation switch.
- **Scroll ownership:** `overflow-anchor: none` sits on `html`, `#main`, `.chat__messages`, and `textarea`; scroll offsets are measured before DOM mutation; real user upward touch/wheel intent detaches tail-follow without fighting WebKit expansion, and scrolling back to the bottom re-engages it.
- **KeepAlive safety:** switching away from `#/chat` suspends (`ctx.active = false`) without aborting an in-flight stream or losing composer/editor drafts; async starts that can outlive navigation check `ctx.alive && ctx.active`.
- **No media silently lost:** unsupported media for the current model stays stored and renders a disclosure note; `continue` mode preserves non-text blocks.

## See also

- [shell-and-lifecycle.md](shell-and-lifecycle.md), [models-and-config.md](models-and-config.md), [presets-and-perf.md](presets-and-perf.md), [frontend_core.md](../frontend_core.md), [sharp_edges/frontend.md](../../architecture/sharp_edges/frontend.md).
