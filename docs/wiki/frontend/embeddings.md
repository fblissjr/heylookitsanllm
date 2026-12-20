# Embeddings applet (`#/embeddings`)

last updated: 2026-12-20

Concise v4 ownership and invariant map for `#/embeddings` (`frontend/applets/embeddings/index.js` + `frontend/js/embed-kit.js`). Sits below [frontend_core.md](../frontend_core.md) and [shell-and-lifecycle.md](shell-and-lifecycle.md); wire contract in [api_contract.md](../../api_contract.md) ("Embeddings").

## Files and what each owns

| File | Owns |
|---|---|
| `frontend/applets/embeddings/index.js` | `createApplet` for `#/embeddings` (registers `{ samplers: 'hidden' }`): two-mode multimodal studio (**Compare** and **Embedding Lab**), reactive model picker (`createModelPicker` in `core/ui/model-picker.js`), task/dimension controls, inline thumbnails, cosine matrix & query/video-window ranking, interactive video-window preview `<dialog>` (`openModalDialog` in `core/ui/dialog.js`), **Send to Embedding Lab** bridge, **Send to Chat** handoff (`ctx.bus`), and on-demand JSON vector export. |
| `frontend/js/embed-kit.js` | Pure client-side helpers: `buildPlan`, `planBatches`, `embedWithRetry` (abort-aware backoff + `X-Request-ID` cancellation), `buildSampleDataset`, `evaluateCase`, `summarize` (`Recall@1`, `Recall@3`, `MRR`, cosine margins), `fileToBase64`, `kindOf`, `mimeOf`, `mediaBlock`, `textBlock`, `thumbnail`, `maxBytesFor`, `maxTextCharsFor`. |

## Key State (`applets/embeddings/index.js`)

- **Compare mode:** `s.mode` (`"compare"` | `"lab"`), `s.models` (filtered to embedding-capable models, distinguishing `coreai-ane` vs `mlx` / `gguf`), `s.items` (in-memory text/image/audio/video items), `s.runId`, `s.abort`.
- **Embedding Lab mode:** `s.labSetName`, built-in 8-case multimodal set, items bridged from Compare, or user-loaded `set.json` folder (including windowed video entries), plus multi-config benchmark results.

## Requests

| Action | Route | Notes |
|---|---|---|
| Discover models & limits | `GET /v1/models` (via `ctx.server`) | Reads `engine.embedding` (`prompts`, `dimensions`, `video_windows`, `limits`, `compute: "ane"`). |
| Embed batch | `POST /v1/embeddings` | Sends `X-Request-ID`; honors `dimensions` (`128`/`256`/`512`/`768`), `prompt_name`, and video `"fps"`/`"content"` windows. |
| Cancel in-flight run | `DELETE /v1/requests/{request_id}` | Triggered by Stop or applet teardown alongside `AbortController.abort()`. |

## Invariants

- **Zero persistence:** Compare and Embedding Lab store nothing in SQLite or `localStorage`/`IndexedDB` (the legacy Media Finder tab was retired in `v2.0.243`); inputs and vectors live in memory and export to JSON only on explicit user click.
- **Server-derived limits:** `maxBytesFor` / `maxTextCharsFor` read caps from `engine.embedding.limits` rather than hardcoding parallel constants.
- **Abort-safe execution:** `embedWithRetry` checks `signal.aborted` during retry delays and forwards `DELETE /v1/requests/{id}` on cancel or teardown so GPU/ANE work stops cleanly.
- **No model-list pollution:** Chat and Loom selectors exclude embedding-only models; `#/embeddings` filters to embedding models only.

## See also

- [shell-and-lifecycle.md](shell-and-lifecycle.md), [frontend_core.md](../frontend_core.md), [api_contract.md](../../api_contract.md).
