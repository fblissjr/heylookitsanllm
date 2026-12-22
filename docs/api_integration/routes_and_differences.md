# API Integration: Route Catalog, Residency Pools & Anthropic Differences

Part of [docs/api_integration.md](../api_integration.md). Authoritative contract: [docs/api_contract.md](../api_contract.md).

## 9. Every route, by who it is for

An inference integration needs only the first group. The rest is here so an
agent building against heylook knows what exists and where it is specified;
shapes are in `/openapi.json`, behaviour in
[api_contract.md](../api_contract.md). "Admin" means the
`X-Heylook-Admin-Token` gate from [§6](./streaming_errors_auth.md#6-auth) (a no-op when the server
sets no token); everything else is open.

**Inference** (this document):

| Route | Purpose |
|---|---|
| `POST /v1/messages` | The inference wire (§2-§5) |
| `GET /v1/models` | Served models, capabilities, the `engine` object (§1) |
| `GET /v1/capabilities` | Server version, features, Metal info (§1) |
| `POST /v1/models/{id}/load[?warm=true&warm_vision=true]` | Pay a model load up front; works for chat, embedding, and isolated audio models (§3) |
| `POST /v1/messages/branches` | 2 to 8 replies from one shared prefill on MLX models with `shared_prefix_batch` (§3) |
| `POST /v1/cache/warm` | Prefill-only prefix cache warm (system-only or `open_final_user_turn: true` media overlap; `background: true` runs only on an idle model and gives way to real requests; honors `X-Request-ID` cancel) |
| `POST /v1/models/{id}/image-plan` | Tokens, resize target, and optional `max_tokens` patch-aligned budget solver per image size — exact when resident, static `estimated: true` when unloaded with patch geometry (409 otherwise, 400 text-only; §3, `api_contract.md` "Image plan") |
| `DELETE /v1/requests/{request_id}` | Cancel by `X-Request-ID` across `/v1/messages`, `/v1/cache/warm`, `/v1/embeddings`, and `/v1/audio/*` (§6) |
| `POST /v1/requests/{request_id}/reasoning-end` | Close the open thinking block early, by `X-Request-ID` (§6) |
| `POST /v1/embeddings` | One pooled vector per input item, embedding models only (§10) |
| `POST /v1/audio/transcriptions` | Multipart WAV speech-to-text on an isolated MLX or CoreAI ANE worker (§11) |
| `POST /v1/audio/speech` | Streaming raw PCM16 or WAV text-to-speech on an isolated MLX worker (§11) |
| `GET /v1/audio/voices`, `POST /v1/audio/voices`, `DELETE /v1/audio/voices/{name}` | List, register, or delete model-agnostic server-side named TTS voices with live multi-model cache invalidation (§11) |
| `GET /v1/admin/storage`, `POST /v1/admin/storage/prune` (admin) | Inspect managed disk usage and dry-run/prune stale prefix snapshots and unreferenced voice files |

**Server-side conversation store** (`api_contract.md`, conversations; SQLite WAL-backed,
what this repo's chat page uses). An alternative to keeping history
client-side: the server stores the messages and media and builds each
request itself.

| Route | Purpose |
|---|---|
| `GET/POST /v1/conversations`, `GET/PUT/DELETE /v1/conversations/{id}` | List, create, read (with messages), update metadata, delete |
| `POST /v1/conversations/{id}/clone` | Copy a conversation, media included |
| `POST /v1/conversations/{id}/messages`, `DELETE .../messages?after=` | Append; truncate after a position |
| `PUT/DELETE /v1/conversations/{id}/messages/{msg_id}` | Edit or delete one message |
| `POST /v1/conversations/{id}/generate`, `GET /v1/conversations/{id}/generate` | Start generation into the conversation (`mode`: append, regenerate, continue; same SSE grammar as `/v1/messages`, plus a final `heylook_saved` event carrying the stored rows; an `error` event may precede it while a partial still persists; runs detached and outlives client disconnect), or poll `{generating: bool}` |
| `DELETE /v1/conversations/{id}/generate` | Stop the active generation; the partial persists |
| `POST /v1/conversations/{id}/generate/reasoning-end` | Close the active generation's open thinking block early (§6) |
| `POST /v1/conversations/{id}/warm` | Prefill the conversation in the background after changing it, so the next reply starts sooner (loaded MLX models only); `staged` adds media attached but not sent |
| `POST /v1/conversations/warm` | The same for a conversation that has not been created yet |
| `POST /v1/conversations/{id}/prompt` | The exact prompt string the model would see, rendered by the model's own template (resident models only) |
| `GET /v1/conversations/{id}/media/{media_id}` | A stored image, audio, or video blob (supports HTTP `Range`); stored messages reference media by this URL |
| `GET /v1/conversations/{id}/system-media/{media_id}` | A stored conversation `system_media` image blob |

One generation per conversation: a second generate, and any message write
(append, edit, delete, truncate, conversation delete) while one runs, is a
**409** `{error:{code:"generation_in_progress"}}` (message writes answered
a bare `detail` until v2.0.181). Metadata PUTs stay open.

A conversation's `params` and a generate's `overrides` are the store's
sampler bag, not wire fields: they take the internal names
`enable_thinking`, `thinking_budget_tokens`, and `thinking_loop_guard` (not `thinking`), beside
`reasoning_effort` and the sampler knobs. An unknown key is dropped, and so
is a key the model lacks the capability for, silently. A preset's `params`
use the same names, so expanding one onto `/v1/messages` means either renaming
`enable_thinking` to `thinking` and `thinking_budget_tokens` to
`thinking.budget_tokens` yourself, or calling `POST /v1/presets/resolve` (or
`GET /v1/presets/{id_or_key}/resolve?model=<id>`) to receive a directly
sendable `/v1/messages` payload fragment with incompatible keys filtered out.

**Presets and prefix snapshots** (`api_contract.md`):

`/v1/messages` remains strictly stateless and DB-free (`preset`, `preset_id`,
and `sampler` all return `422`). Stored presets live under one `/v1/presets`
resource (SQLite-backed) and carry optional sync/composition metadata:
`external_key` (unique when non-null, for rename-safe lookups and syncing),
`seeded_sha256` (last synced upstream digest), server-computed `prompt_sha256`
(SHA-256 hex digest of `\r\n`/`\r`-normalized `system_prompt`, or `null` when
empty), `prompt_mode` (`"replace" | "prepend" | "append"`, default
`"replace"`), `composition` (optional ordered `list[str]` of preset references
expanded recursively by `/v1/presets/resolve`), `tags` (optional normalized
lowercase `list[str]`, max 32, for declared contract/behavior metadata), plus
server-derived read-only `kind` (`"base" | "addon" | "media" | "sampler" | "bundle" | "recipe"`),
`channels` (active orthogonal channels among `text`, `media`, `params`, `tags`),
and `namespace` (`external_key` prefix before the earliest `:` or `/`, or `null` for personal
presets). Conversations likewise persist an ordered `applied_preset_ids`
provenance stack mirrored with legacy `applied_preset_id`. (`/v1/notebooks` was
retired in v2.0.364.)

| Route | Purpose |
|---|---|
| `GET /v1/presets/schema` | Machine-readable preset & sampler contract (`{channels, kinds, sampler_fields}`) derived from `samplers.SAMPLER_FIELD_SPECS` and `ChatRequest` bounds — eliminates hand-copied sampler tables in external clients |
| `GET/POST /v1/presets`, `PUT/DELETE /v1/presets/{id}` | List (optional `?kind=`, `?namespace=` empty for personal, and `?tag=` filters), create, patch, and delete named bases, add-ons (`addon`), media packs (`media`), sampler profiles, bundles, and reference-based recipes; bundled creative presets pin `top_k: 0` so `min_p` / vendor sampling is not clipped |
| `GET /v1/presets/{id_or_key}` | Fetch one preset by internal `id` first, falling back to `external_key` (accepts slash-containing keys such as `writing/editor` raw or percent-encoded) |
| `GET /v1/presets/{id}/system-media/{media_id}` | Serve one stored `system_media` image blob attached to a preset |
| `GET /v1/presets/export[?format=json\|md&id=<id_or_key>]` | Export one preset or all presets as `.json` (base64-inlined `system_media`), `.md`, or a safe flat ZIP archive (`Cache-Control: no-store`, `X-Content-Type-Options: nosniff`; `404` if empty/missing) |
| `POST /v1/presets/import[?dry_run=true\|false&overwrite=false\|true]` | Multipart upload of `.json`, `.md`/`.markdown`, or `.zip` preset files parsed server-side via `preset_io.py` and planned/applied through the shared preset sync engine (`dry_run=true` default; `413`/`400` validation) |
| `POST /v1/presets/sync` | Idempotent batch sync (`mode: "dry_run" \| "apply"`, default `"dry_run"`; flags `overwrite`, `auto_update`, `sync_params`, `reset_params`). Matches `external_key` first (preserving user-renamed `name`), falling back to `name` with key stamping (`409` on collision). Preserves/updates `prompt_mode`, `composition`, and `tags`. With `auto_update: true`, performs a 3-way check (`seeded_sha256 != null && prompt_sha256 == seeded_sha256`) so user-edited or unseeded presets are never clobbered (returning `skip_existing` with `remote_system_prompt`). `apply` stamps `seeded_sha256` and invalidates cached prefix snapshots on prompt/media changes. |
| `POST /v1/presets/resolve` | Chain one or more presets (`presets: [id \| external_key \| exact name]`) left-to-right, optionally fitted to `model`, with optional caller base `system`, `system_override`, `params` (caller wins last), and `inline_media` (`true` default; `false` preserves compact blob URL refs). Pure 3-stage pipeline (`compose_preset_layers` -> `fit_composed_to_model` -> `to_messages_payload`): recursively expands any recipe `composition` (`404` missing ref, `400` cycle/depth > 4), composes `system_prompt` by `prompt_mode`, unions `system_media` and `tags`, merges `params`, and returns a full resolution trace (`system_segments` in rendered order, `param_sources`, `shadowed`, `resolved_tags`). When `model` is omitted, returns the unfitted composition + trace (`model: null`, `messages_payload: null`); when `model` is given, statically filters unsupported capabilities **without loading an unloaded model** and populates `messages_payload` + `dropped`. |
| `GET /v1/presets/{id_or_key}/resolve[?model=<id>]` | Convenience single-preset resolver (`id` first, fallback `external_key`; optional `model`, `system`, `system_override`, and `inline_media` query params), including recursive recipe expansion, returning the same response shape without loading the model |
| `GET /v1/presets/snapshots`, `POST/DELETE /v1/presets/{id}/snapshot`, `POST /v1/presets/{id}/snapshot/load` | List, save, delete, and preload managed disk prefix snapshots for a preset's system prompt on the currently loaded MLX model (`409` if the target model is not loaded, prompt changed, or `heylook_prefix_snapshot_v1` checkpoint/tokenizer/template/adapter identity mismatches) |

**Model administration** (admin; `api_contract.md` "Admin models"):

| Route | Purpose |
|---|---|
| `GET/POST /v1/admin/models`, `GET/PATCH/DELETE /v1/admin/models/{id}` | Per-model config in the model's `model.heylook.toml` sidecar (or `heylook.toml` entry); PATCH reports which fields need a reload |
| `POST /v1/admin/models/validate` | Validate a config without saving |
| `GET /v1/admin/model-options` | Every settable field per provider and when a change takes effect |
| `GET/PUT /v1/admin/models/scan-config` | The folders models are discovered from |
| `POST /v1/admin/models/{id}/fit` | Will it fit memory, with optional candidate edits |
| `GET /v1/admin/models/{id}/status` | Loaded state, memory, context use, requests active and queued |
| `POST /v1/admin/models/{id}/prefix-snapshot` | Export the most recently cached prefix from a loaded MLX model to a `heylook_prefix_snapshot_v1` `.safetensors` file with fail-closed checkpoint/tokenizer/template/adapter identity hashes (never loads an idle model: 409) |
| `POST /v1/admin/models/{id}/unload` | Unload (409 while it is generating) |
| `POST /v1/admin/models/{id}/reload` | Unload then load(+warm) as one operation; JSON body `{ctx_size, flash_attn}` |
| `GET/PUT/DELETE /v1/admin/models/{id}/chat-template` | Read, override or reset the chat template in force |
| `GET/PUT /v1/admin/config`, `DELETE /v1/admin/config/{key}` | Server operational settings |
| `GET /v1/admin/config/logs?stream={events\|metrics}&limit=` | Recent observability JSONL records, newest first, with the current `observability_level` (`limit` 1-500) |
| `POST /v1/admin/reload` | Re-read config and clear loaded models without a restart |

**Maintenance, auth, and observability**:

| Route | Purpose |
|---|---|
| `GET/HEAD /health` | Unauthenticated liveness check returning `200 {"status": "ok"}`, or HTTP `503 {"status": "stalled"}` (v2.0.422) if an active generation worker stalls past `HEYLOOK_WORKER_STALL_SECONDS` (`300s` default; idle never stalls; `<= 0` disables; exempt from the access gate with zero extra fields disclosed) |
| `GET/HEAD/POST /login`, `POST /logout` | Browser session sign-in (`heylook_session` cookie) and logout (`include_in_schema=False`; API clients use `x-api-key` or `Authorization: Bearer`) |
| `POST /v1/cache/clear` (admin) | Clear prompt and vision caches for one model or all; 503 `error.code: "model_overloaded"` + `Retry-After` while a model is generating (v2.0.570), so retry rather than treat it as cleared |
| `POST /v1/data/clear` (admin) | Delete every conversation and message (presets survive) |
| `GET /v1/system/metrics` | RAM, loaded models, per-model memory (unknown readings are null) |
| `GET /v1/performance/profile/{1h\|6h\|24h\|7d}` | Aggregated timing by phase (§3 says what it cannot tell you) |
| `POST /v1/telemetry/events` | Ingest this repo's frontend events; not for integrations |
| `GET /v1/ui/applets` | Discover validated frontend applet manifests under `/applets/` (v2.0.378); for the bundled UI shell, not external integrations |

## 12. Parallel residency pools and workload placement

`heylook` separates models into **three independent residency pools** across
Metal and the Apple Neural Engine. Models in different pools never evict one
another and execute concurrently across OS process and accelerator boundaries:

| Pool | Models (`GET /v1/models` discriminator) | Default Capacity | Concurrency & Eviction |
|---|---|---|---|
| **Main GPU (`ModelRouter`)** | Chat LLMs (`capabilities` includes `chat`) and GPU embeddings (`engine.runtime.value` in `mlx`, `llama.cpp`) | `max_loaded_models` (default `1` in `heylook.toml`) | Serialized behind one FIFO `GenerationGate`. Switching `mlx` <-> `gguf` always evicts the other engine family; at `max_loaded_models = 1`, calling a GPU embedding model evicts the active chat model. |
| **MLX Audio sidecar (`AudioRouter`)** | `engine.runtime.value == "mlx-audio"` (streaming TTS and MLX STT) | Multi-model resident until unloaded | Separate OS process and Metal command queue — **streams TTS in parallel with LLM decoding** without touching `ModelRouter`'s LRU or `GenerationGate`. Internal `audio_worker` requests serialize behind one worker lock. |
| **CoreAI ANE sidecar (`CoreAIRouter`)** | `engine.runtime.value == "coreai-ane"` (`engine.audio.compute == "ane"` STT and `engine.embedding.compute == "ane"` embeddings) | `4` co-resident models (`COREAI_WORKER_MAX_LOADED_MODELS`) | Runs on the **Apple Neural Engine** — zero Metal contention, zero LLM eviction, and completely parallel with both Metal pools. |

**Placement rules for multi-model applications:**

- **Keep live/background embeddings off `ModelRouter`:** when an interactive
  chat LLM is active, filter background `/v1/embeddings` discovery strictly on
  `engine.runtime.value == "coreai-ane"` and `engine.embedding.compute == "ane"`
  so a background job never evicts the resident LLM. Reserve GPU
  `mlx`/`gguf` embeddings for offline batch jobs (or raise `max_loaded_models`
  when sufficient unified memory is available).
- **Prefer ANE STT over MLX STT alongside streaming TTS:** choosing an ANE STT
  row (`engine.audio.compute == "ane"`) keeps transcription off `audio_worker`'s
  TTS lock during barge-in and leaves the Metal GPU idle during STT so clients
  can fire `POST /v1/cache/warm` (`open_final_user_turn: true`) in parallel with
  transcription and concurrent CPU `acoustics` extraction.
- **Unify built-in and cloned voices on one `CustomVoice` model:** prefer a
  `Qwen3-TTS` `CustomVoice` row advertising `voice_cloning`, `tts_instruct`, and
  `tts_prosody` so one resident TTS model handles every voice without loading a
  separate `Base` checkpoint.
- **Coordinate ANE bursts when sharing `CoreAIRouter`:** if an app uses
  `coreai-ane` for both continuous webcam/media embeddings and end-of-speech
  STT, pause or cancel (`DELETE /v1/requests/{id}`) background embeds during
  active speech transcription so ANE stays dedicated to STT latency.

## Where this still differs from Anthropic's Messages API

As of v1.79.39 the payloads conform: nested `source` on media blocks,
`thinking` on thinking blocks and their deltas, Anthropic's `stop_reason`
vocabulary, and the same event grammar with no `[DONE]`. v1.79.41 finished
the media-block half — until then the nested form still 422'd for a client
that serializes absent optionals as nulls, which is most generated ones.
What remains is deliberate — and the list below is the best current account
rather than a guarantee, for reasons the closing note gives:

- **`max_tokens` is optional.** Anthropic requires it. Here, absent means the
  server's sampler cascade decides, which is the point.
- **`thinking` is a bool or Anthropic's object form.** The bool is the
  local-model `enable_thinking` template switch. The object form takes
  `type` (`enabled`/`disabled`, no `adaptive`) and `budget_tokens`, and
  relaxes Anthropic in three ways: `budget_tokens` is optional (absent = inherit
  any per-model `thinking_budget_tokens` default, else uncapped; there is no
  1024 minimum), `budget_tokens: 0` is an explicit uncap sentinel overriding
  any model default on both MLX and GGUF, and `type` is optional (absent = the
  model's own default, so a budget can be set without deciding the switch). The
  template variables
  are top-level fields (`thinking`, `reasoning_effort`); a request sending
  llama-server's `chat_template_kwargs` gets a 422 naming them (v2.0.86)
  rather than a silent drop.
- **Tools are engine-neutral (`tools` / `tool_choice`, v2.0.283+).** Declaring
  `tools` (`{name, description, input_schema}`), setting `tool_choice` (`auto`,
  `any`, `none`, or `{type: "tool", name}`), reading `tool_use` blocks / SSE
  `input_json_delta` / `stop_reason: "tool_use"`, and returning `tool_result`
  blocks all work on models carrying the `"tools"` capability across MLX and
  GGUF (400 on models without it). Built-in Anthropic server tools (web search,
  bash, computer use) are not implemented.
- **Thinking blocks carry no `signature`.** Anthropic's is
  `{type, thinking, signature}` and emits a `signature_delta`; heylook emits
  neither. Nothing to verify, nothing to echo back.
- **`stop_sequences` works as Anthropic's does, on the reply only** (v2.0.151;
  ignored before). It never matches inside thinking. `message_start.message`
  omits `stop_reason` and `stop_sequence`.
- **Extensions**: some request fields have no Anthropic equivalent —
  the sampling and decoding knobs (`min_p`, `top_n_sigma`,
  `xtc_probability`, `xtc_threshold`, `repetition_penalty`,
  `repetition_context_size`, `presence_penalty`, `layer_contrast`,
  `seed`), plus `thinking.prefix`, `preserve_thinking` and `reasoning_effort`. All are listed
  under [Knobs](./messages_call.md#knobs) and enumerated authoritatively in `/openapi.json`,
  which is the only list that cannot go stale — this bullet carried a COUNT
  and was wrong twice (v1.79.41, then v1.79.49 dropping
  `include_performance`); `show_special_tokens` left it in v2.0.38. On the stream: a
  `heylook_progress` event and `message_stop.performance`.
- **`message_start.usage.input_tokens` is 0.** The event is emitted before
  the first chunk is absorbed, so prompt tokens are not known yet. Anthropic
  puts input tokens there; read them off `message_delta.usage` instead.
- **No server-side image resize** (see above), and **model ids are
  install-local**.

That list is maintained by hand and has been wrong before — v1.79.39
shipped it claiming to be closed while omitting the four items above, and
told readers to assume Anthropic's spec for anything else. Treat it as the
best current account rather than a guarantee: where it and the running
server disagree, `/openapi.json` and the source are the answer.

The block shapes are defined in `src/heylook_llm/schema/content_blocks.py`,
the request fields in `schema/messages.py`, and the stop-reason mapping in
`schema/converters.py` (`STOP_REASON_FROM_FINISH_REASON` — one copy, because
it previously existed as an inline branch here and a raw passthrough in the
streaming path, and the two disagreed). `/openapi.json` derives from all of
them and cannot drift.

## Further reading

- `GET /openapi.json` — every route, field, bound and enum, generated from
  the code.
- [api_contract.md](../api_contract.md) — the full contract
  including the traps this document summarises, plus the conversation,
  preset and admin surfaces an integration does not need.
- [README.md](../../README.md) — running the server, importing models.

For an agent working in a **consuming** project, this contract also ships as
the `heylook-provider` skill, maintained in one place in
`fb-gemini-plugins` (`skills/heylook-provider`) and referenced from
`fb-claude-skills` via `git-subdir`: same rules, plus a capability probe and
working client code, loaded on demand rather than pasted. Install in
Antigravity with
`agy plugin install https://github.com/fblissjr/fb-gemini-plugins/tree/main/skills/heylook-provider`
or in Claude Code with `/plugin install heylook-provider@fb-claude-skills`.

**That skill and this document are TWINS and must move together.** They
describe one contract from the two ends, so a change to the wire belongs in
both in the same pass. When they disagree, the tiebreak is by kind: on a
**shape** (a field, an enum, a payload) `/openapi.json` wins, because it is
generated and neither prose copy is; on a **story** (why a thing behaves as
it does, which failures are silent, what a client must handle) one of the two
is simply stale and the code settles it.

This is not theoretical. On 2026-08-29 the skill's review found that gating
on `capabilities` was insufficient, and the identical gap was live in §1
here — a streamed refusal arrives in-band, not as the 400 this document
named. Neither review found it alone; the same author had read past it in
both files. Diffing one against the code, rather than reading either on its
own, is what produced it.
