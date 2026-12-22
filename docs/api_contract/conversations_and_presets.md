# Backend API Contract: Conversations & Presets

Part of [docs/api_contract.md](../api_contract.md).

## Conversation-Scoped Generation & Store

**Conversation-scoped generation (added v1.65.0 — plan_chat_orchestration.md
Phase 1; the server-side saga that replaces the client-orchestrated
truncate→stream→persist sequences):**
- `POST /{id}/generate` `{mode:"append"|"regenerate"|"continue",
  message_id?, user_content?, overrides?, stop_sequences?}` → SSE stream (the same
  loop as `/v1/messages`, `messages_api.translate_stream`, since v2.0.153).
  - The server builds the provider request FROM THE STORE: the conversation's
    `system_prompt`, `params` (sampler bag, cap-gated keys dropped for the
    target model), `model_id`, and message rows (media blocks the model can't
    take are dropped at the wire and counted — the server-side twin of the
    client's toWireContent).
  - `append`: optional `user_content` (string or block list) persists as a
    new user turn first, then a fresh assistant turn generates.
  - `regenerate`: `message_id` anchors — everything from the anchor onward is
    excluded from the prompt, and the truncation COMMITS atomically with the
    replacement row only. A failed/empty generation leaves the thread
    untouched.
  - `continue`: prefill semantics — the anchor rides as the final message
    (`continue_final_message:true`; user-role is MLX-only, provider 400s
    in-band otherwise) and the continuation merges back onto the anchor row,
    again committing truncation + update together. Assistant rows carry
    their `thinking` on the wire (v1.79.62; gguf spells it
    `reasoning_content`), and an anchor with thinking and NO content RESUMES
    inside the open thinking block on both engines -- the new thinking is
    appended to the row's trace, and content follows once the model closes
    it. An anchor with content continues the content (thinking rendered
    closed before it). All three MLX families resume (v1.79.63: the channel
    parsers start inside their channel); a template with no thinking
    structure at all 400s in-band with the workaround named.
  - `overrides` layers one-shot sampler values over `params` (same allowlist
    + cap gates) and may carry `model` to generate with a non-stamped model.
    Keys are the store's (`enable_thinking`, `thinking_budget_tokens`), not the
    wire's (`thinking`); an unknown or cap-gated key is dropped silently.
    A stored `thinking_prefix` (v2.0.564) is sent only on a fresh reply that
    thinks: it is left off on `continue`, on any prompt ending in an assistant
    turn, and when thinking resolves off (explicit off, an off depth, the
    model's default switch off, or, since v2.0.565, an off default depth from
    heylook.toml or the template), where the engines would refuse it or it
    would reopen thinking. `samplers.thinking_runs` decides, the twin of the
    page's `isThinkingOff`. It stays stored either way. When it is sent
    (v2.0.565), the stream opens the reply's thinking with it at the first
    real chunk and the saved row's `thinking` starts with it, so a later turn
    with `preserve_thinking` replays the thought the model actually had.
  - Wire: Messages SSE grammar (`message_start` / `content_block_start|delta|
    stop` / `message_delta` / `message_stop`, same translator as
    `/v1/messages` -- so it inherits the v1.79.39 conformance changes above,
    including `thinking_delta` carrying both spellings) plus ONE namespaced
    extension event, always LAST:
    `event: heylook_saved` `data: {type, conversation_id, mode,
    end_reason:"complete"|"aborted"|"error", messages:[<full stored rows>],
    dropped_media:{images,audio}, timing:<the performance object, from the
    same builder as message_stop.performance (v2.0.78): peak_memory_gb,
    queue_wait_ms, prompt_tps, cache, speculative, decoding, ...>}` —
    the client's post-stream state is
    ASSIGNMENT from `messages`, never position arithmetic. An ABORTED run also
    reports `stop_reason:"max_tokens"` on `message_delta` (v1.79.40): it used
    to say `end_turn`, positively asserting the model finished, on the same
    stream whose `heylook_saved.end_reason` said `aborted` -- Anthropic has no
    cancellation value, so the nearest honest one is "stopped early for a
    reason that is not the model's own end". As of v1.79.44 BOTH
    Messages-grammar routes do this: `/v1/messages` gained the same rule
    (streaming and non-streaming) when it became cancellable, because the
    defect reappears on any path that can stop between tokens. v3 reads
    `end_reason`, not `stop_reason`, so this changes nothing here -- it
    matters for external clients, who have only the latter. In-band typed
    `error` events precede it on failure (invalid_request_error /
    api_error, same grammar as `/v1/messages`).
  - Persistence is server-owned: completion, abort, AND client disconnect
    all persist (disconnect via a detached task — a phone locking mid-stream
    loses nothing). Errors before any output persist nothing.
  - Arbitration: one active generation per conversation — a second POST gets
    409 `{error:{code:"generation_in_progress"}}`. While one is active,
    MESSAGE mutations on the conversation (POST/PUT messages, DELETE
    ?after, conversation DELETE) also 409 (v1.67.0; the same
    `generation_in_progress` envelope since v2.0.181, a bare `detail` before): the generation's
    commit truncates by position in its own transaction, and rows appended
    mid-stream by another client would be silently destroyed at that
    commit. Metadata PUTs (title/prompt/params) stay open.
  - Declared specials are ALWAYS stripped here, from the stream and from the
    row that is persisted (v2.0.38 removed the `show_special_tokens` field that
    could keep them — see the Messages section above). Unlike the Messages
    wire this route does not 422 a client that still sends it: the field is
    simply not declared, so pydantic's default `extra="ignore"` drops it and the
    request succeeds. That is DELIBERATE and it is the opposite call from
    `/v1/messages`, for a reason worth keeping. `/v1/messages` is a public wire
    with clients nobody here ships, so being told beats being ignored. This route
    has exactly ONE client (`streamGenerate`, called only from `chat.js`), and
    the client that would still be sending the field is a TAB OPEN ACROSS THE
    UPGRADE — assets are served `no-cache` and revalidate, so stale JS does not
    come from the HTTP cache, but a backgrounded tab keeps the modules it
    already loaded (the same fact `ctx.onResume` exists for). For that tab a 422
    means every generate fails until it is reloaded; ignoring the field means
    specials stop being kept and chat keeps working. Refusing loudly is right
    where the sender can fix it; here it only breaks the one client we ship. `_strip_history_specials`
    still runs on REPLAY and is not redundant with the generation-side strip —
    `content` is user-updatable, so an edited assistant row can carry a control
    token that must not re-enter a prompt.
  - v3 sends `overrides: {model, ...panel snapshot}` on every generate
    (v1.67.0): the store is the request's BASE, but panel writes to it are
    debounced/async — overrides carry the user's live intent past that
    window. A client with no such window can omit them.
- `POST /{id}/warm` `{overrides?, staged?}` → the `/v1/cache/warm` response (v2.0.582).
  `staged` (v2.0.585) is the media attached to a message still being written, as
  content blocks in send order: the prefill then ends where that message's text
  will start. `POST /v1/conversations/warm` does the same for a conversation not
  created yet; it also takes the create body's `model_id`, `system_prompt`,
  `system_media` and `params`.
  Prefills the stored conversation as the next send would feed it, built by the
  request builder generate uses, up to where the next user turn starts. Always a
  background warm (`messages_and_inference.md`): 200 `skipped` when the model is
  not loaded or busy, never a load, never a wait. Persists nothing. v3 calls it
  shortly after a conversation opens, a reply finishes, or the system prompt,
  thinking settings, model or a message changes.
- `POST /{id}/prompt` `{mode, message_id?, user_content?, overrides?,
  edits?:{message_id?,content?,thinking?}}` → `{prompt, model_id, provider,
  mode, continuation:"thinking"|"content"|null, dropped_media, unrendered_media,
  char_count, markers}`
  (v1.79.62). `markers` (v2.0.163): the model's own added tokens (special or
  not: turn markers, `<think>`, tool tags) that occur in `prompt`, longest
  first, read from its tokenizer files (a GGUF's header: control and
  user-defined tokens). v3 highlights exactly these and nothing else. The exact string generate would feed the model, rendered by
  the model's own engine (llama-server `/apply-template`; the MLX tokenizer's
  template through the same builder generation uses). Same rows, same
  builder, same overrides; `user_content` renders as the next user turn and
  `edits` as if saved onto the row it names (v1.79.63; absent `message_id`
  = the continue anchor; an unknown id is 404) -- nothing is persisted. 409
  when the model is not resident: a preview never loads a model. MLX renders
  the text template only (images in history are not represented). v3 calls
  it from the assistant editor ("Preview prompt", continue mode from the
  live boxes) and the composer's eye button (append mode with the draft).
- `GET /{id}/generate` (v2.0.282) → `{conversation_id, generating}`: whether a
  generation is running for `{id}` right now, with no store read. The v3
  client asks it, with backoff, only while the open conversation is
  generating with no local stream (a run it lost its subscription to), and
  fetches the conversation once when the answer turns false. An unknown id
  answers `generating: false`.
- `DELETE /{id}/generate` → aborts the active generation (partial persists;
  the Stop button's server-side spelling). 404 when none is active — on
  404 the v3 client aborts its fetch locally instead (covers the
  503-retry sleep and the pre-claim dispatch window).
- `POST /{id}/generate/reasoning-end` (v2.0.215) → `{signalled: 1, conversation_id}`
  (404 when no generation is active for `{id}`). Closes the active thinking
  block mid-stream without aborting the generation: on GGUF, forwards
  `{"id": cmpl_id, "action": "reasoning_end"}` to `llama-server`'s
  `POST /v1/chat/completions/control` (`#31390`, enabled by sending
  `reasoning_control: true` on thinking-enabled requests); on MLX, arms a
  standby `ThinkingBudgetCriteria` (`budget_exceeded = True`, `thinking_budget = 0`)
  and injects the closing `</think>` sequence (`\n` then `</think>`) on the
  next decode steps. v3 renders an inline **End thinking** button (`button.thinking__end`)
  in the streaming `<details class="thinking"><summary>` header whenever the
  model has the `thinking_budget` capability and hides it as soon as assistant
  content begins streaming.

## Presets (`/v1/presets`)

**Presets** (prefix `/v1/presets`, auth via `AccessGateMiddleware`; added v1.34.22): saved bundles, bases, composable add-ons (`kind: "addon"`), media-only packs (`kind: "media"`), sampler profiles, and reference-based recipes (`system_prompt` + optional `description` (`str | null`, normalized single-line/trimmed, schema v9) + optional `system_media` + `params` + optional `tags` (`list[str]`, normalized lowercase unique, max 32, added v2.0.447) + optional `external_key` / `seeded_sha256` / `prompt_mode` (`"replace"|"prepend"|"append"`, default `"replace"`) / `composition` (`list[str] | null`, added v2.0.433)). Resolved uniformly across all clients (frontend, external apps, CLI) via `POST /v1/presets/resolve`. `/v1/messages` remains strictly stateless and DB-free; a `/v1/messages` request naming `sampler`, `preset`, or `preset_id` is a `422`.
Response bodies are typed in `/openapi.json` (`Preset`, `PresetList`, `PresetDeleted`, `PresetSyncResponse`, `PresetResolveResponse`, `PresetSchemaResponse`).
- `GET /schema` (v2.0.447; `help` metadata v2.0.555) → `{channels, kinds, sampler_fields}` derived from `samplers.PRESET_CHANNELS`, `db.VALID_PRESET_KINDS`, and `samplers.SAMPLER_FIELD_SPECS` + `ChatRequest` field bounds. Single machine-readable source of truth for channel merge rules, preset kinds, and every sampler key's type, bounds, provider restriction, capability requirement, `/v1/messages` wire mapping, and structured `help` (`{summary, when_to_use, watch_out, sweet_spot, badges}` with `badges` drawn from `samplers.VALID_HELP_BADGES`).
- `GET /` (optional `?kind=base|addon|media|sampler|bundle|recipe&namespace=<prefix|empty>&tag=<tag>`) → `{presets:[{id,name,description,system_prompt,system_media,params,tags,external_key,seeded_sha256,prompt_mode,composition,kind,channels,namespace,prompt_sha256,created_at,updated_at}], total}` ordered by name. `kind` is server-derived from stored fields (`recipe` when `composition` is non-empty, `addon` when `prompt_mode` is `prepend`/`append` with text, `media` when `system_media` is non-empty without text/params, `sampler` when no text/media with `params` OR empty `params` carrying the `"reset"` tag, `bundle` when `replace` content + `params`, else `base`); `channels` lists which orthogonal channels (`text`, `media`, `params`, `tags`) the row carries; `namespace` is derived from the `external_key` prefix before the earliest `:` or `/` (`v2.0.437+`; `null` for personal presets, matched by `?namespace=`). `prompt_sha256` is the server-computed SHA-256 hex digest of normalized `system_prompt` (CRLF -> LF, whitespace-only -> `null`).
- `GET /export` (v2.0.460) query `?format=json|md` (default `json`) and optional `?id=<id_or_key>` → single `.json` or `.md` file (when `?id=` is given or only one preset exists) or a safe flat ZIP archive (`heylook-presets-json.zip` / `heylook-presets-markdown.zip`) with `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`. JSON exports inline stored `system_media` blobs as portable base64; empty store or missing `?id=` → `404`.
- `POST /import` (v2.0.460) multipart `files` (`.json`, `.md`/`.markdown`, or `.zip`), query `?dry_run=true|false` (default `true`) and `?overwrite=false|true` (default `false`) → `{mode, presets, actions, counts}`. Parses uploads through `preset_io.py` (deriving plain frontmatter-less `.md` names from filename stem; rejecting oversized archives `413`, unsupported extensions/corrupt ZIPs/duplicate names `400`) and delegates planning/apply to the shared `_run_preset_sync` engine.
- `GET /{id_or_key}` → single `Preset`, looking up internal `id` first and falling back to unique `external_key` (including slash-containing keys). Unknown → `404`.
- `POST /` (201) `{name, description?, system_prompt?, system_media?:[], params?:{}, tags?:list[str], external_key?, seeded_sha256?, prompt_mode?, composition?:list[str]}` → preset. Duplicate `name` or non-null `external_key` → `409`; blank name, invalid `prompt_mode`, or malformed `composition`/`tags` → `400`.
- `PUT /{id}` `{name?,description?,system_prompt?,system_media?,params?,tags?,external_key?,seeded_sha256?,prompt_mode?,composition?}` (only set fields patched — omitting `system_media` preserves existing media, `[]` clears it; `description:null|""` clears; `system_prompt:null` clears; `composition:[]|null` clears; `tags:[]|null` clears;
  empty→400; name or `external_key` collision→409; changing `system_prompt`, `system_media`, or `composition` auto-deletes any cached prefix snapshot for `{id}`) → updated preset.
- `POST /sync` `{presets:[{external_key?,name,description?,system_prompt?,params?,tags?,system_media?,prompt_mode?,composition?}], mode?:"dry_run"|"apply", overwrite?:false, auto_update?:false, sync_params?:false, reset_params?:false}` → `{mode, actions:[{external_key,name,preset_id,action,prompt_changed,prompt_sha256,seeded_sha256,remote_system_prompt?,param_diffs,prompt_diff}], counts}`. Matches by `external_key` first (preserving any user-renamed `name` on update), falling back to `name` (stamping an unused `external_key` cleanly or `409` on collision). Preserves/updates `description`, `prompt_mode`, `composition`, and `tags`. 3-way `auto_update` updates changed existing presets only when `remote.seeded_sha256` is non-null and equals `remote.prompt_sha256` (leaving user-edited and manually created presets intact with `action: "skip_existing"` and `remote_system_prompt` for client-side merge); `mode: "apply"` records `seeded_sha256` on creates and updates.
- `POST /resolve` `{presets:list[str], model?:str|null, system?:str, system_override?:str, params?:SamplerParams, inline_media?:true}` and `GET /{id_or_key}/resolve[?model=<id>][&system=...][&system_override=...][&inline_media=true|false]` → `{model, messages_payload, resolved_system_prompt, resolved_system_media, system_media_placement, resolved_params, resolved_tags, system_segments, param_sources, shadowed, resolved_presets:[{id,name,external_key,prompt_mode,kind,channels,tags,namespace}], dropped:[{key,reason}]}`. Implemented as three pure stages (`compose_preset_layers` -> `fit_composed_to_model` -> `to_messages_payload`): recursively expands any recipe `composition` left-to-right (failing loud `404` on any missing ref and `400` on cycles or nesting depth > 4), composes `system_prompt` by `prompt_mode` (`replace` / `prepend` with `\n\n` / `append` with `\n\n`; empty prompt makes no claim), merges `params` left-to-right (caller `params` win last), unions `system_media` and `tags`, and emits a full resolution trace (`system_segments` in rendered order so `"\n\n".join(s.text for s in system_segments) == resolved_system_prompt`, `param_sources` mapping each key to its winning preset ID or `"caller"`, and `shadowed` recording replaced text or overridden param keys). When `model` is omitted, returns the unfitted composition + trace (`model: null`, `messages_payload: null`, `dropped: []`) so UIs and CLIs share one compiler offline without duplicating fold logic. When `model` is supplied, inspects `model` **statically** (never loads an unloaded model): translates `enable_thinking` + `thinking_budget_tokens` into Anthropic `thinking` (`{"type":"enabled"|"disabled","budget_tokens"?:N}`, preserving `0` as the explicit uncap sentinel), drops unoffered `reasoning_effort` (respecting `off_rejects_depth`), drops `thinking_budget_tokens` when lacking `thinking_budget` or thinking is off, drops `MLX_ONLY_SAMPLER_KEYS` on GGUF/unsupported MLX, and resolves blob-backed `system_media` (`inline_media: true` base64 default, `false` compact URL refs) with `system_media_placement`: `"native"`, `"first_user"`, `"dropped"`, or `null`.
- `GET /{id}/system-media/{media_id}` (v2.0.347) → immutable stored preset system-image bytes.
- `DELETE /{id}` → `{status:"deleted",id}` (also deletes any cached prefix snapshots and system media for `{id}`).
- **Preset prefix snapshots (MLX, v2.0.296):**
  - `GET /snapshots` → `{snapshots:[{preset_id,model_id,filename,tokens,layers,file_bytes,prompt_sha256,backend,cartridge,source_tokens,compression_ratio}]}` (reads safetensors headers only; `cartridge: true` plus `source_tokens` / `compression_ratio` when compiled via `heylook cartridge build`).
  - `POST /{id}/snapshot` body `{model_id}` → prefills only `{id}`'s `system_prompt` on the currently loaded MLX `model_id` (400 if no prompt or non-MLX; 409 if not loaded) and saves a managed `heylook_prefix_snapshot_v1` file under `data/prefix_snapshots/`.
  - `POST /{id}/snapshot/load` body `{model_id}` → rehydrates an existing managed snapshot for `({id}, model_id)` into the loaded MLX model's prefix cache (404 if none; 409 if unloaded or stale). Called best-effort when applying a prompt-carrying preset in Chat.
  - `DELETE /{id}/snapshot` (optional `?model_id=`) → `{status:"deleted",preset_id,removed}`.
- **`applied_preset_ids` (added v2.0.433) / `applied_preset_id` (schema v6, added v1.39.16)** — on conversations,
  the ordered preset provenance stack a document is running (with `applied_preset_id` bidirectionally mirrored to the first entry for legacy clients). Written on EXPLICIT actions
  only: Apply, Layer, and Save stamp it, Del/Clear removes it for the active document, and
  a NEW document created from the selected/stamped preset stack stamps at birth
  (v1.59.0 inheritance -- starting-as IS an apply).
  A document whose state merely *matches* a preset is labelled by live
  client-side inference and is NEVER stamped — storing an inference could
  bind stale state to the wrong document after a failed load (the v1.39.7
  lesson). A stamp naming a deleted preset is self-healing: the client
  resolves stamps against the live preset list, so a dangling id simply
  reads as "no stamp". Note this is deliberately NOT carried inside
  `params`: that object is the sampler bag and everything in it reaches the
  model, so non-sampler state may never live there.
- `params_patch` (conversation PUT only, v2.0.578) changes only the keys it names: a value
  sets the key, `null` removes it, and stored keys it does not name are kept. Validated like
  `params`; sending both is a **400**.
- `params` (conversations and presets, on create and update) is validated on write
  since v2.0.184 (`schema/sampler_params.py`): the keys are the request's sampler fields
  (`samplers.REQUEST_SAMPLER_FIELDS`, which `PARAM_META` in `frontend/js/settings.js` must
  match; `test_sampler_roundtrip.py` pins it) with `ChatRequest`'s types and ranges. An unknown
  key or a bad value is a **422** naming it; a null is not stored. Whether a MODEL can use a
  key is not judged here (a document can change model): v3 removes what the selected model
  cannot use and says so, a preset save keeps only what the panel shows, and the generate
  route still drops it at send. A preset stores only the knobs it pins — absent keys stay on
  the null-means-cascade contract when applied. `thinking_prefix` (v2.0.564, up to 4096
  chars) is the one text key: stored like `seed` (never a model default), it is marked
  `content` in the registry so its text never enters `performance.sampling` or
  `message_stats`, and preset resolve drops it with `thinking is disabled` when the switch
  resolves off, with a depth reason when an off depth (the preset's own or, since v2.0.565,
  the model's default) leaves thinking off, and otherwise sends it as
  `messages_payload.thinking.prefix`.
  Presets survive `POST /v1/data/clear` AND store schema recreates (they're config, not data).
