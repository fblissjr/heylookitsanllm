# Provider and engine contract, thinking, sampling

## Providers & engine contract

- Two LLM providers (`Literal["mlx", "gguf"]`), canonical in `config.PROVIDER_CONFIG_CLASSES` (synced with `router.provider_map`). `LlamaServerProvider` is pure stdlib (no MLX import); "loaded" = running subprocess.
- Output is slotted `GenerationChunk` (`providers/base.py`); absorb new telemetry in `perf_collector.ChunkTelemetry`, never via attribute patches. Errors raise `GenerationFailed`/`InvalidGenerationRequest`.
- One `engine` contract (`providers/contract.py`): static half (`mlx_describe`/`gguf_describe`) + `provider.describe_observed()` at load. Reports call the SAME decision functions as spawn/request paths. Populate `setting.auto` for `load_setting` fields even when overridden. No absolute paths in `engine`.
- Generation audio input is gguf-only (400 on MLX, where audio towers are stripped at chat load). Embeddings retain full MLX towers and return pooled vectors without samplers/APC.

## Thinking

- **GGUF continuation:** Send `ChatMessage.thinking` as `reasoning_content` (`_wire_message`). Continuation echo stripping uses `_continuation_echo_chars` (pair); drop whitespace-only reasoning after echo only on closed-thought continuations.
- **MLX continuation & history:** Resume open thought via `_append_thinking_resume`. Channel-hop formats (`reply_follows_channel_hop`) refuse `thinking.budget_tokens` with 400. Content continuation extends via `vlm_inputs.continue_from_generation_prompt`. Adapt history via `vlm_inputs.thinking_for_template`; preserve `reasoning_content` across rebuilds via `carry_message_extras`.
- **Controls & cascade:** `thinking_controls.detect` derives switch, depth variable, and native depth values by rendering the in-force template (never hardcode a generic level scale). Unoffered `reasoning_effort` -> pre-stream 400 on `/v1/messages` (dropped on `/generate`, reconciled by `settingsBag.reconcile(model)`). Always pass explicit `enable_thinking` bool. Cascade reporters: `samplers.thinking_default()`, `sampler_defaults()`; frontend resolver: `applets/chat/index.js` `effectiveThinking`.
- **Prompt preview (`POST /v1/conversations/{id}/prompt`):** Resident models only (409 otherwise); never loads a model.

## Sampling

- 4-layer cascade: `GLOBAL_SAMPLER_FLOOR` (`temp 1.0`, `top_p 0.95`, `max_tokens 16384`, `KNOBS_OFF`) -> vendor metadata (`generation_config.json` / GGUF `general.sampling.*` via `capabilities._vendor_sampling_pairs`) -> `model.heylook.toml` / `heylook.toml` -> request.
- `/v1/messages` is stateless: `sampler`/`preset`/`preset_id` return 422 (`MessageCreateRequest`, tested through the route). Panel "overridden" check: `key in bag.samplerParams(model)`.

## Image cost (`POST /v1/models/{id}/image-plan`)

- Resident: asks the engine directly (MLX `vlm_prepare_inputs` on pinned worker in `generation_stream`; gguf `/v1/chat/completions/input_tokens`, no vision encode). Unloaded: `image_plan.plan_unloaded` estimates from static checkpoint/`mmproj` geometry (`estimated: true`, never loads weights/spawns), or 409 (`UnloadedPlanUnavailable`).
- Takes no generation gate. `target` is null on resident gguf. `MAX_SIZES` and `attachments.js` `MAX_ATTACH_IMAGES` must match.

## Template overrides & ladders

- Operator override is `chat_template.heylook.jinja` (`chat_template_files.py`, `/v1/admin/models/{id}/chat-template`); never writes through to vendor `chat_template.jinja` and ignores `use_sidecar_chat_template=false`. Routes must stay above `admin_api`'s `/{model_id:path}`. Validate in the engine-mirroring Jinja env (`raise_exception`, `strftime_now`, `tojson`, `{% generation %}`). Applies on reload (`stale` is null when unloaded).
- Never hand-copy subsets of `_AUTO_LADDER`.

Why and history: [sharp_edges/engine-contract.md](../architecture/sharp_edges/engine-contract.md) and [sharp_edges/mlx.md#template-ladders](../architecture/sharp_edges/mlx.md#template-ladders).
