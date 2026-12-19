---
paths:
  - "src/heylook_llm/providers/**"
  - "src/heylook_llm/{router,samplers,capabilities,thinking_controls,thinking_parser,reasoning_parser,chat_template_files,image_plan,model_ops_api,admin_api}.py"
  - "frontend/js/{settings,engine}.js"
  - "frontend/core/ui/settings-panel.js"
---

# Provider and engine contract, thinking, sampling

## Providers & engine contract

- Two LLM providers (`Literal["mlx", "gguf"]`), canonical in `config.PROVIDER_CONFIG_CLASSES` (synced with `router.provider_map`). `LlamaServerProvider` is pure stdlib (no MLX import); "loaded" = running subprocess.
- Provider output is the owned, slotted `GenerationChunk` (`providers/base.py`); absorb new telemetry in `perf_collector.ChunkTelemetry`, never via attribute patches. Errors raise `GenerationFailed`/`InvalidGenerationRequest`.
- One `engine` contract (`providers/contract.py`): static half (`mlx_describe`/`gguf_describe`) + `provider.describe_observed()` recorded at load. Reports call the SAME decision functions as spawn/request paths. Populate `setting.auto` for `load_setting` fields even when overridden. No absolute paths in `engine`. Pinned by `tests/contract/test_engine_contract.py`.
- Generation audio input is gguf-only (400 on MLX, where audio towers are stripped at chat load). Embeddings retain full MLX towers and return pooled vectors without samplers/APC.

## Thinking

- **GGUF continuation:** Send `ChatMessage.thinking` as `reasoning_content` (`_wire_message`). Continuation echo stripping uses `_continuation_echo_chars` (pair); drop whitespace-only reasoning right after echo only on closed-thought continuations.
- **MLX continuation & history:** Resume open thought via `_append_thinking_resume` (`resumes_thinking` on routing parsers). Channel-hop formats (`reply_follows_channel_hop`: harmony, recipient channels, message frames) refuse `thinking.budget_tokens` with 400. Content continuation extends the generation prompt when needed (`vlm_inputs.continue_from_generation_prompt`, e.g. Gemma 4). History thinking adapts per template (`vlm_inputs.thinking_for_template`), and `carry_message_extras` preserves `reasoning_content` across `vlm_inputs` message rebuilds.
- **Controls & cascade:** `thinking_controls.detect` derives switch, depth variable, and template-native depth values by rendering the in-force template (never hardcode a generic level scale). Unoffered `reasoning_effort` -> pre-stream 400 on `/v1/messages` (dropped on `/generate` and reconciled by `settingsBag.reconcile(model)`). Always pass an explicit `enable_thinking` bool to templates. `samplers.thinking_default()` and `sampler_defaults()` are the canonical cascade reporters; `applets/chat/index.js` `effectiveThinking` is the frontend resolver.
- **Prompt preview (`POST /v1/conversations/{id}/prompt`):** Resident models only (409 otherwise); never loads a model.

## Sampling

- 4-layer cascade: `GLOBAL_SAMPLER_FLOOR` (`temp 1.0`, `top_p 0.95`, `max_tokens 16384`, `KNOBS_OFF` identity values) -> vendor metadata (`generation_config.json` / GGUF `general.sampling.*` via `capabilities._vendor_sampling_pairs`, called through source modules; pinned by `test_vendor_layer_reaches_the_report_on_every_engine`) -> `model.heylook.toml` / `heylook.toml` -> request.
- `/v1/messages` is stateless: `sampler`/`preset`/`preset_id` return 422 (`MessageCreateRequest`, tested through the route). Panel "overridden" check is `key in bag.samplerParams(model)`.

## Image cost (`POST /v1/models/{id}/image-plan`)

- `image_plan.plan` asks the resident engine directly when loaded (MLX `vlm_prepare_inputs` on pinned worker in `generation_stream`; gguf `/v1/chat/completions/input_tokens`, no vision encode). When unloaded, `image_plan.plan_unloaded` estimates from static checkpoint / `mmproj` vision geometry (`estimated: true`) without ever loading weights or spawning a subprocess, returning 409 (`UnloadedPlanUnavailable`) when static geometry is unavailable.
- Never loads a model and takes no generation gate. `target` is null on resident gguf. `MAX_SIZES` and `attachments.js` `MAX_ATTACH_IMAGES` are pinned together by `TestImagePlan`.

## Template overrides & ladders

- Operator override is `chat_template.heylook.jinja` (`chat_template_files.py`, `/v1/admin/models/{id}/chat-template`), never writing through to vendor `chat_template.jinja`, unaffected by `use_sidecar_chat_template=false`. Routes must stay declared above `admin_api`'s `/{model_id:path}`. Validate before writing in the engine-mirroring Jinja env (`raise_exception`, `strftime_now`, `tojson`, `{% generation %}`). Changes apply on reload (`stale` is null when unloaded).
- Never hand-copy subsets of `_AUTO_LADDER`.

Why and history: [sharp_edges.md](../../docs/architecture/sharp_edges.md) "Providers", "Thinking and sampling", and [#template-ladders](../../docs/architecture/sharp_edges.md#template-ladders).
