# Backend API Contract: Admin Models & Engine Contract

Part of [docs/api_contract.md](../api_contract.md).

## Admin Models, Sampler Defaults & Engine Contract

**Admin models** (`X-Heylook-Admin-Token`): `GET /v1/admin/models` →
`{models:[{id,provider,description?,tags,capabilities,config,loaded,source,
stale_reload_fields,engine,thinking_default,sampler_defaults,sampler_sources}], total}`.
`sampler_sources` (v2.0.163, also on `/v1/models`) names the layer each sampler default
came from: `model` (this model's own stored settings), `vendor` (its generation_config.json
or GGUF header) or `default` (heylook's floor); v3 shows it beside the value.
`source` (v1.70.0) is `"config"` (a heylook.toml `[[models]]` entry) or `"discovered"`
(found under `[scan].folders`, served with no entry). NOT derivable from `config`: a
discovered model's `config` is not empty — it carries what the scanner assigned
(`model_path`, `mmproj_path`, `modalities`, `supports_thinking`), so on the wire it looks
exactly like a hand-written entry storing those keys. The difference is that those values
are re-derived every load. Since v2.0.115 a save writes only the changed fields into the
model's own `model.heylook.toml` (no heylook.toml entry is materialised). v3 renders a
discovered model with a `no entry` token on the row and a disclosure above the config
editor saying a save writes that file. The list itself comes from the router's merged snapshot, so everything listed
is loadable -- a rescan-per-request would advertise models the loaded router cannot
serve.
`config` is the model's STORED keys only (`exclude_unset`, 2026-08-11) — absent IS how a
default is spelled in heylook.toml, and the config editor + the row's non-default summary
chip depend on telling "explicitly set" from "inherited default". The resolved dump it
used to be made every default look deliberately chosen (chip on every row,
`n_gpu_layers 999` rendered as an explicit choice). NB pydantic validators that ASSIGN
derived values must restore `__pydantic_fields_set__` or their fields leak back into
this dump as "stored" (`_resolve_modalities` does; a test pins it).
`stale_reload_fields` (2026-08-11) is SERVER-derived: the requires_reload keys whose
saved value differs from what the loaded process was built with (always `[]` when not
loaded), plus `chat_template` (v2.0.139) when the template file a respawn would use
differs from the one the process loaded -- a sidecar created, edited or deleted beside
the weights moves no config field. It's the truth behind v3's "config changed — reload to apply" row marker —
client-side bookkeeping of the same fact dies on remount and drifts on partial
failures;
`thinking_default` (v1.79.62, every provider, always a bool; also on every `/v1/models`
entry since v1.79.63, same value): what thinking resolves to
for this model when a request says nothing -- the sampling cascade's own answer for an
empty request (`config.enable_thinking`, else the thinking CAPABILITY, which is the
v1.79.62 fallback: a model that can think, thinks). A `default_sampler` rung sat between
them until v2.0.30 removed the named-sampler system.
Derived, so answered for unloaded models. v3 labels the tri-state thinking control's
"Model default (on|off)" with it and the composer's thinking button reflects it; a request
`enable_thinking: false` is the explicit off.

`sampler_defaults` (v2.0.21, every provider; also on every `/v1/models` entry, same
value): ONE FLAT OBJECT of key → value — what EVERY sampler key resolves to for a request
that says nothing, from the same cascade (`samplers.sampler_defaults`, sibling of
`thinking_default` and bound by the same never-re-derive rule). Keys are a subset of
`REQUEST_SAMPLER_FIELDS`; a key the cascade does not set is absent, and the UI falls back
to the word "auto" for it. Its `enable_thinking` equals the row's `thinking_default` BY
CONSTRUCTION — one cascade call feeds both, so they cannot drift.
It was `{"off": {...}, "on": {...}}` until v2.0.33, and that nesting was earned while the
anti-loop overlay moved `presence_penalty` off the thinking switch: the panel's thinking
control is live, so reporting one state while the user had the other selected put a wrong
number on screen. v2.0.32 removed the overlay, the two halves became identical in every key
but `enable_thinking`, and the shape was reporting a distinction the cascade no longer made.
Each engine's vendor layer is included exactly where that engine's provider includes it
— MLX from `generation_config.json`, gguf from the GGUF header's `general.sampling.*` —
so a gemma row and a Qwen3.6 gguf row each report their own top-k rather than the
global floor's. v3 uses it as the placeholder in every blank sampler field, so a
reader can see what an untouched control means without generating to find out. Both MLX and
GGUF model configs accept per-model `thinking_budget_tokens` (`>= 1`) and `repetition_context_size`
(`>= 1`) defaults (`EFFECT_PER_REQUEST`, never `seed` or `system_prompt`). Stored model-level
`thinking_budget_tokens` is silently dropped when thinking is off or the model lacks
`thinking_budget`, while an explicit request `thinking.budget_tokens: 0` (or
`thinking_budget_tokens: 0`) acts as the uncap sentinel overriding any model default (popped
before reaching MLX or `llama-server`). A field
is rendered as OVERRIDDEN whenever a non-null value survives `samplerParams(model)` — including
an explicit `top_k`, `presence_penalty`, or `thinking_budget_tokens` of `0` (kept on the wire as
explicit OFF/uncapped so a request can override a vendor or model-file default).

`engine` (v2.0.73, plan W13) is the ONE ENGINE CONTRACT, the same object on every
`/v1/models` entry (`providers/contract.py`). It replaced the top-level `effective_loader`,
`context_length` and `context_running`. Same keys on every engine:
`{runtime, context:{length, running}, template:{origin, path, sha256, running_sha256, prefix_stable},
settings:{<name>: {value, configured, auto, reason, provenance, effect}},
cache, thinking, speculative, decoding, vision, embedding, audio, image}`. (`steering`, plan W14's
slot, was removed with LLM activation steering in v2.0.403.)
- Every leaf of `runtime`, `context` and `template` is a Fact
  `{value, provenance, source}`. `provenance` is `derived | configured | observed |
  observed_cached | unknown | not_applicable`; a value whose provenance is `unknown` or
  `not_applicable` is null. `source` and `reason` are sentences for a person, ready to
  display.
- `runtime` is the library that runs the model: `mlx | llama.cpp` (since v2.0.527,
  Wave B3B, every MLX model runs directly on heylook's native MLX engine; `mlx-vlm` and `mlx-lm` no longer appear).
  DERIVED from the provider, so it answers for unloaded models -- the set a live harness
  chooses its engine arms from.
- `context.length` is the ceiling the files declare, from the ONE resolver
  `capabilities.model_context_length` (the GGUF header's training context; MLX
  `config.json`, or the entry's own `context_length`, then `configured`) -- the number the
  provider refuses an over-length prompt against (**400**). `context.running` is what the
  resident gguf process was sized to (`/props` at ready), `unknown` until loaded, and
  `not_applicable` on MLX, which has no fixed allocation. `config.ctx_size` is what was
  ASKED; absent means llama-server chose, and `running` is what it chose.
- `template` is the ladder rung, the file (basename; null when embedded), the sha256 of
  the body the next load uses, the sha256 of the body the running process loaded,
  `prefix_stable`, and `caps` (v2.0.216: `observed` on a loaded gguf process from
  llama-server's `/props` `chat_template_caps` — `{supports_system_role, supports_tools,
  supports_parallel_tool_calls, supports_typed_content}`; `unknown` while unloaded;
  `not_applicable` on MLX).
- `settings` covers EVERY configurable field of the provider (derived from the config
  class, never listed) plus load decisions with no field: gguf `binary`,
  `image_max_tokens`, `metal_keep_alive`. `configured` is non-null
  only for a value a heylook.toml entry stores AND that differs from what discovery derives
  for that file (else the schema default): a materialized entry's copies read as
  `derived` with reason "stored ... same as derived". Sampler keys carry the cascade's
  own answer, equal to `sampler_defaults`. The micro-batch and image cap on gguf are
  `unknown` until a spawn decides them.
- `cache` (v2.0.79, plan W5) is the model's prompt-cache profile, a map of Facts whose
  keys are fixed per engine, loaded or not. gguf: `reuse_class` (`checkpointed` for a
  recurrent or sliding-window header, `truncates anywhere` for full attention; the
  header's answer, since llama.cpp decides from the memory it builds), `kv_shift`
  (v2.0.207: true when `--cache-reuse` is active — auto 256 tokens on text-only
  `full_attention` models via `cache_reuse`, or configured; false whenever a projector
  loads or on recurrent/sliding-window models), `ram_budget_mib`, `checkpoints`,
  `checkpoint_min_spacing` -- each as the spawn will get it: `extra_args`, then the
  config field (`cache_ram_mb`, `ctx_checkpoints`, `checkpoint_min_step`), then
  heylook's auto rule or llama-server's default (v2.0.207: when `cache_ram_mb` is unset,
  `ram_budget_mib` is `unknown` until load and then `observed` from `_auto_cache_ram_mb()`,
  which sizes `-cram` up to 32768 MiB from live working-set headroom; `checkpoint_min_spacing`
  auto-resolves to 256 on recurrent and sliding-window models). MLX (heylook's `b1_runner` CoW `PrefixCacheStore`):
  `reuse`, `reuse_mode` (`cow_prefix`, `cow_prefix_recurrent`, or `uncached` when a model uses an unsupported cache class),
  `image_reuse` (true when `PrefixCacheStore` is active), `checkpoint_interval`,
  `checkpoint_captures` (near-end, coarse interior, and system-prompt snapshots one request
  takes), `checkpoint_entries` (snapshots kept across requests,
  under the byte budget), `memory_budget_bytes` (`vlm_engine.APC_MEMORY_SHARE` of the
  Metal working set, v2.0.252; `APC_MEMORY_MAX_GB` in the server's environment overrides it),
  `vision_cache_budget_bytes` (per-image `VisionFeatureCache` byte ceiling on served vision models, `not_applicable` on text-only), `disk`
  (false); `reuse_mode`, `image_reuse` and `memory_budget_bytes` are `unknown` until
  load, then `observed`. What a request actually reused is `usage` and
  `performance.cache`, not this.
- `speculative` (v2.0.120), Facts: `drafter` (basename, `built-in MTP head`, or null with the
  reason: none found, or turned off in the model's own file), `type` (pinned or inferred from
  the drafter's header), `in_force` (`unknown` until load; then `observed`: true, or false with
  why -- the fit check dropped the drafter, llama-server could not load it, or none is set).
  MLX (v2.0.187, extended v2.0.510): `drafter` (the drafter folder's basename, `"built-in MTP head"`, or null with the reason), `type`
  (the drafter's config.json `model_type`), `drafter_backend` (`native`), `block_size` (derived or observed effective block total), `in_force` (`unknown` until load; then `observed`:
  true, or false with why -- the drafter would not load or did not fit, or none is set). On
  `kind == "mtp"` (since v2.0.250) and `kind == "dflash"` (`DFlash`/`DFlash2`, since v2.0.421), `presence_penalty` and `repetition_penalty` draft and a
  thinking budget drafts (since v2.0.223); `layer_contrast`, `pipeline_parallel`, and prompts exceeding `draft_max_context` run undrafted and carry no
  `performance.speculative`. Unsupported drafters fail closed at model load (`drafter_skipped`).
- `decoding` (v2.0.147), Facts: `mode` (`autoregressive`), `request_fields` (the request fields that engine path
  reads; null = every sampler field), and on MLX models
  `runner` (`b1_runner` for heylook's single-row runner), `model_backend` (`native`), observed `kernels` (active fused Metal kernel flags after load), plus optional observed `pipeline` (asymmetric distributed
  pipeline rank summary) and
  `prefix_snapshot` (preloaded `heylook_prefix_snapshot_v1` basename and token count). gguf: autoregressive, null, `derived`. MLX: autoregressive, null, `derived` / `observed`.
- `health_warnings` (v2.0.510): optional list of lightweight checkpoint warnings (`[{code, severity, message}]`, e.g. unquantized >35 GiB checkpoint, `<= 4-bit` tied embeddings or vision tower, or high default `reasoning_effort`). They come from metadata, plus a few rows of embedding scales on a 4-bit Gemma 4 build: an embedding packed from a QAT checkpoint's Q4_0 grid (v2.0.574) raises no tied-embeddings warning. Null when none apply.
- `thinking.budget` (v2.0.147): `{enforced, reason}` for a model with a thinking switch,
  else null. MLX `enforced` is heylook's own marker check (the same one behind the
  `thinking_budget` capability). gguf is `null` = unknown: llama-server finds the thinking
  end tags per request with its own chat parser and exposes no static answer, so the
  panel's budget row says the cap may not be enforced.
- `vision` (v2.0.347): derived vision capability and patch-grid geometry on served vision models (null elsewhere): `{supports_system_media, supports_video, patch_align_px, min_pixels, max_pixels, native_grid_px, temporal_patch_size, max_soft_tokens, supported_soft_tokens}`. Derived statically from MLX preprocessor/config files or GGUF `mmproj` `clip.vision.*` keys plus the runtime template probe (`template_supports_system_media`), matching the `"system_media"` entry in `capabilities`. `supported_soft_tokens` lists discrete supported soft-token budget tiers (e.g. `[70, 140, 280, 560, 1120]` on Gemma 4) when declared, letting `/image-plan` budget recommendations target higher tiers instead of clamping at the default `max_soft_tokens`.
- `image` is an explicit null (reserved placeholder; image cost is served via `POST /v1/models/{id}/image-plan` and `engine.vision`).
- No absolute path appears anywhere in `engine` (LAN clients read `/v1/models`); paths
  are basenames. The admin row's `config` still carries full paths.
- Checked through both routes by `tests/contract/test_engine_contract.py`.
Adding it moved `GET /v1/admin/models` and `GET /v1/admin/models/{id}` off the event loop
(plain `def`): the derivation stats each served model's `config.json`.
`GET|PUT /v1/admin/models/scan-config` (v1.70.0) → `{folders,
scan_interval_seconds,models_served,warning?}` (`watch_hf_cache` retired v2.0.118). The `[scan]` table from heylook.toml --
the watch folders discovery serves from. PUT takes any subset (absent = leave alone),
writes heylook.toml (comments survive), then reloads the router, and answers with
`models_served` so the UI can name the consequence rather than say "Saved".
`scan_interval_seconds = 0` switches discovery off; other values schedule nothing
(the periodic rescan retired v2.0.118; discovery runs at load and reload). This is the
"add models" flow.
`POST /{id}/fit` (added v1.60.0) body `{config_overrides?:{key: value|null}, headroom_gb?:8}` →
`{weights_gb, headroom_gb, reclaimable_gb, working_set_gb?, max_buffer_gb?,
sysctl_wired_mb?, sysctl_suggest_mb?, kv_headroom_gb?, headroom_thin, hard_working_set,
verdict:"pass"|"warn"|"fail", lines:[{ceiling,verdict,need_gb,have_gb,note}],
sizing_notes:[]}` — the server-computed memory-fit verdict
(`heylook_llm.ram_fit`, same computation as `scripts/ram_report.py`). The UI
RENDERS this and never re-derives fit client-side. `config_overrides` are
candidate (unsaved) edits over the stored config, `null` = reset-to-default
(the PATCH spelling); read-only, ignores sizing-irrelevant keys.
`hard_working_set` carries the engine asymmetry (provider-derived: over the
Metal working set is FAIL for MLX, WARN for gguf, which loads past it and
degrades into paging). `sysctl_suggest_mb` is non-null ONLY while `iogpu.wired_limit_mb` is at its
OS default AND the working set is exceeded or `headroom_thin` is true — show
the sysctl hint iff present. `headroom_thin` (v2.0.13) = working-set headroom
under `ram_fit.THIN_HEADROOM_GB`: the gguf provider then spawns with
llama-server's own micro-batch rather than its 2048 auto value, and a
decode-time Metal OOM at full context is possible; the panel says both. 404 unknown id; 422 `{field:"model_path",...}` when
the (overridden) path does not exist. Every number is measured (file sizes,
device properties, vm_stat); the never-set `estimated` flag was removed in v2.0.151.
`POST /{id}/load[?warm=true]` → `{status:"loaded",model_id,warmed?,warm_ms?|warm_error?}` (400 unknown id, 500 load failure; `warm=true` additionally runs a 1-token generation through the real generation path -- the canonical readiness call for spawn harnesses, 2026-07-20);
`POST /{id}/reload[?warm=true]` with an optional JSON body of load settings (added v1.62.0; body v2.0.136) → unload + load(+warm) as ONE
server-owned operation, exact `load` response shape (shared body, so the warm
contract cannot fork). Reloading an unloaded model is just a load. This is
what v3's "Reload now" sends -- the old browser-driven unload-then-load pair
could strand a model unloaded if the tab died between the calls.
The body (plan W1, v2.0.136; it replaced v1.79.61's `?ctx_size=N` query) is an
object of the provider's `load_setting` fields from `/v1/admin/model-options`
(gguf: `ctx_size`, `flash_attn`; MLX has none), e.g. `{"ctx_size": 65536,
"flash_attn": null}`. Each value is the one to load with, PERSISTED as the model's
config through the one writer a PATCH uses, so the load panel and the models-page
editor read the same value; `null` = the default = drop the stored key (context
from the model fitted to memory; flash attention ON since v2.0.207 — it was off in
v2.0.176–v2.0.206). `flash_attn` takes `on`, `off` or `auto` (llama-server's device
probe); `engine.settings.flash_attn.auto` always carries `"on"` even when a non-default
is stored so `load-panel.js` always renders `flash attn: default (on)`. A key that is not a load setting of the model's provider is a 400 naming the
ones it has; a value the field refuses (`ctx_size` under 512, `flash_attn:"sometimes"`)
is a 400 naming the field. Same values + resident + nothing stale = a plain load, no
restart. This is what chat's Load/Reload button sends for a gguf model; `/load`
stays the call for everything else;
`POST /{id}/unload` →
`{status:"unloaded"|"not_loaded"}`; **409** while the model is generating. `POST /scan` and `POST /import` were retired in v2.0.72 with
`heylookllm import`: every model lives in a watch folder (`/scan-config` above) and is
served with no entry, so there is nothing to scan for or import.

`GET /v1/admin/models`'s `capabilities` is DERIVED through the same helper `/v1/models`
uses (`capabilities.py`, extracted 2026-08-07). It previously reported the stored
`ModelConfig.capabilities` OVERRIDE, which is empty on every entry that never hand-wrote
one — so the Models page listed no capabilities at all while chat, one endpoint over,
gated its entire UI on them.

`POST /v1/models/{id}/load?warm=true` is what v3's Load button sends, so "Loaded" means ready
rather than merely resident; the page renders `warm_ms` as a note and surfaces
`warm_error` without calling the load a failure (the model is loaded either way).
(`GET /{id}/status` → `{loaded, memory_mb, memory_source, context_used, context_capacity,
requests_active, requests_queued}`: one model's slice of the same `get_metrics` call that
`/v1/system/metrics` makes (v2.0.146), on every engine, so the two cannot disagree; every
field but `loaded` is null when not loaded or not known. The perf page reads
`/v1/system/metrics`; `/status` is for a client that asks about one model.
`requests_waiting` (v2.0.140) is now `requests_queued`, the metrics name.) (Backend also exposes status/validate — `/discovered` retired v2.0.118; the sampler roster and
bulk-default-sampler routes were removed in v2.0.30; out of scope unless a
trimmed feature needs them.)

- **Shared-prefix branch batching (`v2.0.556`):** MLX chat models advertise `"shared_prefix_batch"` in `capabilities` and expose `engine.decoding.min_branch_batch_size` (`2` on native MLX, empirically measured against sequential `B=1` with MTP enabled; `not_applicable` on GGUF). Clients with `2..8` same-prefix arms should route to `POST /v1/messages/branches`.
