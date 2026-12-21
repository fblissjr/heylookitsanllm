# Backend API Contract: Per-Model Config, Templates & Snapshots

Part of [docs/api_contract.md](../api_contract.md).

## Per-Model Config Editing

**Per-model config editing** (consumed since 2026-08-11, backend v1.52-1.53):
`GET /v1/admin/model-options` → `{providers:{[provider]:{fields:[{name,effect,
description,type,default,required,minimum?,maximum?,exclusiveMinimum?,exclusiveMaximum?,
enum?,arg?,ui?,shape?,reason?,load_setting?}]}}}` — every settable heylook.toml key per provider, derived
from the provider config classes (a new backend field appears in the UI with no frontend
change). `description` is the field's own help text and the only such text published
anywhere. The provider key is the engine a field reaches (the `engines` tag that
restated it was removed in v2.0.89); `max_queue_depth` is the one field whose description
says it governs the whole server, because the generation gate is process-global.
`description` is required on every field (the backend refuses to import otherwise), so a
UI may render it unconditionally.
NOT under `/v1/admin/models` (its `{model_id:path}` catch-all would eat the path).
`effect` says WHEN a change lands and drives the editor's layout:
`per_request`/`applies_live`/`descriptive` = immediate; `requires_reload` = saved to
heylook.toml, a loaded model keeps running as-is until reloaded (the editor offers
"Reload now" = `POST /{id}/reload?warm=true` after such a save, v1.62.0); `load_time_only` = rendered
disabled with the field's `reason`; `identity` fields are never listed. `arg` is the
llama-server flag spelling (shown as a hint, pinned to the emitted argv by a backend
test); `load_setting:true` (v2.0.136) marks a field the load panel offers and `/reload`'s
body takes; `ui:"advanced"` collapses the field into an Advanced group; `ui:"hidden"` means
NO editor renders it (declared on the field — gguf's host/port/server_binary/
startup_timeout_s, mlx's derived `vision` mirror — so the hide policy has one source
instead of a name-list copied into every consumer); `shape:"flag"` marks a bare
boolean flag. Array fields edit as one element per LINE, never comma-joined —
elements legitimately contain commas (`extra_args`: `--tensor-split "3,1"`).
`PATCH /v1/admin/models/{id}` body `{config:{key: value|null}}` →
`{model, reload_required_fields, warning?}`. Values are TYPED JSON (numbers as numbers);
**null means "unset — back to the default"** and removes the key from the model's own `model.heylook.toml` for a discovered model (v2.0.115; a file left empty is deleted), or from its heylook.toml entry (absent
IS how a default is spelled on disk; this is the same null-means-cascade philosophy as
guardrail #3). `reload_required_fields` is the server's provider-aware answer — the
frontend renders it rather than re-deriving reloadiness client-side. `warning` carries a
post-save config-reload failure. A value TOML can't store returns 400, not 500.
**422 for a `file_only` field or HTTP template path** (v2.0.123; `rpc`/`pipeline_peers` v2.0.208; GGUF `host`/`port` & `chat_template_source` HTTP guard v2.0.489): `server_binary`, `extra_args`, `chat_template_path`, `rpc`, `pipeline_peers`, `host`, and `port` (the set is `config.FILE_ONLY_FIELDS`, flagged `file_only:true` in `/v1/admin/model-options`, which also marks them `ui:"hidden"`) are set in `heylook.toml` only (stripped with a warning from untrusted `model.heylook.toml` sidecars by `ModelImporter._apply_sidecar`, and refused whole with `422` on HTTP `POST`/`PATCH`). Similarly, `MLXModelConfig.chat_template_source` over HTTP `POST`/`PATCH` accepts only the four keywords (`auto`, `jinja`, `tokenizer_config`, `chat_template_json`), refusing filesystem paths with `422` (TOML paths stay valid).
CAUTION for harnesses: the PATCH rewrites heylook.toml through `tomli_w`, which drops
every comment in the file — E2E checks must intercept it, never let it land (the E2E
server isolates only the DB, not heylook.toml).
**409 on a read-only instance** (v2.0.112): a server started with
`HEYLOOK_READONLY_MODEL_CONFIG` set (dev_server.sh, the E2E harness) refuses every
model-config write -- config PATCH/POST/DELETE, `/scan-config`, the chat-template
PUT/DELETE -- with 409 and a `detail` naming why. It still serves the same config.
`DELETE /v1/admin/models/{id}` → `{status,model_id,warning?}`: removes a heylook.toml
entry; a model under a scan folder is served again from discovery. There is no enabled
flag (retired v2.0.119: presence in a scan folder is served), so no disabled-override 409.
Every mutating admin route runs in the server's threadpool, not on the event loop: each
one re-runs the `[scan]` discovery walk (twice, counting the reload), so an `async`
handler would freeze in-flight SSE streams for its duration. Expect these calls to take
as long as a scan takes; other requests keep flowing meanwhile.

## Chat Template Override & Preview

**Chat template** (v2.0.22). `GET /v1/admin/models/{id}/chat-template` →
`{model_id, provider, template, origin, override_present, override_path,
writable, inert_reason, override_template, stale, prefix_stable, prefix_note, replay_stable, replay_note, engine_gaps, sources, notes}`. It reads FILES (and, for gguf, the GGUF header),
never a running process, so it answers for models that are NOT resident — the prompt
format a model will load with is the thing worth seeing before loading it.
`origin` is the ladder rung that won, the same phrase the load log prints.
`override_template` is the override file's OWN body, whether or not it won:
`template` is what the model RENDERS with, and the two differ exactly when an
override exists but lost the ladder. **An editor must show `override_template`**,
or a rejected template is unreadable from the surface that wrote it.
`inert_reason` is set when an override exists but something outranks it (an explicit
`chat_template_path` / `chat_template_source`, or a guard refused it): an editor whose
writes go nowhere is worse than no editor, so this is a field, not a note.
`stale` is `true` when the LOADED model renders with something other than what is on
disk now (edited since load — reload to apply), and **`null` when the model is not
loaded, which is NOT the same as `false`** — render the two differently.
`prefix_stable` (v2.0.94, plan W3's lint) says whether each turn's prompt extends the
previous one's, as a prompt cache needs; `false` means every turn re-processes history
and `prefix_note` says where, `null` means it could not be told. It is a warning, never a
refusal, and the same answer rides `engine.template.prefix_stable`.
`replay_stable` (v2.0.573) says whether, with `preserve_thinking` on ("Prior turns'
thinking: Include"), earlier thinking renders back byte for byte after the server's parser
splits it out of the reply, so the next turn can reuse the cache
(`chat_template_files.thinking_replay_stability`). `false` means every Include turn re-reads
the previous turn's thinking and `replay_note` says where; `null` means the template does
not replay thinking on plain turns (stock Gemma 4 replays it only on tool-call turns, which
the check does not simulate) or it could not be told. It costs only Include turns, so it is
reported apart from `prefix_stable`, and like it is a warning, never a refusal.
`engine_gaps` (v2.0.254, gguf only) lists the method calls in `template` that
llama-server's own template engine does not implement, as `.isalpha() at line 92`. Each is
a 500 on any request whose input reaches it, and only then, so it is a static scan
(`chat_template_files.llama_engine_gaps`) on every read. `[]` means none found, `null`
means not a gguf model or a template that does not parse. A warning, never a refusal;
the spawn logs the same warning for whichever rung won.
`sources` (v2.0.99, plan W3) lists every copy of the template present, in ladder order:
`{source, file, sha256, in_force, provenance, download_commit, prefix_stable, prefix_note,
replay_stable, replay_note, thinking, template}`. `provenance` is `downloaded` (the bytes still hash to huggingface_hub's
download record) | `modified since download` | `no download record` | `heylook override`
| `explicit path` | `embedded`. v3 lists them in the template panel with "Start an
override from this", which puts that copy's body in the editor as an unsaved draft; Save
is the usual validated write. The panel also shows the in-force template's
`engine.thinking` in one line. Both engines' load logs carry the in-force body's
sha256 prefix.

`PUT .../chat-template` body `{template}` writes `chat_template.heylook.jinja` beside
the weights and touches NO config; `DELETE` removes it (**404** when there is none, so a
no-op cannot read as a success). Both answer with the same resolved view the GET does,
so a client never re-fetches to learn what its write resolved to. A template that does
not parse or renders nothing is **400 with the reason** and nothing reaches disk — on
gguf a raised jinja exception is a 500 from llama-server, so a bad template on disk
breaks every request to that model at its next load. Both engines bind the template at
LOAD, so a successful write still needs a reload; that is what `stale` says.
Harnesses: this writes a real file into the model directory, so an E2E check must point
the model at a temp dir or intercept the PUT.

`POST .../chat-template/preview` (v2.0.541; depth in v2.0.548) body `{template?:str, preserve_thinking?:bool, reasoning_effort?:str}` →
`{off, on, off_chars, on_chars, off_tokens, on_tokens, baseline_source, delta_off_chars,
delta_on_chars, delta_off_tokens, delta_on_tokens, diff_off, diff_on, badges,
preserve_thinking_supported, preserve_thinking_default, reasoning_effort_supported,
reasoning_effort_values, off_error, on_error, error}`.
CPU-renders a fixed multi-turn sample conversation inside the engine-mirroring Jinja
environment without modifying disk or loading a model; diffs and char/token deltas compare
against the model's shipped vendor/embedded template when present (fast pure-Rust
`tokenizers.Tokenizer.from_file` token counts when `tokenizer.json` exists). `GET .../chat-template`
`sources[]` entries also carry `summary: str | null` parsed from any leading Jinja comment. Unparseable
templates return HTTP `200` with `error` set.

`preserve_thinking` (v2.0.541) is detected by rendering (`engine.thinking.preserve_thinking:
{variable, default, scope}` where `scope` is `"all"` or `"tool_calls"`, or `null`). Models
whose in-force template honors it advertise the `"preserve_thinking"` capability; when unset
in both request and model config, nothing is sent so the template's own default stands.

## Prefix Snapshots (MLX)

**Prefix snapshots (MLX, v2.0.295).** `POST /v1/admin/models/{id}/prefix-snapshot` body
`{filename?: "prefix_snapshot.safetensors", pin?: true}` →
`{filename, tokens, layers, has_drafter, file_bytes, backend, pinned, model?, warning?}`.
Exports the most recently cached prefix entry from a currently LOADED MLX model
(`PrefixCacheStore` on `b1_runner`) to a
`heylook_prefix_snapshot_v1` `.safetensors` file under the managed
`data/prefix_snapshots/models/<slug>/` directory (keeping model weight directories
read-only; writes atomically and refuses overwriting non-snapshot `.safetensors`
files with **409**). Refuses
non-MLX models and unsafe/non-`.safetensors` filenames (**400**), unloaded models or an
empty prefix cache (**409**, never loads a model), and readonly instances (**409** via
`refuse_if_readonly`). When `pin: true` (default), writes `prefix_snapshot_path` to the
model's `model.heylook.toml` and returns the refreshed `AdminModelResponse` in `model` so
the `#/models` panel updates in place. Turning a snapshot off is a normal
`PATCH /v1/admin/models/{id}` with `{config: {prefix_snapshot_path: null}}`.
