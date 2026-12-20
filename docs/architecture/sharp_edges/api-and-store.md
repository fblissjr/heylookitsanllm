# Sharp edges: model registry, config, API, and store

Part of [sharp_edges/](./README.md). Rules: [registry-config.md](../../rules/registry-config.md) · [api-and-store.md](../../rules/api-and-store.md).

## Model registry and config

### Model discovery

(v1.69.0, `model_registry.py`) `heylook.toml` (formerly `models.toml`) is override-only: anything under
`[scan].folders` is served with derived defaults, so a new download needs no
import, no symlink, no edit. The merge is load-time (`ModelRouter._load_config`,
so startup and reload both get it) and never writes `heylook.toml`; a
`[[models]]` entry is served exactly as written and always wins, and discovery
can only add.

Matching is the resolved `model_path` (`.resolve()` follows symlinks), never
the id. An id is derived from the directory name, so a hand-renamed entry
stops matching itself, and vendor symlinks in a model folder make one file
reachable by two spellings sharing no prefix. That pair silently duplicated a
Muse-Glimmer entry (with a wrong `supports_thinking`) on 2026-08-17, which is
also why the importer now dedups on resolved path. Discovery is best-effort: a
failing scan is logged and dropped, never fatal.

Admin edits materialize an entry on write (`update_config` /
`toggle_enabled`) because editing is the override; reads never do, or browsing
the models page would grow the file. `remove_config` deliberately does not
materialize: the next scan would serve it back, and a "removed" model that
reappears is worse than a clear no.

The router keeps `max_loaded_models=1` by default (LRU evict + pin +
idle-unload via `idle_unload_seconds` / `unload_after_idle_seconds`).

### Explicit entries get no derived fields

An explicit entry receives none of discovery's derived fields, and that is the
sharp edge of "served exactly as written": `merge_discovered` skips a
discovered model whose resolved path an entry already names, so nothing
re-derives for it ever again. Adding one field means hand-writing every other
field that model needs.

It bit twice on 2026-09-06 in two different mechanisms. Materialization wrote
a thin entry (identity + `model_path`) on the stated reasoning that the rest
was "re-derived at load", so a `reload?ctx_size=` cost a vision model its
`mmproj_path`, and the next spawn had no `--mmproj` with the projector sitting
unreferenced beside the weights (fixed v2.0.8: materialization now writes the
whole derived config, and the comment claiming otherwise went with it). And
enabling `spec_type` on a text model required writing `draft_model_path` out
longhand, because the drafter the importer would have auto-paired is not
contributed to an entry that exists.

### Config effect classes

Every provider-config field declares when a change takes effect
(`json_schema_extra={"effect": ...}`, the classes in `config.EFFECT_CLASSES`).
The reload set and `/v1/admin/model-options` derive from it (the import
allowlist did too, until import was retired in v2.0.72), because hand-written
second copies drifted; a new field must be classified or `config.py` refuses
to import.

Invariants (v1.55-56; current reference: [backend_core.md §4](../../wiki/backend_core.md#4-configuration-engine--toml-comment-preservation)):
`reload_config()` pushes per_request defaults into loaded providers, which are
construction-time snapshots otherwise ("applies immediately" was a lie before
this). Admin responses serialize config with `exclude_unset`, since absent is
the default's spelling; a validator that assigns derived fields must restore
`__pydantic_fields_set__` or they leak back as "stored". `stale_reload_fields`
on admin responses is the server-derived "saved but the process runs the old
value" truth, never rebuilt client-side.

### toml comments

`heylook.toml` comments survive admin writes (v1.58.0, `toml_comments.py`), but
only while their anchor is unchanged, so a note can never outlive what it
describes. A comment on a top-level key needs that key's value unchanged;
every comment inside a `[[models]]` entry needs that whole model
byte-identical (normalized through `tomli_w`, so old hand-formatting does not
pin anything); a block sitting above a `[[models]]` header additionally needs
that following model unchanged and still next. Consequence: a comment on the
value you are patching is deliberately dropped, so provenance for a value you
are changing belongs in the agent rules, this file, or `internal/`, not next to the
value.

Mechanism invariants: `tomli_w` stays authoritative for values, layout and
order; tomlkit is used strictly read-only for comment extraction, and comments
are injected as lines into the fresh render, gated on the merged text parsing
to exactly the fresh render's values. Any doubt degrades to a comment-less
write, never a refusal. Never graft comments into a tomlkit-parsed document
instead: mutating any item of a parsed array-of-tables (even comment trivia)
makes `tomlkit.dumps` re-render the AoT as an inline array, which is malformed
for nested tables. That is the failure mode that sank the first attempt
against `test_import_reimport.py`.

## API and store

### App assembly and routers

`api.py` has been app assembly only since v1.79.67 (lifespan, the MODEL_BUSY
handler, router mounting; CORS until v2.0.123). Every route is a `*_api.py`
router (`rlm.py` carried its own until RLM was removed in v2.0.123), the
OpenAPI narrative is `openapi_doc.py`, and
the static frontend is `frontend_static.py` (extracted v1.79.77). Root is gone
(v1.79.76: the frontend serves `/`). The shared inference-route guards lived
in `request_guards.py` until v2.0.30 removed it with the named-sampler
system; what remains of that concern is a wire-model validator on
`MessageCreateRequest`.

**The Host check (v2.0.137).** Removing the CORS wildcard stopped other sites
reading answers cross-origin, but not DNS rebinding: a page on another site
points its own hostname at this machine's LAN address and reads everything as
its own origin, from a browser already inside the LAN, which "LAN-only" does
not cover. The Host header is the only thing that shows it, so
`host_check.HostCheckMiddleware` answers only an IP address (rebinding always
arrives with a name), `localhost`, the machine's own names, or a name in
heylook.toml's `allowed_hosts`. Allowing every IP address is what keeps a LAN
client that uses the address from being locked out; a client that uses a
LAN DNS or VPN name needs that name listed, and the refusal says so in its
body and once in the log. `["*"]` turns the check off. Owner-agreed
2026-09-24 in the improvement loop's security findings.

**One app-wide access gate, zero IP exemptions (v2.0.263).** The v2.0.127 key
was removed because it lived on individual routers (`messages`, `load`,
`requests`) and left `conversations`, `notebooks`, `presets`, and static assets
wide open -- looking like authentication without being it. `AccessGateMiddleware`
(`src/heylook_llm/auth.py`) sits as a pure ASGI middleware directly inside
`HostCheckMiddleware`, so every route, static asset, SSE stream, and future
router shares one gate, and `tests/contract/test_access_gate.py` walks
`app.routes` (recursing through `_IncludedRouter`) to fail CI if any route
outside `EXEMPT_ROUTES` answers anything other than 401 without credentials.
Three traps shaped its design:
- **Never store the key in `heylook.toml`**: `/v1/admin/config` reads and writes
  `heylook.toml`, so `AppConfig` and `SettingsSchema` explicitly reject `api_key`.
  The key comes only from `HEYLOOK_API_KEY` or a mode-600 `~/.heylook/api_key`
  (`$HEYLOOK_API_KEY_FILE`), failing closed (`503`) if group/other bits are set.
- **Never exempt loopback or LAN IPs**: reverse proxies on another LAN host and
  loopback forwarders (`tailscale serve`) hide real client addresses behind a
  LAN IP or `127.0.0.1`; exempting either exempts everyone.
- **Always-on Origin, `Sec-Fetch-Site`, and `frame-ancestors 'self'` (v2.0.264)**:
  even when no API key is configured, an unrelated web page open in the local
  machine's browser can `POST` to `http://127.0.0.1:<port>/v1/data/clear`,
  model load/unload, cache clear, or reload without triggering a CORS preflight
  (and the frontend never sends `X-Heylook-Admin-Token`, so setting that token
  breaks its admin views). Likewise, `SameSite=Strict` alone does not stop
  sibling subdomains (`same-site`) or other loopback ports. `AccessGateMiddleware`
  therefore unconditionally sends `Content-Security-Policy: frame-ancestors 'self'`
  (`+ X-Frame-Options: SAMEORIGIN`) on every HTTP response and rejects every
  state-changing request (`POST`/`PUT`/`PATCH`/`DELETE` and WebSockets) whose
  `Sec-Fetch-Site` is not `same-origin`/`none` or whose `Origin` does not match
  `Host` (or a recognized `X-Forwarded-Host` in `own_names`/`allowed_hosts` for
  `tailscale serve`, which rewrites `Host` to loopback), while non-browser CLI
  and SDK clients omit both headers and pass. Cookie-authenticated state changes
  additionally require at least one of `Origin` or `Sec-Fetch-Site` to be
  present, while omitting `Secure` on plain HTTP loopback so Safari still stores
  the cookie locally.

The OpenAPI drift guard (`generated-api.ts`, `scripts/check_openapi_sync.sh`,
the pre-commit block, `/openapi-regen`) was retired 2026-07-09 with the legacy
React app that consumed the generated TS types; v3 hand-writes `api.js`.

### Client URLs are dialed at the address that was checked (v2.0.391)

The image guard (v2.0.319) resolved the host, refused non-public addresses,
then handed the URL to `requests`, which resolved it again to connect. A name
that answers a public address first and loopback second passed the check and
reached the loopback service. Two more paths never had the guard:
`embedding.py` and the speech route's `ref_audio` called `urlopen` on the
client's URL directly, following redirects to anywhere. `utils._download_remote_media`
now resolves once in a urllib3 connection override, refuses the fetch if any
address is non-public, and connects to the address it checked; the hostname
stays on the connection, so TLS, SNI, certificate checks and `Host` are
unchanged (a wrong-host certificate still fails). Environment proxies are
ignored, since a proxy would make its own resolution. Every client-URL fetch
goes through it. v2.0.392: the first version dialed only the first checked
address, which lost the fallback `socket.create_connection` gives a dual-stack
name (an unreachable AAAA answer ended the fetch); it now tries every checked
address in resolver order. `requests`' `timeout` bounds each socket read, not
the download, so a server dripping a byte just inside it held a worker thread
indefinitely; since v2.0.393 the whole download, redirects included, ends at
`utils.REMOTE_MEDIA_DEADLINE_S`. 100.64.0.0/10 (carrier-grade NAT, which Tailscale uses) is
neither private nor global to `ipaddress`, so the `is_private` predicate let it
through; since v2.0.392 `_is_disallowed_ip` also refuses anything not
`is_global`, and a tailnet host is refused like a LAN one (owner decision). The
older predicates stay, because `is_global` is true for multicast.

### Login throttle behind a same-host proxy (v2.0.391)

`POST /login` throttled per socket peer with uvicorn's `proxy_headers` off.
Behind Caddy or `tailscale serve` on the same host every client arrives from
loopback, so one stranger's failed logins locked the owner out too.
`auth.login_throttle_key` reads `X-Forwarded-For` only when the peer is
loopback, and takes the last entry: the one the local proxy appended, which a
client cannot choose. A LAN client talking to the port directly cannot spoof
a key, because a non-loopback peer's header is never read. Whether
`tailscale serve` sets the header was not checked on this host; if it does
not, its clients still share one key.

### One inference wire

(v1.79.66) The inference wire is `/v1/messages` (Anthropic Messages-conformant
plus the documented heylook extensions) and the conversation generate route
that shares its grammar. The OpenAI-compatible `/v1/chat/completions` +
`/v1/batch/chat/completions` routes, the route-level batch processor (and in
v2.0.57 the batch internals behind it: `mlx_batch_text.py`, `schema/batch.py`,
`create_batch_chat_completion`; `batch_vision.py` is parallel image loading
and stays), the server-side image resize and the `: keepalive` SSE comment
were removed. Owner call: v3 and the owner's other project speak Messages, and
nothing else that matters spoke OpenAI.

`ChatRequest` stays: it is the internal request every provider takes and still
speaks OpenAI's vocabulary (content parts, `finish_reason`); the rename to
Anthropic's happens once, at the Messages boundary (`converters`).

A consequence worth holding: nothing binds `ChatRequest` as a request body any
more, so a validator on it cannot see a client. A guard refusing a removed or
renamed field belongs on `MessageCreateRequest`, the wire model. Pydantic's
default `extra` policy is ignore, so a field the wire model does not declare
is dropped in silence and the request succeeds. v1.79.74 put the `logprobs`
refusal on `ChatRequest` and shipped green, because its test constructed a
`ChatRequest` directly (the one caller shape no wire produces) while
`POST /v1/messages {"logprobs":true}` answered a normal 200 (fixed v1.79.79;
the `preset` rename guard had been dead the same way since v1.79.66). A
model-level test passes whether or not any route binds the model it tests.

`/v1/models` keeps the OpenAI list shape because v3 and external clients read
`data`; that is a shape, not a wire. (`scripts/benchmark.py` was retired in
v2.0.455 in favor of `scripts/perf_ab.py`; `tests/eval` was ported in v2.0.71,
`apps/batch-labeler` in v2.0.154; the labeler's own suite had stayed green
against the dead route for months, which is why
`tests/contract/test_batch_labeler_wire.py` now checks its payload and parser
against the server's own classes).

### Messages wire conformance

(v1.79.39-40) `/v1/messages` was Anthropic Messages-shaped but not
Messages-conformant for three payloads, each of which failed silently for a
client written against Anthropic's spec.

- Media blocks now accept both the nested `source` object and the original
  flat `source_type` form (`content_blocks._flatten_source`, gated on
  `source_type` being absent so a flat block carrying an unrelated `source` key
  is left alone). `source` is a declared `MediaSource` field, not
  validator-only, because a `mode="before"` validator contributes nothing to
  the generated JSON Schema: `/openapi.json` advertised only the flat form
  while the docs recommended the nested one.
- Thinking blocks and `thinking_delta` carry the text under both `thinking`
  (Anthropic) and `text` (v3's `streaming.js` reads `text` in two places);
  dropping either breaks one of the two readers.
- `stop_reason` is Anthropic's vocabulary via one table,
  `converters.STOP_REASON_FROM_FINISH_REASON`. Providers speak OpenAI's
  `finish_reason` because the internal ChatRequest does, and the rename happens
  at that boundary.

There are two routes on this grammar: `/v1/messages` and
`/v1/conversations/{id}/generate` share `StreamingEventTranslator`, so block
payloads agree by construction, but each assigned `stop_reason` itself, and
fixing one left the other emitting `"length"` for a commit. The whole per-path
suite stayed green throughout: per-path behavioural tests are structurally
blind to cross-path divergence, which is why `TestStopReasonHasOneMapper`
asserts the shared mapper is the only writer rather than asserting either
path's output. v2.0.153 removed the second copy instead of policing it: both
routes stream through `messages_api.translate_stream` (the finish-reason
rename, the cancel rule, stop sequences), and
`test_every_messages_stream_runs_the_one_loop` fails when a route builds a
translator without it. Each route still owns its own ending: Messages closes
the grammar; the conversation route also persists and emits heylook_saved.

An aborted generate run reports `max_tokens`, not `end_turn`: Anthropic has no
cancellation value and `end_turn` positively asserts the model finished.
`error` is not a stop reason: it was added on an untraced claim that api.py
set it, and a non-streaming failure raises HTTPException, so no
MessageResponse exists at all. Deliberate remaining differences are enumerated
in `docs/api_integration.md`; that list is hand-maintained and has been wrong.
Asymmetry: the `/v1/conversations` store accepts only the nested `source`, so
nested is the spelling that works on every surface.

### Constrained decoding (retired, owner ruling 2026-08-30 / v2.0.478)

Grammar-constrained decoding was rejected as a general server feature on 2026-08-30 (prose quality invariant); an opt-in `response_format` path was briefly carried (v2.0.181) and retired in v2.0.478 alongside structured-output schemas. Keep ordinary generation unconstrained.

### Cancellation

(v1.79.44, `request_registry.py`) A streaming request is cancellable by
hanging up: the server is writing, so it notices the peer is gone. A
non-streaming one writes nothing until it finishes and never notices, so an
abandoned run continued to completion and blocked everything behind it.
`DELETE /v1/requests/{request_id}` sets that run's existing `AbortEvent` (the
plumbing was already there; what was missing was a way to name a running
request from outside it).

It makes a run stoppable, not self-stopping: a client that hangs up without
calling DELETE still leaves it running, and disconnect polling was
deliberately not built (owner call: an explicit endpoint cannot mistake a
proxy hiccup for a departed client and kill a live generation).

The id is client-supplied, so `/v1/messages` had to stop generating its own
and honour `X-Request-ID`, via the one shared `resolve_request_id`, which
bounds and charset-restricts it: these reach logs and JSONL, and a newline
would forge a log line. The registry maps an id to a set, because two live
requests can share an id and a single-slot map would let the second orphan the
first. A streaming body outlives its route function, so it is registered by
wrapping the generator (`tracked_stream`), never by a `with` around the
return.

### SQLite WAL store (formerly DuckDB)

`db.py` holds conversations, messages, media blobs, presets, voices, and stats
in SQLite WAL (`notebooks` and the `settings` table were retired in v2.0.364),
with a single serialized writer thread and transactional ops; `HEYLOOK_DB_PATH`
(or `HEYLOOK_DATA_DIR` via `paths.py`, v2.0.461) overrides the location. Dynamic
field names are gated by allowlists: the `_UPDATABLE_*_FIELDS` frozensets plus
`UPDATABLE_CONVERSATION_FIELDS`, which is public because the update route
pre-filters with the same set and carried a hand-written second copy of it until
v2.0.6. A `_SCHEMA_VERSION` bump drops conversation/message tables; `presets`
are drop-safe config and are not in the drop list.

DB/config policy (solo deploy, no data to preserve): never write migration
code. Dropping, recreating or truncating any store or config on a schema change
is fine and preferred.

### Observability

The spine (`observability.py`) has one ingestion path,
`record_event(type, *, tier, min_level, source, fields=<dict>)`, writing
level-gated JSONL under `logs/`: `metrics.jsonl` is content-free and
aggregatable; `events.jsonl` is correlated and may carry bounded error text
(type + message + cause chain), still never prompts, responses or token IDs.
`fields` is an explicit dict, not `**kwargs`, so caller/client keys cannot
collide with the reserved kwargs. It is best-effort and never raises
(inference must not break). `diag_event` (`diagnostic_logger.py`) delegates
here; `memory.py`'s legacy streams also write under `logs/` and are gated by
the master off switch.

Control is a single knob, `observability_level`
(off|minimal|standard|debug), an operational setting resolved DB > default,
and the default is `off`. File logging is opt-in (owner rule 2026-08-13: no
files under `logs/` unless the level is raised; `logs/` resolves CWD-relative,
so an on-by-default level sprinkled log dirs wherever the server was started).
There is no env override, because env silently beating the admin UI is a
footgun; env is bootstrap-only (`HEYLOOK_LOGS_DIR`, `HEYLOOK_DB_PATH`). `off`
is the master kill switch: it silences the spine, memory.py's streams, and the
llama-server subprocess `.log`. The gguf provider checks the level at spawn,
so capturing llama-server output needs level > off at load time, then a
reload. A failed load is the exception, and it is not a log: the error
llama-server prints while loading is quoted in the failure message and held
nowhere else (`SpawnLog`). Before that, a sidecar template a llama.cpp
rebuild started rejecting (2026-10-01) failed as `exited with code 1 --
output not captured`, and the cause was found only by re-running the spawn
argv by hand.

Settings live in the App-DB `settings` table (`db.get_setting` /
`set_setting`), the contract in `settings.py` (`SettingsSchema` +
`resolve_settings`), CRUD via `/v1/admin/config`; the level and retention are
cached in-process (`observability.configure`) and refreshed at startup and on
PUT. Rotation is file-based (size + age, hourly on the tick). The content
invariant is level-independent: `minimal` is not "content-free" (its events
carry error text); only the metrics tier is guaranteed content-free.
Redesign status and the memory.py-stream consolidation follow-ups:
`docs/project/TODO.md` and `internal/research/observability_and_config_redesign.md`.

## Worker routers and audit invariants

### Worker routers: a worker start held the lock the event loop takes (v2.0.393)

`AudioRouter` and `CoreAIRouter` each kept one `threading.Lock` for their
state and held it across spawning the worker and polling it for readiness,
up to `ready_timeout_s`. The spawn ran in a thread, but model status
(`get_loaded_model_ids`), unload, voice invalidation and the abort callback
behind `DELETE /v1/requests/{id}` (`cancel_request_sync`) take that lock on
the event loop, so a status poll during a worker start froze every SSE stream
until the worker answered. Each router now has a separate `_spawn_lock` that
serializes starts and is the only lock held across the wait; it is only taken
off the loop. The socket path or port is published only once the worker
answers, so a reader in the meantime sees no worker rather than one that
cannot answer. Related, on CoreAI: using a model the running worker was not
started with restarts it, and the restart killed any embedding or
transcription in flight. A request is now counted under `_spawn_lock` together
with getting the worker's URL (`_start_counted`), and a restart waits for the
count to drain (503 if it does not within `ready_timeout_s`). Two gaps stayed
open in v2.0.393 and closed in v2.0.400: stopping a worker waited up to seven
seconds for the old process to exit while holding `_lock` (CoreAI's
`unload_model` did that on the event loop itself), and a CoreAI model load
was not counted, so a restart for another model could kill the worker under
it. Stopping is now two steps, `_detach_locked` under `_lock` and
`_stop_detached` outside it, and a load counts like a request.

### Audit remediation invariants (`v2.0.483`–`v2.0.492`)

- **Never bind strong `self` closures onto model or cache instances (`weak_binding.py`):** Patching a method onto a live model with a closure capturing `model` (or `model.blank_id` in `audio_runtime.bind_parakeet_runtime`) creates a reference cycle that pins multi-GB Metal weights until cyclic GC runs. Use `WeakBoundMethod` / `unwrap_upstream` and capture scalar attributes outside closures, verified with `gc.disable()` weakref teardown tests.
- **Never run synchronous drain `shutdown()` on the asyncio event loop (`api.py`):** `CoreAIRouter.shutdown()` and `AudioRouter.shutdown()` hold `_spawn_lock` while waiting on `_inflight_cv` for `_requests_active == 0`; calling them directly in async lifespan shutdown starves the event-loop `finally:` callbacks that decrement `_requests_active`. Always offload via `await asyncio.to_thread(...)`, and pair `asyncio.to_thread(_start_counted, ...)` with an `_inflight_lock`-guarded `abort_box` so `CancelledError` cannot leak active counts.
- **Capture instance `_gen_gate` before `del provider` (`router.py`):** `_gen_gate` is an instance attribute on `MLXProvider`, not a class attribute. Reading `MLXProvider._gen_gate` raises `AttributeError` and silently bypasses the gate guard around `mx.clear_cache()`.
- **Pre-register audio worker cancel events once and pass them through (`audio_worker.py`):** Registering a cancel event in `_AudioRequestHandler` before submitting to `_mlx_executor` and then registering a second event inside `transcribe`/`synthesize_to_socket` strands queued cancellations on the first event. Pass `cancel_ev` into the engine method so one `threading.Event` owns the request.
- **Enforce `PixelBudget` lazily before `.convert("RGB")` (`utils.py`, `batch_vision.py`, `video_input.py`):** Summing image pixels only after parallel decode lets a multi-image/video-frame pixel bomb allocate gigabytes of RGB buffers before rejection. Reserve header `width * height` under a shared `PixelBudget` right after `Image.open()`.
- **Keep API-key failure throttling independent of `Authorization` scheme (`auth.py`):** Setting `failure_reason = "unsupported_authorization_scheme"` on a paired `Authorization: Basic` header overwrote `"invalid_api_key"` and bypassed `record_failure()`. Track `failed_api_cred` separately, and unwrap `ip.ipv4_mapped` before matching proxy CIDRs.
- **Never revive terminal `ThinkingState.DONE` or let non-thought `<channel|>` trip `DONE` (`thinking_budget.py`, `b1_runner.py`, `layer_cd.py`):** Standby `end_thinking_criteria` must advance through `observe_standby_token()` (never `in_thinking = True`), Gemma 4 `<channel|>` closing a non-thought channel (`call:`) in `BEFORE_THINK` must stay in `BEFORE_THINK`, and consecutive `<|channel><|channel>thought` tokens must stay in `AWAITING_CHANNEL` until the channel name arrives.
