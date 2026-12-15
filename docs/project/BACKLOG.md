# Backlog (older open items)

Moved unchanged from [TODO.md](./TODO.md) on 2026-12-11: every section dated
2026-10-05 or earlier, and the P2/P3 lists, so the file read at session start
stays short. Sessions do not read this file at start; search it before
starting work in an area, and before filing a new item. Nothing here was
re-triaged in the move: a section's own status marks are as they stood, and an
open item may since have landed (check `CHANGELOG.md`).

## From the 2026-09-26 settings session (v2.0.172 - v2.0.176)

- [ ] **Models page "override hides chat_template.jinja" line, live.** Only
  the render suite covers it; a live check writes an override into a model
  folder (owner's files, ask first), loads the Models page, then reverts.

## From the 2026-09-24 improvement loop (merged as v2.0.121)

Record: `internal/claude/improve/archive/runs-2026-09-24/` (report.html has the evidence).

- [ ] **Move the pin again past Blaizzy/mlx-vlm#2356** once it merges (restored
  qwen3_5 decode). Carried locally since v2.0.185 (`mlx_vlm_patches.py`), still
  needed at `003311ec` (v2.0.223-225: `perf_ab` `followup_decode_tps` better
  with it, chain probe green). A red `TestCarriedPatches` does not by itself
  mean "delete the carry": at `003311ec` it meant upstream had moved the call
  the carry wraps (`test_2356_restore_site_calls_the_method_the_carry_binds`
  now says which). Delete it only when the retirement test fails cleanly and a
  `perf_ab --workloads followup` run shows no difference. Smoke not yet run.
- [ ] **Upstream PR to separate APC captures from store size** and let a
  caller name boundaries; it would delete heylook's local capture rule
  (`vlm_engine.install_capture_policy`). Drafted in `internal/claude/improve/ledger.md`, under "Upstream drafts (NOT posted)".
  Kept here, not filed (owner, 2026-09-24): file it only after #2356 lands
  and the owner says go, since filing sends it off this machine.

## gguf Continue: does llama-server's prefill render drop a generation prefix? (2026-09-23)

v2.0.85 fixed MLX: gemma-4 with thinking off opens an empty thought channel
in its generation prompt that its history render omits, and Continue then
degraded (fixed-seed A/B record in `internal/claude/w2/`). llama-server
continues an assistant prefill with its own render, so the same question
stands there for gemma-4 gguf: compare `/apply-template` for the history plus
generation prompt against the continuation render, then a seeded A/B on the
output if they differ. Belongs with W2 (thinking and templates).

## Unit-suite pruning pass, AFTER W5 + W10 (2026-09-23)

Owner direction: the tier that finds real bugs here is live checks that
assert on engine behaviour and telemetry. Unit tests earn their keep on pure
invariants (schema, parser properties, config validation, a guard tested
through its route) and not on mocked engine behaviour.

Once W5's live cache checks and W10 exist:
- classify each unit test as a pure invariant (keep), mock-driven (candidate
  to delete now that live coverage exists) or covering removed code (delete);
- let the owner weigh the candidates.

No mutation ritual; the owner rejected it. Start from
`docs/testing/audit_2026-09-08_backend_suite.md`.

## Eval-gate reminder: bring it back or not (2026-09-23)

The eval bank speaks `/v1/messages` again (v2.0.71, an adapter in `run.py`;
`/eval-ab` unblocked). Still open: whether the eval-gate reminder retired with
hookify comes back as a native PostToolUse hook (logic in `scripts/hooks/`).

## Retire per-model entries from models.toml (2026-09-08)

Phases 0-4 of `plan_registry_sidecars.md` (retired, in git history) are
done (v2.0.107-115): models.toml holds no per-model entries, a model's own
settings live in its folder's `model.heylook.toml`, admin edits write that
file, only the daily server writes, and discovery pairs drafters wherever
they ship. Read the plan before touching `model_registry.py`,
`model_importer.py`, `model_service.py` or the admin config editor.

- [ ] **Qwen3.8-Flash-Next's `MTP/` drafter**: a split-out head (no
  `token_embd.weight`) that the llama.cpp build cannot load. Its
  `model.heylook.toml` unsets it; drop that `unset` once a build loads it.

## Loop setup for the improvement-loops plugin (2026-09-24)

`docs/loops.md` is the profile the plugin's `/improve` and `/optimize` read as
part of AGENTS.md.

- [ ] **Fill Measurement with `/design-scoreboard`** (user-invoked): primary
  scenarios, guardrails and counter-checks for the reuse and
  time-to-first-token goal; then `/claim-audit` on `docs/loops.md`.
- [ ] **Promote the loop's scenario runner** from
  `internal/claude/improve/harness/` into `scripts/` once it has tracked real
  use over several runs; `scripts/perf_ab.py` is the provider-level half.

## e2e: audit for clicks or seeds before an async list lands (2026-09-23)

Races of this shape surfaced at v2.0.73 (the panel seed before capabilities
landed; the danger-zone click during the model-list layout shift). Audit
only the checks the next workstream touching the chat or models page
touches, not the whole suite.

## Frontend coverage gaps found mapping chat.js (2026-09-06)

Surfaced by a full structural map of `frontend/js/pages/chat.js` (3078 lines).
None is a known bug; each is a path no automated check reaches, which is what
a future refactor would fly blind through. Listed most-worth-doing first.

- [ ] **Audio attachments have no end-to-end check at all** (P2). `addFiles`
  and `ATTACH_KINDS` are ONE shared funnel for images and audio, and every
  image path through it is covered (cap at 8, paste, drop, refusal, resize,
  round-trip) while no audio path is -- so the factory is half-tested and
  reads as fully tested. The staging half is client-side and stubbable in
  `render.mjs` (cap, chips in `renderAttachStrip`, `buildContentBlocks`);
  the send/render half needs a gguf model, which `tests/e2e/suites/chat.mjs`
  already has an arm for. Asymmetric coverage of a shared factory is exactly
  the shape that let paste ship image-only while looking done.
- [ ] **Partly covered since v2.0.136**: `e2e:render`'s load-panel check clicks
  `chat__load-btn` on a cold gguf model and asserts the reload body. Still
  unchecked: the resident Reload branch, `warm_error` and the
  `context_running` status line. **The Load / Reload button path is untested** (P3). `refreshLoadBtn`,
  `loadModelNow`, the gguf reload-with-`ctx_size` branch, and the
  `warm_error` / `context_running` status lines: no check references
  `chat__load-btn`. This is the one place the chat page can spend a model
  load, and the ctx_size branch writes config through the server.
- [ ] **Sidebar rename is untested** (P3), including the guard in
  `refreshAfterResume` that leaves the list alone while a rename input is
  open. That guard exists because a WebKit rename commits against the
  conversation object it started on and the list swapping underneath orphans
  it -- a real bug, with nothing pinning the fix.
- [ ] **Per-message model attribution is untested** (P3): the
  `message-model-note` element and the `mixedModels` branch of `msgSignature`.
Two structural notes from the same pass, both already acted on: the two
misleading section dividers were renamed (v2.0.5), and the superseded-stream
guard in `finishGenerate` was fixed with a check that was shown red first.
The map's conclusion on splitting the file: don't. The streaming seam alone
needs 11 state fields and ~15 functions crossing the boundary, and would
separate the scroll-follow rule from `paintStream`, which enforces it.

## Frontend/backend state boundary (2026-09-08) -- DONE except the device pass

From an audit of what the frontend keeps client-side versus what the server
stores. Two rules sorted every finding, and the audit found both broken in
opposite directions:

1. **A client-local value may decide what you SEE. It may never decide what the
   server STORES.** The twin of the rule `params` already has.
2. **Per-browser state belongs per-browser; per-document state belongs on the
   document.** Place-keeping was stored nowhere at all.

Net effect: `settings.js` now touches no browser storage, and the app is down to
two browser-local keys (the parked system-prompt draft and which conversation
this browser is looking at), both behind one `heylook.` namespace and one
wrapper in `utils.js`. Backend suite green; `bun run e2e:render` green.

- [ ] **Verify the batch on the iPhone 17 Pro** (P2). THE ONE THING NOT DONE --
  it needs the physical device. `bun run e2e:render` is green and real WebKit at
  phone size is available in the simulator, but neither can raise the software
  keyboard (see the entry below). Three of the changes above have device-only
  risk. The composer Map is the sharp one: swapping textarea content plus
  `autoGrow` while the keyboard is up is exactly where iOS keeps the LAYOUT
  viewport and shrinks only the VISUAL one, and restoring text into a focused
  field can move the caret and scroll. The active-conversation restore needs its
  evicted-storage path walked rather than assumed. And the models page's
  unsaved-template warning rides `createUnloadGuard`, which binds `beforeunload`
  ALONE while the codebase binds both spellings everywhere else (`ctx.onHide`)
  precisely because one is not enough here -- so whether that dialog fires on the
  phone at all is unknown and worth one check while the device is attached.
  Do it in one sitting with the iOS entry below.

## iOS keyboard check: RUN, keyboard still uncovered (2026-09-05, updated 2026-09-06)

- [ ] **Run the keyboard half on a real device** (P2). The harness itself is
  no longer unrun: `tests/e2e/ios-sim.mjs` first ran 2026-09-06 and its own
  header carries the result and the method. What it established is a NEGATIVE
  worth keeping -- the Simulator will not raise the software keyboard under
  `safaridriver` (WebDriver click leaves activeElement on BODY;
  ConnectHardwareKeyboard=false changes nothing; Element Send Keys DOES focus
  the field and the visual viewport still never shrinks). Focus works, the
  keyboard does not exist there. The four keyboard checks are therefore gated
  on the ENVIRONMENT, not on the outcome, so they skip loudly rather than
  passing vacuously, and `IOS_REAL_DEVICE=1` runs them for real. What still
  runs in the simulator is real WebKit at phone size, which the Chrome 390px
  checks only emulate. LEFT TO DO: attach the iPhone 17 Pro over Web Inspector
  and run with `IOS_REAL_DEVICE=1`; the "report" check prints whether the
  bottom nav is still on screen with the keyboard up, which decides whether
  hiding the nav on composer focus (log_2026-09-05) is worth building. The
  simulator lists 15 Pro devices, so safe areas differ by a few points from
  the real target anyway. This is the same device pass the state-boundary
  section above depends on -- do them in one sitting.

## MLX vision prefill: what v2.0.55 left open (2026-09-21)

The vision path now prefills the way mlx-vlm's own loop does and lets mlx-lm
sample the first token (`docs/architecture/mlx_provider.md`, `VLMVisionStrategy`).
Verified by token parity against `mlx_vlm.generate.ar.generate_step`
(`scripts/vlm_parity_probe.py`) on qwen3_5 and qwen3_vl. Open:

- **PARKED (owner, 2026-09-25): gemma models on MLX are set aside until new
  weights arrive; every MLX gemma except diffusiongemma was removed from the
  model folder.** The two gemma-4 vision items below wait for that.
- [ ] **The pre-v2.0.55 gemma-4 vision path ran NON-CAUSAL attention over the
  prompt, and nobody has measured what that cost.** heylook always passed an
  int32 ones `mask` into the full-VLM forward; gemma-4's language model uses a
  caller's mask INSTEAD of building its own causal + sliding-window +
  bidirectional masks (`mlx_vlm/models/gemma4/language.py`, the
  `if mask is None` branch), and at the op level that ones mask equals no mask.
  Read from code and checked on the attention op alone -- never on a loaded
  model. It is fixed by construction now (no mask reaches the language model),
  but "gemma-4 vision quality before v2.0.55" is an open question, and any
  earlier gemma-4 vision observation in `internal/research/` was taken under
  it. The same exposure applied to gemma3, pixtral and llava_next; qwen was
  never affected (its mask does not reach attention). A parity-probe run of
  the OLD commit on gemma-4 would size it: expect a real divergence, not the
  one-quantum near-ties the qwen baseline showed.
- [ ] **gguf penalties still count the tail of the prompt, and cannot be made
  not to by request.** llama.cpp's server accepts every prompt token into the
  sampler and penalises over its recent-token window (read in `coderef/`, not
  measured). So `presence_penalty` is not the same knob on the two engines.
  Documented in `docs/api_integration.md`; nothing to build unless upstream
  grows a generated-only switch.

## Sidecar-template follow-ups (2026-08-30 code review, v1.79.43)

Acted-on findings are in the changelog. These three were judged real and left
open; each names what would settle it.

- [ ] **Re-measure the Qwen3.8-27B template facts** (P3): CLAUDE.md records,
  as live-measured, that ggml-org embeds the official template at 8952 bytes
  and unsloth a patched 9993, and that the difference decides whether two
  leading system messages render or 500. That entry's sidecar is 9708 bytes --
  a THIRD template -- so as of v1.79.43 the entry no longer runs the template
  that prose describes. Done when the two-leading-system-messages probe is
  re-run against the sidecar and CLAUDE.md either confirms or splits the
  claim. Note this compounds the `reasoning_effort` re-check above: both are
  template-dependent and the default flip moved the variable underneath them.
- [ ] **"Fails open" is overstated for the vision capability** (P3): the
  guarantee is that only POSITIVE non-support drops `vision`, but
  `mlx_vlm_supports` returns a clean False when mlx-vlm is merely absent or
  broken -- so an install condition reads as a model property and every
  `loader=auto` VLM loses the capability at once, with one INFO line per
  model_type as the only signal. Sharpened by the uncommitted uv.lock already
  bumping mlx-vlm, which makes `uv lock --upgrade` a thing that can change
  which models advertise vision. Done when an import failure is
  distinguished from an unregistered model_type, or the docs stop claiming
  the stronger guarantee.

## Chat reliability (2026-08-13, plan: `plan_chat_orchestration.md`)

- [ ] **Intermittent Metal fault cascade / load-hang under load-unload
  churn** (P2, observed 2026-08-18 during Q7 verification): three
  incidents in one afternoon on a hot machine -- a mid-generation wedge, a
  0.8B weight-load hang after a MoE unload, and a
  kIOGPUCommandBufferCallbackErrorSubmissionsIgnored cascade that 500'd
  every later MLX request. The cascade REPRODUCED ON STASHED BASELINE
  code, so it predates the v1.75.0 cache rewrite; morning runs of the
  same bank were clean. Related: the streaming_utils quarantine
  warnings. Needs its own investigation (candidate mitigations: detect
  the fault signature and refuse-with-restart-hint; py-spy needs sudo).
- [ ] **`prefill_step_size` / `vision_tokens` are unmeasured** (P3, raised
  2026-09-20): both are `per_request`, so trying either costs no reload, and
  both are the plausible levers on a PREFILL-BOUND workload -- a long fixed
  system prompt with a short answer, which is what the Qwen-Image prompt
  encoders are. Nothing here has measured either at any value. `vision_tokens`
  applies to the image-to-image encoder only; the text-to-image one takes no
  image. Measure with the usual controls: match
  prompt length, cache state, sampling and seed across arms, never at temp 0,
  and keep the numbers out of tracked docs.

  Do NOT reach for the prompt cache instead. On these models (`model_type:
  qwen3_5`) it is blocked twice over: `_mrope_reuse_safe` gates the family
  explicitly, and underneath that the slot stores the last generation, so a
  new request is a TRIM -- which qwen3_5 refuses, because its `make_cache`
  returns `ArraysCache` for the linear GDN layers and that inherits
  `is_trimmable() -> False`. Lifting the gate alone buys nothing. Owner call
  2026-09-20: leave prompt caching alone.

- [ ] **`max_loaded_models`: keep it or force 1?** (P3, raised 2026-09-20,
  priced and NOT done): the question was whether to remove the field so the
  server only ever holds one model. Removal deletes less than it looks --
  eviction is fully LIVE at 1 (a second model's request calls
  `_evict_lru_model`; pinning, which could refuse it, was removed in v2.0.126), so
  what actually goes is the `AppConfig` field, the importer writes, the `>1`
  branch and a test helper default. Eviction gets more frequent, not less.

  The argument for KEEPING it is a real local workload: the two Qwen-Image
  prompt encoders are ~18 GB each, ~36 GB for the pair on a large-memory host, and a
  consumer alternating text-to-image and image-to-image pays an 18 GB
  evict-and-reload per switch at `max_loaded_models = 1`. Current
  recommendation: keep the field, default 1; if anything, warn at load when a
  `>1` combination exceeds the Metal working set, the way the fit panel does.
  The stale `= 2` that prompted this was a dead default in `schema/system.py`,
  deleted wholesale in v2.0.48.

- [ ] **Prompt-cache reuse for quantized/rotating CONFIGS** (P3, deliberate
  non-widening in v1.75.0): the config-level gate (cache_type standard, no
  max_kv_size) predates Q7 and was kept verbatim. Under the snapshot+
  native-trim design, EXTENSION reuse would be sound for those configs
  too (nothing is sliced); widening needs its own live verification on a
  kv-quantized model, not a ride-along.

- [ ] **At-rest encryption for the conversation store** (future state,
  owner ask 2026-08-13): conversations/messages (prompt inputs/outputs)
  sit plaintext in the DuckDB file. VERIFIED on the installed duckdb
  1.5.5: native encryption works -- `ATTACH 'file' (ENCRYPTION_KEY ...)`
  round-trips and a key-less open is refused. Vehicle when picked up
  (owner direction 2026-08-13): connect-then-ATTACH in db.py, key held
  ONLY in 1Password and fetched at server start via `op read` (the owner's
  gemini-bridge pattern in fb-claude-skills) -- the Touch ID popup at
  launch is the human-in-the-loop: with the server down, ANY attempt to
  read the key (Claude included) fires a popup the owner can deny, which
  the silent-same-user Keychain cannot offer. One fingerprint per server
  start; launchd auto-start becomes impossible (a boot service cannot
  fingerprint); a down 1Password agent blocks start, fail-loud. iOS Safari
  is UNAFFECTED -- the server holds the key and decrypts, the phone never
  touches 1Password. Per-ACCESS fingerprinting was considered and
  rejected: approvals render on the Mac (stalls every phone read) and the
  server must see plaintext to build prompts at all -- an LLM chat server
  is structurally a plaintext-processing machine while it runs. Turning
  encryption on is a fresh start or one-time manual copy per the
  no-migration policy.
  THREAT-MODEL BOUNDARY (do not oversell, discussed 2026-08-13): this
  protects the FILE at rest -- backups, cloud sync of the raw .duckdb,
  other user accounts, copied disk images (FileVault covers only the
  powered-off disk). It does NOT protect against any live process running
  as the owner: the key must be readable at server start, and the running
  server serves decrypted conversations over the loopback API, whose
  conversation routes carry no auth (the partial inference API key was
  removed in v2.0.127; the Host check, v2.0.137, refuses foreign host
  names, not local processes). "An agent with my shell can't read it" requires
  harness-side sandbox deny rules + enforced API auth, not encryption.

## Upstream-borrow follow-ups (vllm-metal scan + delta review, 2026-07-20)

From the coderef/vllm-metal optimization scan + mlx-lm/mlx-vlm delta review
(session log 2026-07-20). Verdicts validated against the plan's Phase 5
ordering and the sole-user/minimal-custom-code posture.

- [ ] **LLM behavior-eval harness follow-ups** (P2, owner-directed 2026-07-20):
  `tests/eval/` (opt-in, seed bank generalized from the 2026-07-20 live
  verification scripts) is the base. Direction the owner wants explored:
  (a) eval as an API surface (trigger runs / read results server-side) and
  (b) an eval page in frontend v3 (run the bank against loaded models,
  compare results -- fits the introspection identity). Design with the
  Phase 6 admin surface + observability pages, not a bolt-on; results
  storage could ride the observability JSONL + DuckDB-over-files pattern.
  Also queue: run the eval bank as the optional gate for changes touching
  templates/parsers/stop-tokens/vision (the 4 bug classes it was built on).

## Presets/system-prompt follow-ups (from the v1.34.22-.24 review passes)

- [ ] **Unknown `params` keys stripped on apply-then-save** (P3, edge): a
  preset authored via the API with keys outside `PARAM_META` loses them if
  the UI applies then re-saves it (panel state is the source of truth).
  Fine for UI-authored presets; document or merge-through if API authoring
  becomes real.

## Chat-template resolution follow-ups (from the v1.34.38 review, 2026-07-10)

v1.34.38 made template resolution a registry concern (server import detects jinja,
chat_template.json fallback, auto-install-when-missing, actionable errors). The
review (10 verified findings) split into a quick hardening batch and design items.

**Design items** (need a decision, not just a patch):

- [ ] **List-form `chat_template` silently dropped** (P3): HF's legacy named-template
  list (`[{"name","template"}]`, still read AND written by transformers 5.5.4; real
  repos ship it, e.g. command-r-plus conversions) is treated as no-template by
  `_read_embedded_template` -- empty template for harmony/thinking detection and a
  false "lacks a chat_template field" warning under explicit source. Decide: pick
  the "default" entry, or keep string-only and log the list case explicitly.
- [ ] **chat_template.json fallback can change response shape** (P4, note-only?):
  a json-only model whose template carries <think> markers now selects the thinking
  parser (split `thinking` field) where it previously streamed inline -- arguably
  correct (the processor already applied that template) and no local model hits it
  (all json-shipping folders also have jinja), but it's an undocumented behavior
  change; consider a CHANGELOG amendment when touching this area next.

## Model registry: modalities/loader follow-ups (from the v1.34.43 split, 2026-07-11)

v1.34.43 split the overloaded `vision: bool` into `modalities` (description,
`model_importer.detect_modalities`) + `loader` (routing,
`providers/common/loader_routing.py`); `is_vlm`/`MLXProvider.effective_loader`
derive from it. Design + decision recorded in `plan_2026-07.md` Phase 6
("Refinement 2026-07-11"). Shipped, simplified (v1.34.43+), and audited against a
19-model modelzoo sweep. Three deferred items, none urgent, all Phase-6-coupled:

- [ ] **Remove the `vision` derived-mirror once readers migrate to `modalities`**
  (P3, cleanup): `vision` is kept as a validator-maintained mirror of
  `"vision" in modalities` for back-compat. Migrate readers to `modalities`
  (grep `config.vision` / `.get("vision")` / `config["vision"]` -- known:
  `capabilities.py::infer_model_capabilities`, `model_importer` entry-build,
  `loader_routing._modalities_of` raw-dict fallback), then drop the mirror + the
  bool. Do NOT do piecemeal -- it's a coordinated removal.
  (`model_service._raw_to_scanned` was migrated 2026-08-07 -- it read
  `config["vision"]`, which no entry builder writes any more, and so reported
  `vision:false` for every scanned model of both providers.)
- [ ] **Audit the other five v3 pages for the status-area shape** (P2, found
  2026-08-07): the models page wrote an error and then awaited an internal
  refetch that cleared it on success, so it had never once shown a load failure
  since the page was built (fixed v1.50.2 via a `keepStatus` flag). For chat,
  notebook, explore, perf and jspace: find any handler that writes an error and
  then awaits a refresh whose success path clears it. Unknown whether any share
  the shape -- this item is the check, not a claim that they do.
- [ ] **`test-audit` over the payload/cascade tests** (P2, found 2026-08-07):
  two green-but-blind escapes in one session, both assertions written from the
  perspective of the case the author had in mind. One actively PINNED the bug
  as correct (`"chat_template_kwargs" not in unset`). Specific question, not a
  general sweep: does any other test assert a key's ABSENCE where the sent
  VALUE is the contract? Grep `not in payload` / `not in body` across `tests/`
  and review each hit.
See also the Phase 6 "per-model SIDECAR ARTIFACTS" note (draft model / j-space
lens / future LoRA managed as a group on the admin CRUD surface).

## Observability + config redesign (2026-07-11)

Full design + status: `internal/research/observability_and_config_redesign.md`
(local-only). Backend spine + config layer landed this session
(v1.34.44-.55).

**Done (backend):**
**Backend TODO (mine):**
- [ ] **`modalities` dim in `request_complete`** (P3): only
  `provider`/`effective_loader`/`is_vlm` captured; `modalities` needs
  `model_config` threaded to `_maybe_log_request_event`.
- [ ] **Never-stops health signal** (P3): flag models whose requests consistently
  hit `stop_reason=length`/`abort` (surfaces broken templates in the metrics).

**Config-editor / audit follow-ups (2026-08-11, sourced from the four-agent
audit; design context `internal/research/expert_offload_design_frontend.md`
+ `_backend.md`):**
- [ ] **Continuation loose ends** (P3, from v1.61.0-1.61.1; the feature is
  complete and review-hardened, these are parity/depth): MessageCreateRequest
  has no explicit `continue_final_message` field (the auto trailing-assistant
  convention works on /v1/messages and block-form prefill is flattened, but
  there is no explicit control; the removed OpenAI route had one, and the
  generate route's `continue` mode is where the explicit spelling lives now);
  image-history
  continuation is a deliberate 400 (the vision strategy has no open-turn
  spelling yet); the eval bank's thinking/stop tasks have not been run over
  the template change (explicit-ask tier per testing-cost discipline --
  normal-path rendering is covered by the suite + live E2E).
- [ ] Small backend nits (P3): `extra_args` schema reports `default: null`
  (default_factory not serialized) and array fields carry no `items` type;
  top-level `description`/`tags` not clearable via null (asymmetric with
  config nulls); admin `/import` still log-skips invalid entries while the
  CLI importer refuses loudly; `$HEYLOOK_LLAMA_SERVER` pointing at an older
  build than the default-location one gets no staleness warning; consider
  `-t`/`--threads` field (design doc's trigger -- experts-on-CPU landed)
  and widening `n_gpu_layers` to accept `auto`/`all` (b10362 idiom);
  `num_draft_tokens`/`prefill_step_size` effect-class re-read now that
  per_request means "refreshed live into loaded providers".
- [ ] Small editor nits (P3): armed reload label could name the recorded
  cost (retain last warm_ms per model); F8 field-level 422 mapping onto the
  offending input; F6b warn when an `extra_args` token collides with a
  managed field's declared `arg`; per-group collapse on phone widths.

**Frontend TODO (v3):**
**Docs / rot:**

## P2 - Medium Priority (scheduled)

### Build v1.20.0: Models Config TUI + CI Foundation

#### gguf follow-ups (post-Phase-7 loose ends, 2026-07-26)
- [ ] gemma-4 12B MTP A/B on Metal (E4B measured net loss, Qwen3.6 +21%;
      12B unmeasured -- entry has the drafter paired, spec_type set:
      measure before trusting).

## P3 - Nice to Have (opportunistic)

### Preset curation & long-base prefill (deferred from `preset-schema-and-receipts`, 2026-12-15)
- [ ] **Local `data/conversations.db` preset curation** (owner-driven): after backing up `data/conversations.db`, review the 11 app-owned presets missing `external_key` and 19 legacy `bundle` presets to decide which to migrate or prune.
- [ ] **Long-base `Base + Add-on` prefill measurement**: measure TTFT with `scripts/perf_ab.py` on long `Base + Add-on` stacks (e.g., h3 / Loom arms) before considering open-system-turn boundary snapshots.

### CI/CD Pipeline
- [ ] Add GitHub Actions workflow (`.github/workflows/test.yml`, `.github/workflows/lint.yml`)
- [ ] Automated testing on commit/push
- [ ] Coverage reporting
