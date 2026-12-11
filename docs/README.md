# Documentation index

Last updated: 2026-11-23

**Start with the wiki: [wiki/README.md](./wiki/README.md).** It explains how the
system works end to end -- the backend, the frontend, the two providers, how
llama-server is built and spawned, and where caching and performance come from
-- and links out to the evidence behind each claim. Everything below is either
narrower (design records, dated audits) or about the project rather than the
system (roadmap, status, plans).

Git-tracked docs for heylookitsanllm. Working notes, daily logs, strategy notes,
and research live local-only in `internal/` (gitignored) and are not part of this
tree. The agent operating guide is the root [AGENTS.md](../AGENTS.md) (the root
CLAUDE.md imports it), with per-area rules in `.claude/rules/` that it indexes.

## Architecture reference
These two overlap in subject and differ in kind. Read the wiki to learn how a
subsystem works; read `architecture/` for why a specific decision was made and
what must not be broken. Neither is the live API surface -- that is the code
plus `/openapi.json`.

- [wiki/](./wiki/README.md) -- **engineering wiki**: how the system works end to
  end (architecture, backend, frontend, providers, the llama-server build/spawn
  deep dive, performance). Explanatory and self-contained; carries no throughput
  or model-quality figures (see its principle 6).
- [architecture/](./architecture/) -- backend design records + invariants (config
  history, provider mechanisms, MLX ecosystem posture, crash postmortems).
  Narrower and decision-shaped. Start at its [README](./architecture/README.md).
- [architecture/sharp_edges.md](./architecture/sharp_edges.md) -- the rationale and
  incident history behind each rule in AGENTS.md and `.claude/rules/`, by subsystem.

## Test audits
Dated evidence records, not living documents: what was measured, on what commit,
and by what method. Each is a snapshot -- re-derive before trusting a figure.
They exist because a green suite proves only what its checks can actually fail
on, and both of these found checks that could not.

- [testing/audit_2026-09-08_render_suite.md](./testing/audit_2026-09-08_render_suite.md)
  -- mutation audit of `tests/e2e/render.mjs` via `E2E_V3_ROOT`; carries the
  repeatable method
- [testing/audit_2026-09-08_backend_suite.md](./testing/audit_2026-09-08_backend_suite.md)
  -- runtime + mutation audit of `tests/unit/` + `tests/contract/`; claims are
  marked verified-here vs reported
- [testing/gguf_runtime_audit_2026-09-23.md](./testing/gguf_runtime_audit_2026-09-23.md)
  -- llama-server build, spawn, vision cost, thinking depth and prompt-cache
  behaviour across three vision models. Carries no figures; the measured data
  is a local JSON file it names. Found the template defect that had disabled
  one model's multi-turn cache.

## Project -- roadmap / status / backlog
- [project/plan_2026-07.md](./project/plan_2026-07.md) -- the phased roadmap (0-7; Phase 0 is the
  decisions block, and the 2026-07-28 re-plan re-cut Phases 1-5 into Waves 1-5)
- [project/CURRENT.md](./project/CURRENT.md) -- graded done/left status
- [project/TODO.md](./project/TODO.md) -- backlog; older open items in [project/BACKLOG.md](./project/BACKLOG.md)
- [project/frontend_open_bugs.md](./project/frontend_open_bugs.md) -- open frontend
  defects from the 2026-11-24 review, each with its location, status and smallest fix
- [project/plan_engine_coverage.md](./project/plan_engine_coverage.md) -- why
  provider is not engine, and the origin of the three smoke arms (mlx-text,
  mlx-vision, gguf); all phases shipped
- [project/plan_chat_orchestration.md](./project/plan_chat_orchestration.md) --
  the design behind the server-owned chat generate route (the Phase 3b chat half)
- [project/plan_dark_mode.md](./project/plan_dark_mode.md) -- the dark theme
  (Lamplight) in three CSS-first phases, the iOS 27 / Safari 27 fixes, and seven
  gated steps toward the Workbench direction
- [project/plan_runtime_visibility.md](./project/plan_runtime_visibility.md) --
  APPROVED 2026-09-23: make every effective setting and every cache/spec
  outcome visible, and make MLX and gguf behave the same. Covers thinking
  detection and mapping, template provenance and lint, image geometry, the
  load panel, and MLX checkpoint caching. Its W0 is the registry-sidecars plan
  below.
- [project/plan_registry_sidecars.md](./project/plan_registry_sidecars.md) --
  PROPOSED: retire per-model entries from models.toml in favour of a sidecar in
  the model's own directory. Phase 0 is a served-set diff and gates the rest,
  because every later phase changes which models get served and nothing today
  can show that before the edit.
- [project/plan_consolidation.md](./project/plan_consolidation.md) -- getting
  back to a releasable state after a day of audit work and a parallel session:
  the tree, the smoke standard the repo already sets, the changelog, and the
  parallel-session protocol. Explicitly ends rather than becoming a programme.
- Distributed inference (two Macs over Thunderbolt: `llama.cpp` `ggml-rpc`
  and asymmetric MLX pipeline parallelism) shipped in v2.0.208 - v2.0.210; how
  it works is [wiki/distributed_inference.md](./wiki/distributed_inference.md).
  Its plan was written around the owner's machines and moved out of the tracked
  tree on 2026-12-11 (git history, and the local `internal/archive/`).

## Research / design
- [research/2026-11-23_qwen38_svd_erasure_and_steering.md](./research/2026-11-23_qwen38_svd_erasure_and_steering.md) --
  Qwen 3.8 27B weight-delta SVD, teacher-forced `<think>` activation/logit X-ray,
  3-regime steering shootouts (`NoWait`, `L63` ray-gated erasure, `Swift 1.5`),
  and production resolution (`Swift-1.5-Qwen3.8-27B-MLX-8bit` + clean `medium`-default template)
- [frontend_v3_user_guide.md](./frontend_v3_user_guide.md) -- how the UI behaves, for the person USING it
  (the state model behind presets vs ad-hoc settings, the generation lifecycle, editing; ends with the
  known rough edges it exposed)
- [frontend_v3.md](./frontend_v3.md) -- orientation + backend coupling map
- [frontend_v3_spec.md](./frontend_v3_spec.md) -- build contract (§4 = the API contract)

## Guides
- [sampling_and_steering_recipes.md](./sampling_and_steering_recipes.md) -- practical scenario recipes (mapped to `--bundled` starter presets), every core sampler, penalty, thinking, contrastive-decoding (`layer_contrast`, `loop_contrast`), and live activation-steering (`steering`, TTS `prosody`) knob explained, and known per-model behavior & gotchas
- [loops.md](./loops.md) -- the loop profile: the sections `/improve`, `/optimize` and
  `/design-scoreboard` (improvement-loops plugin) read as part of AGENTS.md
- [api_integration.md](./api_integration.md) -- wiring an EXTERNAL app to this server
  (which wire to pick, capability discovery, media block spellings, SSE, errors, and the
  deliberate differences from Anthropic's Messages spec). A scoped view of
  `frontend_v3_spec.md` §4, which stays authoritative for the contract
- [optimization_log.md](./optimization_log.md) -- cross-session performance findings
- [steering_lab_guide.md](./steering_lab_guide.md) -- standalone MLX Steering & Mechanistic Lab (`apps/steering-lab/`): non-1D operators (Regime A/B, `IF -> THEN`, `S3`), phase/modality masking, six lab instruments (sweeps, token microscope, Chain Lens, geometry, tangent X-Ray), CLI recipes, and shared access gate
- [loom.md](./loom.md) -- `/loom` spatial multimodal continuation & branching workbench: 50/50 split, Tree/Canvas/Compare views, inline-flow editor, `Weave`/`Voices`/`Slot` modes, capability-gated Arm Recipe lenses, Visual Stage & reticle pins, `.loom.json`, and shortcuts
- [optloop_guide.md](./optloop_guide.md) -- optloop-lib benchmark harness
- [mlx_optimization_plan.md](./mlx_optimization_plan.md) -- MLX engine optimization plan (historical)

## Not current

- [archive/](./archive/) -- superseded docs kept for history, marked as such in
  its own README ("should not be used for current development"). Worth knowing
  the directory exists: it holds a 620-line `CLIENT_INTEGRATION_GUIDE.md` that
  predates [api_integration.md](./api_integration.md) and still names retired
  model ids, so a search for integration docs can land on it with no in-file
  signal that it is history.

