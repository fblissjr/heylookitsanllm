# Documentation index

Last updated: 2026-12-13

**Start with the wiki: [wiki/README.md](./wiki/README.md).** It explains how the
system works end to end -- the backend, the frontend, the two providers, how
llama-server is built and spawned, and where caching and performance come from
-- and links out to the evidence behind each claim. Everything below is either
narrower (design records, dated audits) or about the project rather than the
system (status, backlog).

Git-tracked docs for heylookitsanllm. Working notes, daily logs, strategy notes,
and research live local-only in `internal/` (gitignored) and are not part of this
tree. The agent operating guide is the root [AGENTS.md](../AGENTS.md) (the root
CLAUDE.md imports it), with per-area rules in `.claude/rules/` that it indexes.
Upstream projects and papers incorporated into the codebase are listed in
[CREDITS.md](../CREDITS.md).

## Architecture reference
These two overlap in subject and differ in kind. Read the wiki to learn how a
subsystem works; read `architecture/` for why a specific decision was made and
what must not be broken. Neither is the live API surface -- that is the code
plus `/openapi.json`.

- [wiki/](./wiki/README.md) -- **engineering wiki**: how the system works end to
  end (architecture, backend, frontend, providers, the llama-server build/spawn
  deep dive, performance, distributed inference). Explanatory and self-contained;
  carries no throughput or model-quality figures (see its principle 6).
- [architecture/](./architecture/) -- backend design records + invariants (config
  history, provider mechanisms, MLX ecosystem posture, crash postmortems).
  Narrower and decision-shaped. Start at its [README](./architecture/README.md).
- [architecture/sharp_edges.md](./architecture/sharp_edges.md) -- the rationale and
  incident history behind each rule in AGENTS.md and `.claude/rules/`, by subsystem.
- [parser_strip_unification.md](./parser_strip_unification.md) -- reasoning parser
  routing and `StripSpecials` holdback design record.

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

## Project -- status / backlog
- [project/CURRENT.md](./project/CURRENT.md) -- active mini-projects dashboard & recent verification baseline
- [project/active/](./project/active/README.md) -- active multi-day mini-projects (one file per parallel workstream, listed in `CURRENT.md`, deleted when complete)
- [project/TODO.md](./project/TODO.md) -- small standalone backlog items; older open items in [project/BACKLOG.md](./project/BACKLOG.md)
- [project/frontend_open_bugs.md](./project/frontend_open_bugs.md) -- open frontend
  defects from the 2026-11-24 review, each with its location, status and smallest fix

*(Shipped historical plans and 2025 archive docs were retired from the working tree on 2026-12-13 and remain in git history.)*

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
- [sampling_and_steering_recipes.md](./sampling_and_steering_recipes.md) -- practical scenario recipes (mapped to `--bundled` starter presets), every core sampler, penalty, thinking, contrastive-decoding (`layer_contrast`, `loop_contrast`), and TTS `prosody` knob explained, and known per-model behavior & gotchas
- [loops.md](./loops.md) -- the loop profile: the sections `/improve`, `/optimize` and
  `/design-scoreboard` (improvement-loops plugin) read as part of AGENTS.md
- [api_integration.md](./api_integration.md) -- wiring an EXTERNAL app to this server
  (which wire to pick, capability discovery, media block spellings, SSE, errors, and the
  deliberate differences from Anthropic's Messages spec). A scoped view of
  `frontend_v3_spec.md` §4, which stays authoritative for the contract
- [mlx_conversion_guide.md](./mlx_conversion_guide.md) -- quantization recipes and QAT guidance for converting models with `mlx-vlm`
- [optimization_log.md](./optimization_log.md) -- cross-session optloop-lib benchmark findings
- [steering_lab_guide.md](./steering_lab_guide.md) -- standalone MLX Steering & Mechanistic Lab (`apps/steering-lab/`)
- [loom.md](./loom.md) -- `/loom` spatial multimodal continuation & branching workbench
- [optloop_guide.md](./optloop_guide.md) -- optloop-lib benchmark harness

