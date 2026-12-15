# Preset Schema Finalization, Effective-Settings Receipts & Consumer Sync

- **Status:** Active (Waves 1–3 complete: `v2.0.456`, `v2.0.458`, `fb-gemini-plugins` `82d5e26`; Wave 4 owner-driven follow-ups remain)
- **Started:** 2026-12-15
- **Baseline:** `v2.0.454` (`597ac9e4`)

## Goal & Done Criteria

Finish the single-brain preset/sampler contract (`ChatRequest` -> `resolve_effective_sampling` -> `/v1/presets/resolve`), keep the UI on a single server-derived capability gate, emit truthful per-turn effective-sampling receipts on `/v1/messages` with a quiet 1-tap iPhone 17 Pro Safari UX, and keep `docs/api_integration.md` + `fb-gemini-plugins/skills/heylook-provider` in lockstep.

Done means:
- Wave 1 (`v2.0.456`): redundant UI `provider` gate removed, `PARAM_META` numeric widget bounds pinned inside `ChatRequest` bounds, `/v1/presets/schema` fetch failure surfaced visibly in `#/perf`, and wire `kind: "lens"` -> `"addon"` unified cleanly across backend, frontend, tests, and docs.
- Wave 2 (`v2.0.458`): `resolve_effective_sampling_trace` powers both `capabilities.py` (`sampler_sources`) and `performance.sampling` (`values`, `sources`, non-fatal `dropped`) on `/v1/messages` across MLX and GGUF, rendered 1-tap deep in Chat's message stats `<details>`, verified with full pytest + Chrome CDP E2E + live `/v1/messages` responses from both MLX and GGUF.
- Wave 3 (`fb-gemini-plugins` `82d5e26`): `skills/heylook-provider` synced to `verified_against: "heylookitsanllm 2.0.458"` (`v0.30.10`) with passing plugin tests (`69/69`).
- Wave 4 (owner-driven): real iPhone 17 Pro (iOS 27.3 Safari) daily pass, backed-up local `data/conversations.db` preset curation, and optional measurement/onboarding follow-ups.

## Owned Scope & Coordination

- **Primary scope:**
  - Backend: `src/heylook_llm/{samplers,capabilities,db,preset_api,perf_collector,schema/responses,providers/{base,mlx_provider,llama_server_provider}}.py`
  - Frontend: `frontend/core/{server,shell,ui/settings-panel}.js`, `frontend/js/{settings,preset-io,preset-bar}.js`, `frontend/applets/{perf,presets,chat}/**`
  - Docs & tests: `docs/{api_integration,frontend_v3_spec,wiki/frontend/**}.md`, `tests/unit/test_{request_schema_parity,preset_api,samplers,message_stop_payload,mlx_provider,llama_server_provider}.py`, `tests/e2e/{settings-bag.test.mjs,run.mjs}`
  - External plugin repo: `fb-gemini-plugins/skills/heylook-provider/**`
- **Coordination:** Parallel workstream [repo-cleanup.md](./repo-cleanup.md) shares `docs/project/CURRENT.md`, `CHANGELOG.md`, and `src/heylook_llm/__init__.py`. Always check `git log -n 2` and `git diff --cached --name-only` before staging/committing.

## Open Decisions

1. **Local preset DB curation (`data/conversations.db`, 69 presets):** Confirm which of the 11 app-owned presets missing `external_key` and 19 legacy `bundle` presets to migrate/prune after backing up the DB.
2. **Long-base prefix snapshots:** Defer open-system-turn boundary snapshots until a real `scripts/perf_ab.py` measurement on long `Base + Add-on` prompts (e.g., h3 / Loom arms) shows TTFT impact.

---

## Wave 1 — Single Capability Gate, Bounds Parity, Visible Schema Warnings & Wire `"lens"` -> `"addon"` (`v2.0.456`)

- [x] Drop duplicate UI `provider` gate in `frontend/js/settings.js` (`hydratePresetSchema`, `rowModel`, `keyOffered`) and `frontend/core/ui/settings-panel.js` (`createSettingsPanel`); update `tests/e2e/settings-bag.test.mjs` (`v2.0.456`).
- [x] Extend `tests/unit/test_request_schema_parity.py` to assert every numeric `PARAM_META[k].min`/`max` sits inside `ChatRequest` / `build_sampler_schema()[k]` bounds (`v2.0.456`).
- [x] Add `warnings` tracking (`setWarning`/`clearWarning`/`warnings`) to `frontend/core/server.js`, wire `api.presetSchema()` failure in `frontend/core/shell.js`, and render active warnings in `frontend/applets/perf/index.js` (`#/perf`) + unit test in `tests/e2e/settings-bag.test.mjs` (`v2.0.456`).
- [x] Rename wire `kind: "lens"` -> `"addon"` cleanly (drop `?kind=lens` alias) across `src/heylook_llm/{db,preset_api}.py`, `frontend/js/{preset-io,preset-bar}.js`, `frontend/applets/presets/index.js`, `frontend/css/app.css`, `tests/unit/test_preset_api.py`, `tests/e2e/run.mjs`, `docs/api_integration.md`, `docs/frontend_v3_spec.md`, and `docs/wiki/frontend/` (`v2.0.456`).
- [x] Verification gate: `node --test tests/e2e/*.test.mjs` (`67/67`), full Metal `.venv/bin/pytest tests/unit/ tests/contract/ -q` (`2417/2417`), `scripts/syntax_check.py` (`129/129`), `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh` (`v2.0.456`).

## Wave 2 — Effective-Settings Receipt, `capabilities.py` Unification & 1-Tap Chat Inspector (`v2.0.458`)

- [x] Add `SamplingTrace`, `resolve_effective_sampling_trace()`, and `sampler_defaults_and_sources()` in `src/heylook_llm/samplers.py` (single pass, non-fatal cascade drops only; strict HTTP 400 refusals unchanged) (`v2.0.458`).
- [x] Derive `sampler_defaults` and `sampler_sources` in `src/heylook_llm/capabilities.py` directly from `sampler_defaults_and_sources()` (`v2.0.458`).
- [x] Add `SamplingReport` (`providers/base.py`), `GenerationChunk.sampling`, `ChunkTelemetry.sampling` + `build_performance()` (`perf_collector.py`), `SamplingInfo`/`SamplingDropInfo` on `PerformanceInfo` (`schema/responses.py`), and update `tests/unit/test_message_stop_payload.py` (`v2.0.458`).
- [x] Stamp `chunk.sampling` in both `src/heylook_llm/providers/mlx_provider.py` and `src/heylook_llm/providers/llama_server_provider.py` with unit tests in `test_samplers.py` (`v2.0.458`).
- [x] Render `msg.stats.sampling` 1-tap deep inside a collapsed `<details>` on `.message--assistant` in `frontend/applets/chat/thread.js` + `chat.css` (preserving `.message-stats` selector and quiet iPhone Safari layout) (`v2.0.458`).
- [x] Update `docs/api_integration.md` and `docs/frontend_v3_spec.md` §4 for `performance.sampling` (`v2.0.458`).
- [x] Verification gate: full Metal pytest (`2420/2420`), `node --test tests/e2e/*.test.mjs` (`67/67`), Chrome CDP `cd tests/e2e && node run.mjs` (`51/51`, `0` page errors), `scripts/syntax_check.py` (`129/129`), and live `/v1/messages` proof on both MLX (`Qwen3.5-0.8B-MLX-8bit`) and GGUF (`JonathanColetti_Qwen3.8-27B-Uncensored-GGUF`) (`v2.0.458`).

## Wave 3 — Sync `fb-gemini-plugins/skills/heylook-provider`

- [x] Update `SKILL.md` (`verified_against: "heylookitsanllm 2.0.458"`), `references/{routes,wire_reference,client_recipes,older_servers}.md`, bump `plugin.json` + `.claude-plugin/plugin.json` (`v0.30.10`) + `README.md`/`GEMINI.md`, run plugin `pytest` (`69/69`), and commit locally (`fb-gemini-plugins` `82d5e26`).

## Wave 4 — Owner-Driven Follow-Ups

- [ ] Spot-check today's `v2.0.444`–`v2.0.458` additions (streaming scroll-up detach, 4-slot Recipe Card, 1-tap sampling receipt) on iPhone 17 Pro iOS 27.3 WebKit Safari (initial real-device pass completed 2026-12-14).
- [ ] Backed-up local `data/conversations.db` preset curation (once Open Decision 1 is confirmed).
- [ ] Optional: measure long-base `Base + Add-on` prefill via `scripts/perf_ab.py` before considering boundary snapshots; optional `scripts/onboard_model.py`.

## Exit Rule

Once Wave 4 is closed (or remaining items are moved to [../BACKLOG.md](../BACKLOG.md)), delete this file via `git rm docs/project/active/preset-schema-and-receipts.md` and remove its row from [../CURRENT.md](../CURRENT.md).
