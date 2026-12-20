# Current Work

Last updated: 2026-12-20, v2.0.547, `main`.

Session-start dashboard: active multi-day mini-projects, live caveats, and recent verification. Rules live in `AGENTS.md` and `docs/rules/`, small items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), release history in `CHANGELOG.md`, and today's research/plans index in [2026-12-20_research_and_plans_index.md](./2026-12-20_research_and_plans_index.md).

## Active Mini-Projects

- [substrate-and-vision-hardening.md](./active/substrate-and-vision-hardening.md) — **Active** (started 2026-12-20, baseline `v2.0.549` / `afcd16ad`): Stage A 5-repo `coderef/` gap-audit fixes (Gemma 4 E2B/E4B `_uses_bidirectional_vision` & `_ExactGemma4Verifier` PLE, `qmv_mma_min_rows` `M = B * T`, `convert_mlx.py` pre-sanitize `mtp.*` & CT/NVFP4 guards) plus native VLM vision sizing parity (`MLXModelConfig.image_max_tokens`, Gemma 4 `70..1120` `supported_soft_tokens` in `/image-plan`, Muse/Mistral zero-resample short-circuits).
- [template-sampling-diversity.md](./active/template-sampling-diversity.md) — **Active** (started 2026-12-20, baseline `v2.0.543` / `cc3bc404`): `probe --vision`, `thinking_prefix`, Muse multi-token channel-hop thinking budget/loop guard, `(B, V)`-native reply-scoped `SS_XTC` / `Top-NSigma`, `presets.description`, `/v1/presets/schema` `help` metadata, and sparse 12-preset `Knobs` catalog + `docs/sampling_and_steering_recipes.md`.
- [frontend-unification.md](./active/frontend-unification.md) — **Active** (started 2026-12-20, baseline `v2.0.547` / `fdbaadab`): cross-applet frontend unification & primitives (`frontend/PRIMITIVES.md`, `test_frontend_js_invariants.py`, `ctx.shell` + `ctx.onKey`, `core/ui/{dialog,model-picker,document-settings}.js`, monolith splits).
- [shared-prefix-batch-decode.md](./active/shared-prefix-batch-decode.md) — **Active** (started 2026-12-20, baseline `v2.0.546` / `5866519f`): native MLX + Metal multi-branch (`B = 2..8`) shared-prefix decode (`branch_runner.py`, `POST /v1/messages/branches`, Loom `canBatchArms`, Cascade LSE Metal kernel).

Closed recently: Gemma 4 Optimization & Audit (`v2.0.536`–`v2.0.547`); Wave 3B & Architectural Hardening (`v2.0.519`–`v2.0.528`, full `mlx-vlm` removal).

Parallel sessions add `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above, then `git rm` both on exit.

## Start here

- **Pure-MLX runtime (`v2.0.499`–`v2.0.527`):** `mlx-vlm` is completely removed (AST-enforced by `test_mlx_decoupling_boundary.py`). `src/heylook_llm/models/` owns `qwen4/`, `gemma4/`, `qwen3_5/`, `mistral5/`, `muse_glimmer/`, `embedding_gemma2/` plus drafters over `models/_primitives/` and stdlib `tool_parsers/`; `engine.runtime` reports `"mlx"`; all AR models run on `b1_runner` + `PrefixCacheStore`.
- **v4 applet shell (`v2.0.406`–`v2.0.511`):** all 8 applets run on `createApplet`, server-first `/v1/presets/{sync,resolve}` is live, Loom uses opt-in `data/loom.db`, and `#/chat`, `#/models`, `#/perf` surface backend facts, cache splits, and spec-decode telemetry.
- **Latest smoke & E2E baseline:** `v2.0.522` smoke **`55/55`** (`mlx-vision` `gemma-4-26B-A4B-it-qat-4bit-g32` + `audio`) and **`43/43`** (`mlx-vision` `Qwen3.8-27B-MLX-8bit`); `v2.0.521` Chrome CDP E2E **`53/53`** (`0` errors, `node --test` `92/92`); `v2.0.517` `muse_glimmer` parity/chain/smoke green; `v2.0.516` `gguf` smoke **`38/38`** (`llama-server` `b13524`); `v2.0.512` `mlx-text` **`23/23`**.

## Verification state

Keep only the latest 3 releases; older history lives in `CHANGELOG.md` and git.

| Release | Result |
|---|---|
| v2.0.547 | Metal `unit` + `contract` **`2,759 passed, 0 failed`**; `node --test` **`106/106`**; `syntax_check.py` (231/231), `vendor_frontend.py --check`, `guard_stable_channel.sh`, `check_version_sync.py` clean; live `gemma-4-26B-A4B-it-qat-4bit-g32` passed `logit_parity_probe.py`, `vlm_parity_probe.py`, `chain_probe.py --vision` (5/5), `mlx_profile.py`, and isolated `tests/eval/run.py` (**11/11**). |
| v2.0.544 | Metal `test_convert_mlx.py` **`24/24`**; full suite **`2,755 passed`** (`1` pre-existing `test_request_schema_parity.py` failure fixed by `v2.0.547`); `syntax_check.py`, `ruff`, `vendor_frontend.py --verify`, hygiene guards clean; `convert_mlx.py --mode qat --verify` staged Gemma 4 26B-A4B QAT MoE (`296/296` Q4_0 + `30/30` 8b routers). |
| v2.0.539 | Metal `unit` + `contract` **`2,735 passed, 0 failed`**; `syntax_check.py`, `vendor_frontend.py --verify`, hygiene guards clean; live `gemma-4-31B-it-qat-4bit-g32` + `mtp/` passed `vlm_parity_probe.py`, `chain_probe.py --vision` (5/5), `logit_parity_probe.py`, `mlx_profile.py`, and `tests/eval/run.py` (**12/12** QAT 4-bit vs **11/11** 8-bit). |
