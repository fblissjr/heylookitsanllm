# Current Work

Last updated: 2026-12-20, v2.0.556, `main`.

Session-start dashboard: active multi-day mini-projects, live caveats, and recent verification. Rules live in `AGENTS.md` and `docs/rules/`, small items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), release history in `CHANGELOG.md`, and today's research/plans index in [2026-12-20_research_and_plans_index.md](./2026-12-20_research_and_plans_index.md).

## Active Mini-Projects

- [frontend-unification.md](./active/frontend-unification.md) — **Active** (started 2026-12-20, baseline `v2.0.547` / `fdbaadab`): cross-applet frontend unification & primitives (`frontend/PRIMITIVES.md`, `test_frontend_js_invariants.py`, `ctx.shell` + `ctx.onKey`, `core/ui/{dialog,model-picker,document-settings}.js`, monolith splits).
- [shared-prefix-batch-decode.md](./active/shared-prefix-batch-decode.md) — **Active** (started 2026-12-20, baseline `v2.0.546` / `5866519f`): native MLX + Metal multi-branch (`B = 2..8`) shared-prefix decode (`branch_runner.py`, `POST /v1/messages/branches`, Loom `canBatchArms`, Cascade LSE Metal kernel). Wave 0 complete (`v2.0.552`).

Closed recently: Template & Sampling Diversity (`v2.0.555`); API Contract Modularization (`v2.0.554`); Substrate & Vision Hardening (`v2.0.552`); Gemma 4 Optimization & Audit (`v2.0.536`–`v2.0.547`); Wave 3B & Architectural Hardening (`v2.0.519`–`v2.0.528`, full `mlx-vlm` removal).

Parallel sessions add `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above, then `git rm` both on exit.

## Start here

- **Pure-MLX runtime (`v2.0.499`–`v2.0.527`):** `mlx-vlm` is completely removed (AST-enforced by `test_mlx_decoupling_boundary.py`). `src/heylook_llm/models/` owns `qwen4/`, `gemma4/`, `qwen3_5/`, `mistral5/`, `muse_glimmer/`, `embedding_gemma2/` plus drafters over `models/_primitives/` and stdlib `tool_parsers/`; `engine.runtime` reports `"mlx"`; all AR models run on `b1_runner` + `PrefixCacheStore`.
- **v4 applet shell (`v2.0.406`–`v2.0.511`):** all 8 applets run on `createApplet`, server-first `/v1/presets/{sync,resolve}` is live, Loom uses opt-in `data/loom.db`, and `#/chat`, `#/models`, `#/perf` surface backend facts, cache splits, and spec-decode telemetry.
- **Latest smoke & E2E baseline:** `v2.0.522` smoke **`55/55`** (`mlx-vision` `gemma-4-26B-A4B-it-qat-4bit-g32` + `audio`) and **`43/43`** (`mlx-vision` `Qwen3.8-27B-MLX-8bit`); `v2.0.521` Chrome CDP E2E **`53/53`** (`0` errors, `node --test` `92/92`); `v2.0.517` `muse_glimmer` parity/chain/smoke green; `v2.0.516` `gguf` smoke **`38/38`** (`llama-server` `b13524`); `v2.0.512` `mlx-text` **`23/23`**.

## Verification state

Keep only the latest 3 releases; older history lives in `CHANGELOG.md` and git.

| Release | Result |
|---|---|
| v2.0.556 | `syntax_check.py` (232/232); `node --test` **`108/108`**; Metal `test_shared_prefix_batch.py` + `tests/contract/` (incl. `test_branch_routes.py`) + `test_docs_hygiene.py` + `test_status_doc_size.py` green; live MTP `B=1` vs `branch_runner` crossover confirmed win at `B >= 2` on both 26B-A4B MoE and 31B Dense (`data/perf/branch_crossover_20261220.json`). |
| v2.0.555 | `syntax_check.py` (231/231); `node --test` **`106/106`**; targeted Metal `pytest` **`140/140`** (`test_xtc_and_top_n_sigma`, `test_sampler_cascade`, `test_preset_sync`, `test_request_schema_parity`, `test_preset_store`, `test_preset_api`, `test_docs_hygiene`, `test_status_doc_size`); live DB `v8 -> v9` preserved **78 presets & 4 voices**; live `chat_templates.py probe` (`gemma-4-26B-A4B-it-qat-4bit-g32`) verified `SS_XTC` + `Top-NSigma` raised diversity with zero leaks. |
| v2.0.554 | Full 102-file markdown link/anchor audit (`0` broken); `test_docs_hygiene.py` + `test_status_doc_size.py` **`62/62`**. |
| v2.0.552 | Metal `unit` + `contract` **`2,795 passed, 2 failed`** (both fixed, re-ran **`33/33`** green); `node --test` **`106/106`**; `vendor_frontend.py --check`, `guard_stable_channel.sh`, `syntax_check.py`, `check_version_sync.py` clean; live `gemma-4-26B-A4B-it-qat-4bit-g32` passed `vlm_parity_probe.py` (**4/4** `NATIVE_OK`, `feature_cache_hit`) and `chain_probe.py --vision` (**5/5** exact). |
