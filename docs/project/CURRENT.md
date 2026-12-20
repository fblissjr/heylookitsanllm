# Current Work

Last updated: 2026-12-20, v2.0.559, `main`.

Session-start dashboard: active multi-day mini-projects, live caveats, and recent verification. Rules live in `AGENTS.md` and `docs/rules/`, small items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), release history in `CHANGELOG.md`, and today's research/plans index in [2026-12-20_research_and_plans_index.md](./2026-12-20_research_and_plans_index.md).

## Active Mini-Projects

None currently active (template and lifecycle rules in [active/README.md](./active/README.md)).

Closed recently: Frontend Unification (`v2.0.558`); Shared-Prefix Batch Decode (`v2.0.556`–`v2.0.557`); Template & Sampling Diversity (`v2.0.555`); API Contract Modularization (`v2.0.554`); Substrate & Vision Hardening (`v2.0.552`); Gemma 4 Optimization & Audit (`v2.0.536`–`v2.0.547`).

Parallel sessions add `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above, then `git rm` both on exit.

## Start here

- **Pure-MLX runtime (`v2.0.499`–`v2.0.527`):** `mlx-vlm` is completely removed (AST-enforced by `test_mlx_decoupling_boundary.py`). `src/heylook_llm/models/` owns `qwen4/`, `gemma4/`, `qwen3_5/`, `mistral5/`, `muse_glimmer/`, `embedding_gemma2/` plus drafters over `models/_primitives/` and stdlib `tool_parsers/`; `engine.runtime` reports `"mlx"`; all AR models run on `b1_runner` + `PrefixCacheStore`.
- **v4 applet shell (`v2.0.406`–`v2.0.511`):** all 8 applets run on `createApplet`, server-first `/v1/presets/{sync,resolve}` is live, Loom uses opt-in `data/loom.db`, and `#/chat`, `#/models`, `#/perf` surface backend facts, cache splits, and spec-decode telemetry.
- **Latest smoke & E2E baseline:** `v2.0.522` smoke **`55/55`** (`mlx-vision` `gemma-4-26B-A4B-it-qat-4bit-g32` + `audio`) and **`43/43`** (`mlx-vision` `Qwen3.8-27B-MLX-8bit`); `v2.0.521` Chrome CDP E2E **`53/53`** (`0` errors, `node --test` `92/92`); `v2.0.517` `muse_glimmer` parity/chain/smoke green; `v2.0.516` `gguf` smoke **`38/38`** (`llama-server` `b13524`); `v2.0.512` `mlx-text` **`23/23`**.

## Verification state

Keep only the latest 3 releases; older history lives in `CHANGELOG.md` and git.

| Release | Result |
|---|---|
| v2.0.559 | `syntax_check.py`, `check_version_sync.py`, `test_stage2_gemma4_accuracy_and_importer.py` + `test_convert_mlx.py` + `test_docs_hygiene.py` + `test_status_doc_size.py` green; live `model_registry.scan` + `contract.describe` confirmed Gemma 4 QAT BF16 vision towers no longer emit `quantized_vision_tower`, while Muse 1.5 INT4 still does, and both template overrides report `prefix_stable = True`. |
| v2.0.558 | Metal `unit` + `contract` **`2,832 passed, 0 failed`** (`2` subtests); `node --test` **`123/123`**; live Chrome CDP E2E **`55/55`** (`gemma-4-26B-A4B-it-qat-4bit-g32`, zero page errors); `syntax_check.py` (233/233); `vendor_frontend.py --verify`, `guard_stable_channel.sh`, and `check_version_sync.py` clean. |
| v2.0.557 | Metal `unit` + `contract` **`2,826 passed, 0 failed`** (`2` subtests); `node --test` **`108/108`**; `syntax_check.py` (233/233); `vendor_frontend.py --check`, `guard_stable_channel.sh`, and `check_version_sync.py` clean; live uncontended `gemma-4-31B-it-qat-4bit-g32` (`B=8`) benchmark confirmed faster decode, faster TTFT, and lower peak Metal memory over tiled `KVCache` (`data/perf/prefix_sdpa_31b_20261220.json`). |
