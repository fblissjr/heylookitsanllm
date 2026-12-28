# Current Work

Last updated: 2026-12-28, v2.0.590, `main`.

Session-start dashboard: active multi-day mini-projects, live caveats, and recent verification. Rules live in `AGENTS.md` and `docs/rules/`, small items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), release history in `CHANGELOG.md`, and the 2026-12-20 research/plans index in [2026-12-20_research_and_plans_index.md](./2026-12-20_research_and_plans_index.md).

## Active Mini-Projects

None currently active (template and lifecycle rules in [active/README.md](./active/README.md)).

Closed recently: Frontend Unification (`v2.0.558`); Shared-Prefix Batch Decode (`v2.0.556`–`v2.0.557`); Template & Sampling Diversity (`v2.0.555`); API Contract Modularization (`v2.0.554`); Substrate & Vision Hardening (`v2.0.552`); Gemma 4 Optimization & Audit (`v2.0.536`–`v2.0.547`).

Parallel sessions add `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above, then `git rm` both on exit.

## Start here

- **Thinking and templates (`v2.0.562`–`v2.0.574`):** `thinking.prefix` is a stored setting (the Thinking opener in Chat and Presets), `preserve_thinking` is "Prior turns' thinking" in the UI, the loop guard trips only when the text between repeats repeats too, and `scripts/chat_templates.py check` also tests that replayed thinking renders back byte for byte. Follow-ups are in [BACKLOG.md](./BACKLOG.md) under "Templates, Thinking & Sampling".
- **Page layout (`v2.0.560`–`v2.0.561`):** page applets share the `.page-scroll` scroller in `app.css`; the chat-template editor sits second on the Models config card.

- **Pure-MLX runtime (`v2.0.499`–`v2.0.527`):** `mlx-vlm` is completely removed (AST-enforced by `test_mlx_decoupling_boundary.py`). `src/heylook_llm/models/` owns `qwen4/`, `gemma4/`, `qwen3_5/`, `mistral5/`, `muse_glimmer/`, `embedding_gemma2/` plus drafters over `models/_primitives/` and stdlib `tool_parsers/`; `engine.runtime` reports `"mlx"`; all AR models run on `b1_runner` + `PrefixCacheStore`.
- **v4 applet shell (`v2.0.406`–`v2.0.511`):** all 8 applets run on `createApplet`, server-first `/v1/presets/{sync,resolve}` is live, Loom uses opt-in `data/loom.db`, and `#/chat`, `#/models`, `#/perf` surface backend facts, cache splits, and spec-decode telemetry.
- **Latest smoke & E2E baseline:** live Chrome E2E **`57/57`** (`node --test` `126/126`) on `6c127ef8` (`Gemma 4 26B`, 2026-12-28); live smoke **`67/67`** on `20ba1eb2` (`contract` `11/11`, `mlx-vision` `gemma-4-26B-A4B-it-qat-4bit-g32` `29/29`, `gguf` `unsloth_DeepSeek-V4-Flash-Vision-Exp-GGUF-UD-Q4_K_XL` `27/27`, 2026-12-28). Older results: `v2.0.522` smoke **`55/55`** (`mlx-vision` `gemma-4-26B-A4B-it-qat-4bit-g32` + `audio`) and **`43/43`** (`mlx-vision` `Qwen3.8-27B-MLX-8bit`); `v2.0.521` Chrome CDP E2E **`53/53`** (`0` errors, `node --test` `92/92`); `v2.0.517` `muse_glimmer` parity/chain/smoke green; `v2.0.516` `gguf` smoke **`38/38`** (`llama-server` `b13524`); `v2.0.512` `mlx-text` **`23/23`**.

## Verification state

Keep only the latest 3 releases with a recorded full or live run; older history lives in `CHANGELOG.md` and git.

| Release | Result |
|---|---|
| v2.0.590+ (`20ba1eb2`) | `pytest tests/unit tests/contract` with Metal / MLX `0.34.0.dev` (2,867 passed), `scripts/syntax_check.py` (235/235), and live smoke `67/67` green on 2026-12-28 (`contract` 11/11, `mlx-vision` `gemma-4-26B-A4B-it-qat-4bit-g32` 29/29, `gguf` `unsloth_DeepSeek-V4-Flash-Vision-Exp-GGUF-UD-Q4_K_XL` 27/27); `node --test tests/e2e/*.test.mjs` (`126/126`) and live Chrome E2E (`57/57`, Gemma 4 26B) green on `6c127ef8`. |
| v2.0.589 | `pytest tests/unit tests/contract` with Metal (2,903 passed) and `scripts/syntax_check.py` (237 files) green on 2026-12-28, plus sequential live smokes on Qwen 4 35B-A3B (`QSAQuantizedKVCache` `kv_bits=8`/`4` with Turn-2 APC hits and isolated salts, plus standalone `Qwen4-35B-A3B-MLX-8bit-mtp` drafter active). |
| v2.0.588 | `pytest tests/unit tests/contract` with Metal (2,897 passed) and `scripts/syntax_check.py` green on 2026-12-28, plus live checkpoint A/B parity smoke on Muse Glimmer 1.5 30B INT4 (fused norm + `<|video|>` forward), Qwen 4 35B-A3B (paired-head QSA), NemoChonk 95B-A7B (T=300 layer hand-off), and Gemma 4 26B-A4B. |
