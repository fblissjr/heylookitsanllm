# Current Work

Last updated: 2026-12-21, v2.0.574, `main`.

Session-start dashboard: active multi-day mini-projects, live caveats, and recent verification. Rules live in `AGENTS.md` and `docs/rules/`, small items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), release history in `CHANGELOG.md`, and the 2026-12-20 research/plans index in [2026-12-20_research_and_plans_index.md](./2026-12-20_research_and_plans_index.md).

## Active Mini-Projects

None currently active (template and lifecycle rules in [active/README.md](./active/README.md)).

Closed recently: Frontend Unification (`v2.0.558`); Shared-Prefix Batch Decode (`v2.0.556`–`v2.0.557`); Template & Sampling Diversity (`v2.0.555`); API Contract Modularization (`v2.0.554`); Substrate & Vision Hardening (`v2.0.552`); Gemma 4 Optimization & Audit (`v2.0.536`–`v2.0.547`).

Parallel sessions add `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above, then `git rm` both on exit.

## In flight

- **API docs corrections (branch `fix_api_docs_cache_errors`, not landed as of 2026-12-21).** Until it lands, the docs are wrong or silent on three points:
  - A busy server answers 503 with `error.code` `model_overloaded` (`busy_response.py`). The `/v1/cache/clear` entries say `MODEL_BUSY`, which clients never see as the code.
  - `/v1/cache/warm` refuses `thinking.prefix` unless `messages` ends with a user turn, so a system-only warm must leave it off.
  - `cache_prompt: false` leaves cached entries alone on MLX only. On gguf the request still takes the single slot and replaces the live prompt.

## Start here

- **Thinking and templates (`v2.0.562`–`v2.0.574`):** `thinking.prefix` is a stored setting (the Thinking opener in Chat and Presets), `preserve_thinking` is "Prior turns' thinking" in the UI, the loop guard trips only when the text between repeats repeats too, and `scripts/chat_templates.py check` also tests that replayed thinking renders back byte for byte. Follow-ups are in [BACKLOG.md](./BACKLOG.md) under "Templates, Thinking & Sampling".
- **Page layout (`v2.0.560`–`v2.0.561`):** page applets share the `.page-scroll` scroller in `app.css`; the chat-template editor sits second on the Models config card.

- **Pure-MLX runtime (`v2.0.499`–`v2.0.527`):** `mlx-vlm` is completely removed (AST-enforced by `test_mlx_decoupling_boundary.py`). `src/heylook_llm/models/` owns `qwen4/`, `gemma4/`, `qwen3_5/`, `mistral5/`, `muse_glimmer/`, `embedding_gemma2/` plus drafters over `models/_primitives/` and stdlib `tool_parsers/`; `engine.runtime` reports `"mlx"`; all AR models run on `b1_runner` + `PrefixCacheStore`.
- **v4 applet shell (`v2.0.406`–`v2.0.511`):** all 8 applets run on `createApplet`, server-first `/v1/presets/{sync,resolve}` is live, Loom uses opt-in `data/loom.db`, and `#/chat`, `#/models`, `#/perf` surface backend facts, cache splits, and spec-decode telemetry.
- **Latest smoke & E2E baseline:** the last full Chrome E2E run on record is `v2.0.558`, before the page and settings changes in `v2.0.560`–`v2.0.573`; the last smoke run on record is `v2.0.527` (`mlx-vision` only, Gemma 4 26B). Older results: `v2.0.522` smoke **`55/55`** (`mlx-vision` `gemma-4-26B-A4B-it-qat-4bit-g32` + `audio`) and **`43/43`** (`mlx-vision` `Qwen3.8-27B-MLX-8bit`); `v2.0.521` Chrome CDP E2E **`53/53`** (`0` errors, `node --test` `92/92`); `v2.0.517` `muse_glimmer` parity/chain/smoke green; `v2.0.516` `gguf` smoke **`38/38`** (`llama-server` `b13524`); `v2.0.512` `mlx-text` **`23/23`**.

## Verification state

Keep only the latest 3 releases with a recorded full or live run; older history lives in `CHANGELOG.md` and git.

| Release | Result |
|---|---|
| v2.0.574 | `pytest tests/unit tests/contract` with Metal, `node --test tests/e2e/*.test.mjs` and `scripts/syntax_check.py` all green on 2026-12-21. No live E2E or smoke run. |
| v2.0.564 | Live check of the stored Thinking opener through Chat on an isolated server (Gemma 4 26B, Qwen 4 35B, MLX); records are named in the `CHANGELOG.md` entry. |
| v2.0.558 | Metal `unit` + `contract` **`2,832 passed, 0 failed`** (`2` subtests); `node --test` **`123/123`**; live Chrome CDP E2E **`55/55`** (`gemma-4-26B-A4B-it-qat-4bit-g32`, zero page errors); `syntax_check.py` (233/233); `vendor_frontend.py --verify`, `guard_stable_channel.sh`, and `check_version_sync.py` clean. |
