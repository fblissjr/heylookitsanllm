# Current Work

Last updated: 2026-12-16, v2.0.482, `main`.

Session-start dashboard: active multi-day mini-projects, live operational caveats, and the recent verification baseline. Mechanisms live in `AGENTS.md` and `.claude/rules/`, small standalone items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), and full release history in `CHANGELOG.md`.

## Active Mini-Projects

| Workstream | Plan Doc | Owned Scope | Status |
| :--- | :--- | :--- | :--- |
| v2.0.481 Audit Remediation | [active/open-issues.md](./active/open-issues.md) | Security/DB boundaries, concurrency/unload/ring lifecycle, Metal/disk leaks, API contracts, clean-PyPI overlays | Active (Waves 1–5; `frontend-polish.md` retired at `v2.0.480`) |

Parallel sessions add their own `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above, then `git rm` both when done.

## Start here

- **Single MLX AR engine (`v2.0.477`):** `BatchGenerator` and `APCManager` are retired; all MLX AR models run on `b1_runner` + `PrefixCacheStore`, with generic `mlx_vlm` calls isolated behind `providers/common/mlx_vlm_adapter.py` (AST-enforced).
- **v4 applet shell & composable presets (`v2.0.406`–`v2.0.480`):** all 8 applets run natively on `createApplet`, server-first `/v1/presets/{sync,resolve}` is live, Loom has opt-in `data/loom.db`, and `docs/frontend_v3_user_guide.md` is retired in favor of `PRODUCT.md` + `docs/wiki/frontend/`.
- **Smoke coverage gap (`mlx-text` thinking depth):** all four smoke arms (`mlx-text`, `mlx-vision`, `gguf`, `audio`) passed at `v2.0.480` (`108/108`, 5 skipped) along with live eval (`12/12` on `Qwen3.5-0.8B-MLX-8bit`). Still uncovered: thinking depth on `mlx-text` (no text-only MLX model offering `reasoning_effort` is registered locally).

## Verification state

Only what was actually run, and when. Keep only the latest 3–4 releases here; older history lives in `CHANGELOG.md` and git.

| Suite | Result | As of |
|---|---|---|
| v2.0.482 Configurable startup maintenance interval (`[settings].maintenance_interval_days`, default `7`) for periodic SQLite `VACUUM` (`Store.maybe_vacuum`) + zero-network JS dependency security-check reminder (`CHANGELOG.md`) | Metal pytest **2,466/2,466 passed, 0 skipped** (2 subtests); `test_db_vacuum.py` **8/8**; `syntax_check.py`, `ruff F821`, `check_version_sync.py`, `guard_stable_channel.sh`, & docs/cap hygiene clean. | v2.0.482 |
| v2.0.481 Docs/rules/status purge (`−63%` session + rules context), retired `docs/frontend_v3_user_guide.md`, fixed active wiki/contract/`sharp_edges.md` contradictions, and tightened size/anchor/boundary guards (`CHANGELOG.md`) | Metal pytest **2,456/2,456 passed, 0 skipped** (2 subtests); `syntax_check.py`, `ruff F821`, `check_version_sync.py`, `guard_stable_channel.sh`, & docs/anchor/rule-cap hygiene (`29/29`) clean. | v2.0.481 |
| v2.0.480 Frontend test hardening (`71/71` JS unit + `52/52` Chrome CDP), `frontend-polish.md` retired (`FB-01` fixed), script `mlx_stream` & probe fixes, live 4-arm smoke/eval/parity certification, and `prefill_step_size` sweep confirming `1024` default (`CHANGELOG.md`) | Metal pytest **2,444/2,444 passed, 0 skipped** (2 subtests); JS unit **71/71**; Chrome CDP **52/52** (`0` page errors); live 4-arm smoke **108/108** (5 skipped); eval **12/12**; `vlm_parity_probe.py --step 1024` **3/3 `MATCH`**; Gemma 4 `chain_probe.py` **5/5 exact**; `syntax_check.py`, `ruff F821`, `check_version_sync.py`, `guard_stable_channel.sh`, & docs hygiene clean. | v2.0.480 |
