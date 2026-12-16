# Current Work

Last updated: 2026-12-16, v2.0.484, `main`.

Session-start dashboard: active multi-day mini-projects, live operational caveats, and the recent verification baseline. Mechanisms live in `AGENTS.md` and `.claude/rules/`, small standalone items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), and full release history in `CHANGELOG.md`.

## Active Mini-Projects

| Workstream | Plan Doc | Owned Scope | Status |
| :--- | :--- | :--- | :--- |
| v2.0.481 Audit Remediation | [active/open-issues.md](./active/open-issues.md) | Security/DB boundaries, concurrency/unload/ring lifecycle, Metal/disk leaks, API contracts, clean-PyPI overlays | Active (Tracks 1–7, rebased on `v2.0.482`) |

Parallel sessions add their own `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above, then `git rm` both when done.

## Start here

- **Single MLX AR engine (`v2.0.477`):** `BatchGenerator` and `APCManager` are retired; all MLX AR models run on `b1_runner` + `PrefixCacheStore`, with generic `mlx_vlm` calls isolated behind `providers/common/mlx_vlm_adapter.py` (AST-enforced).
- **v4 applet shell & composable presets (`v2.0.406`–`v2.0.480`):** all 8 applets run natively on `createApplet`, server-first `/v1/presets/{sync,resolve}` is live, Loom has opt-in `data/loom.db`, and `docs/frontend_v3_user_guide.md` is retired in favor of `PRODUCT.md` + `docs/wiki/frontend/`.
- **Smoke coverage gap (`mlx-text` thinking depth):** all four smoke arms (`mlx-text`, `mlx-vision`, `gguf`, `audio`) passed at `v2.0.480` (`108/108`, 5 skipped) along with live eval (`12/12` on `Qwen3.5-0.8B-MLX-8bit`). Still uncovered: thinking depth on `mlx-text` (no text-only MLX model offering `reasoning_effort` is registered locally).

## Verification state

Only what was actually run, and when. Keep only the latest 3–4 releases here; older history lives in `CHANGELOG.md` and git.

| Suite | Result | As of |
|---|---|---|
| v2.0.484 Frontend & iOS 27.3 polish: fenced code/markdown block Copy + language header, floating Jump-to-bottom pill, `touch-action: manipulation`, `.thinking summary` 44px touch target, and composer `enterkeyhint` (`CHANGELOG.md`) | Chrome CDP live E2E **53/53** (`0` page errors); JS unit **71/71**; CSS contrast / storage / mounts pytest **97/97**; `check_version_sync.py`, `guard_stable_channel.sh`, & docs/cap hygiene clean. | v2.0.484 |
| v2.0.483 Audit remediation Tracks 1–2: SQLite transaction/schema atomicity, managed `prefix-snapshot`, `map_provider_error`, `stop_sequences`+`tools`, fail-closed image salt, single-owner `Run` + validate-before-commit, and atomic preset sync (`CHANGELOG.md`) | `HEYLOOK_OVERLAYS=0` Metal pytest **2,483/2,483 passed, 0 skipped** (2 subtests); `syntax_check.py`, `test_docs_hygiene.py`, `test_status_doc_size.py` clean. | v2.0.483 |
| v2.0.482 Configurable startup maintenance interval (`[settings].maintenance_interval_days`, default `7`) for periodic SQLite `VACUUM` (`Store.maybe_vacuum`) + zero-network JS dependency security-check reminder (`CHANGELOG.md`) | Metal pytest **2,466/2,466 passed, 0 skipped** (2 subtests); `test_db_vacuum.py` **8/8**; `syntax_check.py`, `ruff F821`, `check_version_sync.py`, `guard_stable_channel.sh`, & docs/cap hygiene clean. | v2.0.482 |
