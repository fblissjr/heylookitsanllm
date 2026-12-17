# Current Work

Last updated: 2026-12-16, v2.0.493, `main`.

Session-start dashboard: active multi-day mini-projects, live operational caveats, and the recent verification baseline. Mechanisms live in `AGENTS.md` and `.claude/rules/`, small standalone items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), and full release history in `CHANGELOG.md`.

## Active Mini-Projects

| Workstream | Plan Doc | Owned Scope | Status |
| :--- | :--- | :--- | :--- |
| *(None)* | — | All active multi-day tracks closed (`v2.0.481` audit Tracks 1–6 landed; Track 7 deferred to [BACKLOG.md](./BACKLOG.md)) | Idle |

Parallel sessions add their own `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above, then `git rm` both when done.

## Start here

- **Single MLX AR engine (`v2.0.477`):** `BatchGenerator` and `APCManager` are retired; all MLX AR models run on `b1_runner` + `PrefixCacheStore`, with generic `mlx_vlm` calls isolated behind `providers/common/mlx_vlm_adapter.py` (AST-enforced across `src/heylook_llm/` and `apps/steering-lab/src/`).
- **v4 applet shell & composable presets (`v2.0.406`–`v2.0.480`):** all 8 applets run natively on `createApplet`, server-first `/v1/presets/{sync,resolve}` is live, Loom has opt-in `data/loom.db`, and `docs/frontend_v3_user_guide.md` is retired in favor of `PRODUCT.md` + `docs/wiki/frontend/`.
- **Smoke coverage gap (`mlx-text` / `mlx-vision` thinking depth):** all four smoke arms (`mlx-text`, `mlx-vision`, `gguf`, `audio`) passed at `v2.0.492` (`108/108` unique checks, `5` skipped) along with Chrome CDP E2E (`53/53`, `0` page errors), live eval (`12/12` on `Qwen3.5-0.8B-MLX-8bit`), `chain_probe`, and `vlm_parity_probe` (`3/3` `MATCH`). Still uncovered: thinking depth on `mlx-text`/`mlx-vision` (pinned fast models do not advertise `reasoning_effort`) and audio modality on `gguf`.

## Verification state

Only what was actually run, and when. Keep only the latest 3–4 releases here; older history lives in `CHANGELOG.md` and git.

| Suite | Result | As of |
|---|---|---|
| v2.0.493 Docs sync, Track 7 deferral to `BACKLOG.md`, and closing `docs/project/active/open-issues.md` (`CHANGELOG.md`) | `HEYLOOK_OVERLAYS=0` Metal pytest **2,540/2,540 passed, 0 skipped** (2 subtests); `syntax_check.py`, `vendor_frontend.py --check`, `check_version_sync.py`, `test_docs_hygiene.py`, `test_status_doc_size.py` clean. | v2.0.493 |
| v2.0.492 Live verification gates + 5-reviewer follow-up triage fixes (`CHANGELOG.md`) | Chrome CDP E2E **53/53** (`0` page errors); 4-arm smoke **108/108** unique checks (`94/94` `mlx-text`/`mlx-vision`/`gguf` + `25/25` `audio`, 5 skipped); live eval **12/12** (`Qwen3.5-0.8B-MLX-8bit`); `chain_probe` (`5/5` restored, exit `0`); `vlm_parity_probe` **3/3 MATCH**; Metal pytest **2,540/2,540**. | v2.0.492 |
| v2.0.491 Post-Track-6 4-agent review polish: P0 auth throttle, off-loop shutdown, CoreAI cancel atomicity, P1/P2 hardening (`CHANGELOG.md`) | `HEYLOOK_OVERLAYS=0` Metal pytest **2,536/2,536 passed, 0 skipped** (2 subtests); `syntax_check.py` (`135/135`) clean. | v2.0.491 |
| v2.0.490 Track 6: `ThinkingState` FSM, parser-driven `layer_cd`, receipt truth, `.venv` overlay guards & AST `mlx_vlm` pins (`CHANGELOG.md`) | `HEYLOOK_OVERLAYS=0` Metal pytest **2,528/2,528 passed, 0 skipped** (2 subtests); `syntax_check.py` (`135/135`) clean. | v2.0.490 |
