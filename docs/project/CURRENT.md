# Current Work

Last updated: 2026-12-15, v2.0.446, `main`.

This file is the **session-start dashboard**: active multi-day mini-projects, live operational caveats, and the recent verification baseline. Mechanisms live in `AGENTS.md` and `.claude/rules/`, small standalone items in [TODO.md](./TODO.md), parked ideas in [BACKLOG.md](./BACKLOG.md), and full release history in `CHANGELOG.md`.

Pre-`v2.0.433` verification rows and earlier handoff history are archived in git (`git show 1f1f69a2:docs/project/CURRENT.md`, `git show 761f2c89:docs/project/CURRENT.md`) and locally under `internal/archive/CURRENT_2026-12-15.md`.

## Active Mini-Projects

| Workstream | Plan Doc | Owned Scope | Status |
| :--- | :--- | :--- | :--- |
| Repo cleanup & complexity reduction | [active/repo-cleanup.md](./active/repo-cleanup.md) | `src/`, `scripts/`, `apps/`, `docs/`, `.claude/`, `tests/` (`frontend/` coordinated) | Active — Wave 1 Part 1 shipped (`v2.0.446`); Wave 1 Part 2 next |

Parallel sessions (e.g., frontend refactoring) add their own `docs/project/active/<slug>.md` (see [active/README.md](./active/README.md)) and a row above so workstreams stay isolated and discoverable. Remove both the file (`git rm`) and its row when done.

## Start here

- **v4 applet shell, composable presets & Loom Track 2 are live (`v2.0.406`–`v2.0.444`):** all 8 applets run natively on `createApplet`, server-first `/v1/presets/{sync,resolve}` and composable `applied_preset_ids` are live, and Loom has opt-in SQLite persistence (`data/loom.db`) + pinch-to-zoom canvas.
- **Active cleanup & bug-fix backlog:** see [active/repo-cleanup.md](./active/repo-cleanup.md) (5 waves from the 2026-12-15 repo-wide sweep; Wave 4 awaits owner calls on `steering-lab` Anatomy, `scripts/benchmark.py`, and `apps/optloop-lib`).
- **Smoke coverage gap (`mlx-text` thinking depth):** all four smoke arms (`mlx-text`, `mlx-vision`, `gguf`, `audio`) passed at `v2.0.444` (`108/108`, 5 skipped). Still uncovered: thinking depth on `mlx-text` (no text-only MLX model offering `reasoning_effort` is registered locally).
- **Deferred host check:** `tailscale serve` `X-Forwarded-For` live verification is deferred until Tailscale is running.

## Verification state

Only what was actually run, and when. A suite not re-run is listed as such rather than carried forward as green.

| Suite | Result | As of |
|---|---|---|
| v2.0.446 Wave 1 Part 1 — security (`POST /v1/admin/models` `FILE_ONLY_FIELDS`, pipeline path/length guards, `HostCheckMiddleware` cap/log sanitize), tooling (`config_toml_posttool`, `perf_ab`, `gguf_probe`, `pytest.ini` consolidation), & core backend fixes (`stop_reason`, refcounted `RequestRegistry` + eager `tracked_stream`, lock-free `ModelRouter` teardown, `tool_calling` multimodal system, `continue` media preserve, `GGUFModelConfig.unload_after_idle_seconds`, `ImageBlock` validation, `DELETE` pre-check, canonical preset snapshots, macOS `launchctl` check, `loom_api` hardening; `CHANGELOG.md`) | `.venv/bin/pytest tests/unit/ tests/contract/ -q` on Metal **2406/2406 passed** (2 subtests); `scripts/syntax_check.py` (`129/129`), `scripts/vendor_frontend.py --verify`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh` clean. NOT run: `tests/e2e/run.mjs`, `tests/smoke/`, `tests/eval/` (backend/tooling-only). | v2.0.446 |
| v2.0.445 Mini-project PM workflow (`docs/project/active/`), `repo-cleanup.md` 5-wave plan, `CURRENT.md` dashboard trim, `AGENTS.md`/`docs/README.md` updates, 4 broken-link fixes & `tests/unit/test_docs_hygiene.py` (`CHANGELOG.md`) | `uv run pytest tests/unit/ tests/contract/ -q` on Metal **2391/2391 passed** (2 subtests, incl. 3 new `test_docs_hygiene.py` checks); `scripts/syntax_check.py` (`129/129`), `scripts/vendor_frontend.py --verify`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh` clean. NOT run: `tests/e2e/run.mjs`, `tests/smoke/`, `tests/eval/` (docs/test-guard-only release). | v2.0.445 |
| v2.0.444 iOS Safari streaming scroll-up detach, granular Preset/Lens creation (`#/presets` + drawer + Role Picker), Loom Track 2 opt-in `data/loom.db` + 2-finger pinch canvas, & combined 4-arm live smoke/eval sweep (`CHANGELOG.md`) | `uv run pytest tests/unit/ tests/contract/ -q` on Metal **2388/2388 passed** (2 subtests); `node --test tests/e2e/*.test.mjs` **64/64**; Chrome CDP `cd tests/e2e && node run.mjs` **50/50 passed** (`0` page errors); isolated `:8991` live `tests/smoke/run.py --arm mlx-text --arm mlx-vision --arm gguf --arm audio` **108/108 passed, 5 skipped** (uncovered: `mlx-text` depth/vision, `mlx-vision` depth, `gguf` audio); live `tests/eval/run.py` on `Qwen3.5-0.8B-MLX-8bit` **12/12 passed**; `scripts/syntax_check.py` (`129/129`), `scripts/vendor_frontend.py --verify`, `scripts/check_version_sync.py`, `scripts/guard_stable_channel.sh` clean. | v2.0.444 |
| v2.0.440 Zero-jump stream -> settled handoff, iPhone 17 Pro pixel-review polish & `prompt-section.js` `setValue()` reorder (`CHANGELOG.md`) | Chrome CDP `node tests/e2e/run.mjs` **47/47 passed** (`0` page errors); `node --test tests/e2e/*.test.mjs` **64/64**; targeted pytest **121/121**; live `402×874` dark/light screenshot verification; `syntax_check`, `vendor_frontend --verify`, `check_version_sync`, `guard_stable_channel` clean. NOT run: `tests/smoke/`, `tests/eval/` (frontend-only). | v2.0.440 |
| v2.0.439 Calm mobile Chat/Prompt UX (Wave 1A/1B: 2-tier `setHeader`, 3-row Recipe Card + top-layer Role Picker & Prompt Editor `<dialog>`s, Chat battery cuts, Loom Arm `/v1/presets/resolve`; `CHANGELOG.md`) | Chrome CDP `node tests/e2e/run.mjs` **47/47 passed** (`0` page errors); `node --test tests/e2e/*.test.mjs` **64/64**; targeted pytest **121/121**; live `402×874` dark/light screenshot audit. NOT run: `tests/smoke/`, `tests/eval/` (frontend-only). | v2.0.439 |
| v2.0.438 Universal `system_media` `first_user` hoisting (MLX/GGUF), leading-user-image APC checkpointing, calm Chat/Presets UX, `ios-sim.mjs` fix & spec/TODO cleanup (`CHANGELOG.md`) | `uv run pytest tests/unit/ tests/contract/ -q` on Metal **2369/2369 passed** (2 subtests); Chrome CDP `node tests/e2e/run.mjs` **47/47 passed** (`0` page errors); `node --test tests/e2e/*.test.mjs` **64/64**. NOT run: `tests/smoke/`, `tests/eval/`. | v2.0.438 |
| v2.0.436–v2.0.437 SQLite-on-up backend audit hardening (`CHANGELOG.md`) | `uv run pytest tests/unit/ tests/contract/ -q` on Metal **2366 passed** + targeted Batch 2 & `test_status_doc_size.py` **92/92**. NOT run: `tests/smoke/`, `tests/eval/`, `tests/e2e/run.mjs`. | v2.0.437 |
| v2.0.433–v2.0.435 Backend-first preset `kind`/`namespace`, reference `composition` recursive `/v1/presets/resolve`, & Track 1 Frontend composable presets (`CHANGELOG.md`) | `uv run pytest tests/unit/ tests/contract/ -q` on Metal **2358 passed** (`v2.0.433`), targeted **498/498** (`v2.0.435`); Chrome CDP `node tests/e2e/run.mjs` **47/47** (`0` page errors); `node --test tests/e2e/*.test.mjs` **64/64**. NOT run: `tests/smoke/`, `tests/eval/`. | v2.0.435 |
| Earlier rows (`v2.0.378`–`v2.0.428`) archived to `internal/archive/CURRENT_2026-12-15.md` (`git show 1f1f69a2:docs/project/CURRENT.md`) | — | 2026-12-15 |
