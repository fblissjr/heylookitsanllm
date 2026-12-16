---
paths:
  - "tests/**"
---

# Test harnesses

Test discipline and which check to run for which change live in `AGENTS.md` ("Tests"). This file holds harness mechanics.

## Backend suite

- Invocation order is not load-bearing on Apple hardware. `--timeout` is not installed.
- Never apply an MLX `sys.modules` mock at module level with `.start()`; use `with patch.dict(...)` or the `mock_mlx` fixture. `helpers.mlx_mock` must mock only dotted paths imported at module level.
- `test_mlx_provider.py` segfaults at GC teardown in near-isolation; run batched. `Fatal Python error: gilstate_tss_set` (exit 134 after pass count) is a mocked-MLX teardown artifact. Real-MLX failures poison later real-MLX tests in the same process: chase the first failure.
- Provider unit tests pass raw un-normalized config dicts (e.g. missing `modalities`); keep tolerating them.
- `git archive` is not isolation because the package is editable-installed: prepend `PYTHONPATH=<export>/src` and verify `heylook_llm.__file__`.

## Live harnesses (`tests/eval/`, `tests/smoke/`)

- Both are opt-in and never spawn a server; point at an isolated `scripts/dev_server.sh` instance (`ram_report.py` pre-flight must succeed).
- `tests/eval/` runs `stream=False` (chunking belongs to `TestParserInvariants`) and reports uncovered tasks.
- `tests/smoke/` splits engines via `tests/helpers/engines.py` (`mlx-text`, `mlx-vision`, `gguf`, `audio`); missing arms report uncovered, never green. `--contract-only` loads nothing.

## Browser E2E (`tests/e2e/`)

- Zero-dependency Node + Chrome CDP (`lib/cdp.mjs`: `page.js` and `page.cdp` only; do not grow a selector/interception framework). Pure-JS unit tests run via `node --test tests/e2e/*.test.mjs`.
- `node run.mjs` runs unsandboxed, spawns its own isolated server (`lib/server.mjs`, `POST /v1/models/{id}/load?warm=true`), and refuses an already-bound `E2E_PORT` (probe by connect, not bind). Default fast vision model: `Qwen3.5-0.8B-MLX-8bit`.
- Wait on conditions (`page.waitFor`), never fixed sleeps; legal early exits call `skip()`. Chrome cannot test WebKit/Safari scroll anchoring or the iOS software keyboard — use `node ios-sim.mjs` (or `IOS_REAL_DEVICE=1`) for real Mobile Safari.

Why and history: [sharp_edges.md](../../docs/architecture/sharp_edges.md) "Tests".
