# Test harnesses

## Which check for which change

- Templates, parsers, stop tokens, vision: `tests/eval/run.py` (unit tests cannot certify these).
- Cache, KV, or position changes: `scripts/chain_probe.py` per model class; prompt path, image or sampler changes also `scripts/media_matrix.py`.
- Speed or memory claims: `scripts/perf_ab.py` (arms by git rev or config; contaminated runs get no verdict).
- MLX vision path: `scripts/vlm_parity_probe.py`.
- Frontend: `tests/e2e/run.mjs` (plus a new check for new behavior).
- Live streaming/latency: default to a fast model (`Qwen3.5-0.8B-MLX-8bit`).
- Release standard (provider/loader/template/lifecycle): `tests/smoke/` green on `mlx-text`, `mlx-vision`, `gguf` (+ `audio` when touched; name uncovered arms in changelog), `scripts/vendor_frontend.py --check`, and note thinking-depth coverage on MLX arms when depth-capable models aren't pinned.
- Read the constant a protocol/text assertion is meant to match; check `docs/testing/` audits before assuming coverage.

## Backend suite

- `tests/conftest.py` auto-activates the `~/.heylook/mlx/overlay` built by `scripts/build_mlx.py` before any test imports `mlx` (no-op when absent; pass `HEYLOOK_OVERLAYS=0` to test against `.venv` PyPI `mlx`).
- `--timeout` is not installed. Invocation order is not load-bearing on Apple hardware.
- Never apply an MLX `sys.modules` mock at module level with `.start()`; use `patch.dict` or `mock_mlx`. `helpers.mlx_mock` mocks only dotted paths imported at module level.
- `test_mlx_provider.py` segfaults at GC teardown in near-isolation; run batched. `Fatal Python error: gilstate_tss_set` (exit 134 after pass count) is a mocked-MLX teardown artifact. Real-MLX failures poison later tests in the same process — chase the first failure.
- Provider unit tests pass raw un-normalized config dicts (e.g. missing `modalities`); keep tolerating them.
- `git archive` is not isolation (editable install): prepend `PYTHONPATH=<export>/src` and verify `heylook_llm.__file__`.

## Live harnesses (`tests/eval/`, `tests/smoke/`)

- Opt-in, never spawn a server; point at an isolated `scripts/dev_server.sh` instance (`ram_report.py` pre-flight must pass).
- `tests/eval/` runs `stream=False` (chunking belongs to `TestParserInvariants`) and reports uncovered tasks.
- `tests/smoke/` splits engines via `tests/helpers/engines.py` (`mlx-text`, `mlx-vision`, `gguf`, `audio`); missing arms report uncovered, never green. `--contract-only` loads nothing.

## Browser E2E (`tests/e2e/`)

- Zero-dependency Node + Chrome CDP (`lib/cdp.mjs`: `page.js` and `page.cdp` only; do not grow a selector/interception framework). Pure-JS unit tests: `node --test tests/e2e/*.test.mjs`.
- `node run.mjs` runs unsandboxed, spawns its own server (`lib/server.mjs`), and refuses an already-bound `E2E_PORT` (probe by connect, not bind). Default fast vision model: `Qwen3.5-0.8B-MLX-8bit`.
- Wait on conditions (`page.waitFor`), never fixed sleeps; legal early exits call `skip()`. Use `node ios-sim.mjs` (or `IOS_REAL_DEVICE=1`) for Mobile Safari scroll anchoring/keyboard checks.

Why and history: [sharp_edges/repo-and-tests.md#tests](../architecture/sharp_edges/repo-and-tests.md#tests).
