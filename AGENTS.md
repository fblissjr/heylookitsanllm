# AGENTS.md

<!-- Repo-specific operating guide, loaded every session. Global conventions live in
the user-level CLAUDE.md and still apply; don't duplicate them here, except the
two in Repo rules that other agents (Codex) need and cannot read there. Rules that matter
only while editing one area live in .claude/rules/ (table below) and load when a
matching file is read. The why and the incident history behind every rule is
docs/architecture/sharp_edges.md. -->

Personal MLX inference server on Apple Silicon: a FastAPI backend (`src/heylook_llm/`) with native pure-MLX (`b1_runner` over `models/` + `_primitives/`, text/vision/embeddings), gguf (one `llama-server` subprocess per loaded model), and isolated non-evicting `mlx-audio` (STT/TTS) and `coreai-ane` (`heylook-coreai-worker`) pools, plus a vanilla-JS v4 applet frontend (`frontend/`, served at `/`).

## Where to look first

- [VISION.md](./VISION.md): what the project is for. It breaks ties when a design choice is unclear; it carries no status and no plan. A change that conflicts with it is raised with the owner before it is built, naming the principle; the vision changes by an explicit edit, never by drift.
- [docs/wiki/](./docs/wiki/README.md): how the system works end to end. Start here to learn a subsystem.
- [docs/project/CURRENT.md](./docs/project/CURRENT.md), [docs/project/active/](./docs/project/active/README.md), and [TODO.md](./docs/project/TODO.md): status, active mini-projects, and small standalone backlog items. Read `CURRENT.md` before starting; multi-day efforts live one-per-file in `docs/project/active/<slug>.md` (listed in `CURRENT.md`, deleted via `git rm` on completion) so parallel sessions do not collide. Older open items are in [BACKLOG.md](./docs/project/BACKLOG.md): not read at start, searched before starting work in an area.
- [docs/architecture/sharp_edges.md](./docs/architecture/sharp_edges.md): why each rule here and in `.claude/rules/` exists. Read an area's section before changing it, and the [postmortems](./docs/architecture/postmortems/) before touching providers.
- [docs/api_contract.md](./docs/api_contract.md): the authoritative API contract.
- Loops (`/improve`, `/optimize`, `/design-scoreboard`): [docs/loops.md](./docs/loops.md) holds this repo's North star, Where things live, How to work, Other sessions, Measurement, Reporting and Loop state sections. It counts as part of this file; read it before any loop run.
- Everything else: [docs/README.md](./docs/README.md).
- `internal/` (logs, research, local notes), `heylook.toml`, `coderef/` and `forks/` are gitignored and never committed. `scripts/build_llama.py` builds the running `llama-server` under `~/.heylook/llama.cpp` (`~/.heylook/llama.cpp/build/heylook-build.json` names the commit). `coderef/` checkouts are read-only upstream references; any upstream PR work lives in `forks/`, never in `coderef/`.

## Rules by area

Each file below holds the mechanisms that bite in its area. Claude Code loads it when a matching file is read; other agents read it before editing there. These files are part of this guide: a reference to "AGENTS.md's rules" includes them, and decisions they mark as owner decision, owner call or owner rule are settled. Don't reopen one without a new reason, and take that reason to the owner.

| Area | Rule file |
|---|---|
| Provider and engine contract, thinking, sampling, template overrides | [.claude/rules/engine-contract.md](./.claude/rules/engine-contract.md) |
| gguf: llama-server templates, context, memory, spec decode, binary | [.claude/rules/gguf.md](./.claude/rules/gguf.md) |
| MLX engine: native models, threads, caches, tokenizers, parsers | [.claude/rules/mlx.md](./.claude/rules/mlx.md) |
| Model registry, heylook.toml, config effect classes | [.claude/rules/registry-config.md](./.claude/rules/registry-config.md) |
| API routes, the Messages wire, SQLite store, observability | [.claude/rules/api-and-store.md](./.claude/rules/api-and-store.md) |
| Frontend | [.claude/rules/frontend.md](./.claude/rules/frontend.md) |
| Test harnesses, mocks, e2e, smoke, eval | [.claude/rules/tests.md](./.claude/rules/tests.md) |
| pyproject, uv.lock, local engine overlays | [.claude/rules/dependencies.md](./.claude/rules/dependencies.md) |
| scripts/, apps/ | [.claude/rules/scripts-and-apps.md](./.claude/rules/scripts-and-apps.md) |

`tests/unit/test_rule_paths.py` fails when a rule file's pattern matches no file, so a rename can't silently stop a rule from loading. Prefer a directory pattern to a list of file names where the area allows it.

## Commands

- Set up: `uv sync` (dev tooling included). Serve: `heylookllm --log-level INFO` (API and UI on :8000). Isolated server for live checks: the `dev-server` skill (`scripts/dev_server.sh`).
- Backend suite: `uv run pytest tests/unit/ tests/contract/ -v`.
- Syntax & static lint: `.venv/bin/python scripts/syntax_check.py` (AST syntax + `ruff` `F401`/`F821`/`F841` across `src/heylook_llm/`).
- Browser checks (opt-in, unsandboxed, no dependencies): `cd tests/e2e && node run.mjs`. It starts its own isolated server and drives system Chrome over the DevTools protocol.
- Eval bank, against a running server: `uv run python tests/eval/run.py --server <url> --models <ids>`.
- Live smoke, against a running server: `tests/smoke/` (see [tests/README.md](./tests/README.md)).
- llama-server: `scripts/build_llama.py` builds it; nothing else does.

## Done means

- `tests/unit/` and `tests/contract/` are fully green (Metal-gated skips are fine). Any failure is a regression to investigate; there is no pre-existing-failure allowlist.
- The checks the Tests section names for what you touched have run, and you say which did not.
- Docs moved in the same commit: the matching wiki page when a subsystem's behaviour changed, `docs/api_contract.md` when an API contract changed, and `sharp_edges.md` when a new rule has a story behind it.
- For a change landing on main, `CHANGELOG.md` has the entry and `src/heylook_llm/__init__.py` `__version__` matches it (a pre-commit guard checks this). On a branch someone else will merge, such as a loop run's, leave both alone and propose the entry in your report: sessions on main bump the version constantly, so a branch that bumps it conflicts at merge.
- Public `pyproject.toml` and `uv.lock` stay on clean PyPI releases (local bleeding-edge builds live outside the repo under `~/.heylook/` via `scripts/build_llama.py` and `scripts/build_mlx.py`). `scripts/guard_stable_channel.sh` blocks external `git =` pins, local paths, and channel overrides unless `HEYLOOK_ALLOW_CHANNEL_COMMIT=1` is set. A pure dependency-lock sync on its own needs no CHANGELOG entry or version bump; name what moved and what ran in the commit message.
- `internal/log/log_YYYY-MM-DD.md` is updated before the session ends.

## Tests

- There is no "make it fail first" rule here, and adding one back is a regression. Write the check, run the suite, move on. The author of a check shares its blind spot; an independent review catches a check that cannot fail.
- When a check asserts on text or a protocol, read the constant it is supposed to match. An assertion aimed at a string the code never emits is indistinguishable from a fixed bug.
- The dated audits in `docs/testing/` found checks that could not fail. Read them before concluding a suite covers something.
- Which check for which change:
  - templates, parsers, stop tokens, vision: the eval bank (unit tests cannot certify these);
  - any cache, KV or position change: `scripts/chain_probe.py` per model class;
  - any speed or memory claim: `scripts/perf_ab.py` (arms by git rev or config; a contaminated run gets no verdict);
  - the MLX vision path: `scripts/vlm_parity_probe.py`;
  - frontend: `tests/e2e/run.mjs`, plus a new check there when the change has a behaviour to hold (the suite is small; `tests/e2e/README.md` lists what the removed suites covered and is not yet ported);
  - streaming or latency, live: a fast model, `Qwen3.5-0.8B-MLX-8bit` by default (a slow dense model looks like a delivery bug).
- Release standard (not a CI gate): a release touching provider, loader, template or lifecycle code runs `tests/smoke/` green on all three chat arms (mlx-text, mlx-vision, gguf) plus `audio` when touched, names any uncovered arm in the changelog, runs `scripts/vendor_frontend.py --check`, and notes thinking-depth coverage on MLX arms when depth-capable models are not pinned.

## Repo rules

- Derive, never hand-copy. A hand-copied constant list is a defect with a delay. When you add a field to a cascade, grep for any tuple, set or frozenset that enumerates its siblings and derive from it (`X = SHARED_TUPLE + ("extra",)`).
- **Never materialize fallback constants before the single terminal resolver.** Intermediate layers (forms, `SettingsBag`, presets, config loaders) store `None`/`null` or omit unset keys so a hardcoded fallback can never silently override vendor or model defaults.
- **Canonical Homes** (import or derive from here — never write a second copy):
  - Native MLX registry & runtime protocols → `src/heylook_llm/models/registry.py` + `models/_primitives/protocol.py` (zero `mlx_vlm` imports anywhere in `src/`, AST-enforced by `tests/unit/test_mlx_decoupling_boundary.py` and `tests/unit/test_arch_invariants.py`)
  - Sampler fields, bounds, capability gates, `depends_on` → `src/heylook_llm/config.py` (`ChatRequest` `json_schema_extra`)
  - Sampling cascade, sources & per-turn receipts → `src/heylook_llm/samplers.py` (`resolve_effective_sampling_trace`)
  - Preset compilation & model fitting → `src/heylook_llm/preset_api.py` (`compose_preset_layers` → `fit_composed_to_model` → `to_messages_payload`)
  - Preset JSON/Markdown/ZIP codec & diff → `src/heylook_llm/preset_io.py` (never duplicate in JS)
  - Preset sync/import conflict & upsert rules → `src/heylook_llm/preset_sync.py` + `preset_api.py` (`_run_preset_sync`)
  - Generation telemetry & `performance` wire shape → `src/heylook_llm/perf_collector.py` (`build_performance`) + `schema/responses.py` (`PerformanceInfo`)
  - Frontend SSE streaming → `frontend/js/streaming.js` (`streamTypedSSE`)
  - Frontend dialogs & system media strip → `frontend/js/utils.js` (`wireDialogLightDismiss`) & `frontend/js/prompt-section.js` (`createSystemMediaStrip`)
- Repo rules are enforced, not reminded: a deterministic rule belongs in a pre-commit guard (`scripts/check_version_sync.py`), a unit test (`test_field_keyword_defaults.py`) or a Claude Code hook whose logic lives in `scripts/hooks/` and whose wiring is `.claude/settings.json`.
- Never write migration code (solo deploy, no data to preserve). Dropping, recreating or truncating the SQLite store or config on a schema change is fine and preferred.
- Parallel sessions are normal: assume another session has uncommitted work. Stage files by name (never `git add -A`/`-u`/`.` or `git commit -a`; `scripts/hooks/git_add_guard.py` refuses them), run `git status` before committing, and leave files you did not touch unstaged. After any scripted string-replace, check the edit landed.
- Where knowledge goes: mechanisms in this file and `.claude/rules/`; status (what is done, counts, "until X lands") in `docs/project/`; active multi-day or subsystem tracks live one-per-file in `docs/project/active/<slug>.md` (listed in `CURRENT.md`, `git rm`'d on completion, never linked from outside `docs/project/`, enforced by `tests/unit/test_docs_hygiene.py`) — never split an active track across `TODO.md`, `BACKLOG.md`, or standalone `*_open_bugs.md` files; rationale and incident history in `sharp_edges.md`; how a subsystem works in `docs/wiki/`, which carries no figures. `internal/` is unversioned: copy a long-lived doc there to an `archive/` subdir before rewriting it destructively.
- `.claude/` is local by default. Tracking a new file there takes two edits: the `.gitignore` negation block and `ALLOWED_PATHS` in the local pre-commit hook.
- Commits are fine without asking; never push unless told.
- No performance numbers in tracked docs: state the relationship and point to the local data and its conditions. Spot observations are not performance testing.
- GPG signing needs the 1Password agent; on socket errors use `git -c commit.gpgsign=false commit`.

## Sandbox traps

- `ENV=x uv run ...` does not match the uv sandbox exemption, so it runs sandboxed with no Metal.
- Sandboxed `curl` cannot reach localhost; probe with `uv run python` and urllib.
- Never launch the server piped to `head` (SIGPIPE wedges it); redirect to a file.
- To verify a change is schema-neutral, export `app.openapi()` from a HEAD~1 worktree and byte-compare.
- Never prefix `git commit` with `GIT_CONFIG_GLOBAL=/dev/null` (use it only on read-only sandboxed `git` commands); suppressing global config falls back to the machine hostname email unless repo-local `user.email` is set.
