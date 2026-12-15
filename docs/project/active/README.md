# Active Mini-Projects (`docs/project/active/`)

One tracked markdown file per multi-day mini-project (`docs/project/active/<slug>.md`).

## Why this exists

- **Parallel-session safe:** Each active workstream owns its own file (e.g., `repo-cleanup.md`, `frontend-refactor.md`), avoiding edit collisions in `CURRENT.md` and `TODO.md`.
- **Worktree & multi-Mac visible:** Unlike `internal/` (gitignored and omitted from git worktrees), tracked files here travel with every branch and worktree.
- **Self-cleaning:** When a mini-project finishes, delete its file (`git rm docs/project/active/<slug>.md`) in the closing commit. Git history and `CHANGELOG.md` are the permanent record.

## Required sections in each `<slug>.md`

Keep each file concrete and scannable so any fresh session can resume in seconds:

1. **Header:** Status (`Active` / `Blocked`), Started date, and baseline version/commit.
2. **`## Goal & Done Criteria`** — 2–3 lines stating the outcome and what "done" means.
3. **`## Owned Scope & Coordination`** — directories/files this workstream owns and any areas coordinated with parallel sessions.
4. **`## Open Decisions`** — owner calls blocking a wave.
5. **`## Waves`** — ordered `- [ ]` checklists with exact file paths/symbols and per-wave verification gates. Annotate `- [x]` items with the landing commit SHA as work ships.
6. **`## Exit Rule`** — `git rm docs/project/active/<slug>.md` in the final commit; move any consciously deferred items to [../BACKLOG.md](../BACKLOG.md).

## Enforced invariants (`tests/unit/test_docs_hygiene.py`)

- Every `docs/project/active/<slug>.md` (other than this README) must be listed in [../CURRENT.md](../CURRENT.md) under **Active Mini-Projects**.
- No tracked doc *outside* `docs/project/` may link to an individual `docs/project/active/<slug>.md` (only `AGENTS.md` and `docs/README.md` link to this README). That guarantees deleting a finished mini-project can never leave broken links in `docs/wiki/`, `docs/architecture/sharp_edges.md`, or `.claude/rules/`.
