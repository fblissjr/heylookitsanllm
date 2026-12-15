# Backend architecture reference

Last updated: 2026-12-15

Git-tracked incident history and postmortems for the `heylookitsanllm` backend.
Current subsystem architecture lives in [../wiki/](../wiki/) (`backend_core.md`,
`providers_architecture.md`, `frontend_core.md`, and
[../wiki/frontend/README.md](../wiki/frontend/README.md)); roadmap/status live in
[../project/](../project/). Earlier July–Sept 2026 architecture snapshots
(`config.md`, `conversation_store.md`, `mlx_provider.md`, `ecosystem_strategy.md`,
`mlx_runtime_design.md`) were retired in `v2.0.456` and remain in git history.

| Doc | Covers |
|-----|--------|
| [sharp_edges.md](./sharp_edges.md) | The why and incident history behind the rules in AGENTS.md and `.claude/rules/`, grouped by subsystem (dated history, not status) |

## Postmortems

Crash postmortems referenced throughout these docs (read before touching the
provider / cache layers):

| Doc | Covers |
|-----|--------|
| [postmortems/mlx_thread_teardown_abort.md](./postmortems/mlx_thread_teardown_abort.md) | SIGTRAP process abort on generation-thread teardown (v1.31.2) |
| [postmortems/radix_thread_affinity.md](./postmortems/radix_thread_affinity.md) | "no Stream(gpu, N)" crash on radix cache reuse + the v1.32.0 eligibility gate |

Still local-only in `internal/` (not refreshed for tracking): the stale
subsystem notes (`internal/backend/{logprobs,thinking}.md`; the batch note was
archived when batch inference was removed in v2.0.57). A few prose
references into `internal/` from these docs resolve for maintainers with the
full checkout but dangle when browsing on GitHub.
