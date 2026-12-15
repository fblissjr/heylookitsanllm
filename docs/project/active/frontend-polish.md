# Frontend Polish, iPhone Safari Pass & E2E Coverage

- **Status:** Active
- **Started:** 2026-12-15
- **Baseline:** `v2.0.465` (`67fe6ca1`)

## Goal & Done Criteria

Hold all remaining, verified-open `frontend/` work in one canonical place — replacing the retired `docs/project/frontend_open_bugs.md` (which had shrunk to a single device-only row, `FB-01`) and stale v3-era frontend items previously scattered across `TODO.md` and `BACKLOG.md`.

Done means:
- Wave 1 (owner-driven iPhone 17 Pro iOS 27.3 Safari pass) confirms or closes `FB-01` and verifies the `v2.0.444`–`v2.0.460` mobile flows and touch keyboard ergonomics on real hardware.
- Wave 2 (battery/rendering perf) is measured via a ported paint-cost instrument before deciding whether either remaining streaming cut is worth building.
- Wave 3 (E2E coverage gaps) is ported opportunistically when touching each area (or in a dedicated test-hardening pass) and `cd tests/e2e && node run.mjs` stays 100% green with 0 page errors.

## Owned Scope & Coordination

- **Primary scope:** `frontend/**`, `tests/e2e/**`, `docs/wiki/frontend/**`, `docs/frontend_v3_user_guide.md`.
- **Coordination:** Check `git status --short` before committing when parallel backend/tooling sessions are active; stage files explicitly by name and leave untouched files unstaged.
- **Rules & references:** Behavioral invariants live in [.claude/rules/frontend.md](../../../.claude/rules/frontend.md), concise v4 subsystem maps in [docs/wiki/frontend/README.md](../../wiki/frontend/README.md), design tokens/rules in [frontend/DESIGN.md](../../../frontend/DESIGN.md), and incident rationale in [docs/architecture/sharp_edges.md](../../architecture/sharp_edges.md) ("Frontend").

## Open Decisions

1. **Graphite palette & Phase 4 Steps 6–7 spacing sweep:** Decide after the real iPhone 17 Pro pass whether any off-grid spacing/radius or dark-palette adjustments are actually wanted.
2. **Remaining streaming battery cuts (Wave 2):** Wait for a real phone baseline and `paint_cost.mjs` numbers before refactoring thinking-trace DOM growth or streaming-tail sanitization.

---

## Wave 1 — Real iPhone 17 Pro (iOS 27.3 Safari) Device Pass

Chrome DevTools and iOS Simulator (`safaridriver`) cannot raise the iOS software keyboard or reproduce WebKit visual-viewport / scroll-anchoring behavior. Close these in one physical-device sitting (`IOS_REAL_DEVICE=1 node tests/e2e/ios-sim.mjs` + live daily use):

- [ ] **`FB-01` runaway scroll trial (`sharp_edges.md`, "Scroll anchoring"):** In a long conversation, focus an in-place message editor and confirm whether `v2.0.279`'s `overflow-anchor: none` across `html`, `#main`, `.chat__messages`, and `textarea` stopped the runaway upward scroll.
- [ ] **Verify `v2.0.444`–`v2.0.460` flows on phone:** Streaming scroll-up detach + re-engage at bottom, 4-row composable Recipe Card + Role Picker `<dialog>`s, 1-tap `performance.sampling` `<details>` receipt, and server-first preset export/import download.
- [ ] **Touch keyboard & Safari 27 ergonomics (`IOS_REAL_DEVICE=1`):** Confirm Return inserts a newline on touch keyboard, message-action tap targets feel right, the cold-model Load strip fits at phone text size, composer `autoGrow` + draft swap behave cleanly with the software keyboard open, scrim & Safari 27 scroller ownership hold cleanly, and evaluate Phase 4 Steps 6–7 token/spacing polish.

## Wave 2 — Chat Streaming Battery & Paint-Cost Instrumentation

*(Redundant warm-turn `refreshLoadedIds()` and whole-thread `mixedModels` signature churn already shipped in `v2.0.439`.)*

- [ ] **Port `paint_cost.mjs`** (`git show 310c7ac4:tests/e2e/paint_cost.mjs`) onto `tests/e2e/lib/cdp.mjs` to measure Chrome layout/script counters across one streamed reply before optimizing.
- [ ] **Evaluate remaining battery cuts (only if phone baseline + paint-cost justify them):** thinking trace rendered as one growing text node, and avoiding per-paint sanitize/re-parse of the streaming tail.

## Wave 3 — Remaining E2E & Live Browser Coverage Gaps

*(Tail-follow across a mid-stream viewport shrink already landed in `tests/e2e/run.mjs` at `v2.0.461`. Port each remaining check when touching its area, or in a focused pass:)*

- [ ] **Message-list keyed reconciliation (`frontend/applets/chat/thread.js`):** Assert rows reconcile in place rather than rebuilding DOM on updates, and an open inline editor survives background/list updates (reference: `git show 310c7ac4:tests/e2e/render.mjs`).
- [ ] **Audio attachment funnel (`frontend/applets/chat/attachments.js`):** Cover `addFiles` / `ATTACH_KINDS` audio staging, count cap, chips, and `buildContentBlocks` (currently only the image half of the shared funnel is tested).
- [ ] **Chat Load / Reload panel (`frontend/js/load-panel.js`):** Cover resident `chat__load-btn` reload path, `warm_error` note, and `context_running` status line.
- [ ] **Sidebar rename & mixed-model attribution (`frontend/applets/chat/{index,thread}.js`):** Cover the `refreshAfterResume` guard while a rename input is open, plus `message-model-note` / `mixedModels` attribution.
- [ ] **`#/embeddings` live browser verification:** Run Compare and Embedding Lab across audio/video and larger multimodal corpora on MLX and GGUF embedding models.

---

## Explicitly Parked / Left on Purpose (Do Not Schedule Unless Triggered)

- **`#/models` full-row rebuild on action:** Rebuilding every row and the open config editor on an action breaks nothing and sees low phone traffic; leave alone unless actively refactoring `#/models`.
- **Minor `#/models` config-editor nits:** Armed reload label naming last `warm_ms`, field-level `422` mapping onto offending inputs, `extra_args` flag-collision warning against managed `arg`s, and phone-width group collapse.
- **Unsaved drafts across hash navigation / iOS Safari reload:** Chat template and preset-edit drafts survive desktop reload via `beforeunload`, not in-app hash navigation or iOS Safari reload (documented rough edges in [docs/frontend_v3_user_guide.md](../../frontend_v3_user_guide.md)).

## Exit Rule

Once Wave 1 is closed and any remaining Wave 2/3 items are either shipped or consciously deferred to [../BACKLOG.md](../BACKLOG.md), remove this file (`git rm docs/project/active/frontend-polish.md`) and its row from [../CURRENT.md](../CURRENT.md) in the closing commit.
