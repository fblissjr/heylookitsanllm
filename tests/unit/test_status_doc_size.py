"""The two status files every session reads first stay small.

AGENTS.md tells each session to read docs/project/CURRENT.md and TODO.md
before starting. By 2026-12-11 they had grown to hundreds of KB of history,
all of it paid for in context at every session start, and were cut down by
hand (v2.0.395, v2.0.396). A cap makes the next drift a failing suite rather
than a cleanup someone has to notice.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

CAPS = {
    "docs/project/CURRENT.md": 25_000,
    "docs/project/TODO.md": 50_000,
}

WHERE_HISTORY_GOES = (
    "Move finished history out instead of raising the cap: old TODO sections to "
    "docs/project/BACKLOG.md (searched before work in an area, not read at start), "
    "an old CURRENT.md handoff to internal/archive/ (copy before cutting) with a "
    "pointer to the git revision that still has it."
)


@pytest.mark.unit
@pytest.mark.parametrize("rel,cap", sorted(CAPS.items()))
def test_session_start_status_doc_stays_under_cap(rel, cap):
    size = (ROOT / rel).stat().st_size
    assert size <= cap, f"{rel} is {size} bytes, over its {cap}-byte cap. {WHERE_HISTORY_GOES}"
