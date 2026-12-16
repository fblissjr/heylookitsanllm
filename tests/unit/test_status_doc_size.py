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
    "docs/project/CURRENT.md": 8_000,
    "docs/project/TODO.md": 8_000,
}

RULE_MAX_BYTES = 10_000
RULES_TOTAL_MAX_BYTES = 50_000
RULES_DIR = ROOT / ".claude" / "rules"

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


@pytest.mark.unit
@pytest.mark.parametrize("rule", sorted(RULES_DIR.glob("*.md")), ids=lambda p: p.name)
def test_rule_file_stays_under_cap(rule):
    size = rule.stat().st_size
    assert size <= RULE_MAX_BYTES, (
        f".claude/rules/{rule.name} is {size} bytes, over its {RULE_MAX_BYTES}-byte cap. "
        "Keep rules terse and link rationales to docs/architecture/sharp_edges.md."
    )


@pytest.mark.unit
def test_rules_total_stays_under_cap():
    total = sum(p.stat().st_size for p in RULES_DIR.glob("*.md"))
    assert total <= RULES_TOTAL_MAX_BYTES, (
        f".claude/rules/*.md total is {total} bytes, over the {RULES_TOTAL_MAX_BYTES}-byte aggregate cap. "
        "Move incident stories to docs/architecture/sharp_edges.md instead of growing rule files."
    )
