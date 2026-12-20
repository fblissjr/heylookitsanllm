"""Size caps for always-loaded routing/status docs, rules, and sharp-edge sheets.

Prevents AGENTS.md, session-start status files, docs/rules/*.md, and
docs/architecture/sharp_edges/*.md from silently drifting back into monoliths.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

CAPS = {
    "AGENTS.md": 3_000,
    "docs/project/CURRENT.md": 8_000,
    "docs/project/TODO.md": 8_000,
}

RULE_MAX_BYTES = 7_500
RULES_TOTAL_MAX_BYTES = 35_000
RULES_DIR = ROOT / "docs" / "rules"

SHARP_EDGE_MAX_BYTES = 42_000
SHARP_EDGES_DIR = ROOT / "docs" / "architecture" / "sharp_edges"

WIKI_MAX_BYTES = 40_000
WIKI_DIR = ROOT / "docs" / "wiki"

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
def test_rules_dir_populated():
    assert list(RULES_DIR.glob("*.md")), "no docs/rules/*.md found"


@pytest.mark.unit
@pytest.mark.parametrize("rule", sorted(RULES_DIR.glob("*.md")), ids=lambda p: p.name)
def test_rule_file_stays_under_cap(rule):
    size = rule.stat().st_size
    assert size <= RULE_MAX_BYTES, (
        f"docs/rules/{rule.name} is {size} bytes, over its {RULE_MAX_BYTES}-byte cap. "
        "Keep rules terse and link rationales to docs/architecture/sharp_edges/."
    )


@pytest.mark.unit
def test_rules_total_stays_under_cap():
    total = sum(p.stat().st_size for p in RULES_DIR.glob("*.md"))
    assert total <= RULES_TOTAL_MAX_BYTES, (
        f"docs/rules/*.md total is {total} bytes, over the {RULES_TOTAL_MAX_BYTES}-byte aggregate cap. "
        "Move incident stories to docs/architecture/sharp_edges/ instead of growing rule files."
    )


@pytest.mark.unit
def test_sharp_edges_dir_populated():
    assert list(SHARP_EDGES_DIR.glob("*.md")), "no docs/architecture/sharp_edges/*.md found"


@pytest.mark.unit
@pytest.mark.parametrize("sheet", sorted(SHARP_EDGES_DIR.glob("*.md")), ids=lambda p: p.name)
def test_sharp_edge_file_stays_under_cap(sheet):
    size = sheet.stat().st_size
    assert size <= SHARP_EDGE_MAX_BYTES, (
        f"docs/architecture/sharp_edges/{sheet.name} is {size} bytes, over its {SHARP_EDGE_MAX_BYTES}-byte cap. "
        "Split by subsystem instead of regrowing a monolith."
    )


@pytest.mark.unit
def test_wiki_dir_populated():
    assert list(WIKI_DIR.rglob("*.md")), "no docs/wiki/**/*.md found"


@pytest.mark.unit
@pytest.mark.parametrize(
    "page",
    sorted(WIKI_DIR.rglob("*.md")),
    ids=lambda p: str(p.relative_to(WIKI_DIR)),
)
def test_wiki_page_stays_under_cap(page):
    size = page.stat().st_size
    assert size <= WIKI_MAX_BYTES, (
        f"docs/wiki/{page.relative_to(WIKI_DIR)} is {size} bytes, over its {WIKI_MAX_BYTES}-byte cap. "
        "Split into a docs/wiki/<area>/ subdirectory instead of growing a monolith."
    )
