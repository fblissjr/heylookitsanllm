"""Enforce markdown link integrity and the docs/project/active/ boundary.

Why this exists:
- Deleted ad-hoc `plan_*.md` files previously left broken links in permanent docs
  (`sharp_edges.md`, `BACKLOG.md`, `docs/testing/`).
- Active multi-day mini-projects live one-per-file in `docs/project/active/<slug>.md`
  and are deleted (`git rm`) when complete. Forbidding permanent docs outside
  `docs/project/` from linking to individual active plans guarantees deletion can
  never break a permanent doc, wiki page, or rule file.
- Requiring every `docs/project/active/<slug>.md` to appear in `CURRENT.md`
  prevents forgotten workstreams from drifting silently out of sight.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROJECT_DIR = (ROOT / "docs" / "project").resolve()
ACTIVE_DIR = (PROJECT_DIR / "active").resolve()
ACTIVE_README = (ACTIVE_DIR / "README.md").resolve()
CURRENT_MD = (PROJECT_DIR / "CURRENT.md").resolve()

_FENCED_RE = re.compile(r"(```.*?```|~~~.*?~~~)", re.S)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
_EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "file://", "javascript:")


def _tracked_markdown_files() -> list[Path]:
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    proc = subprocess.run(
        ["git", "ls-files", "*.md"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    paths = {
        (ROOT / line).resolve()
        for line in proc.stdout.splitlines()
        if line.strip() and line.strip() != "CHANGELOG.md"
    }
    if ACTIVE_DIR.is_dir():
        for p in ACTIVE_DIR.glob("*.md"):
            paths.add(p.resolve())
    return sorted(p for p in paths if p.is_file())


def _iter_relative_links(md_path: Path):
    text = md_path.read_text(encoding="utf-8", errors="replace")
    cleaned = _FENCED_RE.sub("", text)
    cleaned = _INLINE_CODE_RE.sub("", cleaned)
    for match in _LINK_RE.finditer(cleaned):
        raw = match.group(1).strip()
        if not raw or raw.startswith("#") or raw.startswith(_EXTERNAL_PREFIXES):
            continue
        target = raw.split("#", 1)[0].split()[0].strip("<>")
        if not target or target.startswith("/"):
            continue
        yield raw, (md_path.parent / target).resolve()


@pytest.mark.unit
def test_no_broken_relative_markdown_links():
    broken: list[tuple[str, str]] = []
    for md_path in _tracked_markdown_files():
        rel = str(md_path.relative_to(ROOT))
        for raw, resolved in _iter_relative_links(md_path):
            if not resolved.exists():
                broken.append((rel, raw))
    assert not broken, f"Broken relative markdown links found: {broken}"


@pytest.mark.unit
def test_permanent_docs_never_link_to_active_plans():
    violations: list[tuple[str, str]] = []
    for md_path in _tracked_markdown_files():
        if md_path.is_relative_to(PROJECT_DIR):
            continue
        rel = str(md_path.relative_to(ROOT))
        for raw, resolved in _iter_relative_links(md_path):
            if resolved.is_relative_to(ACTIVE_DIR) and resolved not in (ACTIVE_DIR, ACTIVE_README):
                violations.append((rel, raw))
    assert not violations, (
        "Docs outside docs/project/ must not link to individual docs/project/active/<slug>.md "
        f"files (link to docs/project/active/README.md instead): {violations}"
    )


@pytest.mark.unit
def test_active_plans_are_indexed_in_current():
    if not ACTIVE_DIR.is_dir():
        return
    current_text = CURRENT_MD.read_text(encoding="utf-8")
    missing = [
        p.name
        for p in sorted(ACTIVE_DIR.glob("*.md"))
        if p.name != "README.md" and f"active/{p.name}" not in current_text
    ]
    assert not missing, (
        f"Active mini-project doc(s) not listed in docs/project/CURRENT.md: {missing}"
    )
