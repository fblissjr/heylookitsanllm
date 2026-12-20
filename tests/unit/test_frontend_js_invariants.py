"""Static JavaScript and applet structure invariants for `frontend/`.

Browser-free companion to `tests/unit/test_frontend_css_invariants.py`:
1. Raw `visibilitychange` / `pagehide` / `pageshow` listeners live only in
   `frontend/core/applet.js` and `frontend/core/server.js`.
2. Hardcoded breakpoint `matchMedia('(max-width|min-width: ...)')` calls are
   forbidden inside `frontend/applets/` (temporary Wave 1 allowlist below).
3. Every `frontend/applets/<id>/` directory ships matching `manifest.json`,
   `index.js`, and `<id>.css` with `@scope (.applet[data-applet="<id>"])`.
4. Global `document` / `window` `addEventListener(...)` calls inside
   `frontend/applets/` pass `signal` (temporary Wave 1 allowlist below).
5. Applet modules do not re-declare local sampler key arrays/Sets (temporary
   Wave 2 allowlist below; derive from `PARAM_META` / `js/settings.js`).
6. Developer reference `frontend/PRIMITIVES.md` exists and is not exposed by
   `src/heylook_llm/frontend_static.py`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "frontend"
APPLETS_DIR = FRONTEND / "applets"

LIFECYCLE_LISTENER_ALLOWLIST = frozenset({
    "frontend/core/applet.js",
    "frontend/core/server.js",
})

# Temporary allowlists drained in frontend-unification.md Waves 1 and 2A.
BREAKPOINT_MATCHMEDIA_ALLOWLIST = frozenset({
    "frontend/applets/loom/index.js",  # Wave 1 -> ctx.shell.isCompact()
})
GLOBAL_LISTENER_NO_SIGNAL_ALLOWLIST = frozenset({
    "frontend/applets/chat/attachments.js",  # Wave 1 -> ctx.listen
    "frontend/applets/loom/canvas.js",  # Wave 1 -> ctx.listen
    "frontend/applets/loom/index.js",  # Wave 1 -> ctx.onKey / ctx.listen
    "frontend/applets/presets/index.js",  # Wave 1 -> ctx.listen
})
SAMPLER_KEY_LIST_ALLOWLIST = frozenset({
    "frontend/applets/loom/substrates.js",  # Wave 2A -> PARAM_META / settings.js
})

CANONICAL_SAMPLER_KEYS = frozenset({
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "max_tokens",
    "repetition_penalty",
    "repetition_context_size",
    "presence_penalty",
    "frequency_penalty",
    "seed",
})

_LIFECYCLE_RE = re.compile(
    r"\baddEventListener\(\s*['\"](?:visibilitychange|pagehide|pageshow)['\"]"
)
_BREAKPOINT_MQ_RE = re.compile(
    r"\bmatchMedia\(\s*['\"`][^'\"`]*(?:max-width|min-width)\s*:"
)
_GLOBAL_ADD_LISTENER_RE = re.compile(
    r"\b(?:document|window)\.addEventListener\("
)
_STRING_LITERAL_RE = re.compile(r"['\"]([a-z_]+)['\"]")
_SAMPLER_LIST_RE = re.compile(
    r"(?:new\s+Set\(\s*\[|\[)([^\[\]]{20,500})\]",
    re.S,
)


def _js_files(*roots: Path) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.js")):
            if "vendor" in path.parts:
                continue
            files.append(path)
    return files


def _strip_comments(source: str) -> str:
    # Remove /* ... */ and // ... comments without disturbing URLs inside strings.
    source = re.sub(r"/\*[\s\S]*?\*/", "", source)
    return re.sub(r"(?<!:)//[^\n]*", "", source)


def _extract_call_args(source: str, open_paren_idx: int) -> str:
    depth = 0
    for idx in range(open_paren_idx, len(source)):
        ch = source[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return source[open_paren_idx + 1 : idx]
    return source[open_paren_idx + 1 :]


def test_no_raw_visibility_or_pagehide_listeners_outside_core():
    violations: list[str] = []
    for path in _js_files(FRONTEND / "core", FRONTEND / "js", APPLETS_DIR):
        rel = path.relative_to(ROOT).as_posix()
        if rel in LIFECYCLE_LISTENER_ALLOWLIST:
            continue
        text = _strip_comments(path.read_text(encoding="utf-8"))
        for match in _LIFECYCLE_RE.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            violations.append(f"{rel}:{line}: {match.group(0)}")
    assert not violations, (
        "Use createApplet's ctx.onHide / ctx.onResume instead of raw "
        "visibilitychange/pagehide/pageshow listeners:\n" + "\n".join(violations)
    )


def test_no_hardcoded_breakpoint_match_media_in_applets():
    violations: list[str] = []
    for path in _js_files(APPLETS_DIR):
        rel = path.relative_to(ROOT).as_posix()
        if rel in BREAKPOINT_MATCHMEDIA_ALLOWLIST:
            continue
        text = _strip_comments(path.read_text(encoding="utf-8"))
        for match in _BREAKPOINT_MQ_RE.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            violations.append(f"{rel}:{line}: {match.group(0)}")
    assert not violations, (
        "Hardcoded width breakpoint matchMedia() found inside frontend/applets/ "
        "(use shell compact layout state / ctx.shell.isCompact()):\n"
        + "\n".join(violations)
    )


def test_every_applet_folder_has_manifest_entry_and_scoped_css():
    applet_dirs = [
        p for p in sorted(APPLETS_DIR.iterdir())
        if p.is_dir() and not p.name.startswith((".", "_"))
    ]
    assert applet_dirs, "Expected at least one applet directory under frontend/applets/"
    errors: list[str] = []
    for app_dir in applet_dirs:
        aid = app_dir.name
        manifest_path = app_dir / "manifest.json"
        if not manifest_path.is_file():
            errors.append(f"{aid}: missing manifest.json")
        else:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if data.get("id") != aid:
                errors.append(f"{aid}: manifest.json id={data.get('id')!r} != {aid!r}")
        if not (app_dir / "index.js").is_file():
            errors.append(f"{aid}: missing index.js")
        css_path = app_dir / f"{aid}.css"
        if not css_path.is_file():
            errors.append(f"{aid}: missing {aid}.css")
        else:
            css = css_path.read_text(encoding="utf-8")
            scope_re = re.compile(
                rf'@scope\s*\(\s*\.applet\[data-applet="{re.escape(aid)}"\]\s*\)'
            )
            if not scope_re.search(css):
                errors.append(
                    f'{aid}: {aid}.css missing @scope (.applet[data-applet="{aid}"])'
                )
    assert not errors, "Applet folder invariant violations:\n" + "\n".join(errors)


def test_global_listeners_in_applets_pass_signal():
    violations: list[str] = []
    for path in _js_files(APPLETS_DIR):
        rel = path.relative_to(ROOT).as_posix()
        if rel in GLOBAL_LISTENER_NO_SIGNAL_ALLOWLIST:
            continue
        text = _strip_comments(path.read_text(encoding="utf-8"))
        for match in _GLOBAL_ADD_LISTENER_RE.finditer(text):
            args = _extract_call_args(text, match.end() - 1)
            if "signal" not in args:
                line = text.count("\n", 0, match.start()) + 1
                violations.append(f"{rel}:{line}: {match.group(0)}...)")
    assert not violations, (
        "Global document/window addEventListener() inside frontend/applets/ must "
        "pass `{ signal: ctx.signal }` (or use ctx.onKey / ctx.listen):\n"
        + "\n".join(violations)
    )


def test_no_hardcoded_sampler_key_lists_in_applets():
    violations: list[str] = []
    for path in _js_files(APPLETS_DIR):
        rel = path.relative_to(ROOT).as_posix()
        if rel in SAMPLER_KEY_LIST_ALLOWLIST:
            continue
        text = _strip_comments(path.read_text(encoding="utf-8"))
        for match in _SAMPLER_LIST_RE.finditer(text):
            found = set(_STRING_LITERAL_RE.findall(match.group(1))) & CANONICAL_SAMPLER_KEYS
            if len(found) >= 3:
                line = text.count("\n", 0, match.start()) + 1
                violations.append(f"{rel}:{line}: {sorted(found)}")
    assert not violations, (
        "Hardcoded sampler key list found inside frontend/applets/ "
        "(derive from PARAM_META / frontend/js/settings.js):\n"
        + "\n".join(violations)
    )


def test_frontend_primitives_doc_not_mounted_at_web_root():
    primitives = FRONTEND / "PRIMITIVES.md"
    assert primitives.is_file(), "frontend/PRIMITIVES.md must exist"
    static_py = (ROOT / "src" / "heylook_llm" / "frontend_static.py").read_text(
        encoding="utf-8"
    )
    assert "PRIMITIVES.md" not in static_py, (
        "frontend/PRIMITIVES.md is developer documentation and must not be mounted "
        "in src/heylook_llm/frontend_static.py"
    )
