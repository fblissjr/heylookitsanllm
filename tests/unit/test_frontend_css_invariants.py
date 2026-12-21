"""Static CSS invariants protecting iOS/mobile touch and scroll ergonomics.

Enforces three rules across every core and applet stylesheet (excluding
`frontend/js/vendor/`):
1. One vertical scroller per pane/dialog: only allowlisted pane roots,
   top-layer dialogs/popovers, and textareas declare `overflow-y: auto|scroll`
   or 2-axis `overflow: auto|scroll`, and every non-textarea vertical scroller
   explicitly disables browser scroll anchoring (`overflow-anchor: none`).
2. Visual/reveal `:hover` rules sit inside `@media (hover: hover)` so touch
   taps on iOS Safari do not leave sticky hover highlights.
3. Touch-target height rules (`min-height` / `min-block-size: var(--ctrl-h-touch)`)
   do not gate solely on `@media (hover: none)` without `pointer: coarse`.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSS_DIRS = (ROOT / "frontend" / "css", ROOT / "frontend" / "applets")

# Explicit allowlist of legitimate vertical scrollers (pane roots, top-layer
# dialogs/drawers/popovers, and textareas). Matched against the stripped rule
# selector (with whitespace normalized).
ALLOWED_VERTICAL_SCROLLERS = frozenset({
    ".anatomy-scroll",
    ".page-scroll",  # app.css: Models, Presets, Perf, Audio, Embeddings pane root
    ".inspector-aside",
    ".capture-dialog",
    ".raw-json-pre",
    ".chat__convs-list",
    ".chat__messages",
    ".chat__engine-panel",
    ".prompt-preview__text",
    ".loom-saved-list",
    ".loom-tree-view",
    ".loom-compare-view",
    ".loom-doc",
    ".cfg-tmpl__body",  # <textarea> (overflow-anchor: none set globally in app.css)
    ".cfg-tmpl-sheet__input",  # <textarea>
    ".preset-import__body",
    ".preset-picker-dialog__list",
    ".sysprompt-sheet__input",  # <textarea>
    ".hotkeys-dialog",
    ".knob-help-sheet",
    ".switcher-sheet",
    "dialog.drawer",
})

# Allowlisted vertical scrollers that are <textarea> elements (covered by the
# global `#main, textarea { overflow-anchor: none; }` rule in app.css).
TEXTAREA_SCROLLERS = frozenset({
    ".cfg-tmpl__body",
    ".cfg-tmpl-sheet__input",
    ".sysprompt-sheet__input",
})

_OVERFLOW_Y_RE = re.compile(r"\boverflow-y\s*:\s*(auto|scroll)\b", re.I)
_OVERFLOW_SHORTHAND_RE = re.compile(r"\boverflow\s*:\s*(auto|scroll)\b", re.I)
_OVERFLOW_ANCHOR_NONE_RE = re.compile(r"\boverflow-anchor\s*:\s*none\b", re.I)
_TOUCH_HEIGHT_RE = re.compile(r"\bmin-(?:height|block-size)\s*:\s*var\(--ctrl-h-touch\)", re.I)
_HOVER_PSEUDO_RE = re.compile(r":hover\b")


def _strip_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def _css_files() -> list[Path]:
    files: list[Path] = []
    for base in CSS_DIRS:
        files.extend(sorted(base.rglob("*.css")))
    return files


def _iter_rules(css: str):
    """Yield `(at_stack, selector, declarations)` for every declaration block."""
    text = _strip_comments(css)
    stack: list[str] = []
    i = 0
    n = len(text)
    buf = ""
    while i < n:
        ch = text[i]
        if ch == "{":
            header = " ".join(buf.split())
            buf = ""
            if header.startswith("@"):
                stack.append(header)
                i += 1
                continue
            # Scan matching '}' for a normal declaration block (skip nested blocks
            # gracefully if any exist).
            start = i + 1
            depth = 1
            j = start
            while j < n and depth > 0:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                j += 1
            body = text[start : j - 1]
            yield tuple(stack), header, body
            i = j
            continue
        if ch == "}":
            if stack:
                stack.pop()
            buf = ""
            i += 1
            continue
        if ch == ";":
            buf = ""
            i += 1
            continue
        buf += ch
        i += 1


def _has_hover_media(at_stack: tuple[str, ...]) -> bool:
    return any(h.startswith("@media") and "hover: hover" in h for h in at_stack)


def _is_bare_hover_none_media(at_stack: tuple[str, ...]) -> bool:
    for h in at_stack:
        if h.startswith("@media") and "hover: none" in h and "pointer: coarse" not in h:
            return True
    return False


def test_vertical_scrollers_are_allowlisted_and_disable_scroll_anchoring():
    unlisted: list[str] = []
    missing_anchor: list[str] = []
    for path in _css_files():
        rel = path.relative_to(ROOT)
        for _stack, selector, body in _iter_rules(path.read_text(encoding="utf-8")):
            if not (_OVERFLOW_Y_RE.search(body) or _OVERFLOW_SHORTHAND_RE.search(body)):
                continue
            for raw_sel in selector.split(","):
                sel = " ".join(raw_sel.split())
                if sel not in ALLOWED_VERTICAL_SCROLLERS:
                    unlisted.append(f"{rel}: {sel!r}")
                elif sel not in TEXTAREA_SCROLLERS and not _OVERFLOW_ANCHOR_NONE_RE.search(body):
                    missing_anchor.append(f"{rel}: {sel!r}")
    assert not unlisted, (
        "Unexpected vertical scroll container(s) outside the allowlist "
        "(use natural flow, -webkit-line-clamp, or overflow-x: auto):\n"
        + "\n".join(unlisted)
    )
    assert not missing_anchor, (
        "Allowlisted vertical scroller(s) missing `overflow-anchor: none`:\n"
        + "\n".join(missing_anchor)
    )


def test_no_ungated_hover_rules():
    ungated: list[str] = []
    for path in _css_files():
        rel = path.relative_to(ROOT)
        for stack, selector, _body in _iter_rules(path.read_text(encoding="utf-8")):
            if not _HOVER_PSEUDO_RE.search(selector):
                continue
            if not _has_hover_media(stack):
                ungated.append(f"{rel}: {selector!r} (stack={list(stack)})")
    assert not ungated, (
        "Found `:hover` rule(s) outside `@media (hover: hover)` "
        "(causes sticky hover highlights on iOS Safari):\n"
        + "\n".join(ungated)
    )


def test_touch_target_height_rules_match_coarse_or_no_hover():
    bad: list[str] = []
    for path in _css_files():
        rel = path.relative_to(ROOT)
        for stack, selector, body in _iter_rules(path.read_text(encoding="utf-8")):
            if _TOUCH_HEIGHT_RE.search(body) and _is_bare_hover_none_media(stack):
                bad.append(f"{rel}: {selector!r} (stack={list(stack)})")
    assert not bad, (
        "Touch-target height rule(s) gated only on `@media (hover: none)` "
        "(use `@media (pointer: coarse), (hover: none)`):\n"
        + "\n".join(bad)
    )


BODY_MOUNTED_DIALOG_CLASSES = (
    "sysprompt-sheet",
    "cfg-tmpl-sheet",
    "preset-picker-dialog",
    "hotkeys-dialog",
    "knob-help-sheet",
    "switcher-dialog",
    "drawer",
)
_BODY_DIALOG_SELECTOR_RE = re.compile(
    r"(?<![\w-])\.(?:"
    + "|".join(re.escape(cls) for cls in BODY_MOUNTED_DIALOG_CLASSES)
    + r")(?:__[\w-]+|--[\w-]+)?(?![\w-])"
)
_JS_BODY_DIALOG_RE = re.compile(
    r"createEl\(\s*['\"]dialog['\"]\s*,\s*\{[^}]*?class\s*:\s*['\"]([^'\"]+)['\"]",
    re.S,
)


def _discovered_body_dialog_classes() -> set[str]:
    classes = set(BODY_MOUNTED_DIALOG_CLASSES)
    for folder in (ROOT / "frontend" / "js", ROOT / "frontend" / "core"):
        for path in folder.rglob("*.js"):
            if "vendor" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            if "document.body.append(" not in text:
                continue
            for match in _JS_BODY_DIALOG_RE.finditer(text):
                for cls in match.group(1).split():
                    if cls:
                        classes.add(cls)
    return classes


def test_body_mounted_dialogs_not_trapped_in_applet_scope():
    classes = sorted(_discovered_body_dialog_classes())
    sel_re = re.compile(
        r"(?<![\w-])\.(?:"
        + "|".join(re.escape(cls) for cls in classes)
        + r")(?:__[\w-]+|--[\w-]+)?(?![\w-])"
    )
    trapped: list[str] = []
    applets_dir = ROOT / "frontend" / "applets"
    for path in sorted(applets_dir.rglob("*.css")):
        rel = path.relative_to(ROOT)
        for stack, selector, _body in _iter_rules(path.read_text(encoding="utf-8")):
            if not any(part.startswith("@scope") for part in stack):
                continue
            if sel_re.search(selector):
                trapped.append(f"{rel}: {selector!r} (stack={list(stack)})")
    assert not trapped, (
        "Body-mounted `<dialog>` selector(s) trapped inside `@scope (.applet[...])` "
        "(move them to `frontend/css/app.css` or `frontend/css/shell.css`):\n"
        + "\n".join(trapped)
    )


def test_no_malformed_css_comments():
    """Guard against split/nested `/*` or stray `*/` comments that drop rules."""
    problems: list[str] = []
    for path in _css_files():
        rel = path.relative_to(ROOT)
        text = path.read_text(encoding="utf-8")
        i = 0
        line = 1
        in_comment = False
        open_line = 0
        while i < len(text):
            if text[i] == "\n":
                line += 1
                i += 1
            elif not in_comment and text[i : i + 2] == "/*":
                in_comment = True
                open_line = line
                i += 2
            elif in_comment and text[i : i + 2] == "/*":
                problems.append(f"{rel}:{line}: nested `/*` inside comment opened at line {open_line}")
                i += 2
            elif in_comment and text[i : i + 2] == "*/":
                in_comment = False
                i += 2
            elif not in_comment and text[i : i + 2] == "*/":
                problems.append(f"{rel}:{line}: stray `*/` outside comment")
                i += 2
            else:
                i += 1
        if in_comment:
            problems.append(f"{rel}:{open_line}: unclosed `/*` comment")
    assert not problems, "Malformed CSS comments found:\n" + "\n".join(problems)


def test_compact_chat_bubble_rule_does_not_clobber_assistant():
    """`:scope[data-compact] .message-bubble` has specificity (0,3,0) and beats
    `.message--assistant .message-bubble` (0,2,0), shrinking assistant replies on phones."""
    chat_css = (ROOT / "frontend" / "applets" / "chat" / "chat.css").read_text(encoding="utf-8")
    bad: list[str] = []
    for _stack, selector, _body in _iter_rules(chat_css):
        for raw_sel in selector.split(","):
            sel = " ".join(raw_sel.split())
            if "[data-compact]" in sel and ".message-bubble" in sel and ".message--user" not in sel:
                bad.append(sel)
    assert not bad, (
        "Compact `.message-bubble` rule must scope to `.message--user` so assistant bubbles keep 100% width:\n"
        + "\n".join(bad)
    )
