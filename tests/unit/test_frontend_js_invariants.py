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

# All temporary Wave 1 / Wave 2A allowlists are drained.
BREAKPOINT_MATCHMEDIA_ALLOWLIST = frozenset()
GLOBAL_LISTENER_NO_SIGNAL_ALLOWLIST = frozenset()
SAMPLER_KEY_LIST_ALLOWLIST = frozenset()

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
    # Single left-to-right pass so `/*` inside a `//` line comment never eats code.
    return re.sub(
        r"""/\*[\s\S]*?\*/|(?<!:)//[^\n]*""",
        lambda m: "\n" * m.group(0).count("\n"),
        source,
    )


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


_IMPORT_FROM_RE = re.compile(
    r"""\bimport\s+([\s\S]*?)\s+from\s+['"]([^'"]+)['"]""",
)
_EXPORT_DECL_RE = re.compile(
    r"""\bexport\s+(?:async\s+)?(?:function|const|let|var|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)"""
)
_EXPORT_BLOCK_RE = re.compile(
    r"""\bexport\s*\{([^}]+)\}(?:\s*from\s*['"]([^'"]+)['"])?"""
)
_JS_KEYWORDS_AND_BUILTINS = frozenset({
    "if", "else", "for", "while", "do", "switch", "case", "default", "break",
    "continue", "return", "throw", "try", "catch", "finally", "new", "delete",
    "typeof", "void", "in", "of", "instanceof", "await", "async", "yield",
    "function", "class", "extends", "super", "this", "true", "false", "null",
    "undefined", "let", "const", "var", "import", "export", "from", "as",
    "static", "get", "set", "Object", "Array", "Map", "Set", "WeakMap",
    "WeakSet", "String", "Number", "Boolean", "Symbol", "BigInt", "Math",
    "Date", "RegExp", "Error", "TypeError", "RangeError", "SyntaxError",
    "DOMException", "JSON", "Promise", "Reflect", "Proxy", "Intl",
    "Uint8Array", "Int16Array", "Float32Array", "ArrayBuffer", "DataView",
    "Blob", "File", "FileReader", "FormData", "URL", "URLSearchParams",
    "Headers", "Request", "Response", "AbortController", "AbortSignal",
    "Event", "CustomEvent", "EventTarget", "TextDecoder", "TextEncoder",
    "ReadableStream", "AudioContext", "AudioWorkletNode", "MediaRecorder",
    "ClipboardItem", "DataTransfer", "IntersectionObserver", "ResizeObserver",
    "MutationObserver", "HTMLElement", "HTMLInputElement", "HTMLTextAreaElement",
    "HTMLSelectElement", "HTMLButtonElement", "HTMLDialogElement", "Element",
    "Node", "NodeFilter", "DocumentFragment", "Range", "Selection", "DOMParser",
    "CSS", "window", "document", "navigator", "location", "history", "console",
    "performance", "crypto", "fetch", "setTimeout", "clearTimeout",
    "setInterval", "clearInterval", "requestAnimationFrame",
    "cancelAnimationFrame", "queueMicrotask", "structuredClone", "atob", "btoa",
    "encodeURIComponent", "decodeURIComponent", "encodeURI", "decodeURI",
    "parseInt", "parseFloat", "isFinite", "isNaN", "getComputedStyle",
    "getSelection", "matchMedia", "alert", "confirm", "prompt",
    "globalThis", "self", "status", "open", "close", "focus", "blur", "print",
})


def _strip_comments_and_strings_keep_tpl_exprs(source: str) -> str:
    """Strip JS comments and string/template text while preserving `${...}` code."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                i += 1
            out.append(" ")
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i < n and not (source[i] == "*" and i + 1 < n and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            out.append(" ")
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            out.append(' "" ')
            while i < n and source[i] != quote:
                if source[i] == "\\":
                    i += 2
                else:
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
            i += 1
            continue
        if ch == "`":
            i += 1
            out.append(' "" ')
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == "`":
                    i += 1
                    break
                if source[i] == "$" and i + 1 < n and source[i + 1] == "{":
                    i += 2
                    out.append(" ( ")
                    brace = 1
                    while i < n and brace > 0:
                        if source[i] in ("'", '"'):
                            q = source[i]
                            i += 1
                            out.append(' "" ')
                            while i < n and source[i] != q:
                                if source[i] == "\\":
                                    i += 2
                                else:
                                    if source[i] == "\n":
                                        out.append("\n")
                                    i += 1
                            i += 1
                            continue
                        if source[i] == "{":
                            brace += 1
                        elif source[i] == "}":
                            brace -= 1
                            if brace == 0:
                                i += 1
                                break
                        out.append(source[i])
                        i += 1
                    out.append(" ) ")
                    continue
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _balanced_parens(source: str, open_idx: int) -> str:
    """Return text inside balanced parentheses starting at `open_idx`."""
    depth = 0
    for idx in range(open_idx, len(source)):
        ch = source[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return source[open_idx + 1 : idx]
    return source[open_idx + 1 :]


def _exports_of(path: Path, cache: dict[Path, set[str]]) -> set[str]:
    if path in cache:
        return cache[path]
    # Guard against circular re-exports.
    cache[path] = set()
    raw = path.read_text(encoding="utf-8")
    nc = _strip_comments(raw)
    exports: set[str] = set()
    for m in _EXPORT_DECL_RE.finditer(nc):
        exports.add(m.group(1))
    if re.search(r"\bexport\s+default\b", nc):
        exports.add("default")
    for m in _EXPORT_BLOCK_RE.finditer(nc):
        block, src = m.group(1), m.group(2)
        for part in block.split(","):
            clean = part.strip()
            if not clean:
                continue
            as_match = re.match(r"([A-Za-z_$][A-Za-z0-9_$]*)\s+as\s+([A-Za-z_$][A-Za-z0-9_$]*)", clean)
            exports.add(as_match.group(2) if as_match else clean)
        if src and src.startswith("."):
            target = (path.parent / src.split("?", 1)[0]).resolve()
            if target.is_file() and block.strip() == "*":
                exports.update(_exports_of(target, cache))
    for m in re.finditer(r"""\bexport\s*\*\s*from\s*['"](\.[^'"]+)['"]""", nc):
        target = (path.parent / m.group(1).split("?", 1)[0]).resolve()
        if target.is_file():
            exports.update(_exports_of(target, cache))
    cache[path] = exports
    return exports


def _local_declarations(raw: str, stripped: str) -> set[str]:
    decls: set[str] = set(_JS_KEYWORDS_AND_BUILTINS)
    nc = _strip_comments(raw)
    for m in _IMPORT_FROM_RE.finditer(nc):
        clause = m.group(1).strip()
        named = re.search(r"\{([\s\S]*?)\}", clause)
        if named:
            for part in named.group(1).split(","):
                clean = part.strip()
                if not clean:
                    continue
                parts = re.split(r"\s+as\s+", clean)
                decls.add(parts[-1].strip())
        ns = re.search(r"\*\s+as\s+([A-Za-z_$][A-Za-z0-9_$]*)", clause)
        if ns:
            decls.add(ns.group(1))
        default_m = re.match(r"^([A-Za-z_$][A-Za-z0-9_$]*)", clause)
        if default_m:
            decls.add(default_m.group(1))
    for src in (nc, stripped):
        for m in re.finditer(r"\b(?:function|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)", src):
            decls.add(m.group(1))
        for m in re.finditer(r"\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=", src):
            decls.add(m.group(1))
        for m in re.finditer(r"\b(?:const|let|var)\s*(?:\{([\s\S]*?)\}|\[([\s\S]*?)\])\s*=", src):
            inner = m.group(1) or m.group(2) or ""
            for ident in re.findall(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\b", inner):
                decls.add(ident)
        for m in re.finditer(r"\bfunction(?:\s+[A-Za-z_$][A-Za-z0-9_$]*)?\s*\(", src):
            params = _balanced_parens(src, m.end() - 1)
            for ident in re.findall(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\b", params):
                decls.add(ident)
        for m in re.finditer(r"\bcatch\s*\(([^)]*)\)", src):
            for ident in re.findall(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\b", m.group(1)):
                decls.add(ident)
        for m in re.finditer(r"(?:\(([^()]*)\)|([A-Za-z_$][A-Za-z0-9_$]*))\s*=>", src):
            params = m.group(1) or m.group(2) or ""
            for ident in re.findall(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\b", params):
                decls.add(ident)
        for m in re.finditer(r"^\s*(?:async\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s*\([^)]*\)\s*\{", src, re.M):
            decls.add(m.group(1))
    return decls


def test_relative_es_imports_resolve_to_declared_exports():
    export_cache: dict[Path, set[str]] = {}
    errors: list[str] = []
    for path in _js_files(FRONTEND / "core", FRONTEND / "js", APPLETS_DIR):
        rel = path.relative_to(ROOT).as_posix()
        raw = path.read_text(encoding="utf-8")
        raw_nc = _strip_comments(raw)
        for m in _IMPORT_FROM_RE.finditer(raw_nc):
            clause, spec = m.group(1).strip(), m.group(2)
            if not spec.startswith("."):
                continue
            target = (path.parent / spec.split("?", 1)[0]).resolve()
            if not target.is_file():
                errors.append(f"{rel}: missing import target {spec!r}")
                continue
            exports = _exports_of(target, export_cache)
            named = re.search(r"\{([\s\S]*?)\}", clause)
            if named:
                for part in named.group(1).split(","):
                    clean = part.strip()
                    if not clean:
                        continue
                    orig = re.split(r"\s+as\s+", clean)[0].strip()
                    if orig not in exports:
                        t_rel = target.relative_to(ROOT).as_posix()
                        errors.append(f"{rel}: '{orig}' not exported by {t_rel}")
    assert not errors, "Broken relative ES module imports:\n" + "\n".join(errors)


def test_no_undeclared_cross_file_calls_in_frontend():
    shared_helpers = (
        FRONTEND / "js" / "utils.js",
        FRONTEND / "js" / "settings.js",
        FRONTEND / "js" / "api.js",
        FRONTEND / "core" / "ui" / "dialog.js",
        FRONTEND / "core" / "ui" / "model-picker.js",
        FRONTEND / "core" / "ui" / "knob-help.js",
    )
    export_cache: dict[Path, set[str]] = {}
    shared_exports: set[str] = set()
    shared_consts: set[str] = set()
    for sf in shared_helpers:
        for name in _exports_of(sf, export_cache):
            if name == "default" or len(name) < 4:
                continue
            shared_exports.add(name)
            if re.fullmatch(r"[A-Z][A-Z0-9_]{3,}", name):
                shared_consts.add(name)

    violations: list[str] = []
    files = _js_files(FRONTEND / "core", FRONTEND / "js", APPLETS_DIR)

    # Map each applet directory's top-level function/const symbols so missing
    # cross-file calls from monolith splits fail even when not exported.
    dir_defs: dict[Path, set[str]] = {}
    for path in files:
        parent = path.parent
        bucket = dir_defs.setdefault(parent, set())
        raw = path.read_text(encoding="utf-8")
        for m in re.finditer(r"^(?:export\s+)?(?:async\s+)?(?:function|const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)", raw, re.M):
            if len(m.group(1)) >= 4:
                bucket.add(m.group(1))

    # Avoid flagging HTML/CSS tokens inside stripped template/regex fragments.
    ignored_shared = frozenset({"status", "request", "open", "close"})

    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        raw = path.read_text(encoding="utf-8")
        stripped = _strip_comments_and_strings_keep_tpl_exprs(raw)
        decls = _local_declarations(raw, stripped)
        sibling_symbols = dir_defs.get(path.parent, set()) | shared_exports

        for line_no, line in enumerate(stripped.splitlines(), start=1):
            if re.match(r"^\s*(?:async\s+)?[A-Za-z_$][A-Za-z0-9_$]*\s*\([^)]*\)\s*\{", line):
                continue
            for m in re.finditer(r"(?<![.\w$])([A-Za-z_$][A-Za-z0-9_$]*)\s*\(", line):
                name = m.group(1)
                if name in ignored_shared or name in decls:
                    continue
                if name in sibling_symbols:
                    violations.append(f"{rel}:{line_no}: undeclared call '{name}()'")
            for m in re.finditer(r"(?<![.\w$])([A-Z][A-Z0-9_]{3,})(?!\s*:)", line):
                name = m.group(1)
                if name in decls:
                    continue
                if name in shared_consts:
                    violations.append(f"{rel}:{line_no}: undeclared constant '{name}'")
    assert not violations, (
        "Undeclared cross-file references detected in frontend/:\n" + "\n".join(violations)
    )


def test_applet_facade_calls_match_defined_keys():
    facades = (
        ("presetsApi", APPLETS_DIR / "presets" / "index.js", ("editor.js", "io-dialogs.js", "assist-dialog.js")),
        ("loomApi", APPLETS_DIR / "loom" / "index.js", ("tree-pane.js", "weaves-io.js", "controls.js")),
        ("chat", APPLETS_DIR / "chat" / "index.js", ("model-bar.js", "thread.js", "stream.js", "attachments.js", "voice.js")),
    )
    errors: list[str] = []
    for name, def_path, sibling_names in facades:
        def_src = def_path.read_text(encoding="utf-8")
        m = re.search(rf"ctx\.{re.escape(name)}\s*=\s*\{{([\s\S]*?)\n\s*\}};", def_src)
        assert m, f"Could not locate ctx.{name} definition in {def_path.relative_to(ROOT)}"
        defined = set(re.findall(r"^\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::|,|\()", m.group(1), re.M))
        for sib_name in sibling_names:
            sib_path = def_path.parent / sib_name
            if not sib_path.is_file():
                continue
            sib_src = _strip_comments_and_strings_keep_tpl_exprs(sib_path.read_text(encoding="utf-8"))
            for key in sorted(set(re.findall(rf"\bctx\.{re.escape(name)}\.([A-Za-z_$][A-Za-z0-9_$]*)", sib_src))):
                if key not in defined:
                    errors.append(
                        f"{sib_path.relative_to(ROOT).as_posix()}: ctx.{name}.{key} is not defined in {def_path.name}"
                    )
    assert not errors, "Missing applet facade keys:\n" + "\n".join(errors)
