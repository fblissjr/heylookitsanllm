"""Deterministic architectural invariant guards (Wave B4).

Turns prose-only conventions from AGENTS.md and VISION.md into fast, pure-CPU
AST and schema tests that fail loudly when an invariant regresses.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import re
import sys
from pathlib import Path
from unittest import mock

import pytest

from heylook_llm.samplers import REQUEST_SAMPLER_FIELDS, build_sampler_schema

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "heylook_llm"
FRONTEND_ROOT = REPO_ROOT / "frontend"


def _load_script_module(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _uses_metal_kernel(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if (
            isinstance(fn, ast.Attribute)
            and fn.attr == "metal_kernel"
            and isinstance(fn.value, ast.Attribute)
            and fn.value.attr == "fast"
        ):
            return True
    return False


def test_metal_kernel_modules_have_off_switches():
    """Every module defining mx.fast.metal_kernel must carry a HEYLOOK_* toggle.

    verify_linear.py is the sole opt-in exception: its dense GEMV kernel is
    never enabled by default (gated behind exact_speculative_verify=True).
    """
    opt_in_only = {
        "src/heylook_llm/models/_primitives/verify_linear.py",
    }
    kernel_files: set[str] = set()
    missing_toggle: list[str] = []
    env_flag_re = re.compile(r"\bHEYLOOK_[A-Z0-9_]+\b")

    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        if not _uses_metal_kernel(tree):
            continue
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        kernel_files.add(rel)
        if rel in opt_in_only:
            continue
        if not env_flag_re.search(source):
            missing_toggle.append(rel)

    assert not missing_toggle, (
        "Modules defining mx.fast.metal_kernel must expose a HEYLOOK_* off-switch "
        f"for 4-bar A/B testing: {missing_toggle}"
    )
    stale_exemptions = opt_in_only - kernel_files
    assert not stale_exemptions, (
        f"Remove stale opt_in_only entries that no longer define metal_kernel: {stale_exemptions}"
    )


def test_api_py_route_allowlist():
    """HTTP routes belong in dedicated *_api.py / *_routes.py modules, never directly on api.py."""
    api_path = SRC_ROOT / "api.py"
    tree = ast.parse(api_path.read_text(encoding="utf-8"), filename=str(api_path))
    http_verbs = {"get", "post", "put", "delete", "patch", "options", "head"}
    found_routes: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr in http_verbs
                and isinstance(dec.func.value, ast.Name)
                and dec.func.value.id == "app"
                and dec.args
                and isinstance(dec.args[0], ast.Constant)
                and isinstance(dec.args[0].value, str)
            ):
                found_routes.add(f"{dec.func.attr.upper()} {dec.args[0].value}")

    assert found_routes == set(), (
        f"api.py must not declare direct @app.<verb> routes (got {sorted(found_routes)}). "
        "Mount routes through an APIRouter module instead."
    )


def test_db_py_contains_no_alter_table_migrations():
    """Solo deploy: db.py uses PRAGMA user_version clean recreate, never ALTER TABLE SQL."""
    db_path = SRC_ROOT / "db.py"
    db_text = db_path.read_text(encoding="utf-8")
    tree = ast.parse(db_text, filename=str(db_path))
    alter_literals = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and "ALTER TABLE" in node.value.upper()
    ]
    assert not alter_literals, (
        f"db.py contains ALTER TABLE SQL at lines {alter_literals}; bump _SCHEMA_VERSION instead."
    )
    assert "PRAGMA user_version" in db_text


def test_tracked_pre_commit_checks_script_is_valid_and_complete():
    """Generic repo pre-commit checks live in tracked scripts/hooks/pre_commit_checks.sh."""
    import os
    import subprocess

    script = REPO_ROOT / "scripts" / "hooks" / "pre_commit_checks.sh"
    assert script.is_file(), "missing tracked scripts/hooks/pre_commit_checks.sh"
    assert os.access(script, os.X_OK), "scripts/hooks/pre_commit_checks.sh must be executable"
    text = script.read_text(encoding="utf-8")
    for required in (
        "scripts/guard_stable_channel.sh",
        "scripts/check_version_sync.py",
        "scripts/vendor_frontend.py --verify --staged",
        "scripts/syntax_check.py --staged",
    ):
        assert required in text, f"pre_commit_checks.sh missing required guard: {required}"
    proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"


def test_frontend_param_meta_matches_server_sampler_schema():
    """frontend/js/settings.js PARAM_META keys & bounds must stay aligned with ChatRequest."""
    settings_js = (FRONTEND_ROOT / "js" / "settings.js").read_text(encoding="utf-8")
    match = re.search(
        r"export const PARAM_META = \{(?P<body>.*?)\n\};",
        settings_js,
        flags=re.S,
    )
    assert match is not None, "Could not locate export const PARAM_META in frontend/js/settings.js"
    body = match.group("body")

    js_entries: dict[str, str] = {}
    for entry_match in re.finditer(r"^\s{2}([a-z][a-z0-9_]*):\s*\{([^\n]*(?:\n\s{4,}[^\n]*)*)\}", body, flags=re.M):
        js_entries[entry_match.group(1)] = entry_match.group(2)

    server_schema = build_sampler_schema()
    assert set(js_entries.keys()) == set(REQUEST_SAMPLER_FIELDS) == set(server_schema.keys()), (
        f"PARAM_META keys drifted from REQUEST_SAMPLER_FIELDS: "
        f"only_in_js={sorted(set(js_entries) - set(server_schema))}, "
        f"only_in_server={sorted(set(server_schema) - set(js_entries))}"
    )

    for key, spec in server_schema.items():
        raw = js_entries[key]
        if "min" in spec:
            m_min = re.search(r"\bmin:\s*([0-9.]+)", raw)
            assert m_min is not None, f"PARAM_META.{key} missing min matching server {spec['min']}"
            assert float(m_min.group(1)) == float(spec["min"]), (
                f"PARAM_META.{key}.min={m_min.group(1)} != server {spec['min']}"
            )
        elif spec.get("type") == "integer" and "exclusive_min" in spec:
            m_min = re.search(r"\bmin:\s*([0-9.]+)", raw)
            expected_min = float(spec["exclusive_min"]) + 1.0
            assert m_min is not None and float(m_min.group(1)) == expected_min, (
                f"PARAM_META.{key}.min must match integer exclusive_min+1 ({expected_min})"
            )
        if "max" in spec:
            m_max = re.search(r"\bmax:\s*([0-9.]+)", raw)
            assert m_max is not None, f"PARAM_META.{key} missing max matching server {spec['max']}"
            assert float(m_max.group(1)) == float(spec["max"]), (
                f"PARAM_META.{key}.max={m_max.group(1)} != server {spec['max']}"
            )


def test_frontend_applets_have_no_unregistered_polling_intervals():
    """No unguarded setInterval timers in frontend/applets/; all active timers must pair with clearInterval."""
    expected_interval_files = {
        "frontend/applets/audio/index.js": 2,
        "frontend/applets/chat/voice.js": 1,
    }
    actual: dict[str, int] = {}
    for js_file in sorted((FRONTEND_ROOT / "applets").rglob("*.js")):
        text = js_file.read_text(encoding="utf-8")
        count = len(re.findall(r"\bsetInterval\s*\(", text))
        if count:
            rel = js_file.relative_to(REPO_ROOT).as_posix()
            actual[rel] = count
            assert "clearInterval(" in text, f"{rel} calls setInterval without clearInterval teardown"

    assert actual == expected_interval_files, (
        f"Unexpected setInterval usage in frontend/applets/: got {actual}, expected {expected_interval_files}. "
        "Prefer SSE or event-driven updates over background polling timers."
    )


def test_git_add_guard_blocks_broad_staging_and_stage_alias():
    """git_add_guard.py must block broad staging across add, stage alias, trailing slash, and commit -a."""
    guard = _load_script_module("scripts/hooks/git_add_guard.py", "git_add_guard")
    blocked = [
        "git add -A",
        "git add --all",
        "git add -u",
        "git add .",
        "git add ./",
        "git add .//",
        "git stage .",
        "git stage -A",
        "git stage ./",
        "git -C repo add --update",
        "git commit -am 'wip'",
        "git commit --all -m 'wip'",
        "FOO=1 git add -u && git status",
    ]
    for cmd in blocked:
        assert guard.refusal(cmd) is not None, f"expected refusal for: {cmd!r}"

    allowed = [
        "git add frontend/js/settings.js tests/unit/test_arch_invariants.py",
        "git stage scripts/syntax_check.py",
        "git commit -m 'stage files explicitly'",
        "git commit -F - <<'EOF'\nNote: never run git add -A or git commit -a\nEOF",
    ]
    for cmd in allowed:
        assert guard.refusal(cmd) is None, f"unexpected refusal for {cmd!r}: {guard.refusal(cmd)}"


def test_syntax_check_fails_closed_when_ruff_missing(monkeypatch):
    """scripts/syntax_check.py must fail closed when ruff is missing unless HEYLOOK_ALLOW_NO_RUFF=1."""
    sc = _load_script_module("scripts/syntax_check.py", "syntax_check_mod")
    monkeypatch.setattr(sc, "_find_ruff", lambda: None)
    monkeypatch.delenv("HEYLOOK_ALLOW_NO_RUFF", raising=False)
    assert sc.check_lint() is False

    monkeypatch.setenv("HEYLOOK_ALLOW_NO_RUFF", "1")
    assert sc.check_lint() is True


def test_config_toml_posttool_fails_closed_on_internal_import_error(tmp_path, monkeypatch):
    """config_toml_posttool skips only unsynced venv (missing heylook_llm/pydantic), never internal ImportErrors."""
    hook = _load_script_module("scripts/hooks/config_toml_posttool.py", "config_toml_posttool_mod")
    toml_file = tmp_path / "heylook.toml"
    toml_file.write_text('host = "127.0.0.1"\n', encoding="utf-8")
    payload = json.dumps({"tool_input": {"file_path": str(toml_file)}})

    real_import = __import__

    def _raise_internal(name, *args, **kwargs):
        if name == "heylook_llm.config":
            raise ModuleNotFoundError("No module named 'broken_internal_dep'", name="broken_internal_dep")
        return real_import(name, *args, **kwargs)

    def _raise_missing_pkg(name, *args, **kwargs):
        if name == "heylook_llm.config":
            raise ModuleNotFoundError("No module named 'heylook_llm'", name="heylook_llm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    with mock.patch("builtins.__import__", side_effect=_raise_internal):
        assert hook.main() == 2

    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    with mock.patch("builtins.__import__", side_effect=_raise_missing_pkg):
        assert hook.main() == 0
