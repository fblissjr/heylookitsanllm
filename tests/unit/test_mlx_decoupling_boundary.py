"""Enforce the zero-``mlx_vlm`` boundary via pure AST scanning.

All MLX model loading, processors, tool parsers, caches, speculative decoding,
and embeddings run on native ``heylook_llm`` modules. Neither ``src/heylook_llm/``
nor ``apps/steering-lab/src/`` nor ``pyproject.toml`` may depend on ``mlx_vlm``.

This test is CPU-only (never imports ``mlx`` or ``mlx_vlm``).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src" / "heylook_llm"

# Wave B3B completed the mlx-vlm exit: zero modules may import ``mlx_vlm``.
_ALLOWED_MLX_VLM_IMPORTERS: frozenset[str] = frozenset()


def _imports_mlx_vlm(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "mlx_vlm" or alias.name.startswith("mlx_vlm."):
                    hits.append((node.lineno, f"import {alias.name}"))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "mlx_vlm" or mod.startswith("mlx_vlm."):
                hits.append((node.lineno, f"from {mod} import ..."))
    return hits


@pytest.mark.unit
def test_only_allowlisted_modules_import_mlx_vlm() -> None:
    actual: dict[str, list[tuple[int, str]]] = {}
    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        rel = py_file.relative_to(_SRC_ROOT).as_posix()
        hits = _imports_mlx_vlm(py_file)
        if hits:
            actual[rel] = hits

    unexpected = sorted(set(actual) - _ALLOWED_MLX_VLM_IMPORTERS)
    assert not unexpected, (
        "Direct mlx_vlm imports are forbidden after Wave B3B: "
        + ", ".join(
            f"{rel} (lines {[ln for ln, _ in actual[rel]]})" for rel in unexpected
        )
    )

    # Also ensure the allowlist itself doesn't retain stale entries.
    stale = sorted(_ALLOWED_MLX_VLM_IMPORTERS - set(actual))
    assert not stale, (
        "Remove modules that no longer import mlx_vlm from _ALLOWED_MLX_VLM_IMPORTERS: "
        + ", ".join(stale)
    )


@pytest.mark.unit
def test_no_default_false_perf_env_flags_in_providers_common() -> None:
    """Prevent forgotten opt-in (default=False) performance env flags from accumulating."""
    common_dir = _SRC_ROOT / "providers" / "common"
    offenders: list[str] = []
    for py_file in sorted(common_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if fn_name not in ("_env_enabled", "_qwen4_env_enabled"):
                continue
            default_val = None
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                default_val = node.args[1].value
            for kw in node.keywords:
                if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                    default_val = kw.value.value
            if default_val is False:
                flag = (
                    node.args[0].value
                    if node.args and isinstance(node.args[0], ast.Constant)
                    else "<dynamic>"
                )
                offenders.append(f"{py_file.name}:{node.lineno} ({fn_name}({flag!r}, default=False))")
    assert not offenders, (
        "Opt-in default=False perf env flags are forbidden in providers/common/ "
        "(either promote to default=True after perf_ab or delete): "
        + ", ".join(offenders)
    )


@pytest.mark.unit
def test_scripts_do_not_import_mlx_vlm_generate_common() -> None:
    """In-process probe/benchmark scripts must use heylook's owned mlx_stream, not mlx_vlm.generate.common."""
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    offenders: list[str] = []
    for name in ("_inproc.py", "perf_ab.py", "vlm_parity_probe.py"):
        path = scripts_dir / name
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "mlx_vlm.generate.common" or alias.name.startswith("mlx_vlm.generate.common."):
                        offenders.append(f"scripts/{name}:{node.lineno} (import {alias.name})")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "mlx_vlm.generate.common" or mod.startswith("mlx_vlm.generate.common."):
                    offenders.append(f"scripts/{name}:{node.lineno} (from {mod} import ...)")
    assert not offenders, (
        "Direct imports from mlx_vlm.generate.common found in scripts "
        "(use heylook_llm.providers.common.mlx_stream instead): "
        + ", ".join(offenders)
    )


_STEERING_LAB_SRC = _REPO_ROOT / "apps" / "steering-lab" / "src"
_ALLOWED_STEERING_LAB_MLX_VLM_IMPORTERS: frozenset[str] = frozenset()


@pytest.mark.unit
def test_pyproject_excludes_mlx_vlm() -> None:
    """``pyproject.toml`` must not declare ``mlx-vlm`` as a dependency."""
    import tomllib

    data = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = list(data.get("project", {}).get("dependencies", []))
    opt = data.get("project", {}).get("optional-dependencies", {})
    for group_deps in opt.values():
        deps.extend(group_deps)
    bad = [
        d for d in deps
        if d.lower().startswith(("mlx-vlm", "mlx_vlm"))
        or d.lower().split(";")[0].split("[")[0].split(">")[0].split("=")[0].split("<")[0].strip()
        in ("mlx-vlm", "mlx_vlm")
    ]
    assert not bad, f"mlx-vlm must not appear in pyproject.toml dependencies: {bad}"


@pytest.mark.unit
def test_steering_lab_only_allowlisted_modules_import_mlx_vlm() -> None:
    if not _STEERING_LAB_SRC.is_dir():
        pytest.skip("apps/steering-lab/src not present")
    actual: dict[str, list[tuple[int, str]]] = {}
    for py_file in sorted(_STEERING_LAB_SRC.rglob("*.py")):
        rel = py_file.relative_to(_STEERING_LAB_SRC).as_posix()
        hits = _imports_mlx_vlm(py_file)
        if hits:
            actual[rel] = hits

    unexpected = sorted(set(actual) - _ALLOWED_STEERING_LAB_MLX_VLM_IMPORTERS)
    assert not unexpected, (
        "Direct mlx_vlm imports found outside steering-lab allowlist: "
        + ", ".join(f"{rel} (lines {[ln for ln, _ in actual[rel]]})" for rel in unexpected)
    )
    stale = sorted(_ALLOWED_STEERING_LAB_MLX_VLM_IMPORTERS - set(actual))
    assert not stale, (
        "Remove modules that no longer import mlx_vlm from _ALLOWED_STEERING_LAB_MLX_VLM_IMPORTERS: "
        + ", ".join(stale)
    )


@pytest.mark.unit
def test_models_packages_have_zero_mlx_vlm_or_providers_imports() -> None:
    """Native model packages and ``_primitives/`` must never import ``mlx_vlm``,
    ``mlx_vlm_adapter``, or ``heylook_llm.providers`` (only ``models/registry.py``
    may bridge into providers for fallback resolution)."""
    models_root = _SRC_ROOT / "models"
    offenders: list[str] = []
    for py_file in sorted(models_root.rglob("*.py")):
        rel = py_file.relative_to(models_root).as_posix()
        if rel == "registry.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if (
                        name == "mlx_vlm"
                        or name.startswith("mlx_vlm.")
                        or "mlx_vlm_adapter" in name
                        or name == "heylook_llm.providers"
                        or name.startswith("heylook_llm.providers.")
                    ):
                        offenders.append(f"models/{rel}:{node.lineno} (import {name})")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if (
                    mod == "mlx_vlm"
                    or mod.startswith("mlx_vlm.")
                    or "mlx_vlm_adapter" in mod
                    or mod == "heylook_llm.providers"
                    or mod.startswith("heylook_llm.providers.")
                ):
                    offenders.append(f"models/{rel}:{node.lineno} (from {mod} import ...)")
    assert not offenders, (
        "Forbidden mlx_vlm / providers imports found inside src/heylook_llm/models/: "
        + ", ".join(offenders)
    )


@pytest.mark.unit
def test_no_default_false_perf_env_flags_in_models() -> None:
    """Prevent forgotten opt-in (default=False) performance env flags in ``models/``."""
    models_root = _SRC_ROOT / "models"
    offenders: list[str] = []
    for py_file in sorted(models_root.rglob("*.py")):
        rel = py_file.relative_to(models_root).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if fn_name not in ("env_enabled", "_env_enabled"):
                continue
            default_val = None
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                default_val = node.args[1].value
            for kw in node.keywords:
                if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                    default_val = kw.value.value
            if default_val is False:
                flag = (
                    node.args[0].value
                    if node.args and isinstance(node.args[0], ast.Constant)
                    else "<dynamic>"
                )
                offenders.append(f"models/{rel}:{node.lineno} ({fn_name}({flag!r}, default=False))")
    assert not offenders, (
        "Opt-in default=False env flags are forbidden in models/ "
        "(either promote to default=True after perf_ab or delete): "
        + ", ".join(offenders)
    )


@pytest.mark.unit
def test_every_mx_compile_in_models_is_shapeless() -> None:
    """Every ``mx.compile`` use in ``src/heylook_llm/models/`` must specify ``shapeless=True``."""
    models_root = _SRC_ROOT / "models"
    offenders: list[str] = []

    def _is_mx_compile(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "mx"
            and node.attr == "compile"
        )

    for py_file in sorted(models_root.rglob("*.py")):
        rel = py_file.relative_to(models_root).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        # Bare `@mx.compile` decorator on any function
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if _is_mx_compile(dec):
                        offenders.append(f"models/{rel}:{dec.lineno} (bare @mx.compile)")
            elif isinstance(node, ast.Call):
                if _is_mx_compile(node.func):
                    has_shapeless = any(
                        kw.arg == "shapeless"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                        for kw in node.keywords
                    )
                    if not has_shapeless:
                        offenders.append(f"models/{rel}:{node.lineno} (mx.compile without shapeless=True)")
                elif (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "partial"
                    and node.args
                    and _is_mx_compile(node.args[0])
                ):
                    has_shapeless = any(
                        kw.arg == "shapeless"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                        for kw in node.keywords
                    )
                    if not has_shapeless:
                        offenders.append(
                            f"models/{rel}:{node.lineno} (partial(mx.compile, ...) without shapeless=True)"
                        )
    assert not offenders, (
        "Non-shapeless mx.compile found under src/heylook_llm/models/ "
        "(use @partial(mx.compile, shapeless=True)): " + ", ".join(offenders)
    )


@pytest.mark.unit
def test_unloaded_mlx_describe_does_not_import_mlx() -> None:
    """Static ``describe()`` on an unloaded MLX chat/VLM model must stay strictly zero-MLX."""
    import subprocess
    import sys

    code = """
import sys
from heylook_llm.config import ModelConfig
from heylook_llm.providers.contract import describe

mc = ModelConfig(
    id="unloaded-vlm-probe",
    provider="mlx",
    config={"model_path": "/nonexistent/probe", "modalities": ["text", "vision"]},
)
ed = describe(mc)
assert ed.runtime.value == "mlx", ed.runtime
assert "mlx" not in sys.modules, f"mlx imported: {[k for k in sys.modules if k.startswith('mlx')]}"
assert "mlx.core" not in sys.modules
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
