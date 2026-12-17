"""Enforce the Wave 2 ``mlx_vlm`` import boundary via pure AST scanning.

Generic Heylook runtime modules must route ``mlx_vlm`` calls through
``providers/common/mlx_vlm_adapter.py`` (or owned helpers like ``mlx_stream.py``,
``samplers.py``, ``audio_windows.py``, ``speculative_verify.py``). Only the
adapter itself and explicitly scoped model-family / applet modules may directly
import ``mlx_vlm``.

This test is CPU-only (never imports ``mlx`` or ``mlx_vlm``).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "heylook_llm"

# Exact set of modules permitted to import ``mlx_vlm`` directly.
# Generic runtime files belong behind ``mlx_vlm_adapter.py``, not here.
_ALLOWED_MLX_VLM_IMPORTERS = frozenset(
    {
        "providers/common/mlx_vlm_adapter.py",
        # Model-family-specific monkeypatches & runtime kernels
        "providers/common/gemma4_runtime.py",
        "providers/common/gemma4_vision.py",
        "providers/common/qwen3_5_runtime.py",
        "providers/common/qwen4_moe_kernels.py",
        "providers/common/dflash_runtime.py",
        # Experimental / research applets with direct model-internals hooks
        "providers/common/cartridge.py",
        "applets/anatomy_capture.py",
    }
)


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
        "Direct mlx_vlm imports found outside the Wave 2 adapter boundary "
        "(route through providers/common/mlx_vlm_adapter.py instead): "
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


_STEERING_LAB_SRC = Path(__file__).resolve().parents[2] / "apps" / "steering-lab" / "src"
_ALLOWED_STEERING_LAB_MLX_VLM_IMPORTERS = frozenset({"steering_lab/runtime.py"})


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
