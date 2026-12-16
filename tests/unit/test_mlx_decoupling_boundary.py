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
