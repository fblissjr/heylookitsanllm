"""Sandbox-safe MLX Metal availability probing for pytest.

In MLX 0.33.0 inside a macOS sandbox without GPU access, the first
``import mlx.core`` raises ``ImportError: [metal::load_device] No Metal device
available.`` (with ``name=None``, so ``pytest.importorskip`` does not skip),
and a second import in the same Python process calls ``abort()`` inside
``PyInit_core`` (SIGABRT, exit 134). Probing once in a short subprocess keeps
the parent pytest process unpoisoned.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest

_METAL_AVAILABLE: bool | None = None


def metal_available() -> bool:
    """Return True when ``mlx.core`` can initialize a Metal GPU device."""
    global _METAL_AVAILABLE
    if _METAL_AVAILABLE is not None:
        return _METAL_AVAILABLE

    mod = sys.modules.get("mlx.core")
    if mod is not None and isinstance(getattr(mod, "__file__", None), str):
        try:
            _METAL_AVAILABLE = bool(mod.metal.is_available())
        except Exception:
            _METAL_AVAILABLE = False
        return _METAL_AVAILABLE

    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import mlx.core as mx; raise SystemExit(0 if mx.metal.is_available() else 1)",
            ],
            capture_output=True,
            timeout=15,
            check=False,
        )
        _METAL_AVAILABLE = proc.returncode == 0
    except Exception:
        _METAL_AVAILABLE = False
    return _METAL_AVAILABLE


def require_metal(reason: str = "Metal device required") -> Any:
    """Skip the current test if Metal is unavailable; otherwise return ``mlx.core``."""
    if not metal_available():
        pytest.skip(reason)
    import mlx.core as mx

    return mx
