"""Bundled settings-only sampler, DoLa, and thinking starter presets.

All files in this package directory are strictly settings-only (`system_prompt`
omitted / `None`); user system prompts live in SQLite or unversioned exports and
must never be committed here.
"""

from __future__ import annotations

from pathlib import Path


def bundled_presets_dir() -> Path:
    """Return the package directory containing settings-only `.md` presets."""
    return Path(__file__).resolve().parent
