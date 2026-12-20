"""Bundled creative chat-template variants for supported model families.

Pure stdlib (zero MLX imports) so ``chat_template_files.py``, admin routes,
and ``scripts/chat_templates.py`` can discover variants without loading weights.
Files in ``<family>/*.jinja`` are generated and drift-checked by
``scripts/chat_templates.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

CHAT_TEMPLATES_ROOT = Path(__file__).resolve().parent
VARIANT_FILENAME_PREFIX = "chat_template.heylook."
VARIANT_FILENAME_SUFFIX = ".jinja"

GEMMA4_FAMILY = "gemma4"
MUSE_GLIMMER_1_0_FAMILY = "muse_glimmer_1_0"
MUSE_GLIMMER_1_5_FAMILY = "muse_glimmer_1_5"
QWEN3_8_FAMILY = "qwen3_8"
QWEN4_FAMILY = "qwen4"

_GEMMA4_MODEL_TYPES = frozenset({"gemma4", "gemma4_unified"})
_MUSE_GLIMMER_MODEL_TYPES = frozenset({"muse_glimmer", "muse_glimmer_text"})
_QWEN3_8_MODEL_TYPES = frozenset({"qwen3_5", "qwen35", "qwen3_8"})
_QWEN4_MODEL_TYPES = frozenset({"qwen4", "qwen4_moe", "qwen4_exp"})


def list_families() -> list[str]:
    """Sorted bundled family directory names containing at least one ``.jinja`` file."""
    out: list[str] = []
    if not CHAT_TEMPLATES_ROOT.is_dir():
        return out
    for entry in sorted(CHAT_TEMPLATES_ROOT.iterdir()):
        if entry.is_dir() and not entry.name.startswith(("_", ".")) and any(entry.glob("*.jinja")):
            out.append(entry.name)
    return out


def list_bundled_variants(family: str) -> list[tuple[str, Path]]:
    """Return ``[(variant_name, path), ...]`` sorted by filename for ``family``."""
    family_dir = CHAT_TEMPLATES_ROOT / family
    if not family_dir.is_dir():
        return []
    return [(p.stem, p) for p in sorted(family_dir.glob("*.jinja")) if p.is_file()]


def resolve_bundled_variant(spec: str) -> Optional[Path]:
    """Resolve ``<family>/<variant>`` (with or without ``.jinja``) to a bundled path."""
    raw = (spec or "").strip()
    if "/" not in raw:
        return None
    family, name = raw.split("/", 1)
    if not family or not name or "/" in name or ".." in (family, name):
        return None
    stem = name[:-6] if name.endswith(".jinja") else name
    candidate = (CHAT_TEMPLATES_ROOT / family / f"{stem}.jinja").resolve()
    try:
        candidate.relative_to(CHAT_TEMPLATES_ROOT.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def _vendor_template_text(directory: Optional[Path]) -> str:
    if directory is None:
        return ""
    vendor_jinja = directory / "chat_template.jinja"
    if not vendor_jinja.is_file():
        return ""
    try:
        return vendor_jinja.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def family_for_model(
    directory: Optional[Path],
    *,
    provider: str = "mlx",
    template_body: Optional[str] = None,
    model_path: Optional[str] = None,
) -> Optional[str]:
    """Identify the bundled template family for a model, or None when unmapped.

    Prefers structured model metadata (``config.json`` on MLX, GGUF metadata
    architecture when ``provider == "gguf"``) and refuses ambiguous families:
    plain ``qwen3_5`` (no ``reasoning_effort``), ``diffusion_gemma``, and
    ``embedding_gemma2`` intentionally return None.
    """
    model_type: Optional[str] = None
    vision_cfg: dict = {}

    if directory is not None:
        cfg_path = directory / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cfg = None
            if isinstance(cfg, dict):
                raw_type = cfg.get("model_type")
                if isinstance(raw_type, str):
                    model_type = raw_type.lower()
                raw_vc = cfg.get("vision_config")
                if isinstance(raw_vc, dict):
                    vision_cfg = raw_vc

    if model_type is None and provider == "gguf" and model_path:
        try:
            from heylook_llm import gguf_metadata

            arch = gguf_metadata.architecture(Path(model_path))
            if isinstance(arch, str):
                model_type = arch.lower().replace("-", "_")
        except Exception:
            pass

    if model_type in _GEMMA4_MODEL_TYPES:
        return GEMMA4_FAMILY
    if model_type in _QWEN4_MODEL_TYPES:
        return QWEN4_FAMILY

    body = template_body or ""
    vendor_body = ""
    if model_type in _MUSE_GLIMMER_MODEL_TYPES:
        if vision_cfg.get("use_ij_pos_encoding") is True:
            return MUSE_GLIMMER_1_5_FAMILY
        if "reasoning_effort" in body and "to=self<|message|>" in body:
            return MUSE_GLIMMER_1_5_FAMILY
        vendor_body = _vendor_template_text(directory)
        if "reasoning_effort" in vendor_body and "to=self<|message|>" in vendor_body:
            return MUSE_GLIMMER_1_5_FAMILY
        if ("reasoning_strength" in body and "to=self<|message|>" in body) or (
            "reasoning_strength" in vendor_body and "to=self<|message|>" in vendor_body
        ):
            return MUSE_GLIMMER_1_0_FAMILY
        return None

    if model_type in _QWEN3_8_MODEL_TYPES:
        if model_type == "qwen3_8":
            return QWEN3_8_FAMILY
        if "reasoning_effort" in body:
            return QWEN3_8_FAMILY
        vendor_body = _vendor_template_text(directory)
        if "reasoning_effort" in vendor_body:
            return QWEN3_8_FAMILY
        return None

    return None


def local_variant_paths(directory: Optional[Path]) -> list[tuple[str, Path]]:
    """Return ``[(variant_name, path), ...]`` for ``chat_template.heylook.<name>.jinja``."""
    if directory is None or not directory.is_dir():
        return []
    out: list[tuple[str, Path]] = []
    for path in sorted(directory.glob(f"{VARIANT_FILENAME_PREFIX}*{VARIANT_FILENAME_SUFFIX}")):
        if not path.is_file():
            continue
        name = path.name[len(VARIANT_FILENAME_PREFIX):-len(VARIANT_FILENAME_SUFFIX)]
        if name:
            out.append((name, path))
    return out
