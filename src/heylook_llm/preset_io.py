# src/heylook_llm/preset_io.py
"""Portable preset import/export (JSON, Markdown, & safe ZIP) and before/after diffing.

Shared by the `heylook` CLI (`heylook_llm.cli`) and mirrored by
`frontend/js/preset-io.js` so files exported from either surface import cleanly
on the other.

Formats
-------
- JSON:     One preset per ``.json`` file:
            ``{"name": "...", "system_prompt": "..." | null, "params": {...}}``
- Markdown: One preset per ``.md`` file using YAML-style frontmatter:

      ---
      name: Pirate
      params:
        temperature: 1.2
        enable_thinking: true
      ---

      Talk like a pirate.

  Empty/omitted body means ``system_prompt = None`` (settings-only preset).
- ZIP:      Bulk export/import archive containing one ``.json`` or ``.md`` file
            per preset, validated against path traversal, symlinks, encryption,
            unsupported compression methods, and decompression bombs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import difflib
import io
import json
import os
from pathlib import Path
import re
import struct
import tempfile
from typing import Any
import zipfile
import zlib

from pydantic import TypeAdapter, ValidationError

from heylook_llm.db import VALID_PROMPT_MODES
from heylook_llm.schema.sampler_params import SamplerParams

_SAMPLER_ADAPTER = TypeAdapter(SamplerParams)

# Safe ZIP bounds (mirrored in frontend/js/preset-io.js).
MAX_ZIP_ARCHIVE_BYTES = 20 * 1024 * 1024
MAX_ZIP_ENTRIES = 500
MAX_ZIP_ENTRY_BYTES = 2 * 1024 * 1024
MAX_ZIP_TOTAL_BYTES = 20 * 1024 * 1024
MAX_FILENAME_STEM_LEN = 100
_ZIP_READ_CHUNK_BYTES = 64 * 1024
_ZIP_MAGIC_PREFIXES = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_ZIP_ALLOWED_METHODS = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})
_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")

# Characters that require double-quoting a YAML scalar so both our stdlib
# parser and standard YAML parsers read it back identically.
_YAML_SPECIAL_START = set("-?:,[]{}#&*!|>'\"%@`")
_YAML_BOOL_OR_NULL = frozenset({"true", "false", "null", "yes", "no", "on", "off", "~"})
_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$")
_SLUG_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_DASH_RE = re.compile(r"-{2,}")
_MULTI_DOT_RE = re.compile(r"\.{2,}")


@dataclass(frozen=True)
class PresetRecord:
    """Normalized portable representation of a preset."""

    name: str
    system_prompt: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    system_media: tuple[dict[str, Any], ...] | None = None
    external_key: str | None = None
    prompt_mode: str = "replace"
    composition: tuple[str, ...] | None = None
    tags: tuple[str, ...] = ()
    description: str | None = None

    def to_export_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "system_prompt": self.system_prompt,
            "params": dict(self.params),
        }
        if self.description:
            out["description"] = self.description
        if self.system_media:
            out["system_media"] = list(self.system_media)
        if self.external_key:
            out["external_key"] = self.external_key
        if self.prompt_mode and self.prompt_mode != "replace":
            out["prompt_mode"] = self.prompt_mode
        if self.composition:
            out["composition"] = list(self.composition)
        if self.tags:
            out["tags"] = list(self.tags)
        return out


@dataclass(frozen=True)
class ParamDiff:
    key: str
    before: Any  # _MISSING when added
    after: Any   # _MISSING when removed
    kind: str    # "added" | "removed" | "changed"


@dataclass(frozen=True)
class ImportItem:
    incoming: PresetRecord
    existing: dict[str, Any] | None  # stored preset dict when name matches
    changed: bool
    param_diffs: tuple[ParamDiff, ...] = ()
    prompt_diff: tuple[str, ...] = ()
    prompt_changed: bool = False
    media_changed: bool = False
    prompt_mode_changed: bool = False
    composition_changed: bool = False
    tags_changed: bool = False
    description_changed: bool = False


@dataclass(frozen=True)
class ImportPlan:
    items: tuple[ImportItem, ...]

    @property
    def new_items(self) -> list[ImportItem]:
        return [it for it in self.items if it.existing is None]

    @property
    def existing_items(self) -> list[ImportItem]:
        return [it for it in self.items if it.existing is not None]

    @property
    def changed_existing_items(self) -> list[ImportItem]:
        return [it for it in self.items if it.existing is not None and it.changed]

    @property
    def unchanged_existing_items(self) -> list[ImportItem]:
        return [it for it in self.items if it.existing is not None and not it.changed]


class PresetFormatError(ValueError):
    """Raised when an imported preset file cannot be parsed or validated."""


def normalize_prompt(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise PresetFormatError("Preset 'system_prompt' must be a string or null")
    cleaned = value.replace("\r\n", "\n").replace("\r", "\n")
    return cleaned if cleaned.strip() else None


def normalize_params(value: Any, *, validate: bool = True) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise PresetFormatError("Preset 'params' must be an object")
    filtered = {k: v for k, v in value.items() if v is not None}
    if not validate:
        return filtered
    try:
        return _SAMPLER_ADAPTER.validate_python(filtered)
    except ValidationError as exc:
        msgs = "; ".join(e.get("msg", str(e)) for e in exc.errors())
        raise PresetFormatError(f"Invalid preset params: {msgs}") from None


def normalize_system_media(value: Any) -> tuple[dict[str, Any], ...] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise PresetFormatError("Preset 'system_media' must be a list of image blocks")
    out: list[dict[str, Any]] = []
    for block in value:
        if not isinstance(block, dict) or block.get("type") != "image":
            raise PresetFormatError("Preset 'system_media' entries must be image blocks")
        src = block.get("source")
        if not isinstance(src, dict):
            raise PresetFormatError("Preset system_media image block requires a 'source' object")
        stype = src.get("type")
        if stype == "base64":
            mt = src.get("media_type")
            data = src.get("data")
            if not (isinstance(mt, str) and mt and isinstance(data, str) and data):
                raise PresetFormatError("base64 system_media image requires 'media_type' and non-empty 'data'")
            out.append({"type": "image", "source": {"type": "base64", "media_type": mt, "data": data}})
        elif stype == "url":
            url = src.get("url")
            if not (isinstance(url, str) and url):
                raise PresetFormatError("url system_media image requires a non-empty 'url'")
            clean_src: dict[str, Any] = {"type": "url", "url": url}
            if isinstance(src.get("media_type"), str) and src["media_type"]:
                clean_src["media_type"] = src["media_type"]
            if isinstance(src.get("media_id"), str) and src["media_id"]:
                clean_src["media_id"] = src["media_id"]
            out.append({"type": "image", "source": clean_src})
        else:
            raise PresetFormatError("system_media image source 'type' must be 'base64' or 'url'")
    return tuple(out)


def normalize_external_key(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise PresetFormatError("Preset 'external_key' must be a string or null")
    cleaned = value.strip()
    return cleaned or None


def normalize_prompt_mode(value: Any) -> str:
    if value is None or value == "":
        return "replace"
    if not isinstance(value, str):
        raise PresetFormatError("Preset 'prompt_mode' must be a string")
    cleaned = value.strip().lower()
    if cleaned not in VALID_PROMPT_MODES:
        raise PresetFormatError(
            f"Preset 'prompt_mode' must be one of {sorted(VALID_PROMPT_MODES)}, got {value!r}"
        )
    return cleaned


def normalize_composition(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise PresetFormatError("Preset 'composition' must be a list of preset references or null")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise PresetFormatError("Each entry in preset 'composition' must be a non-empty string")
        out.append(item.strip())
    return tuple(out) if out else None


def normalize_tags(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise PresetFormatError("Preset 'tags' must be a list of strings or null")
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            raise PresetFormatError("Each entry in preset 'tags' must be a string")
        cleaned = item.strip().lower()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
    return tuple(out)


def normalize_description(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise PresetFormatError("Preset 'description' must be a string or null")
    cleaned = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    return cleaned or None


def normalize_preset(raw: dict[str, Any], *, validate_params: bool = True) -> PresetRecord:
    if not isinstance(raw, dict):
        raise PresetFormatError("Preset entry must be a JSON object")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise PresetFormatError("Preset 'name' must be a non-empty string")
    prompt = normalize_prompt(raw.get("system_prompt"))
    params = normalize_params(raw.get("params"), validate=validate_params)
    media = normalize_system_media(raw.get("system_media")) if "system_media" in raw else None
    external_key = normalize_external_key(raw.get("external_key"))
    prompt_mode = normalize_prompt_mode(raw.get("prompt_mode"))
    composition = normalize_composition(raw.get("composition")) if "composition" in raw else None
    tags = normalize_tags(raw.get("tags")) if "tags" in raw else ()
    description = normalize_description(raw.get("description")) if "description" in raw else None
    return PresetRecord(
        name=name.strip(),
        system_prompt=prompt,
        params=params,
        system_media=media,
        external_key=external_key,
        prompt_mode=prompt_mode,
        composition=composition,
        tags=tags,
        description=description,
    )


def slugify_preset_name(name: str) -> str:
    """Safe filename stem derived from a preset name."""
    slug = _SLUG_UNSAFE_RE.sub("-", name.strip())
    slug = _MULTI_DASH_RE.sub("-", slug)
    slug = _MULTI_DOT_RE.sub(".", slug).strip("-.")
    if len(slug) > MAX_FILENAME_STEM_LEN:
        slug = slug[:MAX_FILENAME_STEM_LEN].rstrip("-.")
    if not slug:
        return "preset"
    head = slug.split(".", 1)[0].upper()
    if head in _WINDOWS_RESERVED_NAMES:
        slug = f"{slug}-preset"
    return slug


def unique_preset_filenames(
    presets: list[PresetRecord] | list[dict[str, Any]],
    *,
    ext: str = "json",
) -> list[str]:
    """Assign collision-free ``<slug>.<ext>`` filenames for bulk export."""
    clean_ext = ext.lstrip(".").lower()
    if clean_ext not in ("json", "md"):
        raise ValueError(f"Unsupported preset export extension: {ext!r}")
    used: set[str] = set()
    names: list[str] = []
    for preset in presets:
        raw_name = preset.name if isinstance(preset, PresetRecord) else str(preset["name"])
        base = slugify_preset_name(raw_name)
        candidate = f"{base}.{clean_ext}"
        key = candidate.lower()
        if key in used:
            n = 2
            while f"{base}-{n}.{clean_ext}".lower() in used:
                n += 1
            candidate = f"{base}-{n}.{clean_ext}"
            key = candidate.lower()
        used.add(key)
        names.append(candidate)
    return names


# ---------------------------------------------------------------------------
# JSON serialization / parsing (one JSON object per preset)
# ---------------------------------------------------------------------------


def serialize_preset_json(preset: PresetRecord | dict[str, Any]) -> str:
    rec = preset if isinstance(preset, PresetRecord) else normalize_preset(preset, validate_params=False)
    return json.dumps(rec.to_export_dict(), indent=2, ensure_ascii=False) + "\n"


def parse_preset_json(text: str, *, validate_params: bool = True) -> PresetRecord:
    cleaned = text.lstrip("\ufeff")
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise PresetFormatError(f"Invalid JSON: {exc}") from None

    if not isinstance(data, dict) or "name" not in data:
        raise PresetFormatError(
            "JSON file must contain a single preset object with 'name' "
            "(use a .zip archive or multiple .json files for bulk import)"
        )
    return normalize_preset(data, validate_params=validate_params)


# ---------------------------------------------------------------------------
# Markdown serialization / parsing (YAML-style frontmatter + prompt body)
# ---------------------------------------------------------------------------


def _format_yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        return json.dumps({k: value[k] for k in sorted(value.keys())}, separators=(",", ":"), ensure_ascii=False)
    text = str(value)
    needs_quote = (
        not text
        or text != text.strip()
        or text[0] in _YAML_SPECIAL_START
        or ": " in text
        or text.endswith(":")
        or " #" in text
        or "\n" in text
        or "\r" in text
        or "\t" in text
        or '"' in text
        or "\\" in text
        or text.lower() in _YAML_BOOL_OR_NULL
        or bool(_INT_RE.match(text))
        or bool(_FLOAT_RE.match(text))
    )
    return json.dumps(text, ensure_ascii=False) if needs_quote else text


def _parse_yaml_scalar(raw: str, *, as_string: bool = False) -> Any:
    s = raw.strip()
    if not s:
        return "" if as_string else None
    if s.startswith('"'):
        try:
            val = json.loads(s)
        except json.JSONDecodeError as exc:
            raise PresetFormatError(f"Invalid quoted string in frontmatter: {s!r} ({exc})") from None
        return str(val) if as_string else val
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        val = s[1:-1].replace("''", "'")
        return val
    if as_string:
        return s
    if s.startswith("{") and s.endswith("}"):
        try:
            parsed = json.loads(s)
        except json.JSONDecodeError as exc:
            raise PresetFormatError(f"Invalid inline object in frontmatter: {s!r} ({exc})") from None
        if not isinstance(parsed, dict):
            raise PresetFormatError(f"Expected JSON object in frontmatter: {s!r}")
        return parsed
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "~"):
        return None
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s):
        return float(s)
    return s


def serialize_preset_markdown(preset: PresetRecord | dict[str, Any]) -> str:
    rec = preset if isinstance(preset, PresetRecord) else normalize_preset(preset, validate_params=False)
    lines = ["---", f"name: {_format_yaml_scalar(rec.name)}"]
    if rec.external_key:
        lines.append(f"external_key: {_format_yaml_scalar(rec.external_key)}")
    if rec.description:
        lines.append(f"description: {_format_yaml_scalar(rec.description)}")
    if rec.prompt_mode and rec.prompt_mode != "replace":
        lines.append(f"prompt_mode: {_format_yaml_scalar(rec.prompt_mode)}")
    if rec.composition:
        lines.append("composition:")
        for ref in rec.composition:
            lines.append(f"  - {_format_yaml_scalar(ref)}")
    if rec.tags:
        lines.append("tags:")
        for tag in rec.tags:
            lines.append(f"  - {_format_yaml_scalar(tag)}")
    if rec.params:
        lines.append("params:")
        for key in sorted(rec.params.keys()):
            val = rec.params[key]
            if val is not None:
                lines.append(f"  {key}: {_format_yaml_scalar(val)}")
    lines.append("---")
    out = "\n".join(lines) + "\n"
    if rec.system_prompt:
        body = rec.system_prompt
        out += "\n" + body
        if not body.endswith("\n"):
            out += "\n"
    return out


def parse_preset_markdown(
    text: str,
    *,
    fallback_name: str | None = None,
    validate_params: bool = True,
) -> PresetRecord:
    cleaned = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = cleaned.split("\n")

    name: str | None = None
    description: str | None = None
    external_key: str | None = None
    prompt_mode: str | None = None
    composition: list[str] | None = None
    tags: list[str] | None = None
    params: dict[str, Any] = {}
    body_text = cleaned

    if lines and lines[0].strip() == "---":
        end_idx: int | None = None
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                end_idx = idx
                break
        if end_idx is None:
            raise PresetFormatError("Unclosed frontmatter block (missing closing '---')")

        fm_lines = lines[1:end_idx]
        in_params = False
        in_composition = False
        in_tags = False
        in_desc_block: str | None = None
        desc_parts: list[str] = []
        for line in fm_lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent == 0:
                if in_desc_block is not None:
                    sep = "\n" if in_desc_block.startswith("|") else " "
                    description = sep.join(desc_parts).strip() or None
                    in_desc_block = None
                    desc_parts = []
                in_params = False
                in_composition = False
                in_tags = False
                if ":" not in line:
                    raise PresetFormatError(f"Malformed frontmatter line: {line!r}")
                key, rest = line.split(":", 1)
                key = key.strip()
                rest_s = rest.strip()
                if key == "name":
                    name = _parse_yaml_scalar(rest_s, as_string=True)
                elif key == "description":
                    if rest_s in (">", ">-", "|", "|-"):
                        in_desc_block = rest_s
                        desc_parts = []
                    else:
                        description = _parse_yaml_scalar(rest_s, as_string=True) or None
                elif key == "external_key":
                    external_key = _parse_yaml_scalar(rest_s, as_string=True) or None
                elif key == "prompt_mode":
                    prompt_mode = _parse_yaml_scalar(rest_s, as_string=True) or None
                elif key == "composition":
                    if not rest_s:
                        in_composition = True
                        composition = []
                    elif rest_s.startswith("["):
                        try:
                            parsed_c = json.loads(rest_s)
                        except json.JSONDecodeError as exc:
                            raise PresetFormatError(f"Invalid inline composition JSON: {exc}") from None
                        if not isinstance(parsed_c, list):
                            raise PresetFormatError("Frontmatter 'composition' must be a list")
                        composition = parsed_c
                    else:
                        raise PresetFormatError(f"Unexpected value for 'composition': {rest_s!r}")
                elif key == "tags":
                    if not rest_s:
                        in_tags = True
                        tags = []
                    elif rest_s.startswith("["):
                        try:
                            parsed_t = json.loads(rest_s)
                        except json.JSONDecodeError as exc:
                            raise PresetFormatError(f"Invalid inline tags JSON: {exc}") from None
                        if not isinstance(parsed_t, list):
                            raise PresetFormatError("Frontmatter 'tags' must be a list")
                        tags = parsed_t
                    else:
                        raise PresetFormatError(f"Unexpected value for 'tags': {rest_s!r}")
                elif key == "params":
                    if not rest_s:
                        in_params = True
                    elif rest_s.startswith("{"):
                        try:
                            parsed = json.loads(rest_s)
                        except json.JSONDecodeError as exc:
                            raise PresetFormatError(f"Invalid inline params JSON: {exc}") from None
                        if not isinstance(parsed, dict):
                            raise PresetFormatError("Frontmatter 'params' must be an object")
                        params.update(parsed)
                    else:
                        raise PresetFormatError(f"Unexpected value for 'params': {rest_s!r}")
                # Ignore optional metadata fields like id/created_at/updated_at
            elif in_params:
                if ":" not in line:
                    raise PresetFormatError(f"Malformed param line: {line!r}")
                p_key, p_rest = line.strip().split(":", 1)
                p_key = p_key.strip()
                val = _parse_yaml_scalar(p_rest.strip())
                if val is not None:
                    params[p_key] = val
            elif in_composition:
                stripped = line.strip()
                if not stripped.startswith("- "):
                    raise PresetFormatError(f"Malformed composition item: {line!r}")
                item_val = _parse_yaml_scalar(stripped[2:].strip(), as_string=True)
                if composition is None:
                    composition = []
                composition.append(item_val)
            elif in_desc_block is not None:
                desc_parts.append(line.strip())
            elif in_tags:
                stripped = line.strip()
                if not stripped.startswith("- "):
                    raise PresetFormatError(f"Malformed tag item: {line!r}")
                item_val = _parse_yaml_scalar(stripped[2:].strip(), as_string=True)
                if tags is None:
                    tags = []
                tags.append(item_val)
            else:
                raise PresetFormatError(f"Unexpected indented frontmatter line: {line!r}")

        if in_desc_block is not None:
            sep = "\n" if in_desc_block.startswith("|") else " "
            description = sep.join(desc_parts).strip() or None

        rest_lines = lines[end_idx + 1:]
        # Strip the single separator blank line written after '---' and the POSIX EOF newline.
        if rest_lines and rest_lines[0] == "":
            rest_lines = rest_lines[1:]
        if rest_lines and rest_lines[-1] == "":
            rest_lines = rest_lines[:-1]
        body_text = "\n".join(rest_lines)
    else:
        # Plain markdown prompt file with no frontmatter: derive name from filename.
        body_text = cleaned.rstrip("\n")

    resolved_name = (name or fallback_name or "").strip()
    if not resolved_name:
        raise PresetFormatError("Markdown preset is missing 'name' in frontmatter")

    raw_rec: dict[str, Any] = {
        "name": resolved_name,
        "system_prompt": body_text or None,
        "params": params,
    }
    if external_key is not None:
        raw_rec["external_key"] = external_key
    if prompt_mode is not None:
        raw_rec["prompt_mode"] = prompt_mode
    if composition is not None:
        raw_rec["composition"] = composition
    if tags is not None:
        raw_rec["tags"] = tags
    if description is not None:
        raw_rec["description"] = description
    return normalize_preset(raw_rec, validate_params=validate_params)


# ---------------------------------------------------------------------------
# Safe ZIP export / import
# ---------------------------------------------------------------------------


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def _validate_export_zip_filename(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise PresetFormatError("ZIP entry filename must be a non-empty string")
    if _has_control_chars(name):
        raise PresetFormatError(f"Unsafe control character in ZIP entry filename: {name!r}")
    if "/" in name or "\\" in name:
        raise PresetFormatError(f"ZIP export entry must be a flat filename without path separators: {name!r}")
    if name.startswith(".") or ".." in name:
        raise PresetFormatError(f"Unsafe ZIP export filename: {name!r}")
    return name


def _zip_date_time(now: datetime | None = None) -> tuple[int, int, int, int, int, int]:
    dt = now or datetime.now()
    year = min(max(dt.year, 1980), 2107)
    return (year, dt.month, dt.day, dt.hour, dt.minute, dt.second)


def build_zip(
    files: list[tuple[str, str | bytes]],
    *,
    now: datetime | None = None,
) -> bytes:
    """Build a safe flat ZIP archive (regular 0644 files, UTF-8 names, DEFLATE)."""
    if len(files) > MAX_ZIP_ENTRIES:
        raise PresetFormatError(f"Too many files for ZIP archive ({len(files)} > {MAX_ZIP_ENTRIES})")

    seen_lower: set[str] = set()
    total_bytes = 0
    dt_tuple = _zip_date_time(now)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for raw_name, content in files:
            name = _validate_export_zip_filename(raw_name)
            key = name.lower()
            if key in seen_lower:
                raise PresetFormatError(f"Duplicate filename in ZIP archive: {name!r}")
            seen_lower.add(key)

            data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
            if len(data) > MAX_ZIP_ENTRY_BYTES:
                raise PresetFormatError(
                    f"ZIP entry {name!r} exceeds maximum allowed size ({MAX_ZIP_ENTRY_BYTES} bytes)"
                )
            total_bytes += len(data)
            if total_bytes > MAX_ZIP_TOTAL_BYTES:
                raise PresetFormatError(
                    f"ZIP archive exceeds maximum total uncompressed size ({MAX_ZIP_TOTAL_BYTES} bytes)"
                )

            info = zipfile.ZipInfo(filename=name, date_time=dt_tuple)
            info.create_system = 3  # Unix
            info.external_attr = 0o100644 << 16  # Regular file rw-r--r-- (non-executable, non-symlink)
            info.compress_type = zipfile.ZIP_DEFLATED  # zipfile sets UTF-8 bit 0x800 for non-ASCII names
            zf.writestr(info, data)
    return buf.getvalue()


def build_presets_zip(
    presets: list[PresetRecord] | list[dict[str, Any]],
    *,
    fmt: str = "json",
    now: datetime | None = None,
) -> bytes:
    """Build a safe ZIP archive with one .json or .md file per preset."""
    clean_fmt = "md" if fmt in ("md", "markdown") else "json"
    filenames = unique_preset_filenames(presets, ext=clean_fmt)
    serializer = serialize_preset_markdown if clean_fmt == "md" else serialize_preset_json
    files = [(filename, serializer(preset)) for preset, filename in zip(presets, filenames)]
    return build_zip(files, now=now)


def write_presets_zip(
    out_path: Path,
    presets: list[PresetRecord] | list[dict[str, Any]],
    *,
    fmt: str = "json",
    now: datetime | None = None,
) -> int:
    """Atomically write a safe preset ZIP archive to disk."""
    zip_bytes = build_presets_zip(presets, fmt=fmt, now=now)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".heylook-presets-", suffix=".zip.tmp", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(zip_bytes)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return len(presets)


def _validate_import_zip_entry_path(raw_name: str) -> str:
    if not raw_name or _has_control_chars(raw_name):
        raise PresetFormatError(f"Unsafe ZIP entry path: {raw_name!r}")
    if raw_name.startswith(("/", "\\")) or _DRIVE_PREFIX_RE.match(raw_name):
        raise PresetFormatError(f"ZIP archive contains unsafe absolute path: {raw_name!r}")
    norm = raw_name.replace("\\", "/")
    segments = [seg for seg in norm.split("/") if seg]
    if any(seg == ".." for seg in segments):
        raise PresetFormatError(f"ZIP archive contains unsafe path traversal entry: {raw_name!r}")
    return norm


def _is_ignored_zip_metadata(norm_path: str) -> bool:
    segments = [seg for seg in norm_path.split("/") if seg]
    if not segments:
        return True
    if any(seg == "__MACOSX" for seg in segments):
        return True
    base = segments[-1]
    if base.startswith("._") or base.lower() in (".ds_store", "thumbs.db"):
        return True
    return False


def _is_unsafe_zip_unix_mode(external_attr: int) -> bool:
    mode = (external_attr >> 16) & 0o170000
    # 0 means unspecified (e.g. DOS); 0o100000 is regular file; 0o040000 is directory.
    # Reject symlinks (0o120000), FIFOs, devices, sockets.
    return mode not in (0, 0o100000, 0o040000)


def extract_zip_preset_entries(
    zip_bytes: bytes,
    *,
    archive_name: str = "archive.zip",
    max_archive_bytes: int = MAX_ZIP_ARCHIVE_BYTES,
    max_entries: int = MAX_ZIP_ENTRIES,
    max_entry_bytes: int = MAX_ZIP_ENTRY_BYTES,
    max_total_bytes: int = MAX_ZIP_TOTAL_BYTES,
) -> list[tuple[str, str]]:
    """Safely read .json/.md/.markdown preset entries from a ZIP archive in memory."""
    if len(zip_bytes) > max_archive_bytes:
        raise PresetFormatError(
            f"{archive_name}: ZIP archive exceeds maximum allowed size ({max_archive_bytes} bytes)"
        )
    if not any(zip_bytes.startswith(prefix) for prefix in _ZIP_MAGIC_PREFIXES):
        raise PresetFormatError(f"{archive_name}: Invalid ZIP archive (missing ZIP header at start of file)")

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
    except zipfile.BadZipFile as exc:
        raise PresetFormatError(f"{archive_name}: Invalid ZIP archive ({exc})") from None

    with zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise PresetFormatError(
                f"{archive_name}: ZIP archive has too many entries ({len(infos)} > {max_entries})"
            )

        # Verify non-overlapping local entry byte ranges to reject overlapping-entry ZIP bombs.
        ranges: list[tuple[int, int, str]] = []
        for info in infos:
            off = info.header_offset
            if off < 0 or off + 30 > len(zip_bytes) or zip_bytes[off:off + 4] != b"PK\x03\x04":
                raise PresetFormatError(f"{archive_name}: Invalid local file header for {info.filename!r}")
            local_name_len, local_extra_len = struct.unpack_from("<HH", zip_bytes, off + 26)
            data_end = off + 30 + local_name_len + local_extra_len + info.compress_size
            if data_end > len(zip_bytes):
                raise PresetFormatError(f"{archive_name}: ZIP entry data exceeds archive bounds for {info.filename!r}")
            ranges.append((off, data_end, info.filename))
        ranges.sort(key=lambda r: (r[0], r[1]))
        for prev, cur in zip(ranges, ranges[1:]):
            if cur[0] < prev[1]:
                raise PresetFormatError(
                    f"{archive_name}: ZIP archive contains overlapping entries ({prev[2]!r} and {cur[2]!r})"
                )

        extracted: list[tuple[str, str]] = []
        seen_paths: set[str] = set()
        total_uncompressed = 0

        for info in infos:
            try:
                norm_path = _validate_import_zip_entry_path(info.filename)
            except PresetFormatError as exc:
                raise PresetFormatError(f"{archive_name}: {exc}") from None

            if _is_unsafe_zip_unix_mode(info.external_attr):
                raise PresetFormatError(
                    f"{archive_name}: ZIP archive contains unsupported symlink or special file: {info.filename!r}"
                )

            unix_type = (info.external_attr >> 16) & 0o170000
            if info.is_dir() or norm_path.endswith("/") or unix_type == 0o040000:
                continue
            if _is_ignored_zip_metadata(norm_path):
                continue

            path_key = norm_path.lower()
            if path_key in seen_paths:
                raise PresetFormatError(f"{archive_name}: Duplicate entry path in ZIP archive: {norm_path!r}")
            seen_paths.add(path_key)

            suffix = Path(norm_path).suffix.lower()
            if suffix not in (".json", ".md", ".markdown"):
                continue

            if info.flag_bits & 0x1:
                raise PresetFormatError(
                    f"{archive_name}: Encrypted ZIP entries are not supported ({norm_path})"
                )
            if info.compress_type not in _ZIP_ALLOWED_METHODS:
                raise PresetFormatError(
                    f"{archive_name}: Unsupported ZIP compression method ({info.compress_type}) for {norm_path}"
                )
            if info.file_size > max_entry_bytes:
                raise PresetFormatError(
                    f"{archive_name}: ZIP entry {norm_path!r} exceeds maximum allowed size ({max_entry_bytes} bytes)"
                )
            if total_uncompressed + info.file_size > max_total_bytes:
                raise PresetFormatError(
                    f"{archive_name}: ZIP archive exceeds maximum total uncompressed size ({max_total_bytes} bytes)"
                )

            chunks: list[bytes] = []
            entry_bytes = 0
            try:
                with zf.open(info, "r") as stream:
                    while True:
                        remaining = min(max_entry_bytes - entry_bytes, max_total_bytes - total_uncompressed)
                        chunk = stream.read(min(_ZIP_READ_CHUNK_BYTES, remaining + 1))
                        if not chunk:
                            break
                        entry_bytes += len(chunk)
                        total_uncompressed += len(chunk)
                        if entry_bytes > max_entry_bytes:
                            raise PresetFormatError(
                                f"{archive_name}: ZIP entry {norm_path!r} exceeds maximum allowed size "
                                f"({max_entry_bytes} bytes)"
                            )
                        if total_uncompressed > max_total_bytes:
                            raise PresetFormatError(
                                f"{archive_name}: ZIP archive exceeds maximum total uncompressed size "
                                f"({max_total_bytes} bytes)"
                            )
                        chunks.append(chunk)
            except PresetFormatError:
                raise
            except (zipfile.BadZipFile, RuntimeError, zlib.error, EOFError) as exc:
                raise PresetFormatError(f"{archive_name}: Corrupt ZIP entry {norm_path!r} ({exc})") from None

            raw_data = b"".join(chunks)
            if len(raw_data) != info.file_size:
                raise PresetFormatError(
                    f"{archive_name}: Uncompressed size mismatch for ZIP entry {norm_path!r}"
                )
            try:
                text = raw_data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise PresetFormatError(
                    f"{archive_name}: ZIP entry {norm_path!r} is not valid UTF-8 ({exc})"
                ) from None
            extracted.append((norm_path, text))

    if not extracted:
        raise PresetFormatError(f"{archive_name}: No .json or .md preset files found in ZIP archive")
    return extracted


def _parse_single_preset_text(
    text: str,
    *,
    filename: str,
    validate_params: bool = True,
) -> PresetRecord:
    suffix = Path(filename).suffix.lower()
    stem = Path(filename).stem
    if suffix == ".json":
        return parse_preset_json(text, validate_params=validate_params)
    if suffix in (".md", ".markdown"):
        return parse_preset_markdown(text, fallback_name=stem, validate_params=validate_params)
    stripped = text.lstrip("\ufeff \t\r\n")
    if stripped.startswith(("{", "[")):
        return parse_preset_json(text, validate_params=validate_params)
    return parse_preset_markdown(text, fallback_name=stem, validate_params=validate_params)


def parse_presets_zip(
    zip_bytes: bytes,
    *,
    archive_name: str = "archive.zip",
    validate_params: bool = True,
    max_archive_bytes: int = MAX_ZIP_ARCHIVE_BYTES,
    max_entries: int = MAX_ZIP_ENTRIES,
    max_entry_bytes: int = MAX_ZIP_ENTRY_BYTES,
    max_total_bytes: int = MAX_ZIP_TOTAL_BYTES,
) -> list[PresetRecord]:
    """Safely extract and parse all presets from a ZIP archive."""
    entries = extract_zip_preset_entries(
        zip_bytes,
        archive_name=archive_name,
        max_archive_bytes=max_archive_bytes,
        max_entries=max_entries,
        max_entry_bytes=max_entry_bytes,
        max_total_bytes=max_total_bytes,
    )
    records: list[PresetRecord] = []
    seen_names: dict[str, str] = {}
    for entry_path, text in entries:
        label = f"{archive_name}:{entry_path}"
        try:
            rec = _parse_single_preset_text(text, filename=entry_path, validate_params=validate_params)
        except PresetFormatError as exc:
            raise PresetFormatError(f"{label}: {exc}") from None
        if rec.name in seen_names:
            raise PresetFormatError(
                f"Duplicate preset name {rec.name!r} in import input ({seen_names[rec.name]} and {label})"
            )
        seen_names[rec.name] = label
        records.append(rec)
    return records


def load_presets_from_paths(
    paths: list[Path],
    *,
    validate_params: bool = True,
    max_total_bytes: int = MAX_ZIP_TOTAL_BYTES,
    max_presets: int = MAX_ZIP_ENTRIES,
) -> list[PresetRecord]:
    """Load one or more presets from JSON/Markdown/ZIP files or directories."""
    files: list[Path] = []
    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            raise PresetFormatError(f"Path not found: {p}")
        if p.is_dir():
            found = sorted(
                child for child in p.iterdir()
                if child.is_file() and child.suffix.lower() in (".md", ".markdown", ".json")
            )
            if not found:
                raise PresetFormatError(f"No .json or .md preset files found in directory: {p}")
            files.extend(found)
        else:
            files.append(p)

    records: list[PresetRecord] = []
    seen_names: dict[str, str] = {}
    batch_bytes = 0
    for f in files:
        size = f.stat().st_size
        with f.open("rb") as fh:
            head = fh.read(4)
        is_zip = f.suffix.lower() == ".zip" or any(head.startswith(prefix) for prefix in _ZIP_MAGIC_PREFIXES)
        size_cap = MAX_ZIP_ARCHIVE_BYTES if is_zip else MAX_ZIP_ENTRY_BYTES
        if size > size_cap:
            raise PresetFormatError(f"{f}: File exceeds maximum allowed size ({size_cap} bytes)")

        raw_bytes = f.read_bytes()
        if is_zip:
            remaining_bytes = max(0, max_total_bytes - batch_bytes)
            zip_entries = extract_zip_preset_entries(
                raw_bytes,
                archive_name=f.name,
                max_total_bytes=remaining_bytes,
            )
            batch_bytes += sum(len(text.encode("utf-8")) for _, text in zip_entries)
            if batch_bytes > max_total_bytes:
                raise PresetFormatError(
                    f"Import batch exceeds maximum total size ({max_total_bytes} bytes)"
                )
            batch_pairs = [
                (
                    f"{f.name}:{entry_path}",
                    _parse_entry_with_label(
                        text,
                        entry_path=entry_path,
                        label=f"{f}:{entry_path}",
                        validate_params=validate_params,
                    ),
                )
                for entry_path, text in zip_entries
            ]
        else:
            batch_bytes += len(raw_bytes)
            if batch_bytes > max_total_bytes:
                raise PresetFormatError(
                    f"Import batch exceeds maximum total size ({max_total_bytes} bytes)"
                )
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise PresetFormatError(f"{f}: File is not valid UTF-8 ({exc})") from None
            try:
                rec = _parse_single_preset_text(text, filename=f.name, validate_params=validate_params)
            except PresetFormatError as exc:
                raise PresetFormatError(f"{f}: {exc}") from None
            batch_pairs = [(f.name, rec)]

        for source_label, rec in batch_pairs:
            if len(records) + 1 > max_presets:
                raise PresetFormatError(
                    f"Import batch exceeds maximum preset count ({max_presets})"
                )
            if rec.name in seen_names:
                raise PresetFormatError(
                    f"Duplicate preset name {rec.name!r} in import input "
                    f"({seen_names[rec.name]} and {source_label})"
                )
            seen_names[rec.name] = source_label
            records.append(rec)

    if not records:
        raise PresetFormatError("No presets found in input")
    return records


def _parse_entry_with_label(
    text: str,
    *,
    entry_path: str,
    label: str,
    validate_params: bool,
) -> PresetRecord:
    try:
        return _parse_single_preset_text(text, filename=entry_path, validate_params=validate_params)
    except PresetFormatError as exc:
        raise PresetFormatError(f"{label}: {exc}") from None


# ---------------------------------------------------------------------------
# Diffing & Import Planning
# ---------------------------------------------------------------------------


def _param_values_equal(a: Any, b: Any) -> bool:
    # In Python, True == 1 and False == 0; treat bool as distinct from int/float.
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def _media_fingerprint(blocks: Any) -> list[str]:
    import base64
    import hashlib

    out: list[str] = []
    for b in (blocks or []):
        src = b.get("source") if isinstance(b, dict) else None
        if not isinstance(src, dict):
            continue
        if isinstance(src.get("media_id"), str) and src["media_id"]:
            out.append(f"sha256:{src['media_id']}")
        elif src.get("type") == "base64" and isinstance(src.get("data"), str):
            try:
                digest = hashlib.sha256(base64.b64decode(src["data"])).hexdigest()
                out.append(f"sha256:{digest}")
            except Exception:
                out.append(f"b64:{len(src['data'])}")
        elif src.get("type") == "url" and isinstance(src.get("url"), str):
            out.append(f"url:{src['url']}")
    return out


def diff_preset(existing: dict[str, Any], incoming: PresetRecord) -> tuple[bool, tuple[ParamDiff, ...], bool, tuple[str, ...]]:
    """Compute param and system_prompt diffs between stored and incoming presets."""
    old_params = {k: v for k, v in (existing.get("params") or {}).items() if v is not None}
    new_params = {k: v for k, v in incoming.params.items() if v is not None}

    param_diffs: list[ParamDiff] = []
    for key in sorted(set(old_params) | set(new_params)):
        in_old = key in old_params
        in_new = key in new_params
        if not in_old and in_new:
            param_diffs.append(ParamDiff(key=key, before=None, after=new_params[key], kind="added"))
        elif in_old and not in_new:
            param_diffs.append(ParamDiff(key=key, before=old_params[key], after=None, kind="removed"))
        elif not _param_values_equal(old_params[key], new_params[key]):
            param_diffs.append(ParamDiff(key=key, before=old_params[key], after=new_params[key], kind="changed"))

    old_prompt = normalize_prompt(existing.get("system_prompt"))
    new_prompt = incoming.system_prompt
    prompt_changed = old_prompt != new_prompt
    prompt_diff: list[str] = []
    if prompt_changed:
        old_lines = (old_prompt or "").splitlines()
        new_lines = (new_prompt or "").splitlines()
        prompt_diff = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile="before (stored)",
                tofile="after (incoming)",
                lineterm="",
                n=3,
            )
        )

    media_changed = (
        incoming.system_media is not None
        and _media_fingerprint(existing.get("system_media")) != _media_fingerprint(incoming.system_media)
    )
    existing_mode = existing.get("prompt_mode") or "replace"
    mode_changed = existing_mode != (incoming.prompt_mode or "replace")
    existing_comp = tuple(existing.get("composition") or ())
    incoming_comp = tuple(incoming.composition or ())
    comp_changed = existing_comp != incoming_comp
    existing_tags = tuple(existing.get("tags") or ())
    incoming_tags = tuple(incoming.tags or ())
    tags_changed = existing_tags != incoming_tags
    existing_desc = normalize_description(existing.get("description"))
    incoming_desc = normalize_description(incoming.description)
    desc_changed = existing_desc != incoming_desc
    changed = bool(param_diffs or prompt_changed or media_changed or mode_changed or comp_changed or tags_changed or desc_changed)
    return changed, tuple(param_diffs), prompt_changed, tuple(prompt_diff)


def plan_import(incoming: list[PresetRecord], existing_presets: list[dict[str, Any]]) -> ImportPlan:
    by_name = {p["name"]: p for p in existing_presets}
    items: list[ImportItem] = []
    for rec in incoming:
        cur = by_name.get(rec.name)
        if cur is None:
            items.append(ImportItem(incoming=rec, existing=None, changed=True))
        else:
            changed, p_diffs, prompt_changed, prompt_diff = diff_preset(cur, rec)
            media_changed = (
                rec.system_media is not None
                and _media_fingerprint(cur.get("system_media")) != _media_fingerprint(rec.system_media)
            )
            mode_changed = (cur.get("prompt_mode") or "replace") != (rec.prompt_mode or "replace")
            comp_changed = tuple(cur.get("composition") or ()) != tuple(rec.composition or ())
            tags_changed = tuple(cur.get("tags") or ()) != tuple(rec.tags or ())
            desc_changed = normalize_description(cur.get("description")) != normalize_description(rec.description)
            items.append(
                ImportItem(
                    incoming=rec,
                    existing=cur,
                    changed=changed,
                    param_diffs=p_diffs,
                    prompt_diff=prompt_diff,
                    prompt_changed=prompt_changed,
                    media_changed=media_changed,
                    prompt_mode_changed=mode_changed,
                    composition_changed=comp_changed,
                    tags_changed=tags_changed,
                    description_changed=desc_changed,
                )
            )
    return ImportPlan(items=tuple(items))


def format_item_diff(item: ImportItem) -> str:
    """Human-readable before/after diff for one existing preset."""
    lines: list[str] = [f"=== {item.incoming.name} (existing -> incoming) ==="]
    if not item.changed:
        lines.append("  (no differences)")
        return "\n".join(lines)

    if item.prompt_mode_changed:
        old_mode = (item.existing or {}).get("prompt_mode") or "replace"
        lines.append(f"Prompt mode: {old_mode} -> {item.incoming.prompt_mode}")

    if item.composition_changed:
        old_comp = list((item.existing or {}).get("composition") or [])
        new_comp = list(item.incoming.composition or [])
        lines.append(f"Composition: {old_comp} -> {new_comp}")

    if item.tags_changed:
        old_tags = list((item.existing or {}).get("tags") or [])
        new_tags = list(item.incoming.tags or [])
        lines.append(f"Tags: {old_tags} -> {new_tags}")

    if item.description_changed:
        old_desc = normalize_description((item.existing or {}).get("description"))
        new_desc = normalize_description(item.incoming.description)
        lines.append(f"Description: {old_desc!r} -> {new_desc!r}")

    if item.param_diffs:
        lines.append("Params:")
        for d in item.param_diffs:
            if d.kind == "added":
                lines.append(f"  + {d.key}: {json.dumps(d.after)}")
            elif d.kind == "removed":
                lines.append(f"  - {d.key}: {json.dumps(d.before)}")
            else:
                lines.append(f"  - {d.key}: {json.dumps(d.before)}")
                lines.append(f"  + {d.key}: {json.dumps(d.after)}")

    if item.prompt_changed:
        lines.append("System prompt:")
        for dl in item.prompt_diff:
            lines.append(f"  {dl}")

    if item.media_changed:
        old_n = len((item.existing or {}).get("system_media") or [])
        new_n = len(item.incoming.system_media or ())
        lines.append(f"System media: {old_n} image(s) -> {new_n} image(s)")

    return "\n".join(lines)


def format_combined_diffs(plan: ImportPlan) -> str:
    """Combined diff view across all existing presets in a bulk import."""
    blocks = [format_item_diff(it) for it in plan.existing_items]
    return "\n\n".join(blocks)
