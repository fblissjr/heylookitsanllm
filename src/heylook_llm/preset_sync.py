# src/heylook_llm/preset_sync.py
"""Reusable client preset sync engine for `heylook presets sync`.

Zero MLX/torch imports (stdlib + ``preset_io.py``). Syncs tracked system-prompt
files (raw ``.md``, frontmatter ``.md``, ``.json``, ``.zip``, directories, or
``.toml``/``.json`` manifests) against a running ``heylookllm`` server or local
SQLite store.

Design guarantees:
1. **Insert-only by default**: ``--apply`` creates missing presets (``POST``)
   and skips existing ones (``skip_existing``) unless ``--overwrite`` is passed.
2. **Never strips remote sampler keys**: ``PUT`` sends only ``system_prompt``
   unless ``--sync-params`` or ``--reset-params`` is explicitly passed, so
   remote sampler overrides (including ``layer_contrast``)
   and ``heylook``'s sparse-preset cascade stay intact.
3. **Composable Markdown block insertion**: inject one or more reusable ``.md``
   snippets between paragraphs/sections using explicit markers
   (``--insert-marker``), regex anchors (``--insert-after`` / ``--insert-before``),
   positional anchors (``top`` / ``bottom`` / ``after-first``), or inline
   targeted specs (``after:^## Rules=extra.md``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import json
from pathlib import Path
import re
import tomllib
from typing import Any, Literal, Sequence

from heylook_llm.db import compute_prompt_sha256
from heylook_llm.preset_io import (
    ParamDiff,
    PresetFormatError,
    PresetRecord,
    _media_fingerprint,
    diff_preset,
    load_presets_from_paths,
    normalize_composition,
    normalize_external_key,
    normalize_params,
    normalize_prompt,
    normalize_prompt_mode,
    normalize_tags,
    parse_preset_markdown,
    serialize_preset_json,
    serialize_preset_markdown,
)


class SyncConflictError(ValueError):
    """Raised when incoming sync items collide on external_key or name."""

InsertMode = Literal["marker", "after", "before", "top", "bottom", "after-first"]
FallbackPosition = Literal["top", "bottom", "after-first"]

_FENCED_TEXT_RE = re.compile(r"```text\s*\n(.*?)```", re.DOTALL)
_INLINE_SPEC_RE = re.compile(
    r"^(?P<mode>marker|after|before|top|bottom|after-first)(?::(?P<pattern>[^=]+))?=(?P<path>.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InsertRule:
    """One Markdown snippet injection rule applied to synced system prompts."""

    mode: InsertMode
    content: str
    source_path: str
    pattern: str | None = None
    fallback: FallbackPosition = "after-first"


@dataclass(frozen=True)
class SyncPresetEntry:
    """One local preset entry resolved from a manifest or direct file path."""

    name: str
    target_name: str
    system_prompt: str | None
    params: dict[str, Any] = field(default_factory=dict)
    group: str = ""
    description: str = ""
    source_path: Path | None = None
    source_label: str = ""
    source_kind: Literal["raw_md", "frontmatter_md", "json", "zip"] = "raw_md"
    fenced_block_index: int | None = None
    has_insert_rules: bool = False
    has_explicit_params: bool = False
    external_key: str | None = None
    prompt_mode: str | None = None
    system_media: tuple[dict[str, Any], ...] | None = None
    composition: tuple[str, ...] | None = None
    tags: tuple[str, ...] | None = None


@dataclass
class SyncAction:
    """Planned or applied push sync action for one preset."""

    entry: SyncPresetEntry
    action: Literal["create", "update", "skip_existing", "unchanged"]
    remote_id: str | None
    old_system_prompt: str | None
    new_system_prompt: str | None
    old_params: dict[str, Any]
    new_params: dict[str, Any]
    update_params: bool
    prompt_changed: bool
    param_diffs: tuple[ParamDiff, ...] = ()
    prompt_diff: tuple[str, ...] = ()
    effective_name: str = ""
    stamp_external_key: str | None = None
    old_prompt_mode: str = "replace"
    new_prompt_mode: str = "replace"
    update_prompt_mode: bool = False
    old_composition: tuple[str, ...] | None = None
    new_composition: tuple[str, ...] | None = None
    update_composition: bool = False
    old_tags: tuple[str, ...] = ()
    new_tags: tuple[str, ...] = ()
    update_tags: bool = False
    old_description: str | None = None
    new_description: str | None = None
    update_description: bool = False
    update_media: bool = False
    media_changed: bool = False
    remote_prompt_sha256: str | None = None
    remote_seeded_sha256: str | None = None
    new_prompt_sha256: str | None = None
    matched_by: Literal["external_key", "name", "none"] = "none"


@dataclass
class PullAction:
    """Planned or applied pull action (remote heylook preset -> local file)."""

    entry: SyncPresetEntry
    action: Literal["update_local", "unchanged", "missing_remote", "unwritable"]
    reason: str = ""
    remote_id: str | None = None
    old_system_prompt: str | None = None
    new_system_prompt: str | None = None
    prompt_diff: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Markdown block insertion
# ---------------------------------------------------------------------------


def read_insert_markdown(path: str | Path) -> str:
    """Read and normalize a Markdown snippet file for prompt injection."""
    fp = Path(path).expanduser()
    if not fp.is_file():
        raise PresetFormatError(f"Insert markdown file not found: {path}")
    text = fp.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise PresetFormatError(f"Insert markdown file is empty: {path}")
    return text


def parse_insert_rule(
    spec: str,
    *,
    default_mode: InsertMode = "after-first",
    default_pattern: str | None = None,
    default_fallback: FallbackPosition = "after-first",
    base_dir: Path | None = None,
) -> InsertRule:
    """Parse one ``--insert-md`` argument into a validated ``InsertRule``.

    Accepts either a plain file path (inheriting ``default_mode`` /
    ``default_pattern``) or an inline targeted spec:
      - ``marker:<!-- INSERT -->=snippet.md``
      - ``after:^## Rules=snippet.md``
      - ``before:^## Output=snippet.md``
      - ``top=snippet.md`` / ``bottom=snippet.md`` / ``after-first=snippet.md``
    """
    raw = spec.strip()
    if not raw:
        raise PresetFormatError("Empty --insert-md specification")

    mode: InsertMode = default_mode
    pattern: str | None = default_pattern
    path_str = raw

    m = _INLINE_SPEC_RE.match(raw)
    if m:
        parsed_mode = m.group("mode").lower()
        parsed_pat = m.group("pattern")
        path_str = m.group("path").strip()
        if parsed_mode in ("marker", "after", "before"):
            if not parsed_pat:
                raise PresetFormatError(
                    f"--insert-md mode '{parsed_mode}' requires a pattern: '{parsed_mode}:<pattern>=<path>'"
                )
            mode = parsed_mode  # type: ignore[assignment]
            pattern = parsed_pat
        else:
            if parsed_pat:
                raise PresetFormatError(
                    f"--insert-md mode '{parsed_mode}' does not take a pattern: use '{parsed_mode}=<path>'"
                )
            mode = parsed_mode  # type: ignore[assignment]
            pattern = None

    if mode in ("after", "before") and pattern:
        try:
            re.compile(pattern, re.IGNORECASE | re.MULTILINE)
        except re.error as exc:
            raise PresetFormatError(f"Invalid regex in --insert-md ({pattern!r}): {exc}") from None

    fp = Path(path_str).expanduser()
    if not fp.is_absolute() and base_dir is not None and not fp.is_file():
        candidate = base_dir / fp
        if candidate.is_file():
            fp = candidate

    content = read_insert_markdown(fp)
    return InsertRule(
        mode=mode,
        content=content,
        source_path=str(fp),
        pattern=pattern,
        fallback=default_fallback,
    )


def _insert_at_position(paragraphs: list[str], block: str, position: FallbackPosition) -> list[str]:
    out = list(paragraphs)
    if position == "top":
        out.insert(0, block)
    elif position == "bottom":
        out.append(block)
    else:
        # after-first
        out.insert(min(1, len(out)), block)
    return out


def apply_insert_rule(
    system_prompt: str | None,
    rule: InsertRule,
    *,
    strict: bool = False,
) -> str:
    """Apply a single ``InsertRule`` to ``system_prompt`` with clean blank-line padding."""
    block = rule.content.replace("\r\n", "\n").replace("\r", "\n").strip()
    base = (system_prompt or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not block:
        return base
    if not base:
        if strict and rule.mode in ("marker", "after", "before"):
            raise PresetFormatError(
                f"Cannot match insert rule ({rule.mode}: {rule.pattern!r}) against empty prompt"
            )
        return block

    if rule.mode == "marker":
        assert rule.pattern is not None
        if rule.pattern in base:
            idx = base.index(rule.pattern)
            before = base[:idx].rstrip()
            after = base[idx + len(rule.pattern) :].lstrip()
            parts = [p for p in (before, block, after) if p]
            return "\n\n".join(parts)
        if strict:
            raise PresetFormatError(
                f"Insert marker {rule.pattern!r} not found in system prompt (source: {rule.source_path})"
            )
        paragraphs = re.split(r"\n{2,}", base)
        return "\n\n".join(_insert_at_position(paragraphs, block, rule.fallback))

    paragraphs = re.split(r"\n{2,}", base)
    if rule.mode in ("after", "before"):
        assert rule.pattern is not None
        regex = re.compile(rule.pattern, re.IGNORECASE | re.MULTILINE)
        target_idx = next((i for i, p in enumerate(paragraphs) if regex.search(p)), None)
        if target_idx is None:
            if strict:
                raise PresetFormatError(
                    f"Insert regex {rule.pattern!r} matched no paragraph (source: {rule.source_path})"
                )
            return "\n\n".join(_insert_at_position(paragraphs, block, rule.fallback))
        insert_at = target_idx + 1 if rule.mode == "after" else target_idx
        paragraphs.insert(insert_at, block)
        return "\n\n".join(paragraphs)

    return "\n\n".join(_insert_at_position(paragraphs, block, rule.mode))


def apply_insert_rules(
    system_prompt: str | None,
    rules: Sequence[InsertRule],
    *,
    strict: bool = False,
) -> str | None:
    if not rules:
        return normalize_prompt(system_prompt)
    result: str | None = system_prompt
    for rule in rules:
        result = apply_insert_rule(result, rule, strict=strict)
    return normalize_prompt(result)


# ---------------------------------------------------------------------------
# Catalog / Manifest loading
# ---------------------------------------------------------------------------


def format_target_name(name: str, prefix: str = "") -> str:
    """Apply an optional namespace prefix idempotently (never double-prefixes)."""
    clean_name = name.strip()
    clean_prefix = prefix.strip()
    if not clean_prefix:
        return clean_name
    if clean_name.lower().startswith(clean_prefix.lower()):
        return clean_name
    return f"{clean_prefix}{clean_name}"


def _has_yaml_frontmatter(text: str) -> bool:
    norm = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    return norm.startswith("---\n") and ("\n---\n" in norm[4:] or norm[4:].endswith("\n---"))


def _frontmatter_declares_key(text: str, key: str) -> bool:
    norm = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not norm.startswith("---\n"):
        return False
    end = norm.find("\n---\n", 4)
    header = norm[4:end] if end != -1 else (norm[4:-4] if norm[4:].endswith("\n---") else "")
    return bool(re.search(rf"(?m)^{re.escape(key)}\s*:", header))


def _frontmatter_declares_params(text: str) -> bool:
    return _frontmatter_declares_key(text, "params")


def _read_fenced_block(raw_text: str, index: int, *, label: str) -> str:
    blocks = [m.group(1).strip() for m in _FENCED_TEXT_RE.finditer(raw_text)]
    if index < 0 or index >= len(blocks):
        raise PresetFormatError(
            f"{label}: expected ```text block index {index}, found {len(blocks)}"
        )
    return blocks[index]


def _is_manifest_file(path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix == ".toml":
        return True
    if suffix == ".json":
        try:
            raw = json.loads(path.read_text(encoding="utf-8").lstrip("\ufeff"))
        except Exception:
            return False
        return isinstance(raw, dict) and isinstance(raw.get("presets"), list) and "name" not in raw
    return False


def _load_manifest_entries(
    manifest_path: Path,
    *,
    cli_prefix: str | None,
    cli_insert_rules: Sequence[InsertRule],
    insert_strict: bool,
) -> list[SyncPresetEntry]:
    suffix = manifest_path.suffix.lower()
    base_dir = manifest_path.parent
    try:
        if suffix == ".toml":
            data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            data = json.loads(manifest_path.read_text(encoding="utf-8").lstrip("\ufeff"))
    except Exception as exc:
        raise PresetFormatError(f"Failed to parse manifest {manifest_path}: {exc}") from None

    if not isinstance(data, dict) or not isinstance(data.get("presets"), list):
        raise PresetFormatError(f"Manifest {manifest_path} must define a 'presets' list")

    manifest_prefix = str(data.get("prefix") or "").strip()
    eff_prefix = manifest_prefix if cli_prefix is None else cli_prefix.strip()
    default_params = normalize_params(data.get("default_params"), validate=True)

    entries: list[SyncPresetEntry] = []
    for idx, item in enumerate(data["presets"]):
        if not isinstance(item, dict):
            raise PresetFormatError(f"{manifest_path}: presets[{idx}] must be a table/object")
        raw_name = str(item.get("name") or "").strip()
        raw_path = str(item.get("path") or "").strip()
        if not raw_name:
            raise PresetFormatError(f"{manifest_path}: presets[{idx}] missing non-empty 'name'")
        if not raw_path:
            raise PresetFormatError(f"{manifest_path}: presets[{idx}] ({raw_name!r}) missing 'path'")

        fp = Path(raw_path).expanduser()
        if not fp.is_absolute():
            fp = (base_dir / fp).resolve()
        if not fp.is_file():
            raise PresetFormatError(f"{manifest_path}: prompt file not found for {raw_name!r}: {raw_path}")

        fenced_idx = item.get("fenced_block_index")
        if fenced_idx is not None:
            if isinstance(fenced_idx, bool) or not isinstance(fenced_idx, int):
                raise PresetFormatError(f"{manifest_path}: fenced_block_index for {raw_name!r} must be an integer")

        raw_text = fp.read_text(encoding="utf-8")
        file_params: dict[str, Any] = {}
        file_has_params = False
        file_external_key: str | None = None
        file_prompt_mode: str | None = None
        file_system_media: tuple[dict[str, Any], ...] | None = None
        file_composition: tuple[str, ...] | None = None
        file_tags: tuple[str, ...] | None = None
        source_kind: Literal["raw_md", "frontmatter_md", "json", "zip"] = "raw_md"
        if fenced_idx is not None:
            prompt_text: str | None = _read_fenced_block(raw_text, fenced_idx, label=str(fp))
        elif fp.suffix.lower() == ".json":
            rec = load_presets_from_paths([fp], validate_params=True)[0]
            prompt_text = rec.system_prompt
            file_params = dict(rec.params)
            file_has_params = True
            file_external_key = rec.external_key
            file_prompt_mode = rec.prompt_mode
            file_system_media = rec.system_media
            file_composition = rec.composition
            file_tags = rec.tags
            source_kind = "json"
        elif _has_yaml_frontmatter(raw_text):
            rec = parse_preset_markdown(raw_text, fallback_name=raw_name, validate_params=True)
            prompt_text = rec.system_prompt
            file_params = dict(rec.params)
            file_has_params = _frontmatter_declares_params(raw_text) or bool(file_params)
            file_external_key = rec.external_key
            file_prompt_mode = rec.prompt_mode
            file_system_media = rec.system_media
            file_composition = (
                ()
                if (rec.composition is None and _frontmatter_declares_key(raw_text, "composition"))
                else rec.composition
            )
            file_tags = (
                rec.tags
                if (_frontmatter_declares_key(raw_text, "tags") or rec.tags)
                else None
            )
            source_kind = "frontmatter_md"
        else:
            prompt_text = normalize_prompt(raw_text.strip())
            source_kind = "raw_md"

        entry_rules: list[InsertRule] = []
        raw_entry_inserts = item.get("insert_md")
        if isinstance(raw_entry_inserts, str) and raw_entry_inserts.strip():
            entry_rules.append(parse_insert_rule(raw_entry_inserts, base_dir=base_dir))
        elif isinstance(raw_entry_inserts, list):
            for spec in raw_entry_inserts:
                entry_rules.append(parse_insert_rule(str(spec), base_dir=base_dir))
        all_rules = [*entry_rules, *cli_insert_rules]
        prompt_text = apply_insert_rules(prompt_text, all_rules, strict=insert_strict)

        explicit_params = normalize_params(item.get("params"), validate=True)
        merged_params = {**default_params, **file_params, **explicit_params}
        has_explicit_params = bool(
            file_has_params or "params" in item or "default_params" in data or merged_params
        )

        eff_external_key = (
            normalize_external_key(item.get("external_key"))
            if "external_key" in item
            else file_external_key
        )
        eff_prompt_mode = (
            normalize_prompt_mode(item.get("prompt_mode"))
            if "prompt_mode" in item
            else file_prompt_mode
        )
        if "composition" in item:
            norm_comp = normalize_composition(item.get("composition"))
            eff_composition = () if norm_comp is None else norm_comp
        else:
            eff_composition = file_composition
        eff_tags = (
            normalize_tags(item.get("tags"))
            if "tags" in item
            else file_tags
        )

        entries.append(
            SyncPresetEntry(
                name=raw_name,
                target_name=format_target_name(raw_name, eff_prefix),
                system_prompt=prompt_text,
                params=merged_params,
                group=str(item.get("group") or "").strip(),
                description=str(item.get("description") or "").strip(),
                source_path=fp,
                source_label=raw_path,
                source_kind=source_kind,
                fenced_block_index=fenced_idx,
                has_insert_rules=bool(all_rules),
                has_explicit_params=has_explicit_params,
                external_key=eff_external_key,
                prompt_mode=eff_prompt_mode,
                system_media=file_system_media,
                composition=eff_composition,
                tags=eff_tags,
            )
        )
    return entries


def _load_direct_file_entries(
    path: Path,
    *,
    prefix: str,
    insert_rules: Sequence[InsertRule],
    insert_strict: bool,
    recursive: bool,
) -> list[SyncPresetEntry]:
    if not path.exists():
        raise PresetFormatError(f"Path not found: {path}")

    files: list[Path]
    if path.is_dir():
        pattern = "**/*" if recursive else "*"
        files = sorted(
            p for p in path.glob(pattern)
            if p.is_file() and p.suffix.lower() in (".md", ".markdown", ".json")
        )
        if not files:
            raise PresetFormatError(f"No .md or .json preset files found in directory: {path}")
    else:
        files = [path]

    entries: list[SyncPresetEntry] = []
    for f in files:
        if f.suffix.lower() == ".zip":
            recs = load_presets_from_paths([f], validate_params=True)
            for rec in recs:
                prompt_text = apply_insert_rules(rec.system_prompt, insert_rules, strict=insert_strict)
                entries.append(
                    SyncPresetEntry(
                        name=rec.name,
                        target_name=format_target_name(rec.name, prefix),
                        system_prompt=prompt_text,
                        params=dict(rec.params),
                        description=rec.description or "",
                        source_path=None,
                        source_label=f"{f.name}:{rec.name}",
                        source_kind="zip",
                        has_insert_rules=bool(insert_rules),
                        has_explicit_params=True,
                        external_key=rec.external_key,
                        prompt_mode=rec.prompt_mode,
                        system_media=rec.system_media,
                        composition=rec.composition,
                        tags=rec.tags,
                    )
                )
            continue

        is_json = f.suffix.lower() == ".json"
        if is_json:
            rec = load_presets_from_paths([f], validate_params=True)[0]
            has_fm = False
            has_explicit = True
            direct_comp = rec.composition
            direct_tags: tuple[str, ...] | None = rec.tags
        else:
            try:
                raw_text = f.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                raise PresetFormatError(f"{f}: {exc}") from None
            has_fm = _has_yaml_frontmatter(raw_text)
            rec = parse_preset_markdown(raw_text, fallback_name=f.stem, validate_params=True)
            has_explicit = bool((has_fm and _frontmatter_declares_params(raw_text)) or rec.params)
            direct_comp = (
                ()
                if (has_fm and rec.composition is None and _frontmatter_declares_key(raw_text, "composition"))
                else rec.composition
            )
            direct_tags = (
                rec.tags
                if (has_fm and (_frontmatter_declares_key(raw_text, "tags") or rec.tags))
                else None
            )
        prompt_text = apply_insert_rules(rec.system_prompt, insert_rules, strict=insert_strict)
        group = f.parent.name if path.is_dir() and f.parent != path else ""
        entries.append(
            SyncPresetEntry(
                name=rec.name,
                target_name=format_target_name(rec.name, prefix),
                system_prompt=prompt_text,
                params=dict(rec.params),
                group=group,
                description=rec.description or "",
                source_path=f.resolve(),
                source_label=str(f),
                source_kind="json" if is_json else ("frontmatter_md" if has_fm else "raw_md"),
                has_insert_rules=bool(insert_rules),
                has_explicit_params=has_explicit,
                external_key=rec.external_key,
                prompt_mode=rec.prompt_mode,
                system_media=rec.system_media,
                composition=direct_comp,
                tags=direct_tags,
            )
        )
    return entries


def load_sync_entries(
    paths: Sequence[Path],
    *,
    prefix: str | None = None,
    only: Sequence[str] | None = None,
    insert_rules: Sequence[InsertRule] = (),
    insert_strict: bool = False,
    recursive: bool = False,
) -> list[SyncPresetEntry]:
    """Load, compose, filter, and deduplicate preset entries for sync."""
    if not paths:
        raise PresetFormatError("Provide at least one manifest (.toml/.json), file, or directory")

    entries: list[SyncPresetEntry] = []
    for raw_p in paths:
        p = Path(raw_p).expanduser()
        if not p.exists():
            raise PresetFormatError(f"Path not found: {p}")
        if p.is_file() and _is_manifest_file(p):
            entries.extend(
                _load_manifest_entries(
                    p,
                    cli_prefix=prefix,
                    cli_insert_rules=insert_rules,
                    insert_strict=insert_strict,
                )
            )
        else:
            entries.extend(
                _load_direct_file_entries(
                    p,
                    prefix=(prefix or "").strip(),
                    insert_rules=insert_rules,
                    insert_strict=insert_strict,
                    recursive=recursive,
                )
            )

    if only:
        tokens = {
            tok.strip().lower()
            for item in only
            for tok in item.split(",")
            if tok.strip()
        }
        known = (
            {e.name.lower() for e in entries}
            | {e.target_name.lower() for e in entries}
            | {e.group.lower() for e in entries if e.group}
        )
        unknown = sorted(tokens - known)
        if unknown:
            raise PresetFormatError(
                f"Unknown --only selector(s) {unknown}; valid names/groups: {sorted(known)}"
            )
        entries = [
            e
            for e in entries
            if e.name.lower() in tokens
            or e.target_name.lower() in tokens
            or (e.group and e.group.lower() in tokens)
        ]

    if not entries:
        raise PresetFormatError("No preset entries matched")

    seen: dict[str, str] = {}
    for e in entries:
        key = e.target_name.lower()
        if key in seen:
            raise PresetFormatError(
                f"Duplicate target preset name {e.target_name!r} ({seen[key]} and {e.source_label})"
            )
        seen[key] = e.source_label

    return entries


# ---------------------------------------------------------------------------
# Push sync planning, orphan detection, and pull planning
# ---------------------------------------------------------------------------


def find_remote_preset(
    remote_presets: Sequence[dict[str, Any]],
    target_name: str,
    *,
    external_key: str | None = None,
) -> dict[str, Any] | None:
    """Match a remote preset by external_key first, then exact name, then case-insensitive name."""
    if external_key:
        for p in remote_presets:
            if p.get("external_key") == external_key:
                return p
    for p in remote_presets:
        if p.get("name") == target_name:
            return p
    low = target_name.lower()
    for p in remote_presets:
        if str(p.get("name") or "").lower() == low:
            return p
    return None


def plan_preset_sync(
    entries: Sequence[SyncPresetEntry],
    remote_presets: Sequence[dict[str, Any]],
    *,
    overwrite: bool = False,
    auto_update: bool = False,
    sync_params: bool = False,
    reset_params: bool = False,
) -> list[SyncAction]:
    """Plan idempotent create/update/skip_existing/unchanged actions.

    Matching order: ``external_key`` first (preserving any user-renamed ``name``),
    then ``name`` (exact, then case-insensitive). Raises ``SyncConflictError`` on
    duplicate keys/targets in the incoming batch or ``external_key`` collisions.
    """
    by_ext_key: dict[str, dict[str, Any]] = {
        str(p["external_key"]): p
        for p in remote_presets
        if p.get("external_key")
    }
    seen_batch_keys: set[str] = set()
    seen_remote_ids: set[str] = set()
    seen_new_names: set[str] = set()

    actions: list[SyncAction] = []

    for entry in entries:
        ext_key = entry.external_key.strip() if isinstance(entry.external_key, str) and entry.external_key.strip() else None
        if ext_key is not None:
            if ext_key in seen_batch_keys:
                raise SyncConflictError(f"Duplicate external_key in sync batch: {ext_key!r}")
            seen_batch_keys.add(ext_key)

        matched_by: Literal["external_key", "name", "none"] = "none"
        stamp_external_key: str | None = None
        remote: dict[str, Any] | None = None

        if ext_key is not None and ext_key in by_ext_key:
            remote = by_ext_key[ext_key]
            matched_by = "external_key"
        else:
            remote = find_remote_preset(remote_presets, entry.target_name)
            if remote is not None:
                matched_by = "name"
                if ext_key is not None:
                    remote_key = remote.get("external_key")
                    if remote_key is not None and remote_key != ext_key:
                        raise SyncConflictError(
                            f"Preset {remote.get('name')!r} already belongs to external_key "
                            f"{remote_key!r}; cannot claim external_key {ext_key!r}"
                        )
                    if remote_key is None:
                        stamp_external_key = ext_key

        if remote is not None:
            rid = str(remote.get("id") or "")
            if rid:
                if rid in seen_remote_ids:
                    raise SyncConflictError(
                        f"Multiple sync entries target the same preset {remote.get('name')!r} (id={rid})"
                    )
                seen_remote_ids.add(rid)
            effective_name = str(remote.get("name") or entry.target_name)
        else:
            effective_name = entry.target_name
            low_name = effective_name.lower()
            if low_name in seen_new_names:
                raise SyncConflictError(f"Duplicate new preset name in sync batch: {effective_name!r}")
            seen_new_names.add(low_name)

        old_sys = normalize_prompt((remote or {}).get("system_prompt"))
        old_params = {
            k: v for k, v in ((remote or {}).get("params") or {}).items() if v is not None
        }
        old_mode = str((remote or {}).get("prompt_mode") or "replace")
        raw_old_comp = (remote or {}).get("composition")
        old_comp: tuple[str, ...] | None = tuple(raw_old_comp) if raw_old_comp else None
        old_tags: tuple[str, ...] = tuple((remote or {}).get("tags") or ())
        raw_old_desc = (remote or {}).get("description")
        old_desc: str | None = (str(raw_old_desc).strip() or None) if raw_old_desc else None

        new_sys = normalize_prompt(entry.system_prompt)
        new_sha = compute_prompt_sha256(new_sys)
        entry_updates_params = bool(
            reset_params or (sync_params and (entry.has_explicit_params or bool(entry.params)))
        )
        entry_desc = (entry.description.strip() or None) if isinstance(entry.description, str) else None
        if remote is None:
            new_params = dict(entry.params)
            new_mode = entry.prompt_mode or "replace"
            new_comp: tuple[str, ...] | None = entry.composition if entry.composition else None
            new_tags: tuple[str, ...] = tuple(entry.tags) if entry.tags else ()
            new_desc: str | None = entry_desc
        else:
            new_params = dict(entry.params) if entry_updates_params else dict(old_params)
            new_mode = entry.prompt_mode if entry.prompt_mode is not None else old_mode
            if entry.composition is None:
                new_comp = old_comp
            else:
                new_comp = entry.composition if entry.composition else None
            if entry.tags is None:
                new_tags = old_tags
            else:
                new_tags = tuple(entry.tags)
            new_desc = entry_desc if entry_desc is not None else old_desc

        if remote is None:
            prompt_diff = tuple(
                difflib.unified_diff(
                    [],
                    (new_sys or "").splitlines(),
                    fromfile=f"remote/{effective_name} (new)",
                    tofile=f"local/{entry.source_label or effective_name}",
                    lineterm="",
                    n=3,
                )
            )
            param_diffs = tuple(
                ParamDiff(key=k, before=None, after=new_params[k], kind="added")
                for k in sorted(new_params)
            )
            actions.append(
                SyncAction(
                    entry=entry,
                    action="create",
                    remote_id=None,
                    old_system_prompt=None,
                    new_system_prompt=new_sys,
                    old_params={},
                    new_params=new_params,
                    update_params=True,
                    prompt_changed=new_sys is not None,
                    param_diffs=param_diffs,
                    prompt_diff=prompt_diff,
                    effective_name=effective_name,
                    stamp_external_key=ext_key,
                    old_prompt_mode="replace",
                    new_prompt_mode=new_mode,
                    update_prompt_mode=True,
                    old_composition=None,
                    new_composition=new_comp,
                    update_composition=new_comp is not None,
                    old_tags=(),
                    new_tags=new_tags,
                    update_tags=bool(new_tags),
                    old_description=None,
                    new_description=new_desc,
                    update_description=new_desc is not None,
                    update_media=entry.system_media is not None,
                    media_changed=bool(entry.system_media),
                    remote_prompt_sha256=None,
                    remote_seeded_sha256=None,
                    new_prompt_sha256=new_sha,
                    matched_by="none",
                )
            )
            continue

        old_sha = (
            remote.get("prompt_sha256")
            if "prompt_sha256" in remote
            else compute_prompt_sha256(old_sys)
        )
        old_seeded = remote.get("seeded_sha256")

        probe_rec = PresetRecord(
            name=effective_name,
            system_prompt=new_sys,
            params=new_params if entry_updates_params else old_params,
            system_media=entry.system_media,
            prompt_mode=new_mode,
            composition=new_comp,
            tags=new_tags,
            description=new_desc,
        )
        changed, p_diffs, prompt_changed, prompt_diff = diff_preset(remote, probe_rec)
        media_changed = (
            entry.system_media is not None
            and _media_fingerprint(remote.get("system_media")) != _media_fingerprint(entry.system_media)
        )
        mode_changed = old_mode != new_mode
        comp_changed = old_comp != new_comp
        tags_changed = old_tags != new_tags
        desc_changed = old_desc != new_desc

        if not changed:
            if stamp_external_key is not None:
                action: Literal["create", "update", "skip_existing", "unchanged"] = "update"
            else:
                action = "unchanged"
        else:
            can_auto_update = bool(
                auto_update
                and old_seeded is not None
                and old_sha == old_seeded
            )
            action = "update" if (overwrite or can_auto_update) else "skip_existing"

        actions.append(
            SyncAction(
                entry=entry,
                action=action,
                remote_id=str(remote["id"]) if remote.get("id") else None,
                old_system_prompt=old_sys,
                new_system_prompt=new_sys,
                old_params=old_params,
                new_params=new_params,
                update_params=entry_updates_params,
                prompt_changed=prompt_changed,
                param_diffs=p_diffs,
                prompt_diff=prompt_diff,
                effective_name=effective_name,
                stamp_external_key=stamp_external_key,
                old_prompt_mode=old_mode,
                new_prompt_mode=new_mode,
                update_prompt_mode=mode_changed,
                old_composition=old_comp,
                new_composition=new_comp,
                update_composition=comp_changed,
                old_tags=old_tags,
                new_tags=new_tags,
                update_tags=tags_changed,
                old_description=old_desc,
                new_description=new_desc,
                update_description=desc_changed,
                update_media=media_changed,
                media_changed=media_changed,
                remote_prompt_sha256=old_sha,
                remote_seeded_sha256=old_seeded,
                new_prompt_sha256=new_sha,
                matched_by=matched_by,
            )
        )

    return actions


def format_sync_diff(act: SyncAction) -> str:
    """Format both param and system_prompt diffs for one SyncAction."""
    lines: list[str] = []
    if act.param_diffs:
        lines.append("  Params:")
        for d in act.param_diffs:
            if d.kind == "added":
                lines.append(f"    + {d.key}: {json.dumps(d.after)}")
            elif d.kind == "removed":
                lines.append(f"    - {d.key}: {json.dumps(d.before)}")
            else:
                lines.append(f"    - {d.key}: {json.dumps(d.before)}")
                lines.append(f"    + {d.key}: {json.dumps(d.after)}")
    if act.prompt_diff:
        lines.append("  System prompt:")
        for dl in act.prompt_diff:
            lines.append(f"    {dl}")
    return "\n".join(lines)


def find_orphan_presets(
    entries: Sequence[SyncPresetEntry],
    remote_presets: Sequence[dict[str, Any]],
    *,
    prefix: str,
) -> list[dict[str, Any]]:
    """Return remote presets matching ``prefix`` that are absent from ``entries``."""
    clean_prefix = prefix.strip()
    if not clean_prefix:
        return []
    low_prefix = clean_prefix.lower()
    planned_names = {e.target_name.lower() for e in entries}
    planned_keys = {e.external_key.lower() for e in entries if e.external_key}
    orphans: list[dict[str, Any]] = []
    for p in remote_presets:
        rname = str(p.get("name") or "").lower()
        if not rname.startswith(low_prefix):
            continue
        if rname in planned_names:
            continue
        rek = str(p.get("external_key") or "").strip().lower()
        if rek and rek in planned_keys:
            continue
        orphans.append(p)
    return orphans


def plan_preset_pull(
    entries: Sequence[SyncPresetEntry],
    remote_presets: Sequence[dict[str, Any]],
) -> list[PullAction]:
    """Plan pulling remote ``system_prompt`` edits back into local source files."""
    actions: list[PullAction] = []
    for entry in entries:
        remote = find_remote_preset(remote_presets, entry.target_name, external_key=entry.external_key)
        if remote is None:
            actions.append(
                PullAction(entry=entry, action="missing_remote", reason="preset not found on server")
            )
            continue
        if entry.source_path is None or entry.source_kind == "zip":
            actions.append(
                PullAction(
                    entry=entry,
                    action="unwritable",
                    reason="archive entries are read-only",
                    remote_id=str(remote.get("id") or ""),
                )
            )
            continue
        if entry.fenced_block_index is not None:
            actions.append(
                PullAction(
                    entry=entry,
                    action="unwritable",
                    reason="fenced_block_index entries cannot be safely rewritten automatically",
                    remote_id=str(remote.get("id") or ""),
                )
            )
            continue
        if entry.has_insert_rules:
            actions.append(
                PullAction(
                    entry=entry,
                    action="unwritable",
                    reason="cannot pull back into a prompt composed with --insert-md (would bake snippet into source)",
                    remote_id=str(remote.get("id") or ""),
                )
            )
            continue

        local_sys = normalize_prompt(entry.system_prompt)
        remote_sys = normalize_prompt(remote.get("system_prompt"))
        if local_sys == remote_sys:
            actions.append(
                PullAction(
                    entry=entry,
                    action="unchanged",
                    remote_id=str(remote.get("id") or ""),
                    old_system_prompt=local_sys,
                    new_system_prompt=remote_sys,
                )
            )
            continue

        diff_lines = tuple(
            difflib.unified_diff(
                (local_sys or "").splitlines(),
                (remote_sys or "").splitlines(),
                fromfile=f"local/{entry.source_label}",
                tofile=f"remote/{entry.target_name}",
                lineterm="",
                n=3,
            )
        )
        actions.append(
            PullAction(
                entry=entry,
                action="update_local",
                remote_id=str(remote.get("id") or ""),
                old_system_prompt=local_sys,
                new_system_prompt=remote_sys,
                prompt_diff=diff_lines,
            )
        )
    return actions


def apply_preset_pull(actions: Sequence[PullAction]) -> int:
    """Write ``update_local`` pull actions to disk, preserving each file's native format."""
    written = 0
    for act in actions:
        if act.action != "update_local" or act.entry.source_path is None:
            continue
        fp = act.entry.source_path
        if act.entry.source_kind == "json":
            rec = PresetRecord(
                name=act.entry.name,
                system_prompt=act.new_system_prompt,
                params=dict(act.entry.params),
                system_media=act.entry.system_media,
                external_key=act.entry.external_key,
                prompt_mode=act.entry.prompt_mode or "replace",
                composition=act.entry.composition,
                tags=act.entry.tags or (),
                description=act.entry.description or None,
            )
            fp.write_text(serialize_preset_json(rec), encoding="utf-8")
        elif act.entry.source_kind == "frontmatter_md":
            rec = PresetRecord(
                name=act.entry.name,
                system_prompt=act.new_system_prompt,
                params=dict(act.entry.params),
                system_media=act.entry.system_media,
                external_key=act.entry.external_key,
                prompt_mode=act.entry.prompt_mode or "replace",
                composition=act.entry.composition,
                tags=act.entry.tags or (),
                description=act.entry.description or None,
            )
            fp.write_text(serialize_preset_markdown(rec), encoding="utf-8")
        else:
            body = (act.new_system_prompt or "").rstrip()
            fp.write_text((body + "\n") if body else "", encoding="utf-8")
        written += 1
    return written
