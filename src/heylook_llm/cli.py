# src/heylook_llm/cli.py
"""Heylook command-line utility (`uv run heylook ...`).

Lightweight CLI (zero MLX/torch imports) for managing heylook resources such as
presets. Talks to a running heylookllm server over HTTP by default and falls
back to direct local SQLite access when the local server is not running (or
when `--db` is passed explicitly).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Protocol, Sequence, TextIO
import urllib.error
import urllib.parse
import urllib.request

from heylook_llm.preset_io import (
    ImportPlan,
    PresetFormatError,
    PresetRecord,
    format_combined_diffs,
    format_item_diff,
    load_presets_from_paths,
    plan_import,
    serialize_preset_json,
    serialize_preset_markdown,
    slugify_preset_name,
    unique_preset_filenames,
    write_presets_zip,
)

DEFAULT_SERVER_URL = "http://127.0.0.1:8000"
DEFAULT_API_KEY_PATH = Path.home() / ".heylook" / "api_key"


class PresetStore(Protocol):
    def list_presets(self) -> list[dict[str, Any]]: ...
    def create_preset(self, rec: PresetRecord) -> dict[str, Any]: ...
    def update_preset(self, preset_id: str, rec: PresetRecord) -> dict[str, Any]: ...


class StoreError(RuntimeError):
    """Raised on HTTP or SQLite failures when reading/writing presets."""


def _resolve_api_key(explicit: str | None) -> str | None:
    if explicit and explicit.strip():
        return explicit.strip()
    env_key = os.environ.get("HEYLOOK_API_KEY", "").strip()
    if env_key:
        return env_key
    key_file_env = os.environ.get("HEYLOOK_API_KEY_FILE", "").strip()
    key_path = Path(key_file_env).expanduser() if key_file_env else DEFAULT_API_KEY_PATH
    try:
        if key_path.is_file():
            content = key_path.read_text(encoding="utf-8").strip()
            if content:
                return content
    except OSError:
        pass
    return None


class _HttpPresetStore:
    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}{path}"
        headers = {"Accept": "application/json"}
        data: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        if self.api_key:
            headers["x-api-key"] = self.api_key
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            detail = exc.reason
            try:
                body = json.loads(exc.read().decode("utf-8"))
                if isinstance(body, dict):
                    detail = body.get("detail") or body.get("error", {}).get("message") or detail
            except Exception:
                pass
            if exc.code == 401:
                raise StoreError(
                    f"Authentication required by {self.base_url} (401). "
                    "Set HEYLOOK_API_KEY, pass --api-key, or configure ~/.heylook/api_key."
                ) from None
            raise StoreError(f"HTTP {exc.code} on {method} {path}: {detail}") from None
        except urllib.error.URLError as exc:
            raise ConnectionError(f"Cannot reach {self.base_url}: {exc.reason}") from exc

    def list_presets(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/v1/presets")
        return list((data or {}).get("presets", []))

    def create_preset(self, rec: PresetRecord) -> dict[str, Any]:
        body: dict[str, Any] = {
            "name": rec.name,
            "system_prompt": rec.system_prompt,
            "params": rec.params,
        }
        if rec.system_media is not None:
            body["system_media"] = list(rec.system_media)
        if rec.external_key is not None:
            body["external_key"] = rec.external_key
        if rec.prompt_mode and rec.prompt_mode != "replace":
            body["prompt_mode"] = rec.prompt_mode
        if rec.composition is not None:
            body["composition"] = list(rec.composition)
        if rec.tags:
            body["tags"] = list(rec.tags)
        if rec.description is not None:
            body["description"] = rec.description
        return self._request("POST", "/v1/presets", body)

    def update_preset(self, preset_id: str, rec: PresetRecord) -> dict[str, Any]:
        body: dict[str, Any] = {
            "system_prompt": rec.system_prompt,
            "params": rec.params,
            "prompt_mode": rec.prompt_mode or "replace",
            "composition": list(rec.composition) if rec.composition else None,
            "tags": list(rec.tags),
            "description": rec.description,
        }
        if rec.system_media is not None:
            body["system_media"] = list(rec.system_media)
        if rec.external_key is not None:
            body["external_key"] = rec.external_key
        return self._request(
            "PUT",
            f"/v1/presets/{urllib.parse.quote(preset_id, safe='')}",
            body,
        )

    def update_preset_prompt(self, preset_id: str, system_prompt: str | None) -> dict[str, Any]:
        return self._request(
            "PUT",
            f"/v1/presets/{urllib.parse.quote(preset_id, safe='')}",
            {"system_prompt": system_prompt},
        )

    def warm_preset_snapshot(self, preset_id: str, model_id: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/v1/presets/{urllib.parse.quote(preset_id, safe='')}/snapshot",
            {"model_id": model_id},
        )

    def create_message(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/v1/messages", payload)

    def list_models(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/v1/models")
        return list((data or {}).get("data", []))


class _SQLitePresetStore:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = db_path

    def _run(self, fn):
        from heylook_llm import db

        async def _inner():
            conn = await db.get_connection(path=self.db_path)
            try:
                return await fn(db, conn)
            finally:
                await conn.close()

        try:
            return asyncio.run(_inner())
        except Exception as exc:
            raise StoreError(f"SQLite error: {exc}") from None

    def list_presets(self) -> list[dict[str, Any]]:
        return self._run(lambda db, conn: db.list_presets(conn))

    def create_preset(self, rec: PresetRecord) -> dict[str, Any]:
        media = list(rec.system_media) if rec.system_media is not None else None
        return self._run(
            lambda db, conn: db.create_preset(
                conn,
                name=rec.name,
                description=rec.description,
                system_prompt=rec.system_prompt,
                params=rec.params,
                system_media=media,
                external_key=rec.external_key,
                prompt_mode=rec.prompt_mode or "replace",
                composition=list(rec.composition) if rec.composition else None,
                tags=list(rec.tags) if rec.tags else None,
            )
        )

    def update_preset(self, preset_id: str, rec: PresetRecord) -> dict[str, Any]:
        extra: dict[str, Any] = {
            "prompt_mode": rec.prompt_mode or "replace",
            "composition": list(rec.composition) if rec.composition else None,
            "tags": list(rec.tags),
            "description": rec.description,
        }
        if rec.system_media is not None:
            extra["system_media"] = list(rec.system_media)
        if rec.external_key is not None:
            extra["external_key"] = rec.external_key

        async def _op(db, conn):
            prev = await db.get_preset(conn, preset_id)
            updated = await db.update_preset(
                conn,
                preset_id,
                system_prompt=rec.system_prompt,
                params=rec.params,
                **extra,
            )
            return prev, updated

        prev, updated = self._run(_op)
        if updated is not None:
            prev_params = (prev or {}).get("params") or {}
            new_params = updated.get("params") or {}
            thinking_changed = any(
                prev_params.get(k) != new_params.get(k)
                for k in ("enable_thinking", "reasoning_effort", "preserve_thinking")
            )
            if (
                prev is None
                or prev.get("system_prompt") != updated.get("system_prompt")
                or prev.get("system_media") != updated.get("system_media")
                or prev.get("composition") != updated.get("composition")
                or thinking_changed
            ):
                from heylook_llm import preset_snapshots

                preset_snapshots.delete_preset_snapshots(updated["id"])
        return updated

    def update_preset_prompt(self, preset_id: str, system_prompt: str | None) -> dict[str, Any]:
        updated = self._run(
            lambda db, conn: db.update_preset(conn, preset_id, system_prompt=system_prompt)
        )
        if updated is not None:
            from heylook_llm import preset_snapshots

            preset_snapshots.delete_preset_snapshots(updated["id"])
        return updated


def _open_store(
    *,
    server: str | None,
    api_key: str | None,
    db_path: str | None,
    err: TextIO,
) -> tuple[PresetStore, list[dict[str, Any]]]:
    """Connect to either the HTTP server or local SQLite and load current presets."""
    if db_path:
        store: PresetStore = _SQLitePresetStore(db_path)
        return store, store.list_presets()

    env_server = os.environ.get("HEYLOOK_SERVER", "").strip()
    url = (server or env_server or DEFAULT_SERVER_URL).rstrip("/")
    resolved_key = _resolve_api_key(api_key)
    http_store = _HttpPresetStore(url, api_key=resolved_key)
    try:
        return http_store, http_store.list_presets()
    except ConnectionError as exc:
        if server or env_server:
            raise StoreError(str(exc)) from None
        # Default local server is not running: fall back cleanly to local SQLite.
        print(f"Note: server not reachable at {url}; using local SQLite store.", file=err)
        local_store = _SQLitePresetStore(None)
        return local_store, local_store.list_presets()


def _resolve_export_format(fmt: str | None, out_path: Path | None) -> str:
    if fmt:
        return "md" if fmt in ("md", "markdown") else "json"
    if out_path is not None:
        suffix = out_path.suffix.lower()
        if suffix in (".md", ".markdown"):
            return "md"
        if suffix == ".json":
            return "json"
    return "json"


def _cmd_presets_list(
    presets: list[dict[str, Any]],
    *,
    out: TextIO,
) -> int:
    if not presets:
        print("No presets saved.", file=out)
        return 0
    for p in presets:
        prompt = p.get("system_prompt")
        prompt_desc = f"{len(prompt)} chars" if prompt else "settings only"
        params = p.get("params") or {}
        params_desc = ", ".join(f"{k}={v}" for k, v in sorted(params.items())) or "no pinned params"
        print(f"{p['name']}  ({prompt_desc}; {params_desc})", file=out)
    return 0


def _cmd_presets_export(
    args: argparse.Namespace,
    presets: list[dict[str, Any]],
    *,
    out: TextIO,
    err: TextIO,
) -> int:
    if args.all and args.names:
        print("Error: specify either preset names or --all, not both.", file=err)
        return 2
    if not args.all and not args.names:
        print("Error: provide one or more preset names, or pass --all.", file=err)
        return 2

    by_name = {p["name"]: p for p in presets}
    if args.all:
        selected = list(presets)
        if not selected:
            print("No presets to export.", file=err)
            return 1
    else:
        missing = [n for n in args.names if n not in by_name]
        if missing:
            print(f"Error: preset not found: {', '.join(missing)}", file=err)
            return 1
        selected = [by_name[n] for n in args.names]

    out_path = Path(args.output) if args.output else None
    fmt = _resolve_export_format(args.format, out_path)
    fmt_label = "Markdown" if fmt == "md" else "JSON"
    ext = "md" if fmt == "md" else "json"

    if out_path is not None and out_path.suffix.lower() == ".zip":
        try:
            count = write_presets_zip(out_path, selected, fmt=fmt)
        except PresetFormatError as exc:
            print(f"Error: {exc}", file=err)
            return 1
        noun = "preset" if count == 1 else "presets"
        print(f"Exported {count} {fmt_label} {noun} -> {out_path}", file=out)
        return 0

    if len(selected) == 1:
        preset = selected[0]
        content = serialize_preset_markdown(preset) if fmt == "md" else serialize_preset_json(preset)
        if out_path is None:
            out.write(content)
            return 0
        if out_path.is_dir() or str(args.output).endswith(os.sep):
            out_path.mkdir(parents=True, exist_ok=True)
            target = out_path / f"{slugify_preset_name(preset['name'])}.{ext}"
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            target = out_path
        target.write_text(content, encoding="utf-8")
        print(f"Exported {preset['name']!r} -> {target}", file=out)
        return 0

    # Multiple presets without a .zip extension: write one file per preset into a directory
    if out_path is None:
        print("Error: exporting multiple presets requires -o <file.zip> or -o <directory>.", file=err)
        return 2
    if out_path.suffix.lower() in (".json", ".md", ".markdown"):
        print(
            "Error: each .json or .md file holds one preset. "
            "Pass a .zip path (e.g. -o presets.zip) or a directory to export multiple presets.",
            file=err,
        )
        return 2
    if out_path.exists() and not out_path.is_dir():
        print(f"Error: export target for multiple presets must be a .zip file or directory: {out_path}", file=err)
        return 2
    out_path.mkdir(parents=True, exist_ok=True)
    filenames = unique_preset_filenames(selected, ext=ext)
    serializer = serialize_preset_markdown if fmt == "md" else serialize_preset_json
    for preset, filename in zip(selected, filenames):
        (out_path / filename).write_text(serializer(preset), encoding="utf-8")
    print(f"Exported {len(selected)} {fmt_label} preset files -> {out_path}", file=out)
    return 0


def _print_bulk_summary(plan: ImportPlan, out: TextIO) -> None:
    print(f"Bulk import summary ({len(plan.items)} presets):", file=out)
    new_items = plan.new_items
    existing_items = plan.existing_items
    if new_items:
        print(f"  New ({len(new_items)}):", file=out)
        for it in new_items:
            print(f"    + {it.incoming.name}", file=out)
    if existing_items:
        print(f"  Already exist ({len(existing_items)}):", file=out)
        for it in existing_items:
            tag = "changed" if it.changed else "unchanged"
            print(f"    ~ {it.incoming.name} ({tag})", file=out)


def _apply_plan(
    store: PresetStore,
    plan: ImportPlan,
    *,
    include_existing: bool,
    out: TextIO,
) -> int:
    created = 0
    updated = 0
    unchanged = 0
    skipped = 0

    for item in plan.items:
        if item.existing is None:
            store.create_preset(item.incoming)
            created += 1
        elif not include_existing:
            skipped += 1
        elif not item.changed:
            unchanged += 1
        else:
            store.update_preset(item.existing["id"], item.incoming)
            updated += 1

    parts = []
    if created:
        parts.append(f"{created} created")
    if updated:
        parts.append(f"{updated} updated")
    if unchanged:
        parts.append(f"{unchanged} unchanged")
    if skipped:
        parts.append(f"{skipped} skipped")
    summary = ", ".join(parts) or "nothing changed"
    print(f"Import complete: {summary}.", file=out)
    return 0


def _prompt_choice(
    prompt: str,
    *,
    input_fn: Callable[[str], str] | None,
    err: TextIO,
) -> str | None:
    if input_fn is None:
        if not sys.stdin.isatty():
            print(
                "Error: interactive confirmation required on a non-interactive terminal. "
                "Re-run with --yes, --new-only, or --diff.",
                file=err,
            )
            return None
        input_fn = input
    try:
        return input_fn(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.", file=err)
        return "c"


_PRESET_ASSIST_SYSTEM = (
    "You help the user edit saved heylook presets cleanly and accurately. "
    "Use list_presets and get_preset to inspect existing presets before making changes. "
    "When updating a preset's system prompt, weave new wording in naturally and match "
    "the existing prompt's tone, formatting, markdown structure, and casing. "
    "Call propose_preset_update for each preset you want to modify; nothing is saved "
    "until the user reviews the before/after diff and confirms. Keep untouched sections intact."
)

_PRESET_ASSIST_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_presets",
        "description": "List all saved preset names and brief metadata.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_preset",
        "description": "Read the full system_prompt and sampler params of a saved preset by exact name.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Exact preset name"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "propose_preset_update",
        "description": (
            "Stage a proposed update for an existing preset (or a new preset). "
            "Changes are shown to the user as a before/after diff before saving. "
            "Omit params to preserve the preset's existing sampler params."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Preset name"},
                "system_prompt": {
                    "type": ["string", "null"],
                    "description": "Full updated system prompt text (or null to clear; omit to keep existing prompt)",
                },
                "params": {
                    "type": "object",
                    "description": "Optional full replacement sampler params object; omit to keep existing params",
                },
            },
            "required": ["name"],
        },
    },
]


def _run_preset_review_and_apply(
    plan: ImportPlan,
    store: PresetStore,
    *,
    yes: bool,
    new_only: bool,
    diff_only: bool,
    out: TextIO,
    err: TextIO,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    # Preview-only diff mode
    if diff_only:
        if len(plan.items) == 1:
            it = plan.items[0]
            if it.existing is None:
                print(f"New preset: {it.incoming.name}", file=out)
            else:
                print(f"Preset {it.incoming.name!r} already exists.", file=out)
                print(format_item_diff(it), file=out)
        else:
            _print_bulk_summary(plan, out)
            if plan.existing_items:
                print("", file=out)
                print(format_combined_diffs(plan), file=out)
        return 0

    # Non-interactive apply
    if yes:
        if len(plan.items) > 1:
            _print_bulk_summary(plan, out)
        return _apply_plan(store, plan, include_existing=not new_only, out=out)

    # Single-preset flow
    if len(plan.items) == 1:
        item = plan.items[0]
        if item.existing is None:
            print(f"New preset: {item.incoming.name}", file=out)
            ans = _prompt_choice(f"Import preset {item.incoming.name!r}? [Y/n]: ", input_fn=input_fn, err=err)
            if ans is None:
                return 2
            if ans in ("", "y", "yes"):
                return _apply_plan(store, plan, include_existing=True, out=out)
            print("Cancelled.", file=out)
            return 0

        print(f"Preset {item.incoming.name!r} already exists.", file=out)
        print(format_item_diff(item), file=out)
        if not item.changed:
            print("No changes to apply.", file=out)
            return 0
        if new_only:
            print(f"Skipped existing preset {item.incoming.name!r} (--new-only).", file=out)
            return 0
        ans = _prompt_choice(
            f"Overwrite existing preset {item.incoming.name!r}? [y/N]: ",
            input_fn=input_fn,
            err=err,
        )
        if ans is None:
            return 2
        if ans in ("y", "yes"):
            return _apply_plan(store, plan, include_existing=True, out=out)
        print("Cancelled.", file=out)
        return 0

    # Bulk flow
    _print_bulk_summary(plan, out)

    if new_only:
        if not plan.new_items:
            print("No new presets to import.", file=out)
            return 0
        ans = _prompt_choice(
            f"Import {len(plan.new_items)} new preset(s) (skipping existing)? [Y/n]: ",
            input_fn=input_fn,
            err=err,
        )
        if ans is None:
            return 2
        if ans in ("", "y", "yes"):
            return _apply_plan(store, plan, include_existing=False, out=out)
        print("Cancelled.", file=out)
        return 0

    if not plan.existing_items:
        ans = _prompt_choice(
            f"Import {len(plan.new_items)} new preset(s)? [Y/n]: ",
            input_fn=input_fn,
            err=err,
        )
        if ans is None:
            return 2
        if ans in ("", "y", "yes"):
            return _apply_plan(store, plan, include_existing=True, out=out)
        print("Cancelled.", file=out)
        return 0

    while True:
        ans = _prompt_choice(
            "Choose action: [d] view combined diffs, [a] import and apply, [n] import new only, [c] cancel: ",
            input_fn=input_fn,
            err=err,
        )
        if ans is None:
            return 2
        if ans in ("d", "diff", "diffs"):
            print("", file=out)
            print(format_combined_diffs(plan), file=out)
            print("", file=out)
            follow = _prompt_choice(
                "Apply now? [a] import and apply, [n] import new only, [c] cancel: ",
                input_fn=input_fn,
                err=err,
            )
            if follow is None:
                return 2
            if follow in ("a", "apply", "y", "yes"):
                return _apply_plan(store, plan, include_existing=True, out=out)
            if follow in ("n", "new"):
                return _apply_plan(store, plan, include_existing=False, out=out)
            print("Cancelled.", file=out)
            return 0
        if ans in ("a", "apply", "y", "yes"):
            return _apply_plan(store, plan, include_existing=True, out=out)
        if ans in ("n", "new"):
            return _apply_plan(store, plan, include_existing=False, out=out)
        if ans in ("c", "cancel", "q", "quit"):
            print("Cancelled.", file=out)
            return 0
        print("Please enter d, a, n, or c.", file=out)


def _resolve_preset_input_paths(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    if getattr(args, "bundled", False):
        from heylook_llm.data.presets import bundled_presets_dir

        paths.append(bundled_presets_dir())
    paths.extend(Path(p) for p in (getattr(args, "paths", None) or []))
    return paths


def _cmd_presets_import(
    args: argparse.Namespace,
    store: PresetStore,
    existing_presets: list[dict[str, Any]],
    *,
    out: TextIO,
    err: TextIO,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    input_paths = _resolve_preset_input_paths(args)
    try:
        incoming = load_presets_from_paths(input_paths, validate_params=True)
    except PresetFormatError as exc:
        print(f"Error: {exc}", file=err)
        return 1

    plan = plan_import(incoming, existing_presets)
    return _run_preset_review_and_apply(
        plan,
        store,
        yes=args.yes,
        new_only=args.new_only,
        diff_only=args.diff,
        out=out,
        err=err,
        input_fn=input_fn,
    )


def _cmd_presets_sync(
    args: argparse.Namespace,
    *,
    store: PresetStore | None,
    existing_presets: list[dict[str, Any]],
    out: TextIO,
    err: TextIO,
) -> int:
    from heylook_llm.preset_sync import (
        InsertMode,
        apply_preset_pull,
        find_orphan_presets,
        format_sync_diff,
        load_sync_entries,
        parse_insert_rule,
        plan_preset_pull,
        plan_preset_sync,
    )

    anchor_flags = [
        name
        for name, val in (
            ("--insert-marker", args.insert_marker),
            ("--insert-after", args.insert_after),
            ("--insert-before", args.insert_before),
        )
        if val
    ]
    if len(anchor_flags) > 1:
        print(
            f"Error: specify at most one of --insert-marker, --insert-after, --insert-before (got {', '.join(anchor_flags)}).",
            file=err,
        )
        return 2

    default_mode: InsertMode = args.insert_at
    default_pattern: str | None = None
    if args.insert_marker:
        default_mode = "marker"
        default_pattern = args.insert_marker
    elif args.insert_after:
        default_mode = "after"
        default_pattern = args.insert_after
    elif args.insert_before:
        default_mode = "before"
        default_pattern = args.insert_before

    input_paths = _resolve_preset_input_paths(args)
    try:
        insert_rules = [
            parse_insert_rule(
                spec,
                default_mode=default_mode,
                default_pattern=default_pattern,
                default_fallback=args.insert_at,
            )
            for spec in (args.insert_md or [])
        ]
        entries = load_sync_entries(
            input_paths,
            prefix=args.prefix,
            only=args.only or None,
            insert_rules=insert_rules,
            insert_strict=bool(args.insert_strict),
            recursive=bool(args.recursive),
        )
    except PresetFormatError as exc:
        print(f"Error: {exc}", file=err)
        return 1

    if args.list_only:
        for e in entries:
            grp = f" [{e.group}]" if e.group else ""
            desc = f" -- {e.description}" if e.description else ""
            p_info = f" (params={len(e.params)})" if e.params else ""
            print(f"{e.target_name:<28}{grp} {e.source_label}{p_info}{desc}", file=out)
        return 0

    if store is None:
        print("Error: preset store not available.", file=err)
        return 1

    # Pull mode: remote heylook -> local files
    if args.pull:
        pull_actions = plan_preset_pull(entries, existing_presets)
        if args.apply:
            apply_preset_pull(pull_actions)
        counts = {"update_local": 0, "unchanged": 0, "missing_remote": 0, "unwritable": 0}
        mode_label = "PULLED" if args.apply else "PULL DRY-RUN"
        for pa in pull_actions:
            counts[pa.action] = counts.get(pa.action, 0) + 1
            extra = f" ({pa.reason})" if pa.reason else ""
            print(f"  {pa.action:<14} {pa.entry.target_name:<28} -> {pa.entry.source_label}{extra}", file=out)
            if args.diff and pa.prompt_diff:
                for dl in pa.prompt_diff:
                    print(f"    {dl}", file=out)
        print(
            f"\n[{mode_label}] update_local={counts['update_local']} unchanged={counts['unchanged']} "
            f"missing_remote={counts['missing_remote']} unwritable={counts['unwritable']} total={len(pull_actions)}",
            file=out,
        )
        if args.check and (counts["update_local"] or counts["missing_remote"] or counts["unwritable"]):
            return 1
        return 0

    # Push mode: local -> remote heylook
    actions = plan_preset_sync(
        entries,
        existing_presets,
        overwrite=bool(args.overwrite),
        sync_params=bool(args.sync_params),
        reset_params=bool(args.reset_params),
    )

    warmed_ids: list[tuple[str, str]] = []
    if args.apply:
        for act in actions:
            try:
                if act.action == "create":
                    created = store.create_preset(
                        PresetRecord(
                            name=act.entry.target_name,
                            system_prompt=act.new_system_prompt,
                            params=act.new_params,
                            system_media=act.entry.system_media,
                            external_key=act.entry.external_key,
                            prompt_mode=act.new_prompt_mode,
                            composition=act.new_composition,
                            tags=act.new_tags,
                            description=act.new_description,
                        )
                    )
                    if isinstance(created, dict) and created.get("id"):
                        act.remote_id = str(created["id"])
                        warmed_ids.append((act.remote_id, act.entry.target_name))
                elif act.action == "update":
                    if not act.remote_id:
                        raise StoreError(f"Cannot update {act.entry.target_name!r}: missing remote id")
                    only_prompt = not (
                        act.update_params
                        or act.update_prompt_mode
                        or act.update_composition
                        or act.update_tags
                        or act.update_description
                        or act.update_media
                        or act.stamp_external_key
                    )
                    if only_prompt and hasattr(store, "update_preset_prompt"):
                        store.update_preset_prompt(act.remote_id, act.new_system_prompt)  # type: ignore[attr-defined]
                    else:
                        store.update_preset(
                            act.remote_id,
                            PresetRecord(
                                name=act.entry.target_name,
                                system_prompt=act.new_system_prompt,
                                params=act.new_params,
                                system_media=act.entry.system_media if act.update_media else None,
                                external_key=act.stamp_external_key or act.entry.external_key,
                                prompt_mode=act.new_prompt_mode,
                                composition=act.new_composition,
                                tags=act.new_tags,
                                description=act.new_description,
                            ),
                        )
                    warmed_ids.append((act.remote_id, act.entry.target_name))
            except StoreError as exc:
                print(f"Error syncing {act.entry.target_name!r}: {exc}", file=err)
                return 1

    counts = {"create": 0, "update": 0, "skip_existing": 0, "unchanged": 0}
    mode_label = "APPLIED" if args.apply else "DRY-RUN"
    for act in actions:
        counts[act.action] = counts.get(act.action, 0) + 1
        meta_parts: list[str] = []
        if act.action == "create" and act.new_params:
            meta_parts.append(f"params={len(act.new_params)}")
        elif act.update_params and act.param_diffs:
            meta_parts.append(f"param_diffs={len(act.param_diffs)}")
        meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""
        print(f"  {act.action:<13} {act.entry.target_name:<28} <- {act.entry.source_label}{meta_str}", file=out)
        if args.diff:
            diff_text = format_sync_diff(act)
            if diff_text:
                print(diff_text, file=out)

    if args.apply and args.warm_snapshot and warmed_ids:
        warm_fn = getattr(store, "warm_preset_snapshot", None)
        if not callable(warm_fn):
            print("Warning: --warm-snapshot requires an HTTP heylook server (skipped in SQLite mode).", file=err)
        else:
            for pid, pname in warmed_ids:
                try:
                    snap = warm_fn(pid, args.warm_snapshot)
                    print(
                        f"  snapshot      {pname:<28} -> {snap.get('tokens', '?')} tok ({args.warm_snapshot})",
                        file=out,
                    )
                except StoreError as exc:
                    print(f"Warning: snapshot warm failed for {pname!r}: {exc}", file=err)

    orphans: list[dict[str, Any]] = []
    if args.orphans:
        eff_prefix = (args.prefix or "").strip()
        if not eff_prefix and entries:
            # Infer shared prefix from manifest-prefixed entries when --prefix was omitted.
            sample = entries[0]
            if sample.target_name != sample.name and sample.target_name.endswith(sample.name):
                eff_prefix = sample.target_name[: -len(sample.name)]
        if not eff_prefix:
            print("Note: --orphans requires --prefix (or a manifest prefix) to scope remote presets.", file=err)
        else:
            orphans = find_orphan_presets(entries, existing_presets, prefix=eff_prefix)
            if orphans:
                print(f"\nOrphan remote presets matching prefix {eff_prefix!r}:", file=out)
                for p in orphans:
                    print(f"  orphan        {p['name']:<28} (id={p.get('id', '?')})", file=out)

    print(
        f"\n[{mode_label}] create={counts['create']} update={counts['update']} "
        f"skip_existing={counts['skip_existing']} unchanged={counts['unchanged']} total={len(actions)}",
        file=out,
    )
    if counts["skip_existing"] > 0:
        print("  (pass --overwrite to update existing remote presets)", file=out)
    if args.check and (counts["create"] or counts["update"] or counts["skip_existing"] or orphans):
        return 1
    return 0


def _cmd_presets_assist(
    args: argparse.Namespace,
    store: PresetStore,
    existing_presets: list[dict[str, Any]],
    *,
    message_fn: Callable[[dict[str, Any]], dict[str, Any]] | None,
    out: TextIO,
    err: TextIO,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    from heylook_llm.preset_io import normalize_preset

    instruction = args.instruction or ""
    if args.prompt_file:
        instruction = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if not instruction.strip():
        print("Error: provide an instruction string or --prompt-file.", file=err)
        return 2

    if message_fn is None:
        if not isinstance(store, _HttpPresetStore):
            print(
                "Error: `heylook presets assist` requires a running heylookllm server "
                "(pass --server URL if not on http://127.0.0.1:8000).",
                file=err,
            )
            return 1
        message_fn = store.create_message

    model_id = args.model
    if not model_id:
        if isinstance(store, _HttpPresetStore):
            models = store.list_models()
            tool_models = [m["id"] for m in models if "tools" in (m.get("capabilities") or [])]
            if len(tool_models) == 1:
                model_id = tool_models[0]
            else:
                hint = ", ".join(tool_models[:8]) if tool_models else "none detected"
                print(f"Error: specify --model <id>. Tool-capable models: {hint}", file=err)
                return 2
        else:
            print("Error: specify --model <id>.", file=err)
            return 2

    by_name = {p["name"]: p for p in existing_presets}
    staged: dict[str, PresetRecord] = {}

    user_prompt = instruction.strip()
    if args.presets:
        target_list = ", ".join(args.presets)
        user_prompt = f"Target presets: {target_list}\n\n{user_prompt}"

    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]

    def _exec_tool(name: str, tool_input: dict[str, Any]) -> tuple[str, bool]:
        if name == "list_presets":
            summary = [
                {
                    "name": p["name"],
                    "has_system_prompt": bool(p.get("system_prompt")),
                    "params_keys": sorted((p.get("params") or {}).keys()),
                }
                for p in existing_presets
            ]
            return json.dumps({"presets": summary}, ensure_ascii=False), False
        if name == "get_preset":
            target = str(tool_input.get("name") or "")
            p = by_name.get(target)
            if p is None:
                return json.dumps({"error": f"Preset not found: {target}"}), True
            return json.dumps({
                "name": p["name"],
                "system_prompt": p.get("system_prompt"),
                "params": p.get("params") or {},
            }, ensure_ascii=False), False
        if name == "propose_preset_update":
            target = str(tool_input.get("name") or "").strip()
            cur = by_name.get(target)
            raw_params = tool_input.get("params")
            if raw_params is None:
                raw_params = dict((cur or {}).get("params") or {})
            raw_prompt = (
                tool_input["system_prompt"]
                if "system_prompt" in tool_input
                else (cur or {}).get("system_prompt")
            )
            try:
                rec = normalize_preset(
                    {
                        "name": target,
                        "system_prompt": raw_prompt,
                        "params": raw_params,
                    },
                    validate_params=True,
                )
            except PresetFormatError as exc:
                return json.dumps({"error": str(exc)}), True
            staged[rec.name] = rec
            return json.dumps({"status": "staged", "name": rec.name}), False
        return json.dumps({"error": f"Unknown tool: {name}"}), True

    final_texts: list[str] = []
    for _turn in range(max(1, int(args.max_turns))):
        payload: dict[str, Any] = {
            "model": model_id,
            "system": _PRESET_ASSIST_SYSTEM,
            "messages": messages,
            "tools": _PRESET_ASSIST_TOOLS,
            "stream": False,
        }
        try:
            resp = message_fn(payload)
        except StoreError as exc:
            print(f"Error: {exc}", file=err)
            return 1

        blocks = resp.get("content") or []
        messages.append({"role": "assistant", "content": blocks})

        tool_uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
        texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]

        if not tool_uses:
            final_texts.extend(texts)
            break

        tool_results: list[dict[str, Any]] = []
        for tu in tool_uses:
            t_name = str(tu.get("name") or "")
            t_input = tu.get("input") if isinstance(tu.get("input"), dict) else {}
            arg_preview = f"({t_input.get('name')!r})" if "name" in t_input else "()"
            print(f"-> {t_name}{arg_preview}", file=out)
            res_text, is_err = _exec_tool(t_name, t_input)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": str(tu.get("id") or ""),
                "content": res_text,
                **({"is_error": True} if is_err else {}),
            })
        messages.append({"role": "user", "content": tool_results})

    if final_texts:
        print("\n".join(final_texts).strip(), file=out)
        print("", file=out)

    if not staged:
        print("No preset updates were proposed.", file=out)
        return 0

    plan = plan_import(list(staged.values()), existing_presets)
    return _run_preset_review_and_apply(
        plan,
        store,
        yes=args.yes,
        new_only=False,
        diff_only=args.diff,
        out=out,
        err=err,
        input_fn=input_fn,
    )


def _connection_parent_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(
        "--server",
        default=argparse.SUPPRESS,
        help=f"Running heylookllm server URL (default: $HEYLOOK_SERVER or {DEFAULT_SERVER_URL})",
    )
    p.add_argument(
        "--api-key",
        default=argparse.SUPPRESS,
        help="API key for authenticated servers (default: $HEYLOOK_API_KEY or ~/.heylook/api_key)",
    )
    p.add_argument(
        "--db",
        default=argparse.SUPPRESS,
        help="Read/write a local SQLite file directly instead of calling the HTTP API",
    )
    return p


def build_parser() -> argparse.ArgumentParser:
    conn = _connection_parent_parser()
    parser = argparse.ArgumentParser(
        prog="heylook",
        description="Heylook CLI for managing presets and server resources.",
        parents=[conn],
    )

    subparsers = parser.add_subparsers(dest="group", required=True)

    presets_parser = subparsers.add_parser(
        "presets",
        help="List, export, and import presets",
        parents=[conn],
    )
    presets_sub = presets_parser.add_subparsers(dest="action", required=True)

    presets_sub.add_parser("list", help="List saved presets", parents=[conn])

    exp = presets_sub.add_parser(
        "export",
        help="Export one preset (.json/.md) or multiple presets to a .zip archive or directory (one file per preset)",
        parents=[conn],
    )
    exp.add_argument("names", nargs="*", help="Preset name(s) to export")
    exp.add_argument("--all", action="store_true", help="Export all presets")
    exp.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output .json/.md file (single preset), .zip archive, or directory (one file per preset)",
    )
    exp.add_argument(
        "--format",
        choices=["json", "md", "markdown"],
        default=None,
        help="Output format (default: inferred from -o extension, else json)",
    )

    imp = presets_sub.add_parser(
        "import",
        help="Import one or more presets from .json, .md, .zip archive(s), a directory, or --bundled",
        parents=[conn],
    )
    imp.add_argument("paths", nargs="*", help="Preset .json/.md/.zip file(s) or directory")
    imp.add_argument(
        "--bundled",
        action="store_true",
        help="Include bundled settings-only starter presets (heylook_llm.data.presets)",
    )
    imp.add_argument("-y", "--yes", action="store_true", help="Apply without interactive confirmation")
    imp.add_argument("--new-only", action="store_true", help="Import only new presets; skip existing names")
    imp.add_argument("--diff", action="store_true", help="Show summary and before/after diffs without writing")

    sync = presets_sub.add_parser(
        "sync",
        help="Sync tracked prompt files, a .toml/.json manifest, or --bundled presets against heylook /v1/presets (insert-only by default)",
        parents=[conn],
    )
    sync.add_argument(
        "paths",
        nargs="*",
        help="Manifest (.toml/.json), preset .md/.json/.zip file(s), or prompt directory",
    )
    sync.add_argument(
        "--bundled",
        action="store_true",
        help="Include bundled settings-only starter presets (heylook_llm.data.presets)",
    )
    sync.add_argument("--apply", action="store_true", help="Execute planned writes (default: dry-run)")
    sync.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow PUT updates to existing remote presets (default: create missing presets only)",
    )
    sync.add_argument("--diff", action="store_true", help="Print unified prompt and param diffs")
    sync.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if any preset is missing or differs from the server (CI/drift guard)",
    )
    sync.add_argument(
        "--list",
        action="store_true",
        dest="list_only",
        help="List resolved local preset entries offline without contacting the server",
    )
    sync.add_argument(
        "--prefix",
        default=None,
        help="Optional target preset name prefix (e.g. 'h3app_', 'th_'; overrides manifest prefix)",
    )
    sync.add_argument(
        "--only",
        action="append",
        default=[],
        help="Filter by preset name or group (repeatable or comma-separated)",
    )
    sync.add_argument(
        "--recursive",
        action="store_true",
        help="Recurse into subdirectories when syncing a directory path",
    )
    sync.add_argument(
        "--sync-params",
        action="store_true",
        help="Also sync params on existing presets (default: PUT updates system_prompt only so remote sampler knobs are preserved)",
    )
    sync.add_argument(
        "--reset-params",
        action="store_true",
        help="Reset existing remote presets' params to each local entry's declared params (empty dict if none)",
    )
    sync.add_argument(
        "--orphans",
        action="store_true",
        help="List remote presets matching --prefix that are not in the local catalog",
    )
    sync.add_argument(
        "--pull",
        action="store_true",
        help="Pull remote system_prompt edits back into local source files (dry-run unless --apply)",
    )
    sync.add_argument(
        "--warm-snapshot",
        default=None,
        metavar="MODEL_ID",
        help="After --apply, call POST /v1/presets/{id}/snapshot for created/updated presets on MODEL_ID",
    )
    sync.add_argument(
        "--insert-md",
        action="append",
        default=[],
        metavar="SPEC_OR_PATH",
        help=(
            "Insert a Markdown snippet into synced system prompts (repeatable). "
            "Pass a plain file path (uses --insert-marker/--insert-after/--insert-before/--insert-at) "
            "or inline 'marker:<TOKEN>=<file>', 'after:<REGEX>=<file>', 'before:<REGEX>=<file>', "
            "'top=<file>', 'bottom=<file>', or 'after-first=<file>'"
        ),
    )
    sync.add_argument("--insert-marker", default=None, help="Exact marker token to replace with --insert-md")
    sync.add_argument("--insert-after", default=None, help="Regex matching the paragraph to insert --insert-md after")
    sync.add_argument("--insert-before", default=None, help="Regex matching the paragraph to insert --insert-md before")
    sync.add_argument(
        "--insert-at",
        choices=["top", "bottom", "after-first"],
        default="after-first",
        help="Default/fallback placement for --insert-md when no marker/regex matches (default: after-first)",
    )
    sync.add_argument(
        "--insert-strict",
        action="store_true",
        help="Fail instead of falling back to --insert-at when --insert-marker/--insert-after/--insert-before does not match",
    )

    assist = presets_sub.add_parser(
        "assist",
        help="Use a local heylook model with tool calling to revise preset prompts and review diffs before saving",
        parents=[conn],
    )
    assist.add_argument("instruction", nargs="?", default=None, help="Editing instruction for the model")
    assist.add_argument("--prompt-file", default=None, help="Read the editing instruction from a file")
    assist.add_argument("--model", default=None, help="Model ID with `tools` capability")
    assist.add_argument("--presets", nargs="*", default=None, help="Optional target preset name(s) to highlight")
    assist.add_argument("--max-turns", type=int, default=12, help="Max tool-calling turns (default: 12)")
    assist.add_argument("-y", "--yes", action="store_true", help="Apply proposed diffs without interactive prompt")
    assist.add_argument("--diff", action="store_true", help="Show proposed diffs and exit without writing")

    cart_parser = subparsers.add_parser(
        "cartridge",
        help="Build or inspect self-study MLX KV Cartridges (heylook_prefix_snapshot_v1)",
        parents=[conn],
    )
    cart_sub = cart_parser.add_subparsers(dest="action", required=True)

    cart_inspect = cart_sub.add_parser(
        "inspect",
        help="Inspect a cartridge or prefix snapshot .safetensors header without loading weights",
        parents=[conn],
    )
    cart_inspect.add_argument("path", help="Path to a .safetensors snapshot/cartridge file")
    cart_inspect.add_argument("--json", action="store_true", dest="as_json", help="Emit raw JSON metadata")

    cart_build = cart_sub.add_parser(
        "build",
        help="Distill a document corpus into a compact MLX KV Cartridge (.safetensors)",
        parents=[conn],
    )
    cart_build.add_argument("--model", required=True, help="Local MLX model directory path")
    cart_build.add_argument(
        "--corpus",
        nargs="+",
        required=True,
        help="One or more corpus files or directories (.md, .txt, source files)",
    )
    cart_build.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output .safetensors path (default: managed preset snapshot path when --preset is set)",
    )
    cart_build.add_argument(
        "--preset",
        default=None,
        help="Create or update a heylook preset with the trigger prompt and save to data/prefix_snapshots/",
    )
    cart_build.add_argument("--model-id", default=None, help="Override model ID recorded in snapshot metadata")
    cart_build.add_argument(
        "--system-prompt-file",
        default=None,
        help="Optional file containing the trigger system prompt (default: auto-generated from corpus headings)",
    )
    cart_build.add_argument("--qa", default=None, help="Reuse an existing Stage 1 self-study Q&A .jsonl file")
    cart_build.add_argument("--save-qa", default=None, help="Save generated Stage 1 self-study Q&A .jsonl for reuse across models")
    cart_build.add_argument("--passes", type=int, default=2, help="Self-study Q&A synthesis passes (default: 2)")
    cart_build.add_argument("--pairs-per-chunk", type=int, default=6, help="Q&A pairs per chunk per pass (default: 6)")
    cart_build.add_argument("--epochs", type=int, default=5, help="Distillation epochs (default: 5)")
    cart_build.add_argument("--lr", type=float, default=0.02, help="Base RMS-normalized AdamW learning rate (default: 0.02)")
    cart_build.add_argument("--recurrent-lr-scale", type=float, default=0.35, help="Relative LR multiplier for recurrent GDN states (default: 0.35)")
    cart_build.add_argument("--weight-decay", type=float, default=0.05, help="AdamW weight decay anchoring deltas toward Step-0 manifold (default: 0.05)")
    cart_build.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    cart_build.add_argument("--freeze-recurrent", action="store_true", help="Freeze recurrent GDN states and distill KV layers only")
    cart_build.add_argument("--enable-thinking", action="store_true", help="Align trigger prefix with enable_thinking=True")

    return parser


def _cmd_cartridge_inspect(
    args: argparse.Namespace,
    *,
    out: TextIO,
    err: TextIO,
) -> int:
    from heylook_llm.preset_snapshots import inspect_snapshot_file

    path = Path(args.path).expanduser()
    if not path.is_file():
        print(f"Error: file not found: {path}", file=err)
        return 1
    info = inspect_snapshot_file(path)
    if info is None:
        print(f"Error: not a valid heylook_prefix_snapshot_v1 file: {path}", file=err)
        return 1
    if getattr(args, "as_json", False):
        print(json.dumps(info, indent=2), file=out)
        return 0
    kind = "Cartridge" if info.get("cartridge") else "Prefix snapshot"
    size_mb = info["file_bytes"] / 1e6
    print(f"{kind}: {info['filename']} ({size_mb:.2f} MB)", file=out)
    print(f"  model:   {info.get('model_id') or '-'} ({info.get('model_type') or '-'})", file=out)
    print(f"  tokens:  {info['tokens']} across {info['layers']} layers ({info['backend']})", file=out)
    if info.get("source_tokens"):
        print(
            f"  corpus:  {info['source_tokens']} source tokens "
            f"({info.get('compression_ratio', '?')}x compression)",
            file=out,
        )
    if "init_val_kl" in info and "best_val_kl" in info:
        print(f"  val_kl:  {info['init_val_kl']} -> {info['best_val_kl']}", file=out)
    if info.get("preset_id"):
        print(f"  preset:  {info['preset_id']}", file=out)
    return 0


def _cmd_cartridge_build(
    args: argparse.Namespace,
    *,
    store: PresetStore | None,
    out: TextIO,
    err: TextIO,
) -> int:
    from heylook_llm.preset_snapshots import snapshot_path_for
    from heylook_llm.providers.common.cartridge import (
        CartridgeBuildConfig,
        build_cartridge,
        build_default_trigger_prompt,
        load_corpus_documents,
    )

    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_dir():
        print(f"Error: MLX model directory not found: {model_path}", file=err)
        return 1
    model_id = args.model_id or model_path.name

    trigger_prompt: str | None = None
    if args.system_prompt_file:
        trigger_prompt = Path(args.system_prompt_file).expanduser().read_text(encoding="utf-8").strip()

    preset_id: str | None = None
    out_path: Path | None = Path(args.output).expanduser() if args.output else None
    if args.preset:
        try:
            active_store, current_presets = (
                (store, store.list_presets())
                if store is not None
                else _open_store(
                    server=getattr(args, "server", None),
                    api_key=getattr(args, "api_key", None),
                    db_path=getattr(args, "db", None),
                    err=err,
                )
            )
        except StoreError as exc:
            print(f"Error: {exc}", file=err)
            return 1
        if not trigger_prompt:
            docs = load_corpus_documents(args.corpus)
            trigger_prompt = build_default_trigger_prompt(docs)
        existing = next((p for p in current_presets if p.get("name") == args.preset), None)
        existing_comp = (existing or {}).get("composition")
        rec = PresetRecord(
            name=args.preset,
            system_prompt=trigger_prompt,
            params=(existing or {}).get("params") or {},
            external_key=(existing or {}).get("external_key"),
            prompt_mode=(existing or {}).get("prompt_mode") or "replace",
            composition=tuple(existing_comp) if existing_comp else None,
            tags=tuple((existing or {}).get("tags") or ()),
        )
        if existing is not None:
            saved = active_store.update_preset(existing["id"], rec)
            preset_id = str(saved.get("id") or existing["id"])
        else:
            saved = active_store.create_preset(rec)
            preset_id = str(saved["id"])
        if out_path is None:
            out_path = snapshot_path_for(preset_id, model_id)
    elif out_path is None:
        out_path = Path(f"cartridge_{model_id}.safetensors")

    cfg = CartridgeBuildConfig(
        epochs=args.epochs,
        lr=args.lr,
        recurrent_lr_scale=args.recurrent_lr_scale,
        weight_decay=args.weight_decay,
        grad_accum=args.grad_accum,
        freeze_recurrent=bool(args.freeze_recurrent),
        enable_thinking=bool(args.enable_thinking),
    )
    try:
        res = build_cartridge(
            model_path=model_path,
            corpus_paths=args.corpus,
            out_path=out_path,
            model_id=model_id,
            trigger_prompt=trigger_prompt,
            qa_jsonl_path=args.qa,
            save_qa_path=args.save_qa,
            preset_id=preset_id,
            self_study_pairs_per_chunk=args.pairs_per_chunk,
            self_study_passes=args.passes,
            cfg=cfg,
            log=lambda msg: print(msg, file=out, flush=True),
        )
    except Exception as exc:
        print(f"Error: cartridge build failed: {exc}", file=err)
        return 1

    print(
        f"Built cartridge: {res['output_path']} "
        f"({res['file_bytes'] / 1e6:.2f} MB, {res['tokens']} tok <- {res['source_tokens']} tok, "
        f"{res['compression_ratio']}x, val_kl {res['init_val_kl']} -> {res['best_val_kl']})",
        file=out,
    )
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    store: PresetStore | None = None,
    message_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    out_stream = out or sys.stdout
    err_stream = err or sys.stderr
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.group == "cartridge":
        if args.action == "inspect":
            return _cmd_cartridge_inspect(args, out=out_stream, err=err_stream)
        if args.action == "build":
            return _cmd_cartridge_build(args, store=store, out=out_stream, err=err_stream)
        return 2

    if args.group != "presets":
        parser.print_help(err_stream)
        return 2

    if args.action in ("import", "sync") and not _resolve_preset_input_paths(args):
        print("Error: provide one or more preset paths, or pass --bundled.", file=err_stream)
        return 2
    if args.action == "sync" and getattr(args, "bundled", False) and getattr(args, "pull", False):
        print("Error: --pull cannot write back into read-only --bundled package presets.", file=err_stream)
        return 2

    if args.action == "sync" and getattr(args, "list_only", False):
        return _cmd_presets_sync(args, store=None, existing_presets=[], out=out_stream, err=err_stream)

    try:
        if store is None:
            active_store, current_presets = _open_store(
                server=getattr(args, "server", None),
                api_key=getattr(args, "api_key", None),
                db_path=getattr(args, "db", None),
                err=err_stream,
            )
        else:
            active_store = store
            current_presets = active_store.list_presets()
    except StoreError as exc:
        print(f"Error: {exc}", file=err_stream)
        return 1

    if args.action == "list":
        return _cmd_presets_list(current_presets, out=out_stream)
    if args.action == "export":
        return _cmd_presets_export(args, current_presets, out=out_stream, err=err_stream)
    if args.action == "import":
        return _cmd_presets_import(
            args,
            active_store,
            current_presets,
            out=out_stream,
            err=err_stream,
            input_fn=input_fn,
        )
    if args.action == "sync":
        return _cmd_presets_sync(
            args,
            store=active_store,
            existing_presets=current_presets,
            out=out_stream,
            err=err_stream,
        )
    if args.action == "assist":
        return _cmd_presets_assist(
            args,
            active_store,
            current_presets,
            message_fn=message_fn,
            out=out_stream,
            err=err_stream,
            input_fn=input_fn,
        )
    return 2


def entrypoint() -> None:
    sys.exit(main())


if __name__ == "__main__":
    entrypoint()
