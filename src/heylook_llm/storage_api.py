"""Admin storage inventory, staleness classification, and safe pruning.

Provides one truthful view over every persistent store managed by ``heylook``:
- SQLite database (``conversations.db`` + WAL/SHM + table counts)
- Content-addressed managed voice WAVs (``data/voices/`` + SQLite ``voices``)
- Reconstructible preset prefix snapshots (``data/prefix_snapshots/``)
- Optional local research artifacts (``data/steering_evals/``, ``data/anatomy/``)
- Opt-in observability JSONL logs (``logs/``)

Never leaks absolute filesystem paths in public or admin responses.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, Body, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from .auth import require_admin_token
from .config_api import observability_log_dir
from .db import (
    _default_db_path,
    get_db,
    get_storage_table_counts,
    list_presets,
    list_voices,
    referenced_voice_sha256s,
)
from .observability import current_level as current_observability_level
from .preset_snapshots import (
    inspect_preset_snapshot,
    inspect_snapshot_file,
    preset_snapshot_dir,
    resolve_model_prefix_snapshot_path,
)
from .voice_store import (
    DEFAULT_ORPHAN_MIN_AGE_S,
    get_voice_io_lock,
    scan_voice_disk_files,
    voices_dir,
)

logger = logging.getLogger(__name__)

storage_router = APIRouter(
    prefix="/v1/admin/storage",
    tags=["Admin"],
    dependencies=[Depends(require_admin_token)],
)


# ---------------------------------------------------------------------------
# Wire models (zero absolute paths)
# ---------------------------------------------------------------------------

class DatabaseStorageSummary(BaseModel):
    filename: str
    bytes: int
    wal_bytes: int
    shm_bytes: int
    total_bytes: int
    tables: dict[str, int] = Field(default_factory=dict)


class OwnerAppVoiceSummary(BaseModel):
    count: int
    bytes: int


class StorageVoiceItem(BaseModel):
    name: str
    bytes: int
    duration_s: float
    sample_rate: int
    has_ref_text: bool
    owner_app: str
    created_at: str
    updated_at: str
    last_used_at: Optional[str] = Field(default=None)


class VoicesStorageSummary(BaseModel):
    count: int
    bytes: int
    disk_files: int
    disk_bytes: int
    orphan_files: int
    orphan_bytes: int
    by_owner_app: dict[str, OwnerAppVoiceSummary] = Field(default_factory=dict)
    items: list[StorageVoiceItem] = Field(default_factory=list)


SnapshotStatus = Literal["fresh", "stale_prompt", "orphan_preset", "orphan_model", "invalid"]


class StorageSnapshotItem(BaseModel):
    filename: str
    preset_id: Optional[str] = Field(default=None)
    model_id: Optional[str] = Field(default=None)
    bytes: int
    status: SnapshotStatus


class SnapshotsStorageSummary(BaseModel):
    count: int
    bytes: int
    fresh_count: int
    stale_count: int
    items: list[StorageSnapshotItem] = Field(default_factory=list)


class DirStorageSummary(BaseModel):
    files: int
    bytes: int


class ResearchArtifactsSummary(BaseModel):
    steering_evals: DirStorageSummary
    anatomy: DirStorageSummary


class LogsStorageSummary(BaseModel):
    observability_level: str
    files: int
    bytes: int


class LoomStorageInfo(BaseModel):
    filename: str
    bytes: int
    weave_count: int


class StorageInventoryResponse(BaseModel):
    database: DatabaseStorageSummary
    voices: VoicesStorageSummary
    prefix_snapshots: SnapshotsStorageSummary
    research_artifacts: ResearchArtifactsSummary
    logs: LogsStorageSummary
    loom_weaves: Optional[LoomStorageInfo] = Field(default=None)
    total_managed_bytes: int


class StoragePruneRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dry_run: bool = Field(default=True)
    prune_stale_snapshots: bool = Field(default=True)
    prune_orphan_voice_files: bool = Field(default=True)
    checkpoint_wal: bool = Field(default=True)
    orphan_min_age_seconds: int = Field(
        default=DEFAULT_ORPHAN_MIN_AGE_S,
        ge=0,
        le=86400,
        description=(
            "Minimum file age in seconds before an unreferenced file under "
            "`data/voices/` is eligible for pruning (prevents racing in-flight uploads)."
        ),
    )


class PruneCandidate(BaseModel):
    kind: Literal["prefix_snapshot", "orphan_voice_file"]
    name: str
    status: str
    bytes: int


class WalCheckpointResult(BaseModel):
    busy: int
    log_frames: int
    checkpointed_frames: int


class StoragePruneResponse(BaseModel):
    dry_run: bool
    snapshots_pruned: int
    snapshots_bytes: int
    voice_files_pruned: int
    voice_files_bytes: int
    candidates: list[PruneCandidate] = Field(default_factory=list)
    wal_checkpoint: Optional[WalCheckpointResult] = Field(default=None)


# ---------------------------------------------------------------------------
# Pure filesystem helpers
# ---------------------------------------------------------------------------

def _safe_file_size(path: Path) -> int:
    try:
        return int(path.stat().st_size) if path.is_file() else 0
    except OSError:
        return 0


def _dir_file_stats(root: Path, *, recursive: bool = True) -> tuple[int, int]:
    if not root.is_dir() or root.is_symlink():
        return 0, 0
    count = 0
    total = 0
    it = root.rglob("*") if recursive else root.iterdir()
    for p in it:
        if p.is_symlink() or not p.is_file():
            continue
        try:
            total += int(p.stat().st_size)
            count += 1
        except OSError:
            continue
    return count, total


def _database_file_sizes(db_path_str: str) -> tuple[str, int, int, int]:
    if not db_path_str or db_path_str == ":memory:":
        return ":memory:", 0, 0, 0
    p = Path(db_path_str)
    main_b = _safe_file_size(p)
    wal_b = _safe_file_size(Path(f"{p}-wal"))
    shm_b = _safe_file_size(Path(f"{p}-shm"))
    return p.name, main_b, wal_b, shm_b


def _classify_prefix_snapshots(
    presets_by_id: dict[str, dict[str, Any]],
    model_ids: set[str],
    root: Optional[Path] = None,
    *,
    models_by_id: Optional[dict[str, Any]] = None,
) -> list[tuple[StorageSnapshotItem, Path]]:
    snap_dir = root if root is not None else preset_snapshot_dir()
    if not snap_dir.is_dir() or snap_dir.is_symlink():
        return []
    out: list[tuple[StorageSnapshotItem, Path]] = []
    for path in sorted(snap_dir.glob("*.safetensors")):
        if path.is_symlink() or not path.is_file():
            continue
        size = _safe_file_size(path)
        info = inspect_preset_snapshot(path)
        if info is None:
            out.append((
                StorageSnapshotItem(
                    filename=path.name,
                    preset_id=None,
                    model_id=None,
                    bytes=size,
                    status="invalid",
                ),
                path,
            ))
            continue
        pid = info["preset_id"]
        mid = info["model_id"]
        preset = presets_by_id.get(pid)
        if preset is None:
            status: SnapshotStatus = "orphan_preset"
        elif mid not in model_ids:
            status = "orphan_model"
        elif info.get("prompt_sha256") and preset.get("prompt_sha256") != info.get("prompt_sha256"):
            status = "stale_prompt"
        else:
            status = "fresh"
        out.append((
            StorageSnapshotItem(
                filename=path.name,
                preset_id=pid,
                model_id=mid,
                bytes=size,
                status=status,
            ),
            path,
        ))

    models_dir = snap_dir / "models"
    if models_dir.is_dir() and not models_dir.is_symlink():
        pinned_paths: set[Path] = set()
        for mid, mc in (models_by_id or {}).items():
            raw_snap = getattr(getattr(mc, "config", None), "prefix_snapshot_path", None)
            if not raw_snap:
                continue
            model_folder = getattr(getattr(mc, "config", None), "model_path", None)
            try:
                pinned_paths.add(
                    resolve_model_prefix_snapshot_path(
                        mid, raw_snap, model_folder, root=snap_dir
                    ).resolve()
                )
            except OSError:
                continue
        for path in sorted(models_dir.glob("*/*.safetensors")):
            if path.is_symlink() or not path.is_file() or path.parent.is_symlink():
                continue
            size = _safe_file_size(path)
            rel_name = path.relative_to(snap_dir).as_posix()
            info = inspect_snapshot_file(path)
            if info is None:
                out.append((
                    StorageSnapshotItem(
                        filename=rel_name,
                        preset_id=None,
                        model_id=None,
                        bytes=size,
                        status="invalid",
                    ),
                    path,
                ))
                continue
            mid = info.get("model_id") if isinstance(info.get("model_id"), str) else None
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if resolved in pinned_paths and mid in (models_by_id or {}):
                mstatus: SnapshotStatus = "fresh"
            else:
                mstatus = "orphan_model"
            out.append((
                StorageSnapshotItem(
                    filename=rel_name,
                    preset_id=None,
                    model_id=mid,
                    bytes=size,
                    status=mstatus,
                ),
                path,
            ))
    return out


def format_storage_startup_summary(
    *,
    db_path: Optional[Path | str] = None,
    voices_root: Optional[Path] = None,
    snapshots_root: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    observability_level: Optional[str] = None,
    db_counts: Optional[dict[str, int]] = None,
) -> str:
    """Format one concise startup disclosure line covering all managed stores."""
    resolved_db = str(db_path) if db_path is not None else str(_default_db_path())
    _fname, main_b, wal_b, shm_b = _database_file_sizes(resolved_db)
    db_mb = (main_b + wal_b + shm_b) / (1024 * 1024)
    if db_counts is not None:
        db_part = (
            f"db: {db_mb:.1f} MB "
            f"({db_counts.get('conversations', 0)} convs, "
            f"{db_counts.get('presets', 0)} presets, "
            f"{db_counts.get('voices', 0)} voices)"
        )
    else:
        db_part = f"db: {db_mb:.1f} MB"

    v_files, v_bytes = _dir_file_stats(voices_root if voices_root is not None else voices_dir())
    s_files, s_bytes = _dir_file_stats(
        snapshots_root if snapshots_root is not None else preset_snapshot_dir(),
        recursive=True,
    )
    resolved_log_dir = log_dir if log_dir is not None else observability_log_dir()
    l_files, l_bytes = _dir_file_stats(resolved_log_dir, recursive=False)

    if observability_level is not None:
        if observability_level == "off" and l_files == 0:
            log_part = "logs: off"
        else:
            log_part = f"logs: {observability_level} ({l_files} files / {l_bytes / (1024 * 1024):.1f} MB)"
    else:
        log_part = f"logs: {l_files} files / {l_bytes / (1024 * 1024):.1f} MB"

    from .applets.loom_api import get_loom_storage_summary
    loom_info = get_loom_storage_summary()
    loom_part = (
        f", loom: {loom_info['weave_count']} weaves / {loom_info['bytes'] / (1024 * 1024):.1f} MB"
        if loom_info is not None
        else ""
    )

    return (
        f"Storage -- {db_part}, "
        f"voices: {v_files} files / {v_bytes / (1024 * 1024):.1f} MB, "
        f"snapshots: {s_files} files / {s_bytes / (1024 * 1024):.1f} MB, "
        f"{log_part}{loom_part}"
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@storage_router.get(
    "",
    response_model=StorageInventoryResponse,
    summary="Inspect Managed Storage",
    description=(
        "Return byte sizes, row counts, voice attribution, and snapshot staleness "
        "across all persistent stores managed by heylook. Never exposes absolute "
        "filesystem paths."
    ),
)
async def get_storage_inventory(request: Request):
    db = get_db(request)
    router = request.app.state.router_instance
    models_by_id = {mc.id: mc for mc in getattr(router.app_config, "models", [])}
    model_ids = set(models_by_id)

    table_counts, voice_rows, preset_rows = await asyncio.gather(
        get_storage_table_counts(db),
        list_voices(db),
        list_presets(db),
    )
    presets_by_id = {p["id"]: p for p in preset_rows}
    referenced_shas = {str(v["sha256"]) for v in voice_rows if v.get("sha256")}

    def _scan_fs():
        from . import paths
        from .applets.anatomy_api import get_anatomy_dir
        from .applets.loom_api import get_loom_storage_summary

        fname, main_b, wal_b, shm_b = _database_file_sizes(db.path)
        voice_disk = scan_voice_disk_files()
        snaps = _classify_prefix_snapshots(
            presets_by_id, model_ids, models_by_id=models_by_id
        )
        eval_files, eval_bytes = _dir_file_stats(paths.steering_evals_dir())
        anat_files, anat_bytes = _dir_file_stats(get_anatomy_dir())
        log_files, log_bytes = _dir_file_stats(observability_log_dir(), recursive=False)
        loom_info = get_loom_storage_summary()
        return (
            (fname, main_b, wal_b, shm_b),
            voice_disk,
            snaps,
            (eval_files, eval_bytes),
            (anat_files, anat_bytes),
            (log_files, log_bytes),
            loom_info,
        )

    (
        (fname, main_b, wal_b, shm_b),
        voice_disk,
        snaps,
        (eval_files, eval_bytes),
        (anat_files, anat_bytes),
        (log_files, log_bytes),
        loom_info,
    ) = await asyncio.to_thread(_scan_fs)

    db_total = main_b + wal_b + shm_b
    db_summary = DatabaseStorageSummary(
        filename=fname,
        bytes=main_b,
        wal_bytes=wal_b,
        shm_bytes=shm_b,
        total_bytes=db_total,
        tables=table_counts,
    )

    by_owner: dict[str, list[int]] = {}
    voice_items: list[StorageVoiceItem] = []
    voice_ref_bytes = 0
    for row in voice_rows:
        b = int(row.get("byte_size") or 0)
        voice_ref_bytes += b
        owner = str(row.get("owner_app") or "user")
        agg = by_owner.setdefault(owner, [0, 0])
        agg[0] += 1
        agg[1] += b
        voice_items.append(StorageVoiceItem(
            name=row["name"],
            bytes=b,
            duration_s=float(row.get("duration_s") or 0.0),
            sample_rate=int(row.get("sample_rate") or 0),
            has_ref_text=bool(row.get("has_ref_text")),
            owner_app=owner,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_used_at=row.get("last_used_at"),
        ))

    now_ts = time.time()
    visible_voice_disk = [
        f for f in voice_disk
        if not (f.get("is_temp") and (now_ts - float(f.get("mtime") or 0.0)) < DEFAULT_ORPHAN_MIN_AGE_S)
    ]
    disk_bytes = sum(f["bytes"] for f in visible_voice_disk)
    orphans = [f for f in visible_voice_disk if not f["sha256"] or f["sha256"] not in referenced_shas]
    orphan_bytes = sum(f["bytes"] for f in orphans)
    voices_summary = VoicesStorageSummary(
        count=len(voice_items),
        bytes=voice_ref_bytes,
        disk_files=len(visible_voice_disk),
        disk_bytes=disk_bytes,
        orphan_files=len(orphans),
        orphan_bytes=orphan_bytes,
        by_owner_app={
            owner: OwnerAppVoiceSummary(count=vals[0], bytes=vals[1])
            for owner, vals in sorted(by_owner.items())
        },
        items=voice_items,
    )

    snap_items = [item for item, _ in snaps]
    snap_bytes = sum(item.bytes for item in snap_items)
    fresh_count = sum(1 for item in snap_items if item.status == "fresh")
    snapshots_summary = SnapshotsStorageSummary(
        count=len(snap_items),
        bytes=snap_bytes,
        fresh_count=fresh_count,
        stale_count=len(snap_items) - fresh_count,
        items=snap_items,
    )

    research_summary = ResearchArtifactsSummary(
        steering_evals=DirStorageSummary(files=eval_files, bytes=eval_bytes),
        anatomy=DirStorageSummary(files=anat_files, bytes=anat_bytes),
    )
    logs_summary = LogsStorageSummary(
        observability_level=current_observability_level(),
        files=log_files,
        bytes=log_bytes,
    )

    loom_summary = LoomStorageInfo(**loom_info) if loom_info is not None else None
    loom_bytes = loom_summary.bytes if loom_summary is not None else 0

    return StorageInventoryResponse(
        database=db_summary,
        voices=voices_summary,
        prefix_snapshots=snapshots_summary,
        research_artifacts=research_summary,
        logs=logs_summary,
        loom_weaves=loom_summary,
        total_managed_bytes=db_total + disk_bytes + snap_bytes + log_bytes + loom_bytes,
    )


@storage_router.post(
    "/prune",
    response_model=StoragePruneResponse,
    summary="Prune Reconstructible Storage (Dry-Run Default)",
    description=(
        "Dry-run by default (`dry_run=true`). Safely removes stale or orphaned "
        "`prefix_snapshots` and unreferenced WAV files under `data/voices/`, then "
        "runs `PRAGMA wal_checkpoint(TRUNCATE)`. Never deletes registered voices "
        "or presets."
    ),
)
async def prune_storage(
    request: Request,
    body: Optional[StoragePruneRequest] = Body(default=None),
):
    opts = body if body is not None else StoragePruneRequest()
    db = get_db(request)
    router = request.app.state.router_instance
    models_by_id = {mc.id: mc for mc in getattr(router.app_config, "models", [])}
    model_ids = set(models_by_id)

    async def _run_prune():
        preset_rows, referenced_shas = await asyncio.gather(
            list_presets(db),
            referenced_voice_sha256s(db),
        )
        presets_by_id = {p["id"]: p for p in preset_rows}
        cutoff_ts = time.time() - float(opts.orphan_min_age_seconds)

        def _plan_and_execute(live_referenced_shas: set[str]):
            candidates: list[PruneCandidate] = []
            snaps_pruned = 0
            snaps_bytes = 0
            voice_files_pruned = 0
            voice_files_bytes = 0

            if opts.prune_stale_snapshots:
                snap_root = preset_snapshot_dir()
                snap_root_resolved = snap_root.resolve() if snap_root.exists() else None
                for item, path in _classify_prefix_snapshots(
                    presets_by_id, model_ids, root=snap_root, models_by_id=models_by_id
                ):
                    if item.status == "fresh":
                        continue
                    candidates.append(PruneCandidate(
                        kind="prefix_snapshot",
                        name=item.filename,
                        status=item.status,
                        bytes=item.bytes,
                    ))
                    if not opts.dry_run:
                        try:
                            if (
                                snap_root_resolved is None
                                or path.is_symlink()
                                or not path.resolve().is_relative_to(snap_root_resolved)
                            ):
                                logger.warning("Refusing to prune unsafe snapshot path %s", item.filename)
                                continue
                            parent_resolved = path.resolve().parent
                            path.unlink()
                            snaps_pruned += 1
                            snaps_bytes += item.bytes
                            if parent_resolved != snap_root_resolved and parent_resolved.parent == snap_root_resolved / "models":
                                try:
                                    parent_resolved.rmdir()
                                except OSError:
                                    pass
                        except OSError:
                            logger.warning("Failed to prune stale snapshot %s", item.filename, exc_info=True)

            if opts.prune_orphan_voice_files:
                vroot = voices_dir()
                vroot_resolved = vroot.resolve() if vroot.exists() else None
                for entry in scan_voice_disk_files(vroot):
                    if entry["sha256"] and entry["sha256"] in live_referenced_shas:
                        continue
                    if opts.orphan_min_age_seconds > 0 and float(entry.get("mtime") or 0.0) > cutoff_ts:
                        continue
                    candidates.append(PruneCandidate(
                        kind="orphan_voice_file",
                        name=entry["rel_path"],
                        status="unreferenced",
                        bytes=entry["bytes"],
                    ))
                    if not opts.dry_run:
                        try:
                            target = entry["path"]
                            if (
                                vroot_resolved is None
                                or target.is_symlink()
                                or not target.resolve().is_relative_to(vroot_resolved)
                            ):
                                logger.warning("Refusing to prune unsafe voice path %s", entry["rel_path"])
                                continue
                            target.unlink()
                            voice_files_pruned += 1
                            voice_files_bytes += entry["bytes"]
                            parent = target.parent
                            if parent != vroot and parent.is_dir() and not any(parent.iterdir()):
                                parent.rmdir()
                        except OSError:
                            logger.warning("Failed to prune orphan voice file %s", entry["rel_path"], exc_info=True)

            return candidates, snaps_pruned, snaps_bytes, voice_files_pruned, voice_files_bytes

        return await asyncio.to_thread(_plan_and_execute, referenced_shas)

    if opts.dry_run:
        candidates, snaps_pruned, snaps_bytes, voice_files_pruned, voice_files_bytes = await _run_prune()
    else:
        async with get_voice_io_lock(request):
            candidates, snaps_pruned, snaps_bytes, voice_files_pruned, voice_files_bytes = await _run_prune()

    wal_res: Optional[WalCheckpointResult] = None
    if not opts.dry_run and opts.checkpoint_wal:
        chk = await db.checkpoint_wal()
        wal_res = WalCheckpointResult(**chk)

    return StoragePruneResponse(
        dry_run=opts.dry_run,
        snapshots_pruned=snaps_pruned,
        snapshots_bytes=snaps_bytes,
        voice_files_pruned=voice_files_pruned,
        voice_files_bytes=voice_files_bytes,
        candidates=candidates,
        wal_checkpoint=wal_res,
    )


def check_js_security_watch_reminder(
    interval_days: int,
    *,
    state_dir: Path | None = None,
    now: datetime | None = None,
) -> str | None:
    """Return a startup reminder string when the local JS dependency security check is overdue.

    Pure local file check (zero network I/O, never raises): reads
    ``latest_report.json`` written by ``scripts/js_security_watch.py run`` under
    ``$HEYLOOK_JS_WATCH_DIR`` or ``~/.heylook/js-security-watch/``.
    """
    if interval_days <= 0:
        return None
    if state_dir is None:
        env_dir = os.environ.get("HEYLOOK_JS_WATCH_DIR")
        state_dir = Path(env_dir).expanduser() if env_dir else (Path.home() / ".heylook" / "js-security-watch")
    report_path = state_dir / "latest_report.json"
    cmd_hint = "python3 scripts/js_security_watch.py run (or scripts/vendor_frontend.py --check)"
    try:
        raw = json.loads(report_path.read_text(encoding="utf-8"))
        checked_at = raw.get("checked_at") if isinstance(raw, dict) else None
        if not isinstance(checked_at, str) or not checked_at.strip():
            return f"JS dependency security check has no recorded run — run: {cmd_hint}"
        checked_dt = datetime.fromisoformat(checked_at.strip().replace("Z", "+00:00"))
        if checked_dt.tzinfo is None:
            checked_dt = checked_dt.replace(tzinfo=timezone.utc)
    except (OSError, ValueError):
        return f"JS dependency security check has no recorded run — run: {cmd_hint}"

    now_dt = now or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    age_s = (now_dt - checked_dt).total_seconds()
    if age_s >= interval_days * 86400:
        age_days = max(interval_days, int(age_s // 86400))
        return (
            f"JS dependency security check last ran {age_days}d ago "
            f"(threshold {interval_days}d) — run: {cmd_hint}"
        )
    return None
