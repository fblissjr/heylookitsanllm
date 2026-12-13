#!/usr/bin/env python3
"""Scheduled JS dependency & security advisory watcher for heylookitsanllm.

Checks every active JavaScript dependency surface in the repository:
  1. Vendored frontend bundles pinned in `frontend/js/vendor/vendor.json`
     (delegated directly to `scripts/vendor_frontend.py`: banner + full-file
     SHA-256 integrity, npm latest version, deprecation, and OSV GHSA/CVE
     advisories).
  2. Any non-archive `package.json` manifests (e.g. `tests/e2e/package.json`)
     so newly added npm dependencies are audited automatically too.

Stores reports, rolling history, and notification deduplication state outside
the repo under `~/.heylook/js-security-watch/` (never pollutes `git status`).

Usage:
  scripts/js_security_watch.py run [--notify] [--json] [--strict]
  scripts/js_security_watch.py status
  scripts/js_security_watch.py install [--hour 9 --minute 0 | --interval-hours 12]
  scripts/js_security_watch.py uninstall

Stdlib only, on purpose: runs directly from macOS launchd (LaunchAgent, no
sudo required) or cron without needing the project venv synced.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import plistlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

# Sibling import without requiring the project venv.
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import vendor_frontend as vf  # noqa: E402

REPO_ROOT = vf.REPO_ROOT
LABEL = "com.heylook.js-security-watch"
DEFAULT_STATE_DIR = Path.home() / ".heylook" / "js-security-watch"
DEFAULT_PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
MAX_HISTORY_LINES = 200

IGNORED_DIRS = frozenset({
    ".git",
    ".venv",
    "node_modules",
    "coderef",
    "forks",
    "internal",
    ".archive",
    "__pycache__",
})
IGNORED_REL_PREFIXES = ("apps/archive/",)
DEP_SECTIONS = (
    "dependencies",
    "devDependencies",
    "optionalDependencies",
    "peerDependencies",
)
SEMVER_EXTRACT_RE = re.compile(r"^[~^=v\s]*(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)")


def state_dir_from_env(override: str | None = None) -> Path:
    if override:
        return Path(override).expanduser()
    env = os.environ.get("HEYLOOK_JS_WATCH_DIR")
    if env:
        return Path(env).expanduser()
    return DEFAULT_STATE_DIR


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def discover_package_jsons(root: Path = REPO_ROOT) -> list[Path]:
    """Find active (non-archive, non-vendored) package.json files in the repo."""
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        if rel_dir != ".":
            rel_dir_slash = rel_dir + "/"
            if any(rel_dir_slash.startswith(p) for p in IGNORED_REL_PREFIXES):
                dirnames[:] = []
                continue
        if "package.json" in filenames:
            found.append(Path(dirpath) / "package.json")
    return sorted(found)


def _extract_semver(spec: str) -> str | None:
    m = SEMVER_EXTRACT_RE.match(spec.strip())
    return m.group(1) if m else None


def audit_package_jsons(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Audit dependencies declared in any active package.json manifests."""
    manifests = discover_package_jsons(root)
    dep_rows: list[dict[str, Any]] = []
    manifest_summaries: list[dict[str, Any]] = []

    osv_queries: list[tuple[str, str]] = []
    for path in manifests:
        rel_path = str(path.relative_to(root))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            manifest_summaries.append({
                "path": rel_path,
                "dependency_count": 0,
                "error": f"{exc.__class__.__name__}: {exc}",
            })
            continue
        count = 0
        for section in DEP_SECTIONS:
            deps = data.get(section)
            if not isinstance(deps, dict):
                continue
            for pkg, spec in sorted(deps.items()):
                count += 1
                pinned = _extract_semver(str(spec))
                dep_rows.append({
                    "manifest": rel_path,
                    "section": section,
                    "package": pkg,
                    "spec": str(spec),
                    "version": pinned,
                })
                if pinned:
                    osv_queries.append((pkg, pinned))
        manifest_summaries.append({
            "path": rel_path,
            "dependency_count": count,
            "error": None,
        })

    osv_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    osv_error: str | None = None
    if osv_queries:
        osv_map, osv_error = vf.query_osv_advisories(osv_queries)

    network_errors: list[str] = []
    if osv_error:
        network_errors.append(f"osv.dev ({osv_error})")

    npm_cache: dict[str, tuple[dict[str, Any] | None, str | None]] = {}
    outdated: list[str] = []
    vulnerable: list[str] = []
    for row in dep_rows:
        pkg = row["package"]
        if pkg not in npm_cache:
            npm_cache[pkg] = vf.latest_meta(pkg)
        meta, npm_err = npm_cache[pkg]
        newest = meta.get("version") if meta else None
        if npm_err:
            network_errors.append(f"npm/{pkg} ({npm_err})")
        row["latest"] = newest
        row["deprecated"] = meta.get("deprecated") if meta else None
        row["registry_error"] = npm_err
        row["outdated"] = bool(newest and row["version"] and newest != row["version"])
        row["advisories"] = osv_map.get((pkg, row["version"]), []) if row["version"] else []
        if row["outdated"] and pkg not in outdated:
            outdated.append(pkg)
        if row["advisories"] and pkg not in vulnerable:
            vulnerable.append(pkg)

    return {
        "manifests": manifest_summaries,
        "dependencies": dep_rows,
        "outdated": outdated,
        "vulnerable": vulnerable,
        "osv_error": osv_error,
        "network_errors": network_errors,
    }


def collect_full_report(root: Path = REPO_ROOT) -> dict[str, Any]:
    manifest = vf.load_manifest(staged=False)
    vendored = vf.run_check_report(manifest)
    pkg_json = audit_package_jsons(root)

    all_vulnerable = sorted(set(vendored["vulnerable"]) | set(pkg_json["vulnerable"]))
    all_outdated = sorted(set(vendored["outdated"]) | set(pkg_json["outdated"]))
    all_net_errors = sorted(set(vendored["network_errors"]) | set(pkg_json["network_errors"]))

    if not vendored["integrity_ok"]:
        overall = "integrity_error"
    elif all_vulnerable:
        overall = "vulnerable"
    elif all_outdated:
        overall = "outdated"
    elif all_net_errors:
        overall = "network_error"
    else:
        overall = "ok"

    return {
        "checked_at": utc_now_iso(),
        "status": overall,
        "integrity_ok": vendored["integrity_ok"],
        "vulnerable": all_vulnerable,
        "outdated": all_outdated,
        "network_errors": all_net_errors,
        "vendored": vendored,
        "package_json": pkg_json,
    }


def alert_fingerprint(report: dict[str, Any]) -> dict[str, Any]:
    """Stable digest of actionable findings used to deduplicate notifications."""
    integrity_errs = [
        {"package": p["package"], "errors": sorted(p["integrity_errors"])}
        for p in report["vendored"]["packages"]
        if not p["integrity_ok"]
    ]
    vulns: list[dict[str, Any]] = []
    outdated: list[dict[str, Any]] = []

    for p in report["vendored"]["packages"]:
        if p["advisories"]:
            vulns.append({
                "source": "vendor",
                "package": p["package"],
                "version": p["vendored"],
                "ids": sorted(a["id"] for a in p["advisories"]),
            })
        if p["outdated"]:
            outdated.append({
                "source": "vendor",
                "package": p["package"],
                "version": p["vendored"],
                "latest": p["latest"],
            })

    for d in report["package_json"]["dependencies"]:
        if d["advisories"]:
            vulns.append({
                "source": d["manifest"],
                "package": d["package"],
                "version": d["version"],
                "ids": sorted(a["id"] for a in d["advisories"]),
            })
        if d["outdated"]:
            outdated.append({
                "source": d["manifest"],
                "package": d["package"],
                "version": d["version"],
                "latest": d["latest"],
            })

    return {
        "integrity_errors": integrity_errs,
        "vulnerabilities": vulns,
        "outdated": outdated,
    }


def has_actionable_findings(fp: dict[str, Any]) -> bool:
    return bool(fp["integrity_errors"] or fp["vulnerabilities"] or fp["outdated"])


def should_notify(
    report: dict[str, Any],
    prev_state: dict[str, Any] | None,
    *,
    notify_always: bool = False,
) -> tuple[bool, str]:
    fp = alert_fingerprint(report)
    if not has_actionable_findings(fp):
        return False, "clean"
    if notify_always:
        return True, "forced"
    prev_fp = (prev_state or {}).get("last_notified_fingerprint")
    if fp != prev_fp:
        return True, "changed"
    return False, "unchanged_since_last_alert"


def build_notification_text(report: dict[str, Any]) -> tuple[str, str, str]:
    title = "heylook JS Security Watch"
    if not report["integrity_ok"]:
        subtitle = "Integrity mismatch detected"
        bad = [p["package"] for p in report["vendored"]["packages"] if not p["integrity_ok"]]
        body = f"Vendored JS mismatch: {', '.join(bad)}. Run scripts/vendor_frontend.py --verify."
        return title, subtitle, body
    if report["vulnerable"]:
        subtitle = f"{len(report['vulnerable'])} vulnerable JS package(s)"
        body = (
            f"Advisory found for {', '.join(report['vulnerable'])}. "
            "Run scripts/vendor_frontend.py --check then --update."
        )
        return title, subtitle, body
    subtitle = f"{len(report['outdated'])} JS update(s) available"
    body = (
        f"Behind npm latest: {', '.join(report['outdated'])}. "
        "Run scripts/vendor_frontend.py --update && node tests/e2e/run.mjs."
    )
    return title, subtitle, body


def send_macos_notification(title: str, subtitle: str, body: str) -> bool:
    if sys.platform != "darwin":
        return False
    # Pass strings via argv so no untrusted advisory text is interpolated into AppleScript.
    script = (
        "on run argv\n"
        "  display notification (item 3 of argv) with title (item 1 of argv) subtitle (item 2 of argv)\n"
        "end run\n"
    )
    proc = subprocess.run(
        ["osascript", "-e", script, title, subtitle, body],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def save_run_state(
    sdir: Path,
    report: dict[str, Any],
    *,
    notified: bool,
) -> None:
    sdir.mkdir(parents=True, exist_ok=True)
    report_path = sdir / "latest_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    state_path = sdir / "state.json"
    state: dict[str, Any] = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except ValueError:
            state = {}
    state["last_checked_at"] = report["checked_at"]
    state["last_status"] = report["status"]
    fp = alert_fingerprint(report)
    if notified:
        state["last_notified_at"] = report["checked_at"]
        state["last_notified_fingerprint"] = fp
    elif not has_actionable_findings(fp):
        # Clear prior alert state once everything is clean so a future return alerts immediately.
        state.pop("last_notified_fingerprint", None)
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    history_path = sdir / "history.jsonl"
    entry = {
        "checked_at": report["checked_at"],
        "status": report["status"],
        "vulnerable": report["vulnerable"],
        "outdated": report["outdated"],
        "network_errors": report["network_errors"],
        "notified": notified,
    }
    lines: list[str] = []
    if history_path.exists():
        lines = [ln for ln in history_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lines.append(json.dumps(entry))
    if len(lines) > MAX_HISTORY_LINES:
        lines = lines[-MAX_HISTORY_LINES:]
    history_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_full_report(report: dict[str, Any]) -> None:
    print(f"JS Security Watch ({report['checked_at']}) -- status: {report['status'].upper()}")
    print()
    vf.print_check_report(report["vendored"])

    pkg_json = report["package_json"]
    print("\npackage.json manifests:")
    if not pkg_json["manifests"]:
        print("  (none found)")
    else:
        for m in pkg_json["manifests"]:
            if m["error"]:
                print(f"  {m['path']}: ERROR ({m['error']})")
            else:
                print(f"  {m['path']}: {m['dependency_count']} dependency(ies)")
        for d in pkg_json["dependencies"]:
            adv_note = f"{len(d['advisories'])} advisory(ies)" if d["advisories"] else "no advisories"
            ver_note = f"{d['spec']} (latest {d['latest'] or '?'})"
            print(f"    - {d['package']} [{d['section']}]: {ver_note} -- {adv_note}")

    if report["vulnerable"] or report["outdated"]:
        print("\nNext steps:")
        if report["vendored"]["outdated"] or report["vendored"]["vulnerable"]:
            print("  1. python3 scripts/vendor_frontend.py --update")
            print("  2. node --test tests/e2e/*.test.mjs && node tests/e2e/run.mjs")


def build_launchd_plist(
    *,
    python_bin: str,
    script_path: Path,
    state_dir: Path,
    hour: int | None = 9,
    minute: int = 0,
    interval_hours: int | None = None,
    notify: bool = True,
    run_at_load: bool = False,
) -> dict[str, Any]:
    argv = [
        python_bin,
        str(script_path),
        "run",
        "--state-dir",
        str(state_dir),
    ]
    if notify:
        argv.append("--notify")

    log_file = str(state_dir / "launchd.log")
    plist: dict[str, Any] = {
        "Label": LABEL,
        "ProgramArguments": argv,
        "WorkingDirectory": str(REPO_ROOT),
        "StandardOutPath": log_file,
        "StandardErrorPath": log_file,
        "RunAtLoad": bool(run_at_load),
        "ProcessType": "Background",
    }
    if interval_hours is not None:
        plist["StartInterval"] = int(interval_hours) * 3600
    else:
        plist["StartCalendarInterval"] = {
            "Hour": int(hour if hour is not None else 9),
            "Minute": int(minute),
        }
    return plist


def _gui_domain() -> str:
    return f"gui/{os.getuid()}"


def parse_launchctl_state(output: str, plist_exists: bool) -> tuple[str, int | None]:
    """Interpret `launchctl print gui/<uid>/<label>` output truthfully.

    Mirrors `scripts/gpu_wired_limit.sh`'s state machine:
      absent   - no plist, not loaded
      unloaded - plist exists on disk, but launchd has no such job
      loaded   - loaded, no exit code recorded yet (waiting for first scheduled fire)
      ok       - loaded, last exit code == 0
      failed   - loaded, last exit code != 0
    """
    if not output.strip():
        return ("unloaded" if plist_exists else "absent"), None
    m = re.search(r"last exit code = (\d+)", output)
    if not m:
        return "loaded", None
    code = int(m.group(1))
    return ("ok" if code == 0 else "failed"), code


def describe_plist_schedule(plist_path: Path) -> str:
    if not plist_path.exists():
        return "not installed"
    try:
        data = plistlib.loads(plist_path.read_bytes())
    except Exception:
        return "unreadable plist"
    if "StartInterval" in data:
        secs = int(data["StartInterval"])
        if secs % 3600 == 0:
            return f"every {secs // 3600}h"
        return f"every {secs}s"
    cal = data.get("StartCalendarInterval")
    if isinstance(cal, dict):
        h = int(cal.get("Hour", 0))
        m = int(cal.get("Minute", 0))
        return f"daily at {h:02d}:{m:02d} local time"
    return "custom launchd schedule"


def launchd_print(label: str = LABEL) -> str:
    if sys.platform != "darwin":
        return ""
    proc = subprocess.run(
        ["launchctl", "print", f"{_gui_domain()}/{label}"],
        capture_output=True,
        text=True,
    )
    return proc.stdout if proc.returncode == 0 else ""


def cmd_run(args: argparse.Namespace) -> int:
    sdir = state_dir_from_env(args.state_dir)
    prev_state = None
    state_path = sdir / "state.json"
    if state_path.exists():
        try:
            prev_state = json.loads(state_path.read_text(encoding="utf-8"))
        except ValueError:
            prev_state = None

    report = collect_full_report(REPO_ROOT)

    notified = False
    if args.notify:
        do_notify, _reason = should_notify(
            report, prev_state, notify_always=args.notify_always
        )
        if do_notify:
            title, subtitle, body = build_notification_text(report)
            notified = send_macos_notification(title, subtitle, body)

    if not args.no_save:
        save_run_state(sdir, report, notified=notified)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_full_report(report)

    if not report["integrity_ok"]:
        return 1
    if (args.fail_on_vuln or args.strict) and report["vulnerable"]:
        return 2
    if (args.fail_on_outdated or args.strict) and report["outdated"]:
        return 3
    if args.strict and report["network_errors"]:
        return 4
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    sdir = state_dir_from_env(args.state_dir)
    plist_path = Path(args.plist).expanduser() if args.plist else DEFAULT_PLIST

    out = launchd_print(LABEL)
    job_state, exit_code = parse_launchctl_state(out, plist_path.exists())
    sched = describe_plist_schedule(plist_path)

    print(f"LaunchAgent label:   {LABEL}")
    print(f"Plist path:          {plist_path}")
    print(f"Schedule:            {sched}")
    if job_state == "absent":
        print("launchd state:       not installed")
        print(f"  Install with:      python3 {vf.rel(Path(__file__))} install")
    elif job_state == "unloaded":
        print("launchd state:       plist on disk but NOT loaded")
        print(f"  Reload with:       python3 {vf.rel(Path(__file__))} install")
    elif job_state == "loaded":
        print("launchd state:       loaded (awaiting first scheduled run)")
    elif job_state == "ok":
        print("launchd state:       loaded, last run exited 0")
    else:
        print(f"launchd state:       loaded, last run FAILED (exit {exit_code})")
        print(f"  Log:               {sdir / 'launchd.log'}")

    report_path = sdir / "latest_report.json"
    print(f"State dir:           {sdir}")
    if not report_path.exists():
        print("Last report:         none yet (run `python3 scripts/js_security_watch.py run`)")
        return 0

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        print(f"Last report:         corrupt ({exc})")
        return 1

    print(f"Last checked:        {report.get('checked_at', '?')}")
    print(f"Last status:         {str(report.get('status', '?')).upper()}")
    for p in report.get("vendored", {}).get("packages", []):
        adv_n = len(p.get("advisories") or [])
        latest_v = p.get("latest") or "?"
        print(f"  {p['package']}: vendored {p['vendored']}, latest {latest_v}, advisories {adv_n}")
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    if sys.platform != "darwin":
        print("js_security_watch: launchd install is macOS-only; use cron on Linux.", file=sys.stderr)
        return 1
    if args.interval_hours is not None and args.interval_hours < 1:
        print("js_security_watch: --interval-hours must be >= 1", file=sys.stderr)
        return 2
    if not (0 <= args.hour <= 23 and 0 <= args.minute <= 59):
        print("js_security_watch: --hour must be 0..23 and --minute 0..59", file=sys.stderr)
        return 2

    sdir = state_dir_from_env(args.state_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    plist_path = Path(args.plist).expanduser() if args.plist else DEFAULT_PLIST
    plist_path.parent.mkdir(parents=True, exist_ok=True)

    python_bin = args.python or sys.executable
    plist_data = build_launchd_plist(
        python_bin=python_bin,
        script_path=Path(__file__).resolve(),
        state_dir=sdir,
        hour=args.hour,
        minute=args.minute,
        interval_hours=args.interval_hours,
        notify=not args.no_notify,
        run_at_load=args.run_at_load,
    )
    plist_path.write_bytes(plistlib.dumps(plist_data, fmt=plistlib.FMT_XML))

    lint = subprocess.run(["plutil", "-lint", str(plist_path)], capture_output=True, text=True)
    if lint.returncode != 0:
        print(f"js_security_watch: plutil rejected {plist_path}: {lint.stderr.strip()}", file=sys.stderr)
        return 1

    domain = _gui_domain()
    subprocess.run(["launchctl", "bootout", domain, str(plist_path)], capture_output=True)
    boot = subprocess.run(
        ["launchctl", "bootstrap", domain, str(plist_path)],
        capture_output=True,
        text=True,
    )
    if boot.returncode != 0:
        print(f"js_security_watch: launchctl bootstrap failed: {boot.stderr.strip()}", file=sys.stderr)
        return 1

    out = launchd_print(LABEL)
    state, _ = parse_launchctl_state(out, plist_path.exists())
    if state in ("absent", "unloaded"):
        print(f"js_security_watch: plist written to {plist_path} but launchd did not report {LABEL}", file=sys.stderr)
        return 1

    sched = describe_plist_schedule(plist_path)
    print(f"Installed {LABEL} ({sched})")
    print(f"  Plist:   {plist_path}")
    print(f"  Log:     {sdir / 'launchd.log'}")
    print(f"  Remove:  python3 {vf.rel(Path(__file__))} uninstall")
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    if sys.platform != "darwin":
        print("js_security_watch: launchd uninstall is macOS-only.", file=sys.stderr)
        return 1
    plist_path = Path(args.plist).expanduser() if args.plist else DEFAULT_PLIST
    domain = _gui_domain()
    subprocess.run(["launchctl", "bootout", domain, str(plist_path)], capture_output=True)
    if plist_path.exists():
        plist_path.unlink()
        print(f"Removed {plist_path} and unloaded {LABEL}.")
    else:
        print(f"{plist_path} not present (nothing to remove).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Regular JS dependency freshness and security advisory watcher (macOS launchd + CLI)."
    )
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="run integrity, npm freshness, and OSV advisory checks now")
    p_run.add_argument("--state-dir", help="override state/report directory (default: ~/.heylook/js-security-watch)")
    p_run.add_argument("--notify", action="store_true", help="send macOS notification on new advisories/updates")
    p_run.add_argument("--notify-always", action="store_true", help="with --notify, alert even if unchanged since last alert")
    p_run.add_argument("--json", action="store_true", help="emit JSON report to stdout")
    p_run.add_argument("--no-save", action="store_true", help="do not write report/history/state files")
    p_run.add_argument("--fail-on-vuln", action="store_true", help="exit 2 if any security advisory is found")
    p_run.add_argument("--fail-on-outdated", action="store_true", help="exit 3 if any package is behind npm latest")
    p_run.add_argument("--strict", action="store_true", help="exit non-zero on advisories (2), outdated (3), or network error (4)")

    p_status = sub.add_parser("status", help="show LaunchAgent schedule state and last check summary")
    p_status.add_argument("--state-dir", help="override state/report directory")
    p_status.add_argument("--plist", help="override LaunchAgent plist path")

    p_install = sub.add_parser("install", help="install and load the macOS LaunchAgent (no sudo required)")
    p_install.add_argument("--hour", type=int, default=9, help="daily run hour in local time (0-23, default: 9)")
    p_install.add_argument("--minute", type=int, default=0, help="daily run minute (0-59, default: 0)")
    p_install.add_argument("--interval-hours", type=int, help="run every N hours instead of daily calendar time")
    p_install.add_argument("--no-notify", action="store_true", help="disable macOS notifications in scheduled runs")
    p_install.add_argument("--run-at-load", action="store_true", help="also trigger a check immediately when loaded")
    p_install.add_argument("--python", help="python3 interpreter path to record in the plist")
    p_install.add_argument("--state-dir", help="override state/report directory")
    p_install.add_argument("--plist", help="override LaunchAgent plist path")

    p_uninstall = sub.add_parser("uninstall", help="unload and delete the macOS LaunchAgent")
    p_uninstall.add_argument("--plist", help="override LaunchAgent plist path")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    # Default to `run` when invoked with no subcommand.
    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv[0].startswith("-"):
        if not (argv and argv[0] in ("-h", "--help")):
            argv = ["run", *argv]
    args = parser.parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "status":
        return cmd_status(args)
    if args.command == "install":
        return cmd_install(args)
    if args.command == "uninstall":
        return cmd_uninstall(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
