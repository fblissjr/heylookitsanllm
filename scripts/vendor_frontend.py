#!/usr/bin/env python3
"""Vendored frontend dependency manager: verify, check advisories, and update.

The frontend has no build step, so its external libraries are committed files
rather than lockfile entries -- which means nothing could tell you they had
drifted or carried a known vulnerability. Answering "are we current and safe?"
used to require reading a version banner out of a minified file and
hand-checking npm. This script is that answer, and the manifest beside the
files is the pinning record.

THREE MODES, and the split is deliberate:

  --verify   OFFLINE. Do the committed files match the manifest (the recorded
             full-file SHA-256, and the licence version banner where the file
             has one)? No
             network, so it can run in a pre-commit hook without breaking a
             commit made on a plane. A mismatch is a HARD failure: the files
             and the record must never disagree.
  --check    --verify plus npm registry freshness and OSV security advisories
             (GHSA/CVE/npm). Needs the network, so staleness and registry
             outages are REPORTED, not fatal by default -- an npm outage must
             not read as a broken repo. Pass --fail-on-vuln / --fail-on-outdated
             or --strict when running in an automated security gate.
  --update   Fetch npm metadata, verify the tarball SRI integrity hash
             (dist.integrity sha512) before extracting, verify the licence
             banner where the entry names one, install the file, and update
             version + sha256 in the manifest.

THE MANIFEST HAS ONE ENTRY PER VENDORED FILE. Its key is the npm package
name, unless the entry carries ``npm``: a package that ships two files we serve
(a script and its stylesheet) has two entries naming the same package, and
they are fetched, compared and updated together. ``banner_re`` is optional: a
bundle that carries no version banner is identified by its pinned SHA-256
alone, which is then required.

Stdlib only, on purpose: a pre-commit hook and scheduled watcher must not
depend on the project venv being synced, and this has to keep working while
dependencies are exactly the thing in flux.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import io
import json
import re
import subprocess
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, NoReturn

REPO_ROOT = Path(__file__).resolve().parent.parent
# One constant, so a move of the frontend tree is a one-line edit here rather
# than a hunt. Kept in sync with frontend_static.py's own frontend path.
VENDOR_DIR = REPO_ROOT / "frontend" / "js" / "vendor"
MANIFEST = VENDOR_DIR / "vendor.json"
REGISTRY = "https://registry.npmjs.org"
OSV_BATCH_URL = "https://api.osv.dev/v1/querybatch"
OSV_VULN_URL = "https://api.osv.dev/v1/vulns"
# Enough of the file to hold the licence banner without scanning a whole bundle.
BANNER_BYTES = 8192
HTTP_TIMEOUT = 15
TARBALL_TIMEOUT = 60
USER_AGENT = "heylook-vendor-frontend/2"
# The pages and modules that load a vendored file. Each reference carries a
# ?v=<version> pin (frontend_static.py caches a pinned URL as immutable), and
# --update rewrites the pins here. tests/unit/test_vendor_frontend.py reads
# this list, so a new page that loads a vendored file is added in one place.
VENDOR_URL_TARGETS = (
    REPO_ROOT / "frontend" / "index.html",
    REPO_ROOT / "frontend" / "docs.html",
    REPO_ROOT / "frontend" / "js" / "markdown.js",
)


def npm_name(key: str, entry: dict[str, Any]) -> str:
    """The npm package an entry's file comes from: ``npm`` when set, else its key."""
    return str(entry.get("npm") or key)


def load_manifest(staged: bool = False) -> dict[str, Any]:
    if staged:
        proc = subprocess.run(
            ["git", "show", f":{rel(MANIFEST)}"],
            capture_output=True,
            cwd=REPO_ROOT,
        )
        if proc.returncode == 0:
            return json.loads(proc.stdout.decode("utf-8"))
    if not MANIFEST.exists():
        die(f"no manifest at {rel(MANIFEST)} -- run with --update to create it")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def die(msg: str) -> NoReturn:
    print(f"vendor_frontend: {msg}", file=sys.stderr)
    sys.exit(1)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_sri(blob: bytes, integrity: str | None, shasum: str | None = None) -> tuple[bool, str]:
    """Verify npm tarball bytes against SRI `dist.integrity` (or fallback `dist.shasum`)."""
    if integrity:
        for token in integrity.split():
            if "-" not in token:
                continue
            algo, expected_b64 = token.split("-", 1)
            algo_l = algo.lower()
            if algo_l in ("sha512", "sha384", "sha256"):
                digest = hashlib.new(algo_l, blob).digest()
                got_b64 = base64.b64encode(digest).decode("ascii")
                if hmac.compare_digest(got_b64, expected_b64):
                    return True, f"{algo_l} SRI ok"
                return False, f"{algo_l} SRI mismatch (expected {token})"
        return False, f"unsupported SRI format: {integrity!r}"
    if shasum:
        got_sha1 = hashlib.sha1(blob).hexdigest()
        if hmac.compare_digest(got_sha1, shasum.lower()):
            return True, "sha1 shasum ok"
        return False, f"sha1 shasum mismatch (expected {shasum})"
    return False, "npm metadata missing dist.integrity and dist.shasum"


def banner_version(head: str, pattern: str) -> str | None:
    """The version the FILE claims, read from its licence banner.

    The banner is the only self-description a minified bundle carries, which
    makes it the only thing that can contradict the manifest.
    """
    match = re.search(pattern, head)
    return match.group(1) if match else None


def read_blob(pkg: str, entry: dict[str, Any], staged: bool) -> bytes | None:
    """Full file bytes from the working tree, or from the STAGED git blob.

    Staged is what the pre-commit hook wants: git's own guards judge what is
    being committed, not what happens to be lying in the working tree, so a
    dirty checkout cannot block an unrelated commit.
    """
    path = VENDOR_DIR / entry["dest"]
    if not staged:
        if not path.exists():
            die(f"{pkg}: {rel(path)} is missing")
        return path.read_bytes()
    proc = subprocess.run(
        ["git", "show", f":{rel(path)}"],
        capture_output=True,
        cwd=REPO_ROOT,
    )
    if proc.returncode != 0:
        # Not staged and not in the index -- nothing being committed to check.
        return None
    return proc.stdout


def verify_packages(manifest: dict[str, Any], staged: bool = False) -> list[dict[str, Any]]:
    """Verify every vendored package against the manifest offline."""
    results: list[dict[str, Any]] = []
    for pkg, entry in manifest["packages"].items():
        blob = read_blob(pkg, entry, staged)
        if blob is None:
            continue
        want = entry["version"]
        banner_re = entry.get("banner_re")
        got = None
        got_sha = sha256_hex(blob)
        want_sha = entry.get("sha256")
        errors: list[str] = []
        if banner_re:
            head = blob[:BANNER_BYTES].decode("utf-8", errors="replace")
            got = banner_version(head, banner_re)
            if got is None:
                errors.append(f"no version banner in {entry['dest']}")
            elif got != want:
                errors.append(f"file says {got}, manifest says {want}")
        elif not want_sha:
            # No banner to read and no hash to compare: nothing ties this file
            # to the manifest's version at all.
            errors.append(f"{entry['dest']} has neither banner_re nor a pinned sha256")
        if want_sha and not hmac.compare_digest(got_sha, want_sha):
            errors.append(
                f"sha256 mismatch in {entry['dest']} "
                f"(file {got_sha[:12]}..., manifest {want_sha[:12]}...)"
            )
        results.append({
            "package": pkg,
            "dest": entry["dest"],
            "version": want,
            "banner_version": got,
            "sha256": got_sha,
            "expected_sha256": want_sha,
            "ok": not errors,
            "errors": errors,
        })
    return results


def verify(manifest: dict[str, Any], staged: bool = False, quiet: bool = False) -> bool:
    results = verify_packages(manifest, staged=staged)
    ok = True
    for r in results:
        if not r["ok"]:
            ok = False
            if not quiet:
                print(f"  {r['package']}: FAIL -- {'; '.join(r['errors'])}")
        elif not quiet:
            sha_note = ", sha256 ok" if r["expected_sha256"] else ", no sha256 pinned"
            print(f"  {r['package']}: {r['version']} (matches manifest{sha_note})")
    return ok


def _http_json(url: str, data: dict[str, Any] | None = None, timeout: int = HTTP_TIMEOUT) -> Any:
    body = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def fetch_npm_version_meta(pkg: str, tag_or_version: str = "latest") -> dict[str, Any]:
    encoded_pkg = urllib.parse.quote(pkg, safe="@/")
    encoded_ref = urllib.parse.quote(tag_or_version, safe="")
    return _http_json(f"{REGISTRY}/{encoded_pkg}/{encoded_ref}")


def latest_meta(pkg: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return fetch_npm_version_meta(pkg, "latest"), None
    except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
        return None, exc.__class__.__name__


def latest(pkg: str) -> str | None:
    meta, err = latest_meta(pkg)
    if meta is None:
        print(f"  {pkg}: could not reach the registry ({err})")
        return None
    return meta.get("version")


def _extract_fixed_versions(vuln: dict[str, Any], pkg: str) -> list[str]:
    fixed: list[str] = []
    for affected in vuln.get("affected", []):
        apkg = affected.get("package", {})
        if apkg.get("ecosystem") != "npm" or apkg.get("name") != pkg:
            continue
        for rng in affected.get("ranges", []):
            for ev in rng.get("events", []):
                fv = ev.get("fixed")
                if fv and fv not in fixed:
                    fixed.append(fv)
    return fixed


def _extract_severity(vuln: dict[str, Any]) -> str:
    db_sev = (vuln.get("database_specific") or {}).get("severity")
    if isinstance(db_sev, str) and db_sev:
        return db_sev.upper()
    sev_list = vuln.get("severity") or []
    if sev_list and isinstance(sev_list[0], dict):
        score = sev_list[0].get("score")
        if score:
            return str(score)
    return "UNKNOWN"


def _extract_advisory_url(vuln: dict[str, Any], vuln_id: str) -> str:
    for ref in vuln.get("references", []):
        if ref.get("type") == "ADVISORY" and ref.get("url"):
            return str(ref["url"])
    return f"https://osv.dev/vulnerability/{vuln_id}"


def query_osv_advisories(
    packages: list[tuple[str, str]],
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], str | None]:
    """Query OSV (GHSA/CVE/npm) in one batch for a list of (pkg, version) pairs.

    Returns (mapping[(pkg, version)] -> list of normalized advisory dicts, error_or_None).
    """
    if not packages:
        return {}, None
    payload = {
        "queries": [
            {"package": {"name": pkg, "ecosystem": "npm"}, "version": ver}
            for pkg, ver in packages
        ]
    }
    try:
        batch = _http_json(OSV_BATCH_URL, data=payload)
    except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
        return {}, exc.__class__.__name__

    raw_results = batch.get("results", [])
    detail_cache: dict[str, dict[str, Any]] = {}
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for (pkg, ver), entry in zip(packages, raw_results):
        vulns = entry.get("vulns") or []
        advisories: list[dict[str, Any]] = []
        for stub in vulns:
            vid = stub.get("id")
            if not vid:
                continue
            detail = detail_cache.get(vid)
            if detail is None:
                try:
                    detail = _http_json(f"{OSV_VULN_URL}/{urllib.parse.quote(vid, safe='')}")
                except (urllib.error.URLError, OSError, ValueError):
                    detail = stub
                detail_cache[vid] = detail
            aliases = [a for a in (detail.get("aliases") or []) if isinstance(a, str)]
            cves = [a for a in aliases if a.startswith("CVE-")]
            advisories.append({
                "id": vid,
                "cves": cves,
                "aliases": aliases,
                "severity": _extract_severity(detail),
                "summary": detail.get("summary") or detail.get("details", "")[:140].strip(),
                "fixed_versions": _extract_fixed_versions(detail, pkg),
                "url": _extract_advisory_url(detail, vid),
            })
        out[(pkg, ver)] = advisories
    return out, None


def fetch_file(pkg: str, version: str, member: str, meta: dict[str, Any] | None = None) -> bytes:
    if meta is None:
        meta = fetch_npm_version_meta(pkg, version)
    dist = meta.get("dist") or {}
    url = dist.get("tarball") or f"{REGISTRY}/{pkg}/-/{pkg}-{version}.tgz"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TARBALL_TIMEOUT) as resp:
        blob = resp.read()

    ok_sri, sri_msg = verify_sri(blob, dist.get("integrity"), dist.get("shasum"))
    if not ok_sri:
        die(f"{pkg} {version}: tarball integrity check failed ({sri_msg})")

    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        # npm tarballs put everything under "package/".
        extracted = tar.extractfile(f"package/{member}")
        if extracted is None:
            die(f"{pkg} {version}: no {member} inside the tarball")
        return extracted.read()


def update(manifest: dict[str, Any], only: str | None) -> None:
    changed = False
    metas: dict[str, tuple[dict[str, Any] | None, str | None]] = {}
    for pkg, entry in manifest["packages"].items():
        npm = npm_name(pkg, entry)
        # --package takes the npm name as well as the key, so the entries of a
        # two-file package cannot be moved to different versions.
        if only and only not in (pkg, npm):
            continue
        if npm not in metas:
            metas[npm] = latest_meta(npm)
        meta, err = metas[npm]
        if meta is None:
            print(f"  {pkg}: could not reach the registry ({err})")
            continue
        newest = meta["version"]
        if meta.get("deprecated"):
            print(f"  {pkg}: WARNING -- npm marks {newest} deprecated: {meta['deprecated']}", file=sys.stderr)
        dest_path = VENDOR_DIR / entry["dest"]
        if newest == entry["version"]:
            if dest_path.exists():
                cur_sha = sha256_hex(dest_path.read_bytes())
                if entry.get("sha256") != cur_sha:
                    entry["sha256"] = cur_sha
                    changed = True
                    print(f"  {pkg}: already at {newest} (recorded sha256 in manifest)")
                else:
                    print(f"  {pkg}: already at {newest} (sha256 ok)")
            else:
                print(f"  {pkg}: already at {newest} (missing file -- re-fetching)")
                content = fetch_file(npm, newest, entry["source"], meta=meta)
                dest_path.write_bytes(content)
                entry["sha256"] = sha256_hex(content)
                changed = True
            continue
        print(f"  {pkg}: {entry['version']} -> {newest}")
        content = fetch_file(npm, newest, entry["source"], meta=meta)
        if entry.get("banner_re"):
            head = content[:BANNER_BYTES].decode("utf-8", errors="replace")
            got = banner_version(head, entry["banner_re"])
            if got != newest:
                # The registry said one thing and the artifact says another. Do
                # not install a file that cannot identify itself.
                die(f"{pkg}: downloaded {newest} but its banner says {got!r}")
        dest_path.write_bytes(content)
        entry["version"] = newest
        entry["sha256"] = sha256_hex(content)
        changed = True
    if changed:
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        sync_vendor_url_versions(manifest)


def sync_vendor_url_versions(manifest: dict[str, Any]) -> None:
    """Keep the ?v=<version> query pins in VENDOR_URL_TARGETS synced with vendor.json."""
    for path in VENDOR_URL_TARGETS:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        updated = text
        for entry in (manifest.get("packages") or {}).values():
            dest = re.escape(entry["dest"])
            ver = entry["version"]
            updated = re.sub(
                rf"(vendor/{dest})(?:\?v=[^\"'\s>]+)?",
                rf"\1?v={ver}",
                updated,
            )
        if updated != text:
            path.write_text(updated, encoding="utf-8")


def run_check_report(manifest: dict[str, Any]) -> dict[str, Any]:
    """Run offline integrity + npm freshness + OSV advisory check and return structured report."""
    verified = verify_packages(manifest, staged=False)
    verified_by_pkg = {r["package"]: r for r in verified}

    # One query per npm package and version, however many files come from it.
    osv_pairs = list(dict.fromkeys(
        (npm_name(pkg, entry), entry["version"]) for pkg, entry in manifest["packages"].items()
    ))
    osv_map, osv_error = query_osv_advisories(osv_pairs)
    metas: dict[str, tuple[dict[str, Any] | None, str | None]] = {}

    packages_report: list[dict[str, Any]] = []
    network_errors: list[str] = []
    if osv_error:
        network_errors.append(f"osv.dev ({osv_error})")

    for pkg, entry in manifest["packages"].items():
        v = verified_by_pkg.get(pkg, {"ok": False, "errors": ["missing"]})
        npm = npm_name(pkg, entry)
        if npm not in metas:
            metas[npm] = latest_meta(npm)
            if metas[npm][1]:
                network_errors.append(f"npm/{npm} ({metas[npm][1]})")
        meta, npm_err = metas[npm]
        newest = meta.get("version") if meta else None
        deprecated = meta.get("deprecated") if meta else None
        advisories = osv_map.get((npm, entry["version"]), [])
        outdated = bool(newest and newest != entry["version"])
        packages_report.append({
            "package": pkg,
            "dest": entry["dest"],
            "vendored": entry["version"],
            "latest": newest,
            "outdated": outdated,
            "deprecated": deprecated,
            "integrity_ok": bool(v["ok"]),
            "integrity_errors": list(v["errors"]),
            "sha256_pinned": bool(entry.get("sha256")),
            "registry_error": npm_err,
            "advisories": advisories,
        })

    integrity_ok = all(p["integrity_ok"] for p in packages_report)
    outdated_pkgs = [p["package"] for p in packages_report if p["outdated"]]
    vulnerable_pkgs = [p["package"] for p in packages_report if p["advisories"]]

    return {
        "integrity_ok": integrity_ok,
        "osv_error": osv_error,
        "network_errors": network_errors,
        "outdated": outdated_pkgs,
        "vulnerable": vulnerable_pkgs,
        "packages": packages_report,
    }


def print_check_report(report: dict[str, Any]) -> None:
    print("Vendored frontend libraries:")
    for p in report["packages"]:
        if not p["integrity_ok"]:
            print(f"  {p['package']}: FAIL -- {'; '.join(p['integrity_errors'])}")
        else:
            sha_note = ", sha256 ok" if p["sha256_pinned"] else ", no sha256 pinned"
            print(f"  {p['package']}: {p['vendored']} (matches manifest{sha_note})")

    print("\nLatest published:")
    for p in report["packages"]:
        if p["registry_error"]:
            print(f"  {p['package']}: could not reach the registry ({p['registry_error']})")
        elif p["outdated"]:
            print(f"  {p['package']}: {p['latest']} available, vendored {p['vendored']}")
        else:
            print(f"  {p['package']}: {p['latest']} (current)")
        if p["deprecated"]:
            print(f"    WARNING: deprecated on npm: {p['deprecated']}")

    print("\nSecurity advisories (OSV / GHSA / CVE):")
    if report["osv_error"]:
        print(f"  could not reach api.osv.dev ({report['osv_error']})")
    else:
        for p in report["packages"]:
            advs = p["advisories"]
            if not advs:
                print(f"  {p['package']}@{p['vendored']}: none known")
            else:
                print(f"  {p['package']}@{p['vendored']}: {len(advs)} advisory(ies) FOUND")
                for a in advs:
                    cves = f" ({', '.join(a['cves'])})" if a["cves"] else ""
                    fixed = f" | fixed in: {', '.join(a['fixed_versions'])}" if a["fixed_versions"] else ""
                    print(f"    - [{a['severity']}] {a['id']}{cves}: {a['summary']}{fixed}")
                    print(f"      {a['url']}")

    if report["outdated"] or report["vulnerable"]:
        names = sorted(set(report["outdated"]) | set(report["vulnerable"]))
        print(f"\nAction needed ({', '.join(names)}). Update with: {rel(Path(__file__))} --update")


def check(
    manifest: dict[str, Any],
    *,
    as_json: bool = False,
    fail_on_vuln: bool = False,
    fail_on_outdated: bool = False,
    strict: bool = False,
) -> int:
    report = run_check_report(manifest)
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print_check_report(report)

    if not report["integrity_ok"]:
        return 1
    if (fail_on_vuln or strict) and report["vulnerable"]:
        return 2
    if (fail_on_outdated or strict) and report["outdated"]:
        return 3
    if strict and report["network_errors"]:
        return 4
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Install, verify, and check security/freshness of vendored frontend libraries."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify",
        action="store_true",
        help="offline: do the files match the manifest (sha256, and the banner where one exists)? (hook mode)",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="verify, then check npm latest versions and OSV security advisories",
    )
    mode.add_argument(
        "--update",
        action="store_true",
        help="download (with SRI check), verify banner, install latest, and rewrite manifest",
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="with --verify, read staged blobs instead of the working tree",
    )
    parser.add_argument("--package", help="limit --update to one npm package (or one manifest key)")
    parser.add_argument("--json", action="store_true", help="with --check, print JSON report")
    parser.add_argument(
        "--fail-on-vuln",
        action="store_true",
        help="with --check, exit 2 if any vendored package has a known OSV advisory",
    )
    parser.add_argument(
        "--fail-on-outdated",
        action="store_true",
        help="with --check, exit 3 if any vendored package is behind npm latest",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="with --check, fail on advisories (2), outdated packages (3), or network errors (4)",
    )
    args = parser.parse_args()

    manifest = load_manifest(staged=args.staged and not args.update and not args.check)
    if args.update:
        update(manifest, args.package)
    elif args.check:
        rc = check(
            manifest,
            as_json=args.json,
            fail_on_vuln=args.fail_on_vuln,
            fail_on_outdated=args.fail_on_outdated,
            strict=args.strict,
        )
        if rc != 0:
            sys.exit(rc)
    else:
        if not verify(manifest, staged=args.staged):
            print(
                "\nA vendored file disagrees with vendor.json. Either the file was "
                "hand-edited or the manifest was not updated; re-run with --update.",
                file=sys.stderr,
            )
            sys.exit(1)


if __name__ == "__main__":
    main()
