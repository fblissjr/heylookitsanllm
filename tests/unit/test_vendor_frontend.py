"""Unit tests for scripts/vendor_frontend.py and scripts/js_security_watch.py.

Covers offline SHA-256 + banner verification, npm tarball SRI validation, OSV
security advisory parsing, exit-code gates, package.json discovery, notification
deduplication, and launchd plist/status interpretation.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import plistlib
import tarfile
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vf = _load_script("vendor_frontend")
watch = _load_script("js_security_watch")


def _make_tarball(member_path: str, content: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(name=f"package/{member_path}")
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def _sri_sha512(blob: bytes) -> str:
    return "sha512-" + base64.b64encode(hashlib.sha512(blob).digest()).decode("ascii")


class TestVendorFrontendIntegrity:
    def test_real_repo_manifest_passes_offline_verify(self):
        manifest = vf.load_manifest(staged=False)
        results = vf.verify_packages(manifest, staged=False)
        assert len(results) >= 2
        for row in results:
            assert row["ok"], f"{row['package']} failed: {row['errors']}"
            assert row["expected_sha256"], f"{row['package']} missing pinned sha256"

    def test_frontend_vendor_query_pins_match_manifest(self):
        """Every reference to a vendored file carries the manifest's version,
        and every vendored file is referenced by a page the pin sync covers."""
        import re

        manifest = vf.load_manifest(staged=False)
        by_dest = {e["dest"]: e["version"] for e in manifest["packages"].values()}
        seen: set[str] = set()
        for path in vf.VENDOR_URL_TARGETS:
            text = path.read_text(encoding="utf-8")
            for dest, pin in re.findall(r"vendor/([\w.-]+?\.(?:m?js|css))(?:\?v=([^\"'\s>]+))?", text):
                assert dest in by_dest, f"{path.name} loads vendor/{dest}, which vendor.json does not pin"
                assert pin == by_dest[dest], f"{path.name}: vendor/{dest} pinned {pin!r}, manifest {by_dest[dest]}"
                seen.add(dest)
        assert seen == set(by_dest), f"vendored but loaded by no page: {sorted(set(by_dest) - seen)}"

    def test_bannerless_file_is_held_by_sha256_and_two_entries_share_one_npm_package(self, tmp_path, monkeypatch):
        vendor_dir = tmp_path / "vendor"
        vendor_dir.mkdir()
        (vendor_dir / "bundle.js").write_bytes(b"!function(){}();")
        (vendor_dir / "bundle.css").write_bytes(b".x{}")
        packages = {
            "pkg": {"version": "1.2.3", "source": "bundle.js", "dest": "bundle.js",
                    "sha256": vf.sha256_hex(b"!function(){}();")},
            "pkg.css": {"npm": "pkg", "version": "1.2.3", "source": "bundle.css", "dest": "bundle.css"},
        }
        monkeypatch.setattr(vf, "VENDOR_DIR", vendor_dir)
        rows = {r["package"]: r for r in vf.verify_packages({"packages": packages}, staged=False)}
        assert rows["pkg"]["ok"], rows["pkg"]["errors"]
        # No banner to read and no hash recorded: nothing identifies the file.
        assert not rows["pkg.css"]["ok"]
        (vendor_dir / "bundle.js").write_bytes(b"!function(){evil()}();")
        assert not vf.verify_packages({"packages": packages}, staged=False)[0]["ok"]

        asked: list[str] = []
        monkeypatch.setattr(vf, "latest_meta", lambda name: (asked.append(name), ({"version": "1.2.3"}, None))[1])
        monkeypatch.setattr(vf, "query_osv_advisories", lambda pairs: (asked.append(repr(pairs)), ({}, None))[1])
        report = vf.run_check_report({"packages": packages})
        assert asked == ["[('pkg', '1.2.3')]", "pkg"], asked
        assert [p["latest"] for p in report["packages"]] == ["1.2.3", "1.2.3"]

    def test_body_tampering_past_banner_is_caught_by_sha256(self, tmp_path, monkeypatch):
        vendor_dir = tmp_path / "vendor"
        vendor_dir.mkdir()
        good = b"/*! marked v18.4.1 */\n" + b"x" * 10000
        tampered = good[:-4] + b"EVIL"
        dest = vendor_dir / "marked.esm.js"
        dest.write_bytes(tampered)

        manifest = {
            "packages": {
                "marked": {
                    "version": "18.4.1",
                    "source": "lib/marked.esm.js",
                    "dest": "marked.esm.js",
                    "banner_re": r"marked v(\d+\.\d+\.\d+)",
                    "sha256": vf.sha256_hex(good),
                }
            }
        }
        monkeypatch.setattr(vf, "VENDOR_DIR", vendor_dir)
        results = vf.verify_packages(manifest, staged=False)
        assert len(results) == 1
        assert not results[0]["ok"]
        assert any("sha256 mismatch" in e for e in results[0]["errors"])

    def test_verify_sri_accepts_matching_sha512_and_rejects_mismatch(self):
        blob = b"sample-tarball-bytes"
        sri = _sri_sha512(blob)
        ok, msg = vf.verify_sri(blob, sri)
        assert ok, msg

        bad_ok, bad_msg = vf.verify_sri(blob + b"!", sri)
        assert not bad_ok
        assert "mismatch" in bad_msg

        miss_ok, _ = vf.verify_sri(blob, None, None)
        assert not miss_ok

    def test_fetch_file_refuses_corrupt_tarball_before_extract(self, monkeypatch):
        tarball = _make_tarball("lib/marked.esm.js", b"/*! marked v18.4.1 */\nexport {};")
        bad_sri = _sri_sha512(b"different-bytes")

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return tarball

        monkeypatch.setattr(vf.urllib.request, "urlopen", lambda req, timeout=60: _Resp())
        meta = {
            "version": "18.4.1",
            "dist": {
                "tarball": "https://registry.npmjs.org/marked/-/marked-18.4.1.tgz",
                "integrity": bad_sri,
            },
        }
        with pytest.raises(SystemExit):
            vf.fetch_file("marked", "18.4.1", "lib/marked.esm.js", meta=meta)


class TestVendorFrontendAdvisoriesAndCheck:
    def test_query_osv_advisories_parses_cve_severity_and_fixed_version(self, monkeypatch):
        def fake_http_json(url, data=None, timeout=15):
            if url == vf.OSV_BATCH_URL:
                return {
                    "results": [
                        {"vulns": [{"id": "GHSA-aaaa-bbbb-cccc"}]},
                        {},
                    ]
                }
            if url.endswith("/GHSA-aaaa-bbbb-cccc"):
                return {
                    "id": "GHSA-aaaa-bbbb-cccc",
                    "aliases": ["CVE-2026-99999"],
                    "summary": "DOMPurify mXSS bypass",
                    "database_specific": {"severity": "HIGH"},
                    "affected": [
                        {
                            "package": {"ecosystem": "npm", "name": "dompurify"},
                            "ranges": [{"events": [{"introduced": "0"}, {"fixed": "3.5.2"}]}],
                        }
                    ],
                    "references": [
                        {"type": "ADVISORY", "url": "https://github.com/advisories/GHSA-aaaa-bbbb-cccc"}
                    ],
                }
            raise AssertionError(f"unexpected URL: {url}")

        monkeypatch.setattr(vf, "_http_json", fake_http_json)
        advisories, err = vf.query_osv_advisories([("dompurify", "3.5.1"), ("marked", "18.4.1")])
        assert err is None
        assert advisories[("marked", "18.4.1")] == []
        hits = advisories[("dompurify", "3.5.1")]
        assert len(hits) == 1
        assert hits[0]["id"] == "GHSA-aaaa-bbbb-cccc"
        assert hits[0]["cves"] == ["CVE-2026-99999"]
        assert hits[0]["severity"] == "HIGH"
        assert hits[0]["fixed_versions"] == ["3.5.2"]

    def test_check_exit_codes_for_vuln_and_outdated(self, monkeypatch, capsys):
        manifest = vf.load_manifest(staged=False)
        monkeypatch.setattr(
            vf,
            "run_check_report",
            lambda m: {
                "integrity_ok": True,
                "osv_error": None,
                "network_errors": [],
                "outdated": ["marked"],
                "vulnerable": ["dompurify"],
                "packages": [
                    {
                        "package": "marked",
                        "dest": "marked.esm.js",
                        "vendored": "18.4.0",
                        "latest": "18.4.1",
                        "outdated": True,
                        "deprecated": None,
                        "integrity_ok": True,
                        "integrity_errors": [],
                        "sha256_pinned": True,
                        "registry_error": None,
                        "advisories": [],
                    },
                    {
                        "package": "dompurify",
                        "dest": "purify.es.mjs",
                        "vendored": "3.5.1",
                        "latest": "3.5.2",
                        "outdated": True,
                        "deprecated": None,
                        "integrity_ok": True,
                        "integrity_errors": [],
                        "sha256_pinned": True,
                        "registry_error": None,
                        "advisories": [
                            {
                                "id": "GHSA-1",
                                "cves": ["CVE-2026-1"],
                                "aliases": ["CVE-2026-1"],
                                "severity": "HIGH",
                                "summary": "Test advisory",
                                "fixed_versions": ["3.5.2"],
                                "url": "https://osv.dev/vulnerability/GHSA-1",
                            }
                        ],
                    },
                ],
            },
        )
        # Default --check never fails on staleness/vuln (release-note mode).
        assert vf.check(manifest) == 0
        # Security gate flags fail with deterministic exit codes.
        assert vf.check(manifest, fail_on_vuln=True) == 2
        assert vf.check(manifest, fail_on_outdated=True) == 3
        assert vf.check(manifest, as_json=True, fail_on_vuln=True) == 2
        out = capsys.readouterr().out
        assert "GHSA-1" in out


class TestJsSecurityWatch:
    def test_discover_package_jsons_skips_archive_and_finds_e2e(self):
        found = watch.discover_package_jsons(REPO_ROOT)
        rels = [str(p.relative_to(REPO_ROOT)) for p in found]
        assert "tests/e2e/package.json" in rels
        assert all(not r.startswith("apps/archive/") for r in rels)

    def test_audit_package_jsons_detects_deps(self, tmp_path, monkeypatch):
        pkg_dir = tmp_path / "web"
        pkg_dir.mkdir()
        (pkg_dir / "package.json").write_text(
            json.dumps({"name": "web", "dependencies": {"dompurify": "^3.5.0"}}),
            encoding="utf-8",
        )
        monkeypatch.setattr(watch.vf, "latest_meta", lambda pkg: ({"version": "3.5.1"}, None))
        monkeypatch.setattr(
            watch.vf,
            "query_osv_advisories",
            lambda pairs: ({("dompurify", "3.5.0"): [{"id": "GHSA-test"}]}, None),
        )
        res = watch.audit_package_jsons(tmp_path)
        assert res["outdated"] == ["dompurify"]
        assert res["vulnerable"] == ["dompurify"]
        assert res["dependencies"][0]["version"] == "3.5.0"

    def test_notification_deduplication_and_escalation(self, tmp_path):
        def make_report(*, marked_latest="18.4.1", advisories=None):
            advisories = advisories or []
            return {
                "checked_at": "2026-12-13T17:00:00Z",
                "status": "vulnerable" if advisories else ("outdated" if marked_latest != "18.4.0" else "ok"),
                "integrity_ok": True,
                "vulnerable": ["marked"] if advisories else [],
                "outdated": ["marked"] if marked_latest != "18.4.0" else [],
                "network_errors": [],
                "vendored": {
                    "integrity_ok": True,
                    "packages": [
                        {
                            "package": "marked",
                            "vendored": "18.4.0",
                            "latest": marked_latest,
                            "outdated": marked_latest != "18.4.0",
                            "integrity_ok": True,
                            "integrity_errors": [],
                            "advisories": advisories,
                        }
                    ],
                },
                "package_json": {"manifests": [], "dependencies": []},
            }

        # 1. First time outdated -> notify.
        r1 = make_report(marked_latest="18.4.1")
        notify1, _ = watch.should_notify(r1, None)
        assert notify1 is True
        watch.save_run_state(tmp_path, r1, notified=True)
        state1 = json.loads((tmp_path / "state.json").read_text())

        # 2. Same outdated version next day -> suppress duplicate notification.
        notify2, reason2 = watch.should_notify(r1, state1)
        assert notify2 is False
        assert reason2 == "unchanged_since_last_alert"

        # 3. Advisory drops for the same version -> alert immediately!
        r3 = make_report(marked_latest="18.4.1", advisories=[{"id": "GHSA-new-cve"}])
        notify3, _ = watch.should_notify(r3, state1)
        assert notify3 is True

        # 4. Clean run clears prior fingerprint so future update alerts again.
        r_clean = make_report(marked_latest="18.4.0")
        watch.save_run_state(tmp_path, r_clean, notified=False)
        state_clean = json.loads((tmp_path / "state.json").read_text())
        assert "last_notified_fingerprint" not in state_clean

    def test_launchd_plist_and_state_parser(self, tmp_path):
        plist_data = watch.build_launchd_plist(
            python_bin="/usr/bin/python3",
            script_path=Path("/repo/scripts/js_security_watch.py"),
            state_dir=tmp_path,
            hour=8,
            minute=30,
            notify=True,
        )
        raw = plistlib.dumps(plist_data, fmt=plistlib.FMT_XML)
        parsed = plistlib.loads(raw)
        assert parsed["Label"] == watch.LABEL
        assert parsed["StartCalendarInterval"] == {"Hour": 8, "Minute": 30}
        assert "--notify" in parsed["ProgramArguments"]

        plist_file = tmp_path / "test.plist"
        plist_file.write_bytes(raw)
        assert watch.describe_plist_schedule(plist_file) == "daily at 08:30 local time"

        assert watch.parse_launchctl_state("", plist_exists=False) == ("absent", None)
        assert watch.parse_launchctl_state("", plist_exists=True) == ("unloaded", None)
        assert watch.parse_launchctl_state("state = waiting\n", plist_exists=True) == ("loaded", None)
        assert watch.parse_launchctl_state("last exit code = 0\n", plist_exists=True) == ("ok", 0)
        assert watch.parse_launchctl_state("last exit code = 2\n", plist_exists=True) == ("failed", 2)

    def test_macos_notification_uses_argv_not_interpolation(self, monkeypatch):
        seen = {}

        def fake_run(cmd, capture_output=True, text=True):
            seen["cmd"] = cmd
            return mock.Mock(returncode=0)

        monkeypatch.setattr(watch.sys, "platform", "darwin")
        monkeypatch.setattr(watch.subprocess, "run", fake_run)
        ok = watch.send_macos_notification('t"1', "sub", 'body with "quotes" & $(evil)')
        assert ok is True
        assert seen["cmd"][0] == "osascript"
        assert 'body with "quotes" & $(evil)' in seen["cmd"][3:]
        assert 'body with "quotes"' not in seen["cmd"][2]
