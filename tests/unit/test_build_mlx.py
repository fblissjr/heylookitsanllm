# tests/unit/test_build_mlx.py
"""Offline tests for ``scripts/build_mlx.py`` (no network, no CMake)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import build_mlx  # noqa: E402

TOOLCHAIN = {
    "xcode_build": "27C47",
    "metal": "Apple metal version 32023.928 (metalfe-32023.928.1)",
    "sdk": "27.3",
}
_real_metal_toolchain = build_mlx.metal_toolchain


@pytest.fixture(autouse=True)
def _fixed_toolchain(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test here may depend on the machine's Xcode."""
    monkeypatch.setattr(build_mlx, "metal_toolchain", lambda: dict(TOOLCHAIN))


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _sha(cwd: Path, ref: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), "rev-parse", ref],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def mlx_clone(tmp_path: Path) -> Path:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    _git(upstream, "config", "user.email", "t@e.st")
    _git(upstream, "config", "user.name", "test")
    (upstream / "f.txt").write_text("one")
    _git(upstream, "add", "f.txt")
    _git(upstream, "commit", "-qm", "one")
    _git(upstream, "tag", "v0.32.4")

    work = tmp_path / "clone"
    subprocess.run(
        ["git", "clone", "-q", str(upstream), str(work)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    (upstream / "f.txt").write_text("two")
    _git(upstream, "commit", "-qam", "two")
    _git(upstream, "tag", "v0.32.5")
    _git(work, "fetch", "--tags", "--force", "origin")
    return work


@pytest.mark.unit
class TestBuildMlxRevAndStamp:
    def test_resolve_fetched_rev_maps_branch_only(self, mlx_clone: Path):
        assert _sha(mlx_clone, "main") != _sha(mlx_clone, "origin/main")
        assert build_mlx.resolve_fetched_rev(mlx_clone, "main") == "origin/main"

        head_sha = _sha(mlx_clone, "origin/main")
        for passthrough in ("v0.32.5", head_sha, "origin/main", "no-such-ref", "HEAD"):
            assert build_mlx.resolve_fetched_rev(mlx_clone, passthrough) == passthrough

    def test_verify_version_stamp_accepts_sha_and_rejects_stale(self):
        sha = "fc344c986abcdef1234567890"
        build_mlx.verify_version_stamp(sha, f"0.32.5.dev20261119+{sha[:7]}")
        with pytest.raises(SystemExit):
            build_mlx.verify_version_stamp(sha, "0.32.4+deadbee")
        with pytest.raises(SystemExit):
            build_mlx.verify_version_stamp(sha, "")

    def test_apply_prs_skips_ancestor_and_squash_and_merges_open(self, tmp_path: Path):
        upstream = tmp_path / "upstream"
        upstream.mkdir()
        _git(upstream, "init", "-q", "-b", "main")
        _git(upstream, "config", "user.email", "t@e.st")
        _git(upstream, "config", "user.name", "test")
        (upstream / "base.txt").write_text("base\n")
        _git(upstream, "add", "base.txt")
        _git(upstream, "commit", "-qm", "base")

        # PR 101: ancestor-merged into main via --no-ff.
        _git(upstream, "checkout", "-qb", "pr101")
        (upstream / "merged.txt").write_text("merged\n")
        _git(upstream, "add", "merged.txt")
        _git(upstream, "commit", "-qm", "pr101 commit")
        pr101_sha = _sha(upstream, "HEAD")
        _git(upstream, "update-ref", "refs/pull/101/head", pr101_sha)
        _git(upstream, "checkout", "-q", "main")
        _git(upstream, "merge", "--no-ff", "-qm", "merge 101", "pr101")

        # PR 102: separate commit whose exact file change is already on main (squash-merged).
        _git(upstream, "checkout", "-qb", "pr102")
        (upstream / "squash.txt").write_text("same-tree\n")
        _git(upstream, "add", "squash.txt")
        _git(upstream, "commit", "-qm", "pr102 squash branch")
        pr102_sha = _sha(upstream, "HEAD")
        _git(upstream, "update-ref", "refs/pull/102/head", pr102_sha)
        _git(upstream, "checkout", "-q", "main")
        (upstream / "squash.txt").write_text("same-tree\n")
        _git(upstream, "add", "squash.txt")
        _git(upstream, "commit", "-qm", "squash land on main")

        # PR 103: unmerged open PR atop base commit.
        _git(upstream, "checkout", "-qb", "pr103", "HEAD~2")
        (upstream / "open.txt").write_text("open\n")
        _git(upstream, "add", "open.txt")
        _git(upstream, "commit", "-qm", "pr103 open")
        pr103_sha = _sha(upstream, "HEAD")
        _git(upstream, "update-ref", "refs/pull/103/head", pr103_sha)
        _git(upstream, "checkout", "-q", "main")

        work = tmp_path / "work"
        subprocess.run(
            ["git", "clone", "-q", str(upstream), str(work)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base_sha = build_mlx.checkout_rev(work, "main")
        assert base_sha == _sha(upstream, "main")

        applied = build_mlx.apply_prs(work, [101, 102, 103])
        assert applied == [{"number": 103, "sha": pr103_sha}]
        assert (work / "merged.txt").read_text() == "merged\n"
        assert (work / "squash.txt").read_text() == "same-tree\n"
        assert (work / "open.txt").read_text() == "open\n"

    def test_apply_prs_aborts_cleanly_on_conflict(self, tmp_path: Path, capsys):
        upstream = tmp_path / "upstream"
        upstream.mkdir()
        _git(upstream, "init", "-q", "-b", "main")
        _git(upstream, "config", "user.email", "t@e.st")
        _git(upstream, "config", "user.name", "test")
        (upstream / "f.txt").write_text("base\n")
        _git(upstream, "add", "f.txt")
        _git(upstream, "commit", "-qm", "base")

        _git(upstream, "checkout", "-qb", "pr999")
        (upstream / "f.txt").write_text("pr-side\n")
        _git(upstream, "commit", "-qam", "pr999 change")
        pr999_sha = _sha(upstream, "HEAD")
        _git(upstream, "update-ref", "refs/pull/999/head", pr999_sha)

        _git(upstream, "checkout", "-q", "main")
        (upstream / "f.txt").write_text("main-side\n")
        _git(upstream, "commit", "-qam", "main conflicting change")

        work = tmp_path / "work"
        subprocess.run(
            ["git", "clone", "-q", str(upstream), str(work)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        build_mlx.checkout_rev(work, "main")

        with pytest.raises(SystemExit):
            build_mlx.apply_prs(work, [999])

        err = capsys.readouterr().err
        assert "--no-prs" in err
        status = subprocess.run(
            ["git", "-C", str(work), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert status == ""
        assert (work / "f.txt").read_text() == "main-side\n"


@pytest.mark.unit
class TestOverlayAndStatus:
    def test_unpack_wheel_to_overlay_replaces_stale_files_atomically(self, tmp_path: Path):
        overlay = tmp_path / "overlay"
        stale = overlay / "mlx" / "stale_artifact.py"
        stale.parent.mkdir(parents=True)
        stale.write_text("# stale")

        whl = tmp_path / "mlx-0.32.5-cp314-cp314-macosx_14_0_arm64.whl"
        with zipfile.ZipFile(whl, "w") as zf:
            zf.writestr("mlx/__init__.py", "__version__ = '0.32.5'\n")
            zi = zipfile.ZipInfo("mlx/core.cpython-314-darwin.so")
            zi.external_attr = 0o100755 << 16
            zf.writestr(zi, b"fake-so")
            zf.writestr("mlx/lib/libmlx.dylib", b"fake-dylib")

        out = build_mlx.unpack_wheel_to_overlay(whl, overlay)
        assert out == overlay
        assert not stale.exists()
        assert (overlay / "mlx" / "__init__.py").read_text().strip() == "__version__ = '0.32.5'"
        assert (overlay / "mlx" / "lib" / "libmlx.dylib").read_bytes() == b"fake-dylib"
        so_mode = (overlay / "mlx" / "core.cpython-314-darwin.so").stat().st_mode
        assert so_mode & 0o111

    def test_print_status_with_and_without_manifest(self, tmp_path: Path, capsys):
        checkout = tmp_path / "mlx_checkout"
        checkout.mkdir()
        target_py = tmp_path / "missing-python"

        build_mlx.print_status(checkout, target_py)
        first = capsys.readouterr().out
        assert "not built" in first

        overlay = checkout / "overlay"
        overlay.mkdir()
        build_dir = checkout / "build"
        build_dir.mkdir()
        build_mlx.manifest_path(checkout).write_text(
            json.dumps(
                {
                    "rev": "main",
                    "sha": "fc344c986abcdef",
                    "prs": [{"number": 4890, "sha": "1234567890ab"}],
                    "overlay": str(overlay),
                    "wheel": str(checkout / "dist" / "mlx.whl"),
                    "version": "0.32.5.dev20261119+fc344c9",
                    "has_window_size_sdpa": True,
                }
            )
        )
        build_mlx.print_status(checkout, target_py)
        second = capsys.readouterr().out
        assert "fc344c986abc" in second
        assert "#4890@12345678" in second
        assert "0.32.5.dev20261119+fc344c9" in second
        assert "sdpa_ws  True" in second

    def test_print_status_reports_auto_and_override_note(
        self, tmp_path: Path, capsys, monkeypatch
    ):
        checkout = tmp_path / "mlx_checkout"
        overlay = checkout / "overlay"
        (overlay / "mlx").mkdir(parents=True)
        target_py = tmp_path / "missing-python"

        monkeypatch.delenv("HEYLOOK_MLX_OVERLAY", raising=False)
        build_mlx.print_status(checkout, target_py)
        out_default = capsys.readouterr().out
        assert "heylookllm canonical build" in out_default

        monkeypatch.setenv("HEYLOOK_MLX_OVERLAY", "0")
        build_mlx.print_status(checkout, target_py)
        out_disabled = capsys.readouterr().out
        assert "disables canonical overlay discovery" in out_disabled

        custom = tmp_path / "custom_overlay"
        custom.mkdir()
        monkeypatch.setenv("HEYLOOK_MLX_OVERLAY", str(custom))
        build_mlx.print_status(checkout, target_py)
        out_override = capsys.readouterr().out
        assert "will use THAT overlay instead of the canonical build" in out_override


@pytest.mark.unit
class TestUnifiedBuildMlx:
    def test_normalize_parse_pr_and_metadata_reader(self, tmp_path: Path):
        assert build_mlx.normalize_pkg_name("MLX_VLM") == "mlx-vlm"
        assert build_mlx.normalize_pkg_name("transformers") == "transformers"
        assert build_mlx._parse_pr_arg("4826") == 4826
        assert build_mlx._parse_pr_arg("#4826") == 4826
        with pytest.raises(SystemExit):
            build_mlx._parse_pr_arg("not-a-pr")

        staging = tmp_path / "staging"
        dist_info = staging / "mlx_vlm-0.8.0.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            "Metadata-Version: 2.1\n"
            "Name: mlx-vlm\n"
            "Version: 0.8.0\n"
            "Requires-Dist: mlx>=0.32.3\n"
            "Requires-Dist: gradio>=5.0; extra == 'ui'\n",
            encoding="utf-8",
        )
        ver, reqs = build_mlx._read_dist_metadata(staging, "mlx-vlm")
        assert ver == "0.8.0"
        assert len(reqs) == 2

    def test_check_missing_deps_filters_extras(self):
        missing = build_mlx._check_missing_deps(
            Path(sys.executable),
            [
                "pytest>=1.0",
                "definitely-not-installed-xyz>=0.1",
                "optional-only-pkg>=1.0; extra == 'train'",
            ],
        )
        assert missing == ["definitely-not-installed-xyz"]

    def test_resolve_targets_and_mlx_prs(self):
        assert build_mlx.resolve_targets() == ["mlx-vlm", "mlx"]
        assert build_mlx.resolve_targets(with_pkgs=["transformers", "mlx"]) == [
            "mlx-vlm",
            "transformers",
            "mlx",
        ]
        assert build_mlx.resolve_targets(only=["MLX_VLM", "mlx-vlm"]) == ["mlx-vlm"]
        assert build_mlx.resolve_targets(only=["mlx"]) == ["mlx"]
        with pytest.raises(SystemExit):
            build_mlx.resolve_targets(only=["mlx"], with_pkgs=["transformers"])

        assert build_mlx.resolve_mlx_prs() == list(build_mlx.RECOMMENDED_MLX_PRS)
        assert build_mlx.resolve_mlx_prs([4900, 4900]) == [4900]
        assert build_mlx.resolve_mlx_prs([4900], no_prs=True) == []

    def test_only_python_rejects_pr_and_no_prs(self, tmp_path: Path):
        with pytest.raises(SystemExit):
            build_mlx.main(
                [
                    "--dir",
                    str(tmp_path / "mlx"),
                    "--overlays-dir",
                    str(tmp_path / "overlays"),
                    "--only",
                    "mlx-vlm",
                    "--pr",
                    "123",
                ]
            )
        with pytest.raises(SystemExit):
            build_mlx.main(
                [
                    "--dir",
                    str(tmp_path / "mlx"),
                    "--overlays-dir",
                    str(tmp_path / "overlays"),
                    "--only",
                    "mlx-vlm",
                    "--no-prs",
                ]
            )

    def test_up_to_date_checks_for_mlx_and_python_overlay(self, tmp_path: Path):
        target_py = tmp_path / "venv" / "bin" / "python"
        target_py.parent.mkdir(parents=True)
        target_py.write_text("")

        # MLX overlay check
        checkout = tmp_path / "mlx"
        ov = checkout / "overlay"
        (ov / "mlx" / "lib").mkdir(parents=True)
        (ov / "mlx" / "lib" / "mlx.metallib").write_bytes(b"m")
        (ov / "mlx" / "lib" / "libmlx.dylib").write_bytes(b"d")
        (checkout / "build").mkdir()
        prs = [{"number": 4826, "sha": "abcd1234"}]
        build_mlx.manifest_path(checkout).write_text(
            json.dumps(
                {
                    "base_sha": "base111",
                    "prs": prs,
                    "cmake_args": [],
                    "python": str(target_py),
                    "overlay": str(ov),
                    "toolchain": TOOLCHAIN,
                }
            ),
            encoding="utf-8",
        )
        assert (
            build_mlx.mlx_is_up_to_date(
                checkout,
                ov,
                base_sha="base111",
                applied_prs=prs,
                cmake_args=[],
                target_py=target_py,
                toolchain=TOOLCHAIN,
            )
            is not None
        )
        assert (
            build_mlx.mlx_is_up_to_date(
                checkout,
                ov,
                base_sha="base222",
                applied_prs=prs,
                cmake_args=[],
                target_py=target_py,
                toolchain=TOOLCHAIN,
            )
            is None
        )
        assert (
            build_mlx.mlx_is_up_to_date(
                checkout,
                ov,
                base_sha="base111",
                applied_prs=[],
                cmake_args=[],
                target_py=target_py,
                toolchain=TOOLCHAIN,
            )
            is None
        )
        (ov / "mlx" / "lib" / "mlx.metallib").unlink()
        assert (
            build_mlx.mlx_is_up_to_date(
                checkout,
                ov,
                base_sha="base111",
                applied_prs=prs,
                cmake_args=[],
                target_py=target_py,
                toolchain=TOOLCHAIN,
            )
            is None
        )

        # Pure-Python overlay check
        py_ov = tmp_path / "overlays" / "mlx-vlm"
        (py_ov / "mlx_vlm").mkdir(parents=True)
        (py_ov / "heylook-build.json").write_text(
            json.dumps({"sha": "vlm111", "python": str(target_py)}),
            encoding="utf-8",
        )
        assert (
            build_mlx.python_overlay_is_up_to_date(
                py_ov,
                import_name="mlx_vlm",
                sha="vlm111",
                target_py=target_py,
            )
            is not None
        )
        assert (
            build_mlx.python_overlay_is_up_to_date(
                py_ov,
                import_name="mlx_vlm",
                sha="vlm222",
                target_py=target_py,
            )
            is None
        )
        assert (
            build_mlx.python_overlay_is_up_to_date(
                py_ov,
                import_name="mlx_vlm",
                sha="vlm111",
                target_py=tmp_path / "other-py",
            )
            is None
        )

    def test_unified_status_and_remove_modes(self, tmp_path: Path, capsys):
        mlx_dir = tmp_path / "mlx"
        (mlx_dir / ".git").mkdir(parents=True)
        mlx_ov = mlx_dir / "overlay"
        (mlx_ov / "mlx").mkdir(parents=True)
        (mlx_dir / "build").mkdir()
        build_mlx.manifest_path(mlx_dir).write_text(
            json.dumps(
                {
                    "rev": "main",
                    "sha": "deadbeef12345678",
                    "prs": [{"number": 4826, "sha": "abcd1234ef56"}],
                    "overlay": str(mlx_ov),
                    "version": "0.32.5.dev20261122+deadbee",
                }
            ),
            encoding="utf-8",
        )

        py_root = tmp_path / "overlays"
        repo_keep = py_root / ".repos" / "mlx-vlm"
        repo_keep.mkdir(parents=True)
        (repo_keep / "keep.txt").write_text("repo")

        vlm_ov = py_root / "mlx-vlm"
        (vlm_ov / "mlx_vlm").mkdir(parents=True)
        (vlm_ov / "heylook-build.json").write_text(
            json.dumps(
                {
                    "package": "mlx-vlm",
                    "import_name": "mlx_vlm",
                    "sha": "a22a364af9d7ee5e7e063881923cf18a3f42533d",
                    "version": "0.8.0",
                    "overlay": str(vlm_ov),
                }
            ),
            encoding="utf-8",
        )

        rc = build_mlx.main(
            [
                "--dir",
                str(mlx_dir),
                "--overlays-dir",
                str(py_root),
                "--python",
                str(tmp_path / "missing-py"),
                "--status",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "deadbeef1234" in out
        assert "#4826@abcd1234" in out
        assert "mlx-vlm" in out
        assert "a22a364af9" in out

        # --remove mlx-vlm leaves mlx overlay and .repos untouched.
        assert (
            build_mlx.main(
                ["--dir", str(mlx_dir), "--overlays-dir", str(py_root), "--remove", "mlx-vlm"]
            )
            == 0
        )
        assert not vlm_ov.exists()
        assert mlx_ov.exists()
        assert (repo_keep / "keep.txt").exists()

        # --remove mlx removes mlx overlay only, leaving .git and py_root overlays.
        (vlm_ov / "mlx_vlm").mkdir(parents=True)
        assert (
            build_mlx.main(
                ["--dir", str(mlx_dir), "--overlays-dir", str(py_root), "--remove", "mlx"]
            )
            == 0
        )
        assert not mlx_ov.exists()
        assert (mlx_dir / ".git").exists()
        assert vlm_ov.exists()

        # --remove (const='all') cleans both mlx overlay and pure-Python overlays, keeping .git and .repos.
        (mlx_ov / "mlx").mkdir(parents=True)
        ((py_root / "transformers") / "transformers").mkdir(parents=True)
        assert (
            build_mlx.main(
                ["--dir", str(mlx_dir), "--overlays-dir", str(py_root), "--remove"]
            )
            == 0
        )
        assert not mlx_ov.exists()
        assert not vlm_ov.exists()
        assert not (py_root / "transformers").exists()
        assert (mlx_dir / ".git").exists()
        assert (repo_keep / "keep.txt").exists()


def test_sync_python_package_cleans_gitignored_build_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    _git(upstream, "config", "user.email", "t@e.st")
    _git(upstream, "config", "user.name", "test")
    (upstream / ".gitignore").write_text("build/\n*.egg-info/\n")
    (upstream / "pkg.py").write_text("VALUE = 1\n")
    _git(upstream, "add", ".gitignore", "pkg.py")
    _git(upstream, "commit", "-qm", "init")

    overlays_root = tmp_path / "overlays"
    repo_dir = overlays_root / ".repos" / "pkg"
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "-q", str(upstream), str(repo_dir)],
        check=True,
    )

    stale_meta = (
        repo_dir / "build" / "bdist.macosx-11.0-arm64" / "wheel" / "pkg-0.1.0.dist-info" / "METADATA"
    )
    stale_meta.parent.mkdir(parents=True, exist_ok=True)
    stale_meta.write_text("Name: pkg\n")
    stale_egg = repo_dir / "pkg.egg-info" / "PKG-INFO"
    stale_egg.parent.mkdir(parents=True, exist_ok=True)
    stale_egg.write_text("Name: pkg\n")

    staged_calls: list[Path] = []

    def _fake_stage(rdir: Path, *_a, **_kw) -> dict:
        assert not (rdir / "build").exists()
        assert not (rdir / "pkg.egg-info").exists()
        staged_calls.append(rdir)
        return {"package": "pkg", "version": "0.1.0", "sha": _sha(rdir, "HEAD")}

    monkeypatch.setattr(build_mlx, "stage_python_overlay", _fake_stage)

    manifest = build_mlx.sync_python_package(
        "pkg",
        overlays_root=overlays_root,
        target_py=Path(sys.executable),
        repo_url=str(upstream),
        import_name="pkg",
        rev="main",
        rebuild=False,
        clean=False,
        offline=True,
    )
    assert staged_calls == [repo_dir]
    assert manifest["version"] == "0.1.0"



@pytest.mark.unit
class TestVerifyCompile:
    def test_verify_compile_builds_fresh_worktree_and_stages_nothing(
        self, mlx_clone: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _git(mlx_clone, "checkout", "-q", "--detach", "v0.32.4")
        head_before = _sha(mlx_clone, "HEAD")
        target_sha = _sha(mlx_clone, "v0.32.5")

        overlay = mlx_clone / "overlay"
        (overlay / "mlx" / "lib").mkdir(parents=True)
        (overlay / "mlx" / "lib" / "mlx.metallib").write_bytes(b"live-metallib")
        (mlx_clone / "build").mkdir()
        manifest = build_mlx.manifest_path(mlx_clone)
        manifest.write_text(json.dumps({"sha": target_sha, "prs": []}), encoding="utf-8")
        manifest_before = manifest.read_text(encoding="utf-8")

        calls: dict = {}

        def _fake_build_wheel(path, *, target_py, jobs, clean, cmake_args):
            calls["path"] = path
            calls["clean"] = clean
            calls["sha"] = _sha(path, "HEAD")
            calls["fresh"] = not (path / "build").exists()
            whl = path / "dist" / "mlx-0.32.5-cp314-cp314-macosx_14_0_arm64.whl"
            whl.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(whl, "w") as zf:
                zf.writestr("mlx/lib/mlx.metallib", b"fresh-metallib")
                zf.writestr("mlx/lib/libmlx.dylib", b"d")
            return whl

        def _fake_verify(target_py, overlay_dir, sha, *, short_sha=None):
            calls["verified_overlay"] = overlay_dir
            calls["verified_sha"] = sha
            return {"version": f"0.32.5+{sha[:8]}", "metal": True, "window_size": True}

        monkeypatch.setattr(build_mlx, "build_wheel", _fake_build_wheel)
        monkeypatch.setattr(build_mlx, "verify_overlay", _fake_verify)

        rev, prs = build_mlx.resolve_mlx_target(
            mlx_clone, rev_arg=None, cli_prs=[], no_prs=False, from_manifest=True, offline=True
        )
        assert (rev, prs) == (target_sha, [])

        result = build_mlx.verify_mlx_compile(
            path=mlx_clone,
            target_py=tmp_path / "py",
            rev=rev,
            prs_to_apply=prs,
            jobs=2,
            offline=True,
            cmake_args=[],
        )

        assert result["sha"] == target_sha
        assert result["metallib_bytes"] == len(b"fresh-metallib")
        assert calls["sha"] == target_sha and calls["clean"] is True and calls["fresh"] is True
        assert calls["path"] != mlx_clone and not calls["path"].is_relative_to(mlx_clone)
        assert not calls["path"].exists()
        assert not calls["verified_overlay"].is_relative_to(mlx_clone)

        assert _sha(mlx_clone, "HEAD") == head_before
        assert (overlay / "mlx" / "lib" / "mlx.metallib").read_bytes() == b"live-metallib"
        assert manifest.read_text(encoding="utf-8") == manifest_before
        worktrees = subprocess.run(
            ["git", "-C", str(mlx_clone), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert worktrees.count("worktree ") == 1

    def test_verify_compile_cleans_up_on_failed_build(
        self, mlx_clone: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        seen: dict = {}

        def _failing_build(path, **_kwargs):
            seen["path"] = path
            build_mlx.die("compile failed")

        monkeypatch.setattr(build_mlx, "build_wheel", _failing_build)
        with pytest.raises(SystemExit):
            build_mlx.verify_mlx_compile(
                path=mlx_clone,
                target_py=tmp_path / "py",
                rev="v0.32.5",
                prs_to_apply=[],
                jobs=2,
                offline=True,
                cmake_args=[],
            )
        assert not seen["path"].exists()
        worktrees = subprocess.run(
            ["git", "-C", str(mlx_clone), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert worktrees.count("worktree ") == 1

    def test_verify_compile_rejects_staging_flags(self, tmp_path: Path):
        base = ["--dir", str(tmp_path / "mlx"), "--offline", "--verify-compile"]
        for extra in (["--install"], ["--clean"], ["--rebuild"], ["--with", "transformers"], ["--only", "mlx-vlm"]):
            with pytest.raises(SystemExit) as exc:
                build_mlx.main([*base, *extra])
            assert exc.value.code == 1
        with pytest.raises(SystemExit) as exc:
            build_mlx.main(["--dir", str(tmp_path / "mlx"), "--keep"])
        assert exc.value.code == 1


@pytest.mark.unit
class TestPruneWheels:
    @staticmethod
    def _touch_wheel(dist: Path, name: str, mtime: int, size: int = 1024) -> Path:
        p = dist / name
        p.write_bytes(b"w" * size)
        os.utime(p, (mtime, mtime))
        return p

    def test_prune_wheels_keeps_newest_and_ignores_other_files(self, tmp_path: Path):
        dist = tmp_path / "dist"
        dist.mkdir()
        w1 = self._touch_wheel(dist, "mlx-0.32.5.dev1+aaaa-cp314-arm64.whl", 1000)
        w2 = self._touch_wheel(dist, "mlx-0.32.5.dev2+bbbb-cp314-arm64.whl", 2000)
        w3 = self._touch_wheel(dist, "mlx-0.33.0.dev3+cccc-cp314-arm64.whl", 3000)
        w4 = self._touch_wheel(dist, "mlx-0.33.0.dev4+dddd-cp314-arm64.whl", 4000)
        other_whl = self._touch_wheel(dist, "other-1.0.0-py3-none-any.whl", 500)
        notes = dist / "notes.txt"
        notes.write_text("keep me", encoding="utf-8")

        removed = build_mlx.prune_wheels(dist, keep=2)
        assert removed == sorted([w1, w2], key=lambda p: p.name)
        assert not w1.exists() and not w2.exists()
        assert w3.exists() and w4.exists()
        assert other_whl.exists() and notes.exists()

    def test_prune_wheels_always_protects_active_wheel(self, tmp_path: Path):
        dist = tmp_path / "dist"
        dist.mkdir()
        oldest = self._touch_wheel(dist, "mlx-0.32.5.dev1+aaaa-cp314-arm64.whl", 1000)
        middle = self._touch_wheel(dist, "mlx-0.33.0.dev2+bbbb-cp314-arm64.whl", 2000)
        newest = self._touch_wheel(dist, "mlx-0.33.0.dev3+cccc-cp314-arm64.whl", 3000)

        removed = build_mlx.prune_wheels(dist, keep=2, protect=oldest)
        assert removed == [middle]
        assert oldest.exists() and newest.exists()
        assert not middle.exists()

    def test_cli_prune_wheels_and_keep_wheels_validation(self, tmp_path: Path):
        mlx_dir = tmp_path / "mlx"
        dist = mlx_dir / "dist"
        dist.mkdir(parents=True)
        w1 = self._touch_wheel(dist, "mlx-0.32.5.dev1+aaaa-cp314-arm64.whl", 1000)
        w2 = self._touch_wheel(dist, "mlx-0.32.5.dev2+bbbb-cp314-arm64.whl", 2000)
        w3 = self._touch_wheel(dist, "mlx-0.33.0.dev3+cccc-cp314-arm64.whl", 3000)
        w4 = self._touch_wheel(dist, "mlx-0.33.0.dev4+dddd-cp314-arm64.whl", 4000)

        manifest = build_mlx.manifest_path(mlx_dir)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"wheel": str(w1)}), encoding="utf-8")

        rc = build_mlx.main(["--dir", str(mlx_dir), "--prune-wheels", "--keep-wheels", "2"])
        assert rc == 0
        assert w1.exists() and w4.exists()
        assert not w2.exists() and not w3.exists()

        with pytest.raises(SystemExit) as exc:
            build_mlx.main(["--dir", str(mlx_dir), "--prune-wheels", "--keep-wheels", "0"])
        assert exc.value.code == 1

    def test_sync_mlx_prunes_old_wheels_when_up_to_date(
        self, mlx_clone: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        dist = mlx_clone / "dist"
        dist.mkdir()
        w1 = self._touch_wheel(dist, "mlx-0.32.5.dev1+aaaa-cp314-arm64.whl", 1000)
        w2 = self._touch_wheel(dist, "mlx-0.32.5.dev2+bbbb-cp314-arm64.whl", 2000)
        w3 = self._touch_wheel(dist, "mlx-0.33.0.dev3+cccc-cp314-arm64.whl", 3000)

        monkeypatch.setattr(build_mlx, "ensure_checkout", lambda *_a, **_kw: None)
        monkeypatch.setattr(
            build_mlx,
            "mlx_is_up_to_date",
            lambda *_a, **_kw: {"version": "0.33.0", "wheel": str(w3)},
        )
        result = build_mlx.sync_mlx(
            path=mlx_clone,
            overlay_dir=mlx_clone / "overlay",
            target_py=Path(sys.executable),
            rev="v0.32.5",
            prs_to_apply=[],
            jobs=2,
            clean=False,
            rebuild=False,
            offline=True,
            install=False,
            cmake_args=[],
            keep_wheels=2,
        )
        assert result["wheel"] == str(w3)
        assert not w1.exists()
        assert w2.exists() and w3.exists()


@pytest.mark.unit
class TestToolchain:
    METAL_CMD = ("xcrun", "-sdk", "macosx", "metal", "--version")

    def test_metal_toolchain_fingerprints_or_names_the_fix(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        outputs = {
            ("xcodebuild", "-version"): (0, "Xcode 27.3\nBuild version 27C47", ""),
            self.METAL_CMD: (
                1,
                "",
                "error: error: cannot execute tool 'metal' due to missing Metal Toolchain; "
                "use: xcodebuild -downloadComponent MetalToolchain",
            ),
            ("xcrun", "-sdk", "macosx", "--show-sdk-version"): (0, "27.3", ""),
            ("xcode-select", "-p"): (0, "/Library/Developer/CommandLineTools", ""),
        }
        monkeypatch.setattr(build_mlx, "_capture", lambda cmd, env=None: outputs[tuple(cmd)])

        # Toolchain missing or built for another Xcode: the fix is pinned to this Xcode's build.
        with pytest.raises(SystemExit):
            _real_metal_toolchain()
        assert "xcodebuild -downloadComponent MetalToolchain -buildVersion 27C47" in capsys.readouterr().err

        # Command Line Tools active: no Xcode build to pin, so point at Xcode.app first.
        outputs[("xcodebuild", "-version")] = (1, "", "xcode-select: error: tool 'xcodebuild' requires Xcode")
        with pytest.raises(SystemExit):
            _real_metal_toolchain()
        err = capsys.readouterr().err
        assert "xcode-select -s /Applications/Xcode.app" in err and "-buildVersion" not in err

        outputs[("xcodebuild", "-version")] = (0, "Xcode 27.3\nBuild version 27C47", "")
        outputs[self.METAL_CMD] = (0, TOOLCHAIN["metal"] + "\nTarget: air64-apple-darwin27.3.0", "")
        assert _real_metal_toolchain() == TOOLCHAIN

    def test_sync_mlx_fresh_tree_on_toolchain_change_or_rebuild_only(
        self, mlx_clone: Path, monkeypatch: pytest.MonkeyPatch
    ):
        fresh_flags: list[bool] = []

        def _fake_build_wheel(path, *, target_py, jobs, clean, cmake_args, fresh=False):
            fresh_flags.append(fresh)
            whl = path / "dist" / f"mlx-0.32.5.dev{len(fresh_flags)}-cp314-cp314-macosx_27_0_arm64.whl"
            whl.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(whl, "w") as zf:
                zf.writestr("mlx/lib/mlx.metallib", b"m")
                zf.writestr("mlx/lib/libmlx.dylib", b"d")
            return whl

        monkeypatch.setattr(build_mlx, "ensure_checkout", lambda *_a, **_kw: None)
        monkeypatch.setattr(build_mlx, "build_wheel", _fake_build_wheel)
        monkeypatch.setattr(build_mlx, "verify_overlay", lambda *_a, **_kw: {"version": "0.32.5"})

        def _sync(rev: str = "v0.32.5", rebuild: bool = False) -> None:
            build_mlx.sync_mlx(
                path=mlx_clone,
                overlay_dir=mlx_clone / "overlay",
                target_py=Path(sys.executable),
                rev=rev,
                prs_to_apply=[],
                jobs=2,
                clean=False,
                rebuild=rebuild,
                offline=True,
                install=False,
                cmake_args=[],
            )

        manifest = build_mlx.manifest_path(mlx_clone)
        _sync()  # nothing recorded yet: fresh
        assert json.loads(manifest.read_text(encoding="utf-8"))["toolchain"] == TOOLCHAIN
        _sync()  # same source, same toolchain: up to date, no build
        assert fresh_flags == [True]

        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        old = {**TOOLCHAIN, "metal": "Apple metal version 32023.925 (metalfe-32023.925.6)"}
        manifest.write_text(json.dumps({**recorded, "toolchain": old}), encoding="utf-8")
        _sync()  # toolchain changed: fresh
        _sync(rebuild=True)  # --rebuild: fresh even though up to date
        _sync(rev="v0.32.4")  # source changed, toolchain unchanged: incremental
        _sync(rev="v0.32.4")  # up to date
        assert fresh_flags == [True, True, True, False]

    def test_drop_build_tree_keeps_manifest_and_wheels(self, tmp_path: Path):
        mlx = tmp_path / "mlx"
        kernels = mlx / "build" / "temp.macosx-11.0-arm64-cpython-314" / "mlx.core" / "kernels"
        kernels.mkdir(parents=True)
        (kernels / "arg_reduce.air").write_bytes(b"air")
        (mlx / "build" / "lib.macosx-11.0-arm64-cpython-314").mkdir()
        manifest = build_mlx.manifest_path(mlx)
        manifest.write_text("{}", encoding="utf-8")
        wheel = mlx / "dist" / "mlx-0.33.0-cp314-cp314-macosx_27_0_arm64.whl"
        wheel.parent.mkdir()
        wheel.write_bytes(b"w")

        build_mlx._drop_build_tree(mlx)

        assert [p.name for p in (mlx / "build").iterdir()] == [manifest.name]
        assert wheel.exists()
