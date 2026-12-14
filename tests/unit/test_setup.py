"""Unit tests for scripts/setup.py onboarding script."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tomllib
from unittest.mock import patch

import pytest


def _load_setup_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "setup.py"
    spec = importlib.util.spec_from_file_location("heylook_setup_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


setup_mod = _load_setup_module()


def _make_probe(
    tmp_path: Path,
    *,
    uv_path: str | None = "/usr/local/bin/uv",
    git_path: str | None = "/usr/bin/git",
    brew_path: str | None = "/opt/homebrew/bin/brew",
    cmake_path: str | None = "/opt/homebrew/bin/cmake",
    xcode_dev_dir: str | None = "/Applications/Xcode.app/Contents/Developer",
    xcode_app_installed: bool = True,
    metal_compiler_ok: bool | None = True,
    config_exists: bool = False,
    existing_folders: tuple[str, ...] = (),
    xcode_build: str | None = "27C47",
) -> setup_mod.EnvProbe:
    return setup_mod.EnvProbe(
        platform="darwin",
        arch="arm64",
        total_ram_gb=64.0,
        metal_working_set_gb=53.8,
        wired_limit_configured=False,
        uv_path=uv_path,
        git_path=git_path,
        brew_path=brew_path,
        cmake_path=cmake_path,
        xcode_dev_dir=xcode_dev_dir,
        xcode_app_installed=xcode_app_installed,
        metal_compiler_ok=metal_compiler_ok,
        config_path=tmp_path / "heylook.toml",
        existing_folders=existing_folders,
        config_exists=config_exists,
        xcode_build=xcode_build,
    )


class TestConfigRendering:
    def test_render_heylook_toml_valid_and_top_level_order(self, tmp_path: Path):
        first_dir = str(tmp_path / "My Models" / "llms")
        second_dir = str(tmp_path / "Fast Drive" / "models")
        text = setup_mod.render_heylook_toml(
            [first_dir, second_dir],
            allowed_hosts=["mac.local", "box.tailnet.ts.net"],
        )
        parsed = tomllib.loads(text)
        assert parsed["max_loaded_models"] == 1
        assert parsed["idle_unload_seconds"] == 1800
        assert parsed["allowed_hosts"] == ["mac.local", "box.tailnet.ts.net"]
        assert parsed["scan"]["folders"] == [first_dir, second_dir]
        assert parsed["settings"]["observability_level"] == "off"

        cfg_path = tmp_path / "heylook.toml"
        setup_mod.write_config_atomic(cfg_path, text)
        exists, folders = setup_mod.read_existing_scan_folders(cfg_path)
        assert exists is True
        assert folders == (first_dir, second_dir)


class TestPrereqCalculation:
    def test_pypi_mlx_only_needs_no_cmake_or_xcode(self, tmp_path: Path):
        probe = _make_probe(
            tmp_path,
            cmake_path=None,
            xcode_dev_dir=None,
            xcode_app_installed=False,
            metal_compiler_ok=False,
        )
        plan = setup_mod.SetupPlan(config_path=probe.config_path)
        assert setup_mod.compute_missing_prereqs(probe, plan) == []

    def test_mlx_vlm_overlay_needs_git_only(self, tmp_path: Path):
        probe = _make_probe(
            tmp_path,
            git_path=None,
            cmake_path=None,
            xcode_dev_dir=None,
            xcode_app_installed=False,
            metal_compiler_ok=False,
        )
        plan = setup_mod.SetupPlan(config_path=probe.config_path, mlx_vlm_overlay=True)
        missing = setup_mod.compute_missing_prereqs(probe, plan)
        assert [m.name for m in missing] == ["git"]
        assert missing[0].commands == (("brew", "install", "git"),)
        assert missing[0].auto_runnable is True

    def test_mlx_overlay_missing_cmake_and_metal_toolchain(self, tmp_path: Path):
        probe = _make_probe(
            tmp_path,
            cmake_path=None,
            xcode_dev_dir="/Applications/Xcode.app/Contents/Developer",
            xcode_app_installed=True,
            metal_compiler_ok=False,
        )
        plan = setup_mod.SetupPlan(config_path=probe.config_path, mlx_overlay=True)
        missing = setup_mod.compute_missing_prereqs(probe, plan)
        assert [m.name for m in missing] == ["cmake", "Xcode Metal Toolchain"]
        assert all(m.auto_runnable for m in missing)
        assert missing[1].commands == (
            ("xcodebuild", "-downloadComponent", "MetalToolchain", "-buildVersion", "27C47"),
        )

    def test_mlx_overlay_without_xcode_app_is_manual(self, tmp_path: Path):
        probe = _make_probe(
            tmp_path,
            xcode_dev_dir="/Library/Developer/CommandLineTools",
            xcode_app_installed=False,
            metal_compiler_ok=False,
        )
        plan = setup_mod.SetupPlan(config_path=probe.config_path, mlx_overlay=True)
        missing = setup_mod.compute_missing_prereqs(probe, plan)
        assert [m.name for m in missing] == ["Xcode + Metal Toolchain"]
        assert missing[0].auto_runnable is False
        assert missing[0].manual_steps[-1].startswith("uv run scripts/setup.py --mlx-overlay")

    def test_metal_toolchain_download_is_pinned_or_not_offered(self, tmp_path: Path):
        # Every Metal branch, Xcode build known or not: a bare -downloadComponent can
        # install another Xcode's toolchain, so a download is pinned or replaced by a rerun.
        for dev_dir, installed in (
            ("/Applications/Xcode.app/Contents/Developer", True),  # Xcode active
            ("/Library/Developer/CommandLineTools", True),  # Xcode installed, not active
            ("/Library/Developer/CommandLineTools", False),  # no Xcode.app
        ):
            for build in ("27C47", None):
                probe = _make_probe(
                    tmp_path,
                    xcode_dev_dir=dev_dir,
                    xcode_app_installed=installed,
                    metal_compiler_ok=False,
                    xcode_build=build,
                )
                plan = setup_mod.SetupPlan(config_path=probe.config_path, mlx_overlay=True)
                [item] = setup_mod.compute_missing_prereqs(probe, plan)
                downloads = [c for c in item.commands if "-downloadComponent" in c]
                assert all(c[-2:] == ("-buildVersion", "27C47") for c in downloads), (dev_dir, build)
                assert not any("-downloadComponent" in s for s in item.manual_steps), (dev_dir, build)
                assert bool(downloads) == bool(build and installed), (dev_dir, build)
                if not downloads:
                    assert any(s.startswith("uv run scripts/setup.py --mlx-overlay") for s in item.manual_steps)

    @pytest.mark.skipif(sys.platform != "darwin", reason="probe_environment reads Xcode on macOS only")
    def test_probe_reads_build_of_the_xcode_the_fix_activates(self, tmp_path: Path):
        xcode_app = tmp_path / "Xcode.app" / "Contents" / "Developer"
        xcode_app.mkdir(parents=True)
        asked: list[str] = []

        def probe_with(active_dev_dir: str, metal_rc: int):
            def fake_capture(cmd, *, timeout=10.0):
                if cmd[0] == "xcode-select":
                    return 0, active_dev_dir, ""
                if cmd[0] == "xcrun":
                    return metal_rc, "", ""
                return 1, "", ""

            def fake_build(developer_dir):
                asked.append(developer_dir)
                return "27C47"

            with (
                patch.object(setup_mod, "_run_capture", side_effect=fake_capture),
                patch.object(setup_mod, "XCODE_APP_DEV_DIR", xcode_app),
                patch.object(setup_mod, "xcode_build_version", side_effect=fake_build),
            ):
                return setup_mod.probe_environment(tmp_path / "heylook.toml")

        # Command Line Tools active: the fix selects Xcode.app, so its build is read.
        assert probe_with("/Library/Developer/CommandLineTools", 1).xcode_build == "27C47"
        assert asked == [str(xcode_app)]
        # Another Xcode.app active: that one's build is read.
        other = "/Applications/Xcode-beta.app/Contents/Developer"
        probe_with(other, 1)
        assert asked[-1] == other
        # Metal compiler works: nothing is asked.
        assert probe_with(other, 0).xcode_build is None
        assert len(asked) == 2

    def test_llama_missing_clt_and_cmake(self, tmp_path: Path):
        probe = _make_probe(
            tmp_path,
            cmake_path=None,
            xcode_dev_dir=None,
            xcode_app_installed=False,
            metal_compiler_ok=False,
        )
        plan = setup_mod.SetupPlan(config_path=probe.config_path, build_llama=True)
        missing = setup_mod.compute_missing_prereqs(probe, plan)
        assert [m.name for m in missing] == ["cmake", "Xcode Command Line Tools"]


class TestPrereqInteractiveChoices:
    def test_interactive_install_for_me_runs_commands_and_reprobes(self, tmp_path: Path):
        missing_probe = _make_probe(tmp_path, cmake_path=None)
        fixed_probe = _make_probe(tmp_path, cmake_path="/opt/homebrew/bin/cmake")
        plan = setup_mod.SetupPlan(config_path=missing_probe.config_path, build_llama=True)
        ran: list[tuple[str, ...]] = []

        def fake_runner(cmd):
            ran.append(tuple(cmd))
            return 0

        proceed, updated = setup_mod.handle_missing_prereqs(
            missing_probe,
            plan,
            interactive=True,
            runner=fake_runner,
            input_fn=lambda _: "i",
            probe_fn=lambda *a, **k: fixed_probe,
        )
        assert proceed is True
        assert updated is fixed_probe
        assert ran == [("brew", "install", "cmake")]

    def test_interactive_show_commands_runs_nothing_and_stops(self, tmp_path: Path, capsys):
        probe = _make_probe(tmp_path, cmake_path=None)
        plan = setup_mod.SetupPlan(config_path=probe.config_path, build_llama=True)
        ran: list[tuple[str, ...]] = []

        proceed, _ = setup_mod.handle_missing_prereqs(
            probe,
            plan,
            interactive=True,
            runner=lambda cmd: (ran.append(tuple(cmd)), 0)[1],
            input_fn=lambda _: "s",
        )
        assert proceed is False
        assert ran == []
        out = capsys.readouterr().out
        assert "brew install cmake" in out

    def test_interactive_skip_disables_optional_builds_and_continues(self, tmp_path: Path):
        probe = _make_probe(tmp_path, cmake_path=None, metal_compiler_ok=False, xcode_app_installed=False)
        plan = setup_mod.SetupPlan(
            config_path=probe.config_path,
            mlx_overlay=True,
            build_llama=True,
        )
        ran: list[tuple[str, ...]] = []

        proceed, _ = setup_mod.handle_missing_prereqs(
            probe,
            plan,
            interactive=True,
            runner=lambda cmd: (ran.append(tuple(cmd)), 0)[1],
            input_fn=lambda _: "k",
        )
        assert proceed is True
        assert ran == []
        assert plan.mlx_overlay is False
        assert plan.build_llama is False

    def test_noninteractive_prints_commands_unless_install_prereqs(self, tmp_path: Path, capsys):
        probe = _make_probe(tmp_path, cmake_path=None)
        plan = setup_mod.SetupPlan(config_path=probe.config_path, build_llama=True)
        ran: list[tuple[str, ...]] = []

        proceed, _ = setup_mod.handle_missing_prereqs(
            probe,
            plan,
            interactive=False,
            runner=lambda cmd: (ran.append(tuple(cmd)), 0)[1],
        )
        assert proceed is False
        assert ran == []
        assert "brew install cmake" in capsys.readouterr().out

        fixed_probe = _make_probe(tmp_path, cmake_path="/opt/homebrew/bin/cmake")
        plan.install_prereqs = True
        proceed2, _ = setup_mod.handle_missing_prereqs(
            probe,
            plan,
            interactive=False,
            runner=lambda cmd: (ran.append(tuple(cmd)), 0)[1],
            probe_fn=lambda *a, **k: fixed_probe,
        )
        assert proceed2 is True
        assert ran == [("brew", "install", "cmake")]


class TestInteractivePlanAndMain:
    def test_interactive_prompts_populate_plan(self, tmp_path: Path):
        probe = _make_probe(tmp_path, config_exists=False)
        args = setup_mod.build_parser().parse_args(["--config", str(probe.config_path)])
        answers = iter([str(tmp_path / "models"), "y", "n", "n", "y"])

        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys.stdout, "isatty", return_value=True),
        ):
            plan = setup_mod.resolve_interactive_plan(args, probe, input_fn=lambda _: next(answers))

        assert plan.update_config is True
        assert plan.models_dirs == [str(tmp_path / "models")]
        assert plan.mlx_vlm_overlay is True
        assert plan.mlx_overlay is False
        assert plan.build_llama is False
        assert plan.install_service is True

    def test_main_noninteractive_writes_config_and_runs_expected_steps(self, tmp_path: Path):
        cfg_path = tmp_path / "heylook.toml"
        models_dir = tmp_path / "my-models"
        probe = _make_probe(tmp_path)
        ran: list[list[str]] = []

        def fake_step(cmd, **kwargs):
            ran.append(list(cmd))
            return 0

        with (
            patch.object(setup_mod, "probe_environment", return_value=probe),
            patch.object(setup_mod, "_run_step", side_effect=fake_step),
            patch.object(setup_mod, "print_discovered_models_summary"),
        ):
            rc = setup_mod.main(
                [
                    "--config",
                    str(cfg_path),
                    "--models-dir",
                    str(models_dir),
                    "--mlx-vlm-overlay",
                    "--yes",
                ]
            )

        assert rc == 0
        assert cfg_path.is_file()
        assert models_dir.is_dir()
        parsed = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        assert parsed["scan"]["folders"] == [str(models_dir)]
        assert ran == [
            ["uv", "sync", "--no-dev"],
            ["uv", "run", "--no-sync", "heylook", "presets", "sync", "--bundled", "--apply"],
            ["uv", "run", "scripts/build_mlx.py", "--only", "mlx-vlm"],
        ]

    def test_main_check_only_writes_nothing(self, tmp_path: Path):
        cfg_path = tmp_path / "heylook.toml"
        probe = _make_probe(tmp_path)
        ran: list[list[str]] = []

        with (
            patch.object(setup_mod, "probe_environment", return_value=probe),
            patch.object(setup_mod, "_run_step", side_effect=lambda cmd, **kw: (ran.append(list(cmd)), 0)[1]),
        ):
            rc = setup_mod.main(["--config", str(cfg_path), "--check"])

        assert rc == 0
        assert not cfg_path.exists()
        assert ran == []

    def test_print_discovered_models_summary_formats_verdicts(self, tmp_path: Path, capsys):
        fake_venv = tmp_path / ".venv" / "bin" / "python"
        fake_venv.parent.mkdir(parents=True)
        fake_venv.write_text("", encoding="utf-8")
        payload = (
            '{"working_set_gb": 48.0, "models": ['
            '{"id": "m-fit", "provider": "mlx", "drafter": "m-fit-mtp", "weights_gb": 16.0, "verdict": "pass"},'
            '{"id": "m-thin", "provider": "mlx", "drafter": "nested mtp/", "weights_gb": 32.0, "verdict": "thin"},'
            '{"id": "m-big", "provider": "gguf", "drafter": null, "weights_gb": 80.0, "verdict": "fail"}'
            "]}"
        )
        with patch.object(setup_mod, "_run_capture", return_value=(0, payload, "")):
            setup_mod.print_discovered_models_summary(tmp_path / "heylook.toml", repo_root=tmp_path)
        out = capsys.readouterr().out
        assert "Metal working set ceiling: 48.0 GiB" in out
        assert "m-fit (mlx, 16.0 GiB, fits)  drafter=m-fit-mtp" in out
        assert "m-thin (mlx, 32.0 GiB, thin)  drafter=nested mtp/" in out
        assert "m-big (gguf, 80.0 GiB, won't fit)" in out

