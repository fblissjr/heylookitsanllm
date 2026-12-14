#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Interactive & flag-driven first-time setup for heylookitsanllm.

Runs before ``.venv`` exists (stdlib-only) so a fresh clone can be brought up
with one command:

    uv run scripts/setup.py

What it does:
  1. Checks platform, unified RAM / Metal working-set ceiling, and tools
     (``uv``, ``git``, plus ``cmake`` / Xcode / Metal Toolchain when optional
     C++ builds are selected).
  2. Creates ``heylook.toml`` (never overwriting an existing config unless
     asked) with ``[scan].folders`` pointing at your models directory.
  3. Runs ``uv sync --no-dev`` (or ``uv sync`` with ``--dev``).
  4. Seeds the bundled starter presets (``heylook presets sync --bundled --apply``).
  5. Optionally stages bleeding-edge overlays (``scripts/build_mlx.py``),
     builds ``llama-server`` (``scripts/build_llama.py``), or installs the
     background LaunchAgent / systemd service (``heylookllm service install``).
  6. Scans the configured model folder via ``heylook_llm`` and prints found
     models, auto-paired drafters, and RAM fit against this machine.

Missing system prerequisites (``cmake``, Xcode Metal Toolchain, etc.) are never
installed silently: in interactive mode the script asks whether to install them
for you or show the exact commands; in non-interactive mode it prints the
commands unless ``--install-prereqs`` is explicitly passed.

Examples:
    uv run scripts/setup.py                                      # interactive setup
    uv run scripts/setup.py --check                              # read-only preflight
    uv run scripts/setup.py --models-dir /path/to/models --yes   # non-interactive PyPI MLX setup
    uv run scripts/setup.py --models-dir /path/to/models --mlx-vlm-overlay --yes
    uv run scripts/setup.py --models-dir /path/to/models --mlx-overlay --llama --service --yes
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tomllib
from typing import Callable, Sequence

# The Metal Toolchain download lives in build_mlx.py, which also prints it when a
# compile cannot start: one definition, so the pin to the Xcode build cannot drift.
sys.path.insert(0, str(Path(__file__).parent))
from build_mlx import metal_toolchain_download_cmd, xcode_build_version  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = str(Path.home() / "Models")
DEFAULT_MAX_LOADED_MODELS = 1
DEFAULT_IDLE_UNLOAD_SECONDS = 1800
XCODE_APP_DEV_DIR = Path("/Applications/Xcode.app/Contents/Developer")
_GIB = 1024 ** 3


_TTY = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text


def bold(text: str) -> str:
    return _c("1", text)


def green(text: str) -> str:
    return _c("32", text)


def yellow(text: str) -> str:
    return _c("33", text)


def red(text: str) -> str:
    return _c("31", text)


def dim(text: str) -> str:
    return _c("2", text)


@dataclass(frozen=True)
class EnvProbe:
    """Snapshot of the local machine and toolchain."""

    platform: str
    arch: str
    total_ram_gb: float | None
    metal_working_set_gb: float | None
    wired_limit_configured: bool
    uv_path: str | None
    git_path: str | None
    brew_path: str | None
    cmake_path: str | None
    xcode_dev_dir: str | None
    xcode_app_installed: bool
    metal_compiler_ok: bool | None
    config_path: Path
    existing_folders: tuple[str, ...] = ()
    config_exists: bool = False
    # Build of the Xcode the Metal fix makes active; probed only when the compiler fails.
    xcode_build: str | None = None

    @property
    def is_macos(self) -> bool:
        return self.platform == "darwin"

    @property
    def is_apple_silicon(self) -> bool:
        return self.is_macos and self.arch in ("arm64", "aarch64")

    @property
    def xcode_clt_ok(self) -> bool:
        return bool(self.xcode_dev_dir)

    @property
    def xcode_app_active(self) -> bool:
        return bool(self.xcode_dev_dir and ".app/Contents/Developer" in self.xcode_dev_dir)


@dataclass(frozen=True)
class PrereqAction:
    """One missing prerequisite needed for a selected build option."""

    name: str
    needed_for: tuple[str, ...]
    commands: tuple[tuple[str, ...], ...] = ()
    manual_steps: tuple[str, ...] = ()
    auto_runnable: bool = False
    requires_sudo: bool = False


@dataclass
class SetupPlan:
    """Resolved setup choices after flags and optional interactive prompts."""

    config_path: Path
    models_dirs: list[str] = field(default_factory=list)
    allowed_hosts: list[str] = field(default_factory=list)
    update_config: bool = True
    dev: bool = False
    skip_sync: bool = False
    skip_presets: bool = False
    mlx_vlm_overlay: bool = False
    mlx_overlay: bool = False
    build_llama: bool = False
    install_service: bool = False
    install_prereqs: bool = False
    check_only: bool = False


def _run_capture(cmd: Sequence[str], *, timeout: float = 10.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", str(exc)


def _sysctl_int(key: str) -> int | None:
    rc, out, _ = _run_capture(["sysctl", "-n", key], timeout=3.0)
    if rc != 0 or not out:
        return None
    try:
        return int(out.strip())
    except ValueError:
        return None


def _linux_total_ram_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    return (int(parts[1]) * 1024) / _GIB
    except (OSError, ValueError):
        pass
    return None


def read_existing_scan_folders(config_path: Path) -> tuple[bool, tuple[str, ...]]:
    """Return ``(exists, folders)`` from an existing ``heylook.toml``."""
    if not config_path.is_file():
        return False, ()
    try:
        data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return True, ()
    scan = data.get("scan")
    if isinstance(scan, dict) and isinstance(scan.get("folders"), list):
        return True, tuple(str(f) for f in scan["folders"] if str(f).strip())
    return True, ()


def probe_environment(
    config_path: Path,
    *,
    check_metal: bool = True,
) -> EnvProbe:
    """Inspect OS, RAM, installed tools, and existing ``heylook.toml``."""
    plat = sys.platform
    arch = platform.machine()
    total_ram_gb: float | None = None
    metal_ws_gb: float | None = None
    wired_configured = False

    if plat == "darwin":
        mem = _sysctl_int("hw.memsize")
        if mem and mem > 0:
            total_ram_gb = mem / _GIB
            wired_mb = _sysctl_int("iogpu.wired_limit_mb")
            if wired_mb and wired_mb > 0:
                metal_ws_gb = wired_mb / 1024.0
                wired_configured = True
            else:
                metal_ws_gb = total_ram_gb * 0.84
    elif plat.startswith("linux"):
        total_ram_gb = _linux_total_ram_gb()

    xcode_dev_dir: str | None = None
    xcode_app_installed = False
    metal_ok: bool | None = None
    if plat == "darwin":
        rc, out, _ = _run_capture(["xcode-select", "-p"], timeout=3.0)
        if rc == 0 and out:
            xcode_dev_dir = out
        xcode_app_installed = XCODE_APP_DEV_DIR.is_dir()
        if check_metal:
            rc_m, _, _ = _run_capture(["xcrun", "-sdk", "macosx", "metal", "-v"], timeout=5.0)
            metal_ok = rc_m == 0

    exists, folders = read_existing_scan_folders(config_path)
    probe = EnvProbe(
        platform=plat,
        arch=arch,
        total_ram_gb=total_ram_gb,
        metal_working_set_gb=metal_ws_gb,
        wired_limit_configured=wired_configured,
        uv_path=shutil.which("uv"),
        git_path=shutil.which("git"),
        brew_path=shutil.which("brew"),
        cmake_path=shutil.which("cmake"),
        xcode_dev_dir=xcode_dev_dir,
        xcode_app_installed=xcode_app_installed,
        metal_compiler_ok=metal_ok,
        config_path=config_path,
        existing_folders=folders,
        config_exists=exists,
    )
    if probe.metal_compiler_ok is False:
        # The download must match the Xcode that will be active once the fix runs.
        target = (
            probe.xcode_dev_dir
            if probe.xcode_app_active
            else (str(XCODE_APP_DEV_DIR) if probe.xcode_app_installed else None)
        )
        if target:
            probe = replace(probe, xcode_build=xcode_build_version(target) or None)
    return probe


def compute_missing_prereqs(probe: EnvProbe, plan: SetupPlan) -> list[PrereqAction]:
    """Return every missing prerequisite required by ``plan``."""
    missing: list[PrereqAction] = []

    if not probe.uv_path:
        if probe.brew_path:
            missing.append(
                PrereqAction(
                    name="uv",
                    needed_for=("Python environment & dependencies",),
                    commands=(("brew", "install", "uv"),),
                    auto_runnable=True,
                )
            )
        else:
            missing.append(
                PrereqAction(
                    name="uv",
                    needed_for=("Python environment & dependencies",),
                    manual_steps=("curl -LsSf https://astral.sh/uv/install.sh | sh",),
                    auto_runnable=False,
                )
            )

    needs_git: list[str] = []
    if plan.mlx_vlm_overlay or plan.mlx_overlay:
        needs_git.append("MLX overlay")
    if plan.build_llama:
        needs_git.append("llama-server build")
    if needs_git and not probe.git_path:
        if probe.brew_path:
            missing.append(
                PrereqAction(
                    name="git",
                    needed_for=tuple(needs_git),
                    commands=(("brew", "install", "git"),),
                    auto_runnable=True,
                )
            )
        else:
            missing.append(
                PrereqAction(
                    name="git",
                    needed_for=tuple(needs_git),
                    manual_steps=(
                        "xcode-select --install" if probe.is_macos else "Install git via your OS package manager",
                    ),
                    auto_runnable=False,
                )
            )

    needs_cmake: list[str] = []
    if plan.mlx_overlay:
        needs_cmake.append("compiled MLX overlay")
    if plan.build_llama:
        needs_cmake.append("llama-server build")
    if needs_cmake and not probe.cmake_path:
        if probe.brew_path:
            missing.append(
                PrereqAction(
                    name="cmake",
                    needed_for=tuple(needs_cmake),
                    commands=(("brew", "install", "cmake"),),
                    auto_runnable=True,
                )
            )
        else:
            missing.append(
                PrereqAction(
                    name="cmake",
                    needed_for=tuple(needs_cmake),
                    manual_steps=(
                        "Install Homebrew (https://brew.sh) then run: brew install cmake"
                        if probe.is_macos
                        else "Install cmake via your OS package manager",
                    ),
                    auto_runnable=False,
                )
            )

    if probe.is_macos and plan.build_llama and not probe.xcode_clt_ok:
        missing.append(
            PrereqAction(
                name="Xcode Command Line Tools",
                needed_for=("llama-server build",),
                manual_steps=("xcode-select --install",),
                auto_runnable=False,
            )
        )

    if probe.is_macos and plan.mlx_overlay and probe.metal_compiler_ok is not True:
        # A bare -downloadComponent can install another Xcode's toolchain, which the
        # active Xcode reports as uninstalled: the download is always pinned.
        download = (
            (tuple(metal_toolchain_download_cmd(probe.xcode_build)),) if probe.xcode_build else ()
        )
        rerun = (
            "uv run scripts/setup.py --mlx-overlay  "
            "(again: it downloads the Metal Toolchain pinned to the active Xcode's build)"
        )
        if not probe.xcode_app_active and not probe.xcode_app_installed:
            missing.append(
                PrereqAction(
                    name="Xcode + Metal Toolchain",
                    needed_for=("compiled MLX overlay (mlx.metallib)",),
                    manual_steps=(
                        "Install Xcode from the Mac App Store (or https://developer.apple.com/xcode/)",
                        f"sudo xcode-select -s {XCODE_APP_DEV_DIR}",
                        "sudo xcodebuild -license accept",
                        rerun,
                    ),
                    auto_runnable=False,
                )
            )
        elif not probe.xcode_app_active and probe.xcode_app_installed:
            missing.append(
                PrereqAction(
                    name="Xcode active developer dir + Metal Toolchain",
                    needed_for=("compiled MLX overlay (mlx.metallib)",),
                    commands=(
                        ("sudo", "xcode-select", "-s", str(XCODE_APP_DEV_DIR)),
                        ("sudo", "xcodebuild", "-license", "accept"),
                        *download,
                    ),
                    manual_steps=() if download else (rerun,),
                    auto_runnable=True,
                    requires_sudo=True,
                )
            )
        elif download:
            missing.append(
                PrereqAction(
                    name="Xcode Metal Toolchain",
                    needed_for=("compiled MLX overlay (mlx.metallib)",),
                    commands=download,
                    auto_runnable=True,
                )
            )
        else:
            missing.append(
                PrereqAction(
                    name="Xcode Metal Toolchain",
                    needed_for=("compiled MLX overlay (mlx.metallib)",),
                    manual_steps=("xcodebuild -version  (fix what it reports, e.g. sudo xcodebuild -license accept)", rerun),
                    auto_runnable=False,
                )
            )

    return missing


def format_command(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def render_heylook_toml(
    folders: Sequence[str],
    *,
    allowed_hosts: Sequence[str] = (),
    max_loaded_models: int = DEFAULT_MAX_LOADED_MODELS,
    idle_unload_seconds: int = DEFAULT_IDLE_UNLOAD_SECONDS,
) -> str:
    """Render a minimal, valid, override-only ``heylook.toml``."""
    lines = [
        "# heylook.toml -- override-only server configuration (see heylook.example.toml).",
        "# Top-level keys must appear before [scan].",
        "",
    ]
    if allowed_hosts:
        lines.append("allowed_hosts = [")
        for host in allowed_hosts:
            lines.append(f"  {json.dumps(host)},")
        lines.append("]")
        lines.append("")
    lines.extend(
        [
            f"max_loaded_models = {int(max_loaded_models)}",
            f"idle_unload_seconds = {int(idle_unload_seconds)}",
            "",
            "[scan]",
            "# Every MLX or GGUF model directory under these folders is served automatically.",
            "# Drafters auto-pair from <model>/mtp/ or a sibling <model>-mtp folder.",
            "folders = [",
        ]
    )
    for folder in folders:
        lines.append(f"  {json.dumps(folder)},")
    lines.extend(
        [
            "]",
            "",
            "[settings]",
            'observability_level = "off"',
            "observability_retention_days = 30",
            "",
        ]
    )
    text = "\n".join(lines)
    # Fail closed if the rendered TOML is ever invalid.
    tomllib.loads(text)
    return text


def write_config_atomic(config_path: Path, content: str) -> None:
    """Validate and atomically write ``heylook.toml``."""
    tomllib.loads(content)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = config_path.with_suffix(".toml.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, config_path)


def _prompt_line(prompt: str, default: str = "", *, input_fn: Callable[[str], str] = input) -> str:
    suffix = f" [{default}]" if default else ""
    raw = input_fn(f"{prompt}{suffix}: ").strip()
    return raw if raw else default


def _prompt_yes_no(
    prompt: str,
    *,
    default: bool = False,
    input_fn: Callable[[str], str] = input,
) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        raw = input_fn(f"{prompt} [{hint}]: ").strip().lower()
        if not raw:
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("  Please answer y or n.")


def _prompt_choice(
    prompt: str,
    choices: Sequence[tuple[str, str]],
    *,
    default: str,
    input_fn: Callable[[str], str] = input,
) -> str:
    keys = {k.lower(): k for k, _ in choices}
    for key, label in choices:
        marker = bold(f"[{key}]") if key == default else f"[{key}]"
        print(f"  {marker} {label}")
    while True:
        raw = input_fn(f"{prompt} [{default}]: ").strip().lower()
        if not raw:
            return default
        if raw in keys:
            return keys[raw]
        print(f"  Choose one of: {', '.join(k for k, _ in choices)}")


def print_probe_summary(probe: EnvProbe) -> None:
    print(bold("\nHeylook Environment"))
    if probe.is_apple_silicon:
        os_desc = f"macOS Apple Silicon ({probe.arch})"
    elif probe.is_macos:
        os_desc = f"macOS ({probe.arch}) -- note: MLX requires Apple Silicon"
    else:
        os_desc = f"{probe.platform} ({probe.arch}) -- note: MLX is macOS Apple Silicon only"
    print(f"  Platform:      {os_desc}")

    if probe.total_ram_gb is not None:
        ram_str = f"{probe.total_ram_gb:.0f} GiB unified RAM"
        if probe.metal_working_set_gb is not None:
            ws_note = "wired limit" if probe.wired_limit_configured else "~84% OS default"
            ram_str += f" (Metal working set: ~{probe.metal_working_set_gb:.0f} GiB, {ws_note})"
        print(f"  Memory:        {ram_str}")

    def _status(ok: bool, yes_text: str, no_text: str) -> str:
        return green(yes_text) if ok else yellow(no_text)

    print(f"  uv:            {_status(bool(probe.uv_path), probe.uv_path or '', 'missing')}")
    print(f"  git:           {_status(bool(probe.git_path), probe.git_path or '', 'missing')}")
    print(f"  cmake:         {_status(bool(probe.cmake_path), probe.cmake_path or '', 'not installed (only needed for C++ builds)')}")
    if probe.is_macos:
        if probe.metal_compiler_ok is True:
            xcode_str = green(f"ready ({probe.xcode_dev_dir})")
        elif probe.xcode_app_active:
            xcode_str = yellow("Xcode active, MetalToolchain missing (only needed to compile MLX)")
        elif probe.xcode_app_installed:
            xcode_str = yellow("Xcode.app installed, xcode-select points to CLT")
        elif probe.xcode_clt_ok:
            xcode_str = dim(f"Command Line Tools ({probe.xcode_dev_dir}) -- enough for PyPI MLX & llama.cpp")
        else:
            xcode_str = yellow("not installed (needed only for C++ builds)")
        print(f"  Xcode/Metal:   {xcode_str}")

    if probe.config_exists:
        folders = ", ".join(probe.existing_folders) if probe.existing_folders else "(no [scan].folders)"
        print(f"  Config:        {probe.config_path} (existing: {folders})")
    else:
        print(f"  Config:        {probe.config_path} (not created yet)")


def print_prereq_commands(missing: Sequence[PrereqAction]) -> None:
    print(bold("\nCommands to install missing prerequisites:"))
    for item in missing:
        needed = ", ".join(item.needed_for)
        print(f"\n  # {item.name} (needed for: {needed})")
        for step in item.manual_steps:
            print(f"  {step}")
        for cmd in item.commands:
            print(f"  {format_command(cmd)}")


def resolve_interactive_plan(
    args: argparse.Namespace,
    probe: EnvProbe,
    *,
    input_fn: Callable[[str], str] = input,
) -> SetupPlan:
    """Build a ``SetupPlan`` by combining CLI flags with interactive prompts."""
    plan = SetupPlan(
        config_path=probe.config_path,
        models_dirs=list(args.models_dir or []),
        allowed_hosts=list(args.allow_host or []),
        dev=bool(args.dev),
        skip_sync=bool(args.skip_sync),
        skip_presets=bool(args.skip_presets),
        mlx_vlm_overlay=bool(args.mlx_vlm_overlay),
        mlx_overlay=bool(args.mlx_overlay),
        build_llama=bool(args.llama),
        install_service=bool(args.service),
        install_prereqs=bool(args.install_prereqs),
        check_only=bool(args.check),
    )

    interactive = (not args.yes) and (not args.check) and sys.stdin.isatty() and sys.stdout.isatty()

    if not interactive:
        if probe.config_exists and not plan.models_dirs and not plan.allowed_hosts:
            plan.update_config = False
            plan.models_dirs = list(probe.existing_folders)
        elif not plan.models_dirs:
            plan.models_dirs = [DEFAULT_MODELS_DIR]
        return plan

    print(bold("\nSetup Options"))

    # 1. Config / models directory
    if probe.config_exists and not plan.models_dirs:
        keep = _prompt_yes_no(
            f"Keep existing {probe.config_path.name}?",
            default=True,
            input_fn=input_fn,
        )
        if keep:
            plan.update_config = False
            plan.models_dirs = list(probe.existing_folders)
        else:
            default_dir = probe.existing_folders[0] if probe.existing_folders else DEFAULT_MODELS_DIR
            chosen = _prompt_line("Models folder for [scan].folders", default_dir, input_fn=input_fn)
            plan.models_dirs = [chosen]
            plan.update_config = True
    elif not plan.models_dirs:
        chosen = _prompt_line("Models folder for [scan].folders", DEFAULT_MODELS_DIR, input_fn=input_fn)
        plan.models_dirs = [chosen]
        plan.update_config = True

    # 2. Optional overlays / C++ builds / service (skip prompting for flags already set)
    if probe.is_apple_silicon:
        if not plan.mlx_overlay and not plan.mlx_vlm_overlay:
            plan.mlx_vlm_overlay = _prompt_yes_no(
                "Track latest mlx-vlm main overlay? (fast, pure Python, no Xcode; PyPI mlx-vlm works without it)",
                default=False,
                input_fn=input_fn,
            )
        if not plan.mlx_overlay:
            plan.mlx_overlay = _prompt_yes_no(
                "Build compiled ml-explore/mlx C++/Metal overlay from source? (needs cmake + full Xcode + MetalToolchain; PyPI mlx works without it)",
                default=False,
                input_fn=input_fn,
            )

    if not plan.build_llama:
        plan.build_llama = _prompt_yes_no(
            "Build llama-server for GGUF models? (needs cmake; skip if MLX-only)",
            default=False,
            input_fn=input_fn,
        )

    if not plan.install_service:
        plan.install_service = _prompt_yes_no(
            "Install background service to auto-start heylookllm on login?",
            default=False,
            input_fn=input_fn,
        )

    return plan


def handle_missing_prereqs(
    probe: EnvProbe,
    plan: SetupPlan,
    *,
    interactive: bool,
    runner: Callable[[Sequence[str]], int],
    input_fn: Callable[[str], str] = input,
    probe_fn: Callable[..., EnvProbe] = probe_environment,
) -> tuple[bool, EnvProbe]:
    """Resolve missing prerequisites via install-for-me, show-commands, or skip.

    Returns ``(proceed, updated_probe)``.
    """
    missing = compute_missing_prereqs(probe, plan)
    if not missing:
        return True, probe

    print(yellow("\nMissing prerequisites for the selected setup:"))
    for item in missing:
        print(f"  - {bold(item.name)}: needed for {', '.join(item.needed_for)}")

    has_auto = any(item.auto_runnable for item in missing)
    has_manual = any(not item.auto_runnable for item in missing)
    optional_only = all(item.name != "uv" for item in missing)

    if not interactive:
        if plan.install_prereqs and has_auto:
            for item in missing:
                if item.auto_runnable:
                    for cmd in item.commands:
                        print(dim(f"$ {format_command(cmd)}"))
                        rc = runner(cmd)
                        if rc != 0:
                            print(red(f"Prerequisite command failed ({rc}): {format_command(cmd)}"))
                            return False, probe
            if has_manual:
                print_prereq_commands([m for m in missing if not m.auto_runnable])
                return False, probe
            updated = probe_fn(plan.config_path, check_metal=plan.mlx_overlay)
            still_missing = compute_missing_prereqs(updated, plan)
            if still_missing:
                print_prereq_commands(still_missing)
                return False, updated
            return True, updated

        print_prereq_commands(missing)
        return False, probe

    choices: list[tuple[str, str]] = []
    if has_auto:
        label = "Install for me now"
        if has_manual:
            label += " (runs automatic installs and prints remaining manual steps)"
        choices.append(("i", label))
    choices.append(("s", "Show me the commands (stop so I can run them myself)"))
    if optional_only:
        choices.append(("k", "Skip optional C++ builds and continue with PyPI MLX"))

    default_choice = "i" if has_auto else ("k" if optional_only else "s")
    pick = _prompt_choice("\nHow would you like to proceed?", choices, default=default_choice, input_fn=input_fn)

    if pick == "s":
        print_prereq_commands(missing)
        print("\nRe-run `uv run scripts/setup.py` after installing.")
        return False, probe

    if pick == "k":
        if plan.mlx_overlay:
            plan.mlx_overlay = False
        if plan.build_llama:
            plan.build_llama = False
        print(dim("  Skipping compiled C++ builds; continuing with PyPI MLX."))
        return True, probe

    # pick == "i"
    for item in missing:
        if not item.auto_runnable:
            continue
        for cmd in item.commands:
            print(dim(f"$ {format_command(cmd)}"))
            rc = runner(cmd)
            if rc != 0:
                print(red(f"Command failed ({rc}): {format_command(cmd)}"))
                print_prereq_commands(missing)
                return False, probe

    manual_items = [m for m in missing if not m.auto_runnable]
    if manual_items:
        print_prereq_commands(manual_items)
        if optional_only and _prompt_yes_no(
            "\nContinue setup without the optional C++ builds for now?",
            default=True,
            input_fn=input_fn,
        ):
            if any("MLX" in m.name or "Xcode" in m.name for m in manual_items):
                plan.mlx_overlay = False
            if any("Command Line Tools" in m.name or "cmake" in m.name for m in manual_items):
                plan.build_llama = False
            return True, probe_fn(plan.config_path, check_metal=plan.mlx_overlay)
        return False, probe

    updated = probe_fn(plan.config_path, check_metal=plan.mlx_overlay)
    still_missing = compute_missing_prereqs(updated, plan)
    if still_missing:
        print(yellow("\nSome prerequisites are still not detected:"))
        print_prereq_commands(still_missing)
        return False, updated
    return True, updated


def _run_step(cmd: Sequence[str], *, cwd: Path = REPO_ROOT) -> int:
    print(dim(f"$ {format_command(cmd)}"))
    proc = subprocess.run(list(cmd), cwd=cwd, check=False)
    return proc.returncode


def print_discovered_models_summary(config_path: Path, *, repo_root: Path = REPO_ROOT) -> None:
    """Use the synced ``.venv`` to report discovered models, drafters, and RAM fit."""
    venv_py = repo_root / ".venv" / "bin" / "python"
    if not venv_py.exists():
        return

    probe_code = """
import json, sys
from pathlib import Path
import tomllib

cfg_path = Path(sys.argv[1])
if not cfg_path.is_file():
    print(json.dumps({"models": []}))
    sys.exit(0)

doc = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
from heylook_llm.model_registry import discover
from heylook_llm.ram_fit import fit_for_config, metal_ceilings

ceilings = metal_ceilings() or {}
ws_gb = ceilings.get("working_set_gb")
entries = discover(doc)
rows = []
for entry in entries:
    cfg = entry.get("config") or {}
    provider = entry.get("provider", "?")
    draft = cfg.get("draft_model_path")
    draft_label = None
    if draft:
        dp = Path(str(draft))
        mp = Path(str(cfg.get("model_path", "")))
        if dp == mp:
            draft_label = "built-in MTP"
        elif dp.parent == mp:
            draft_label = f"nested {dp.name}/"
        else:
            draft_label = dp.name
    fit = fit_for_config(cfg, hard_working_set=(provider == "mlx"))
    verdict = "unknown"
    if fit is not None:
        verdict = "thin" if (fit.verdict == "pass" and fit.headroom_thin) else fit.verdict
    rows.append({
        "id": entry.get("id"),
        "provider": provider,
        "drafter": draft_label,
        "weights_gb": round(fit.weights_gb, 1) if fit else None,
        "verdict": verdict,
    })
print(json.dumps({"working_set_gb": round(ws_gb, 1) if ws_gb else None, "models": rows}))
"""
    rc, out, err = _run_capture([str(venv_py), "-c", probe_code, str(config_path)], timeout=30.0)
    if rc != 0 or not out:
        if err:
            print(dim(f"\n(Skipped post-setup model scan: {err.splitlines()[-1]})"))
        return

    try:
        payload = json.loads(out)
    except json.JSONDecodeError:
        return

    models = payload.get("models") or []
    ws_gb = payload.get("working_set_gb")
    print(bold("\nDiscovered Models"))
    if ws_gb is not None:
        print(dim(f"  Metal working set ceiling: {ws_gb:.1f} GiB"))
    if not models:
        print("  No models found yet in your scan folder.")
        print("  Drop any MLX or GGUF model folder into your scan directory; drafters auto-pair")
        print("  from <model>/mtp/ or a sibling <model>-mtp folder.")
        return

    for row in models:
        verdict = row.get("verdict") or "unknown"
        if verdict == "pass":
            v_str = green("fits")
        elif verdict in ("thin", "warn"):
            v_str = yellow(verdict)
        else:
            v_str = red("won't fit" if verdict == "fail" else verdict)
        size = f"{row['weights_gb']:.1f} GiB" if row.get("weights_gb") is not None else "?"
        draft = f"  drafter={row['drafter']}" if row.get("drafter") else ""
        print(f"  - {bold(row['id'])} ({row['provider']}, {size}, {v_str}){draft}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="First-time setup for heylookitsanllm (environment, config, presets, optional builds).",
    )
    parser.add_argument(
        "--check",
        "--dry-run",
        dest="check",
        action="store_true",
        help="Run preflight checks and show what setup would do without making changes.",
    )
    parser.add_argument(
        "--models-dir",
        action="append",
        help="Model watch folder for [scan].folders in heylook.toml (repeatable).",
    )
    parser.add_argument(
        "--allow-host",
        action="append",
        help="Optional LAN/VPN hostname to add to allowed_hosts in heylook.toml (repeatable).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "heylook.toml",
        help="Path to heylook.toml (default: ./heylook.toml).",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Install dev tooling too (`uv sync` instead of `uv sync --no-dev`).",
    )
    parser.add_argument(
        "--skip-sync",
        action="store_true",
        help="Skip `uv sync` (use existing .venv).",
    )
    parser.add_argument(
        "--skip-presets",
        action="store_true",
        help="Skip seeding the bundled starter presets.",
    )
    parser.add_argument(
        "--mlx-vlm-overlay",
        action="store_true",
        help="Sync pure-Python mlx-vlm main overlay (`scripts/build_mlx.py --only mlx-vlm`).",
    )
    parser.add_argument(
        "--mlx-overlay",
        action="store_true",
        help="Build compiled ml-explore/mlx + mlx-vlm overlays (`scripts/build_mlx.py`).",
    )
    parser.add_argument(
        "--llama",
        action="store_true",
        help="Build llama-server for GGUF models (`scripts/build_llama.py`).",
    )
    parser.add_argument(
        "--service",
        action="store_true",
        help="Install background service (`heylookllm service install`).",
    )
    parser.add_argument(
        "--install-prereqs",
        action="store_true",
        help="Non-interactively run automatic prerequisite installs (e.g. brew install cmake).",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Non-interactive mode: accept defaults without prompting.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config_path = args.config.expanduser().resolve()
    probe = probe_environment(config_path, check_metal=bool(args.check or args.mlx_overlay))
    print_probe_summary(probe)

    plan = resolve_interactive_plan(args, probe)

    # Re-probe metal compiler if the user interactively opted into --mlx-overlay.
    if plan.mlx_overlay and probe.metal_compiler_ok is None:
        probe = probe_environment(config_path, check_metal=True)

    if plan.check_only:
        missing = compute_missing_prereqs(probe, plan)
        if missing:
            print_prereq_commands(missing)
            return 1
        print(green("\nPreflight OK."))
        return 0

    interactive = (not args.yes) and sys.stdin.isatty() and sys.stdout.isatty()
    proceed, probe = handle_missing_prereqs(
        probe,
        plan,
        interactive=interactive,
        runner=_run_step,
    )
    if not proceed:
        return 1

    # 1. Config bootstrap
    if plan.update_config and plan.models_dirs:
        print(bold(f"\nWriting {plan.config_path}"))
        for folder in plan.models_dirs:
            expanded = Path(folder).expanduser()
            if not expanded.exists():
                if not interactive or _prompt_yes_no(f"Create models directory {expanded}?", default=True):
                    expanded.mkdir(parents=True, exist_ok=True)
                    print(dim(f"  created {expanded}"))
        content = render_heylook_toml(plan.models_dirs, allowed_hosts=plan.allowed_hosts)
        write_config_atomic(plan.config_path, content)
        print(green(f"  saved {plan.config_path}"))
    elif probe.config_exists:
        print(dim(f"\nKeeping existing {plan.config_path}"))

    # 2. Python environment sync
    if not plan.skip_sync:
        print(bold("\nSyncing Python environment"))
        sync_cmd = ["uv", "sync"] if plan.dev else ["uv", "sync", "--no-dev"]
        rc = _run_step(sync_cmd)
        if rc != 0:
            print(red(f"uv sync failed ({rc})."))
            return rc

    # 3. Bundled starter presets
    if not plan.skip_presets:
        print(bold("\nSyncing bundled starter presets"))
        rc = _run_step(["uv", "run", "--no-sync", "heylook", "presets", "sync", "--bundled", "--apply"])
        if rc != 0:
            print(yellow(f"Preset sync returned {rc} (you can re-run `uv run heylook presets sync --bundled --apply` later)."))

    # 4. Optional overlays & C++ builds (PEP 723 scripts run isolated; no --no-sync)
    if plan.mlx_overlay:
        print(bold("\nBuilding MLX + mlx-vlm overlays"))
        rc = _run_step(["uv", "run", "scripts/build_mlx.py"])
        if rc != 0:
            print(red(f"scripts/build_mlx.py failed ({rc})."))
            return rc
    elif plan.mlx_vlm_overlay:
        print(bold("\nSyncing pure-Python mlx-vlm overlay"))
        rc = _run_step(["uv", "run", "scripts/build_mlx.py", "--only", "mlx-vlm"])
        if rc != 0:
            print(red(f"scripts/build_mlx.py --only mlx-vlm failed ({rc})."))
            return rc

    if plan.build_llama:
        print(bold("\nBuilding llama-server (GGUF backend)"))
        rc = _run_step(["uv", "run", "scripts/build_llama.py"])
        if rc != 0:
            print(red(f"scripts/build_llama.py failed ({rc})."))
            return rc

    # 5. Optional background service
    if plan.install_service:
        print(bold("\nInstalling background service"))
        rc = _run_step(["uv", "run", "--no-sync", "heylookllm", "service", "install"])
        if rc != 0:
            print(red(f"Service install failed ({rc})."))
            return rc

    # 6. Post-setup model discovery & RAM fit
    print_discovered_models_summary(plan.config_path)

    print(bold("\nSetup complete"))
    if plan.install_service:
        print("  Service installed. Open: http://localhost:8000/")
        print("  Manage with: uv run heylookllm service status|restart|stop")
    else:
        print("  Start the server: uv run heylookllm --log-level INFO")
        print("  Then open:        http://localhost:8000/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
