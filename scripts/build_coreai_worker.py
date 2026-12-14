#!/usr/bin/env python3
"""Build and stage the CoreAI ANE child worker (`heylook-coreai-worker`).

Compiles `heylook-cli` from a sibling `heylookitsanllm-macos` checkout with
`HEYLOOK_ENABLE_COREAI=1` (and `HEYLOOK_ENABLE_NATIVE_MLX=0` by default for a
lean ~16 MB Release binary), atomically installs it to
`~/.heylook/bin/heylook-coreai-worker`, and writes a build stamp JSON beside it.

Examples:
    uv run python scripts/build_coreai_worker.py --status
    uv run python scripts/build_coreai_worker.py
    uv run python scripts/build_coreai_worker.py --verify-model /path/to/parakeet-tdt-0.6b-v3_float16_static
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Optional

DEFAULT_OUTPUT = Path("~/.heylook/bin/heylook-coreai-worker")


def _default_source_dir() -> Path:
    env_src = os.environ.get("HEYLOOK_MACOS_SRC")
    if env_src:
        return Path(env_src).expanduser().resolve()
    return (Path(__file__).resolve().parents[2] / "heylookitsanllm-macos").resolve()


def _stamp_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".json")


def _instrumentation_sections(binary: Path) -> list[str]:
    """LLVM profiling/coverage sections in ``binary``; empty for a clean build."""
    out = subprocess.run(["otool", "-l", str(binary)], capture_output=True, text=True, check=True).stdout
    return sorted(set(re.findall(r"sectname (__llvm_(?:prf|cov)\w*)", out)))


def _git_head(repo_dir: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except Exception:
        return None


def _xcode_version() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["xcodebuild", "-version"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        return " | ".join(lines) if lines else None
    except Exception:
        return None


def _print_status(output: Path) -> int:
    output = output.expanduser()
    stamp = _stamp_path(output)
    exists = output.is_file()
    executable = exists and os.access(output, os.X_OK)
    size = output.stat().st_size if exists else 0

    info: dict = {
        "binary": str(output),
        "installed": exists,
        "executable": executable,
        "size_bytes": size,
        "stamp_path": str(stamp),
    }
    if stamp.is_file():
        try:
            info["stamp"] = json.loads(stamp.read_text(encoding="utf-8"))
        except Exception as exc:
            info["stamp_error"] = str(exc)
    else:
        info["stamp"] = None

    print(json.dumps(info, indent=2))
    return 0


def _make_smoke_wav(path: Path, duration_s: float = 0.5) -> None:
    sample_rate = 16000
    n_samples = max(1, int(sample_rate * duration_s))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)
    path.write_bytes(buf.getvalue())


def _verify_worker(output: Path, model_path: Path) -> None:
    model_dir = model_path.expanduser().resolve()
    if not model_dir.is_dir():
        raise SystemExit(f"Verification model directory not found: {model_dir}")
    with tempfile.TemporaryDirectory(prefix="heylook-coreai-verify-") as tmp:
        wav_path = Path(tmp) / "smoke.wav"
        _make_smoke_wav(wav_path, 0.5)
        cmd = [str(output), "transcribe", str(wav_path), "--model", str(model_dir)]
        print(f"Verifying worker: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)


def _build_and_install(args: argparse.Namespace) -> int:
    if sys.platform != "darwin":
        raise SystemExit("CoreAI ANE worker builds are only supported on macOS.")

    source_dir = Path(args.source).expanduser().resolve() if args.source else _default_source_dir()
    if not (source_dir / "Package.swift").is_file():
        raise SystemExit(
            f"heylookitsanllm-macos checkout not found at {source_dir} "
            "(pass --source PATH or set HEYLOOK_MACOS_SRC)."
        )

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    temp_dd: Optional[tempfile.TemporaryDirectory[str]] = None
    if args.keep_derived_data:
        dd_path = Path(args.keep_derived_data).expanduser().resolve()
        dd_path.mkdir(parents=True, exist_ok=True)
    else:
        temp_dd = tempfile.TemporaryDirectory(prefix="heylook-coreai-dd-")
        dd_path = Path(temp_dd.name)

    try:
        env = os.environ.copy()
        env["HEYLOOK_ENABLE_COREAI"] = "1"
        env["HEYLOOK_ENABLE_NATIVE_MLX"] = "1" if args.enable_mlx else "0"

        cmd = [
            "xcodebuild",
            "build",
            "-configuration",
            args.configuration,
            "-scheme",
            "heylook-cli",
            "-destination",
            "platform=macOS,arch=arm64",
            "-derivedDataPath",
            str(dd_path),
            "-skipPackagePluginValidation",
            "-skipMacroValidation",
            # The package has a test target, so Xcode's auto-generated scheme
            # compiles every target (dependencies too) with code coverage even
            # for a Release `build`: the worker then carries profiling counters
            # and writes default.profraw into its cwd on exit.
            # `-enableCodeCoverage NO` is refused outside `test` and
            # CLANG_ENABLE_CODE_COVERAGE=NO changes nothing; this is the switch.
            "CLANG_COVERAGE_MAPPING=NO",
        ]
        print(f"Building heylook-cli ({args.configuration}, CoreAI=1, MLX={env['HEYLOOK_ENABLE_NATIVE_MLX']})...")
        subprocess.run(cmd, cwd=str(source_dir), env=env, check=True)

        built_bin = dd_path / "Build" / "Products" / args.configuration / "heylook-cli"
        if not built_bin.is_file():
            raise SystemExit(f"Build succeeded but expected binary was not found at {built_bin}")
        instrumented = _instrumentation_sections(built_bin)
        if instrumented:
            raise SystemExit(
                f"Built binary carries coverage instrumentation ({', '.join(instrumented)}); "
                "not staging it. Xcode turned coverage on despite CLANG_COVERAGE_MAPPING=NO."
            )

        tmp_target = output.with_name(f".{output.name}.tmp.{os.getpid()}")
        try:
            shutil.copy2(built_bin, tmp_target)
            os.chmod(tmp_target, 0o755)
            os.replace(tmp_target, output)
        finally:
            if tmp_target.exists():
                try:
                    tmp_target.unlink()
                except OSError:
                    pass

        stamp_data = {
            "built_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "configuration": args.configuration,
            "enable_native_mlx": bool(args.enable_mlx),
            "source_commit": _git_head(source_dir),
            "binary_bytes": output.stat().st_size,
            "xcode_version": _xcode_version(),
        }
        _stamp_path(output).write_text(json.dumps(stamp_data, indent=2) + "\n", encoding="utf-8")
        print(f"Staged {output} ({stamp_data['binary_bytes'] / (1024 * 1024):.1f} MiB)")

        if args.verify_model:
            _verify_worker(output, Path(args.verify_model))
        return 0
    finally:
        if temp_dd is not None:
            temp_dd.cleanup()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and stage the CoreAI ANE speech worker (heylook-coreai-worker)."
    )
    parser.add_argument("--source", default=None, help="Path to heylookitsanllm-macos checkout (or $HEYLOOK_MACOS_SRC).")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output binary path (default: ~/.heylook/bin/heylook-coreai-worker).")
    parser.add_argument("--configuration", choices=("Release", "Debug"), default="Release", help="Xcode build configuration (default: Release).")
    parser.add_argument("--enable-mlx", action="store_true", help="Also link native MLX Swift (default: CoreAI-only for a leaner binary).")
    parser.add_argument("--keep-derived-data", default=None, help="Optional persistent DerivedData directory (default: temporary dir, auto-cleaned).")
    parser.add_argument("--verify-model", default=None, help="Optional .aimodel speech_recognizer bundle path to smoke-test after staging.")
    parser.add_argument("--status", action="store_true", help="Report installed worker status and build stamp without building.")
    args = parser.parse_args(argv)

    if args.status:
        return _print_status(Path(args.output))
    return _build_and_install(args)


if __name__ == "__main__":
    raise SystemExit(main())
