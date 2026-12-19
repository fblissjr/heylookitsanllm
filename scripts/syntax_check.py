#!/usr/bin/env python3
import argparse
import ast
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _find_ruff():
    venv_sibling = Path(sys.executable).resolve().parent / "ruff"
    if venv_sibling.is_file() and os.access(venv_sibling, os.X_OK):
        return str(venv_sibling)
    repo_venv = Path(".venv/bin/ruff")
    if repo_venv.is_file() and os.access(repo_venv, os.X_OK):
        return str(repo_venv)
    ruff = shutil.which("ruff")
    if ruff:
        return ruff
    fallback = Path.home() / ".local" / "bin" / "ruff"
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    return None


def _allow_missing_ruff():
    return os.environ.get("HEYLOOK_ALLOW_NO_RUFF", "").strip().lower() in ("1", "true", "yes")


def check_syntax_source(filepath, source):
    try:
        ast.parse(source, filename=filepath)
        return True
    except SyntaxError as e:
        print(f"Syntax error in {filepath}: {e}")
        return False
    except Exception as e:
        print(f"Error checking {filepath}: {e}")
        return False


def check_syntax(filepath):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            source = f.read()
    except Exception as e:
        print(f"Error checking {filepath}: {e}")
        return False
    return check_syntax_source(filepath, source)


def check_lint():
    ruff = _find_ruff()
    if not ruff:
        if _allow_missing_ruff():
            print("Note: ruff not found; skipped F401/F821/F841 lint (HEYLOOK_ALLOW_NO_RUFF=1).")
            return True
        print("Error: ruff not found (set HEYLOOK_ALLOW_NO_RUFF=1 to bypass F401/F821/F841 lint).", file=sys.stderr)
        return False
    proc = subprocess.run(
        [ruff, "check", "--select", "F401,F821,F841", "src/heylook_llm/"],
        check=False,
    )
    return proc.returncode == 0


def check_staged():
    diff = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        capture_output=True,
        text=True,
        check=False,
    )
    if diff.returncode != 0:
        print(f"git diff --cached failed: {diff.stderr.strip()}", file=sys.stderr)
        return False

    staged_py = [
        f.strip()
        for f in diff.stdout.splitlines()
        if f.strip().startswith("src/heylook_llm/") and f.strip().endswith(".py")
    ]
    if not staged_py:
        return True

    ruff = _find_ruff()
    if not ruff:
        if _allow_missing_ruff():
            print("Note: ruff not found; skipped F401/F821/F841 lint (HEYLOOK_ALLOW_NO_RUFF=1).")
        else:
            print("Error: ruff not found (set HEYLOOK_ALLOW_NO_RUFF=1 to bypass F401/F821/F841 lint).", file=sys.stderr)
            return False

    ok = True
    for filepath in staged_py:
        blob = subprocess.run(
            ["git", "show", f":{filepath}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if blob.returncode != 0:
            print(f"Error reading staged blob {filepath}: {blob.stderr.strip()}")
            ok = False
            continue
        source = blob.stdout
        if not check_syntax_source(filepath, source):
            ok = False
            continue
        if ruff:
            proc = subprocess.run(
                [ruff, "check", "--stdin-filename", filepath, "--select", "F401,F821,F841", "-"],
                input=source,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                ok = False
    return ok


def main():
    parser = argparse.ArgumentParser(description="Check syntax and F401/F821/F841 lint for src/heylook_llm/.")
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Check only staged blobs under src/heylook_llm/ (for pre-commit hooks).",
    )
    args = parser.parse_args()

    if args.staged:
        sys.exit(0 if check_staged() else 1)

    files_to_check = sorted(glob.glob("src/heylook_llm/**/*.py", recursive=True))
    if not files_to_check:
        print("No Python files found to check.")
        sys.exit(1)

    success = True
    for file in files_to_check:
        if not check_syntax(file):
            success = False

    if not success:
        print("Some files failed syntax check.")
        sys.exit(1)

    if not check_lint():
        print("Lint check (F401/F821/F841) failed.")
        sys.exit(1)

    print(f"All {len(files_to_check)} files passed syntax and F401/F821/F841 lint check.")
    sys.exit(0)


if __name__ == "__main__":
    main()
