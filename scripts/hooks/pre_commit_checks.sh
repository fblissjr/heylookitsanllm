#!/usr/bin/env bash
# Generic repository pre-commit checks (tracked copy of .git/hooks/pre-commit.local).
#
# Wire into a local checkout by invoking this script from .git/hooks/pre-commit
# (or .git/hooks/pre-commit.local when chained behind path-privacy).
#
# Enforces:
#   1. Blocked untracked/local-only paths (internal/, coderef/, .claude/* except
#      the exact tracked allowlist, modelzoo/*, models.toml, .env)
#   2. Blocked personal path and host machine identifiers in added lines
#   3. Stable-channel dependency lock guard (scripts/guard_stable_channel.sh)
#   4. Version/CHANGELOG sync (scripts/check_version_sync.py)
#   5. Vendored frontend integrity against staged blobs (scripts/vendor_frontend.py)
#   6. Python syntax + F401/F821/F841 lint against staged blobs (scripts/syntax_check.py)

set -euo pipefail

BLOCKED_PATHS=(
    "^internal/"
    "^coderef/"
    "^apps/archive/"
    "^\.claude/"
    "^\.archive/"
    "^modelzoo/.+"
    "^models\.toml$"
    "^\.env$"
)

ALLOWED_PATHS=(
    "^modelzoo/\.gitkeep$"
    "^\.claude/settings\.json$"
    "^\.claude/skills/(dev-server|eval-ab)/"
    "^\.claude/rules/(api-and-store|dependencies|engine-contract|frontend|gguf|mlx|registry-config|scripts-and-apps|tests)\.md$"
)

BLOCKED_CONTENT_PATTERNS=(
    "/Users/[a-zA-Z][a-zA-Z0-9_-]*/"
    "M[1-9] ?(Pro|Max|Ultra)([^a-zA-Z]|$)"
    "Mac ?[S]tudio"
    "Mac[B]ook"
    "Mac [m]ini"
)

errors=0

staged_files=$(git diff --cached --name-only --diff-filter=ACMR)

if [ -z "$staged_files" ]; then
    exit 0
fi

for pattern in "${BLOCKED_PATHS[@]}"; do
    matches=$(echo "$staged_files" | grep -E "$pattern" || true)
    if [ -n "$matches" ]; then
        while IFS= read -r f; do
            allowed=false
            for allow in "${ALLOWED_PATHS[@]}"; do
                if echo "$f" | grep -qE "$allow"; then
                    allowed=true
                    break
                fi
            done
            if [ "$allowed" = false ]; then
                echo "ERROR: Staged file blocked by pattern '$pattern': $f"
                errors=1
            fi
        done <<< "$matches"
    fi
done

for file in $staged_files; do
    if [ ! -f "$file" ]; then
        continue
    fi
    if file "$file" | grep -q "binary"; then
        continue
    fi
    for pattern in "${BLOCKED_CONTENT_PATTERNS[@]}"; do
        if git diff --cached -- "$file" | grep -E "^\+" | grep -qE "$pattern"; then
            echo "ERROR: Staged file '$file' adds a line matching blocked pattern '$pattern' (personal path or host machine)"
            errors=1
        fi
    done
done

if [ $errors -ne 0 ]; then
    echo ""
    echo "Commit rejected. Remove blocked files from staging or fix content."
    echo "Use 'git reset HEAD <file>' to unstage."
    exit 1
fi

if [ -x "scripts/guard_stable_channel.sh" ]; then
    scripts/guard_stable_channel.sh || exit 1
fi

if [ -x "scripts/check_version_sync.py" ]; then
    scripts/check_version_sync.py || exit 1
fi

if [ -x "scripts/vendor_frontend.py" ]; then
    scripts/vendor_frontend.py --verify --staged || exit 1
fi

if [ -x "scripts/syntax_check.py" ]; then
    scripts/syntax_check.py --staged || exit 1
fi

exit 0
