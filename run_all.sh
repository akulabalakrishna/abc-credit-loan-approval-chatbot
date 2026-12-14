#!/usr/bin/env bash
# Default: verify the frozen local release. Explicit --reproduce uses new output directories.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n "${PYTHON:-}" ]]; then PY="$PYTHON"
elif [[ -x .venv/Scripts/python.exe ]]; then PY=".venv/Scripts/python.exe"
elif [[ -x .venv/bin/python ]]; then PY=".venv/bin/python"
else PY=python3; fi

if [[ "${1:-}" == "--reproduce" && $# -eq 2 ]]; then
    "$PY" -B src/train.py --output-dir "$2/internal-fit"
    "$PY" -B src/retrain_full.py --output-dir "$2/website-fit"
elif [[ $# -eq 0 ]]; then
    "$PY" -m pip check
    "$PY" -B -m pytest -q
    evidence="$(mktemp -d)"
    "$PY" -B src/scenarios.py --output-dir "$evidence"
    printf 'Scenario evidence: %s\n' "$evidence"
else
    printf 'Usage: %s [--reproduce NEW_OUTPUT_DIRECTORY]\n' "$0" >&2
    exit 2
fi
