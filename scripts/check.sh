#!/usr/bin/env bash
# Quality gate: lint, format check, tests, frozen-protocol hash. Runs automatically before every commit.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
.venv/bin/ruff check src tests scripts
.venv/bin/ruff format --check -q src tests scripts
$PY -m pytest -q
if [ -f config/o4_protocol.sha256 ]; then
  shasum -a 256 -c config/o4_protocol.sha256 >/dev/null || { echo "frozen protocol changed: log a deviation"; exit 1; }
else
  echo "check.sh: protocol not yet frozen (DRAFT) - hash check skipped"
fi
if [ -f config/addendum_A_EXT.sha256 ]; then
  shasum -a 256 -c config/addendum_A_EXT.sha256 >/dev/null || { echo "frozen addendum A-EXT changed: log a deviation"; exit 1; }
fi
echo "check.sh: all quality gates passed"
