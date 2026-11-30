#!/usr/bin/env bash
# Runs scripts/check_claims.py (stale-render check and independent recomputation of every quoted number).
# Set OXY_SKIP_DOCS_CHECK=1 to skip explicitly.
set -uo pipefail
cd "$(dirname "$0")/.."
if [ "${OXY_SKIP_DOCS_CHECK:-0}" = "1" ]; then echo "DOCS CHECK SKIPPED (OXY_SKIP_DOCS_CHECK=1)"; exit 0; fi
PY="${ML_PY:-python3}"
if ! "$PY" -c "import pandas, numpy" >/dev/null 2>&1; then
  echo "check_claims needs pandas and numpy ($PY has none). Install them or set OXY_SKIP_DOCS_CHECK=1 to skip explicitly." >&2
  exit 2
fi
exec "$PY" scripts/check_claims.py
