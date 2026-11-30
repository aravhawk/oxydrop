#!/usr/bin/env bash
# Reproduce the v1/v2 logistic chain pipeline.
# Usage: [PYTHON=/path/to/python] [OXY_BUT=<BUT PPG 2.0.0 dir>] [OXY_MTHS=<MTHS Data dir>] scripts/reproduce.sh [path-to-clone-of-ubicomplab/oximetry-phone-cam-data]
# Always: figures + tables from saved results (numpy, scipy, pandas, matplotlib; no dataset needed).
# With the Hoffman repo path: Python reference check, refit of the shipped weights, v1 vs v2 evaluation (eval_v2.py).
# With OXY_BUT: BUT PPG heart-rate validation and subject-level cross-fit gate selection (validate_hr.py but, hr_crossfit.py).
# With OXY_MTHS: MTHS ratio-of-ratios SpO2 experiment (mths_spo2.py).
set -euo pipefail
PY=${PYTHON:-python3}
cd "$(dirname "$0")/.."
"$PY" -I scripts/make_eval.py
"$PY" -I scripts/make_v2_figs.py
echo "== figures and tables regenerated"
if [ $# -ge 1 ]; then
  HOF="$1"
  export OXY_HOF="$HOF"
  PYTHONPATH=python "$PY" -s python/verify_against_reference.py "$HOF" | tail -1
  PYTHONPATH=python "$PY" -s python/fit_and_export.py "$HOF" /tmp/oxydrop_refit | head -1
  diff -q /tmp/oxydrop_refit/weights.json models/weights.json && echo "== refit weights identical to exported"
  "$PY" -s scripts/eval_v2.py "$HOF" results | tail -8
fi
if [ -n "${OXY_BUT:-}" ]; then
  "$PY" -s scripts/validate_hr.py but
  "$PY" -s scripts/hr_crossfit.py
fi
if [ -n "${OXY_MTHS:-}" ]; then
  "$PY" -s scripts/mths_spo2.py
fi
