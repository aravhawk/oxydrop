#!/usr/bin/env bash
# Reproduce the OxyDrop ML pipeline, one stage at a time.
#   bash scripts/reproduce_ml.sh data|baselines|core-test|core-ssl|core-stageb|core-nested|core-report|hybrid-test|hybrid-fit|hybrid-final|hybrid-report|hybrid-export|conformal-test|conformal-calib|conformal|openox-report|hr-vote|docs
# Uses OXY_CACHE (default ~/.cache/oxydrop) for data shards, runs, and checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${ML_PY:-python3}
STAGE=${1:-}

OXY_CACHE_DIR=${OXY_CACHE:-$HOME/.cache/oxydrop}
RUNS=${RUNS:-$OXY_CACHE_DIR/runs/final}
CK=${CK:-$OXY_CACHE_DIR/ckpt}
HYB=${HYB:-$OXY_CACHE_DIR/runs/hyb}
HYBF=${HYBF:-$OXY_CACHE_DIR/runs/hyb_final}

if [ "$STAGE" = "data" ]; then
  for ds in hoffman mths butppg; do (cd python && "$PY" -m oxydrop_ml.data.$ds --build --check); done
  # (cd python && "$PY" -m oxydrop_ml.data.openox --build --check)   # credentialed OpenOximetry
  (cd python && "$PY" -m pytest oxydrop_ml/tests -q)
fi

if [ "$STAGE" = "baselines" ]; then
  (cd python && "$PY" -m pytest oxydrop_ml/tests/test_baselines.py -q)
  (cd python && "$PY" -m oxydrop_ml.baselines.run_baselines --all)
fi

if [ "$STAGE" = "core-test" ]; then (cd python && "$PY" -m pytest oxydrop_ml/tests/test_train.py -q); fi
if [ "$STAGE" = "core-ssl" ]; then
  (cd python && "$PY" -m oxydrop_ml.ssl_pretrain --steps 2500 --out "$CK/ssl_full.pt" --curve ../results/ml/ssl_loss_curve_full.csv --manifest ../results/ml/ssl_manifest.json --tag ssl_full
   "$PY" -m oxydrop_ml.ssl_pretrain --steps 2500 --no-openox --out "$CK/ssl_noox.pt" --curve ../results/ml/ssl_loss_curve_noox.csv --manifest ../results/ml/ssl_manifest.json --tag ssl_noox
   "$PY" -m oxydrop_ml.ssl_pretrain --probe "$CK/ssl_full.pt")
fi
if [ "$STAGE" = "core-stageb" ]; then
  (cd python && "$PY" -m oxydrop_ml.train --stageb --steps 2500 --init "$CK/ssl_full.pt" --out "$CK/stageB_full.pt"
   "$PY" -m oxydrop_ml.train --stageb --steps 2500 --out "$CK/stageB_nossl.pt")
fi
if [ "$STAGE" = "core-nested" ]; then
  (cd python && "$PY" -m oxydrop_ml.loso_run nested --out "$RUNS/nested" --init "$CK/stageB_full.pt" --hp '{"steps":400,"lr":0.001}' --shard "${SHARD:-0/1}"
   "$PY" -m oxydrop_ml.loso_run select "$RUNS/nested")
fi
if [ "$STAGE" = "core-report" ]; then
  (cd python && "$PY" -m oxydrop_ml.core_report --runs "$RUNS" --out ../results/ml --baselines ../results/ml)
fi
if [ "$STAGE" = "core-hybrid" ]; then
  (cd python && "$PY" -m oxydrop_ml.stack_run run --out "$RUNS/stack/s0" --init "$CK/stageB_full.pt" --recipe "$RUNS/recipe.json" --shard "${SHARD:-0/1}"
   "$PY" -m oxydrop_ml.stack_run report --runs "$RUNS/stack/s0" --out ../results/ml)
fi

if [ "$STAGE" = "hybrid-test" ]; then (cd python && "$PY" -m pytest oxydrop_ml/tests/test_hybrid.py -q); fi
if [ "$STAGE" = "hybrid-fit" ]; then
  (cd python && "$PY" -m oxydrop_ml.hybrid_run run --families P R D L --seeds 0 1 2 --out "$HYB" --init "$CK/stageB_full.pt" --recipe "$RUNS/recipe.json" --shard "${SHARD:-0/1}" --threads 1)
fi
if [ "$STAGE" = "hybrid-final" ]; then
  (cd python && "$PY" -m oxydrop_ml.hybrid_run final --families P R D L --seeds 0 1 2 --out "$HYBF" --init "$CK/stageB_full.pt" --recipe "$RUNS/recipe.json" --threads 1)
fi
if [ "$STAGE" = "hybrid-report" ]; then
  (cd python && "$PY" -m oxydrop_ml.hybrid_run report --runs "$HYB" --out ../results/ml --seeds 0 1 2 --B 2000 --families P R D L && "$PY" -m oxydrop_ml.hybrid_md --res ../results/ml)
fi
if [ "$STAGE" = "hybrid-export" ]; then
  (cd python && "$PY" -m oxydrop_ml.export_hybrid --runs "$HYB" --seeds 0 1 2 --final-dir "$HYBF" --out-dir ../models --fixture ../tests/fixtures/hybrid_ref.json)
fi

if [ "$STAGE" = "conformal-test" ]; then (cd python && "$PY" -m pytest oxydrop_ml/tests/test_conformal.py oxydrop_ml/tests/test_openox_spo2.py oxydrop_ml/tests/test_hr_vote.py -q); fi
if [ "$STAGE" = "conformal-calib" ]; then
  (cd python && "$PY" -m oxydrop_ml.conformal calib --runs "$HYB" --seeds 0 1 2 --res ../results/ml && "$PY" -m oxydrop_ml.export_conformal oof --runs "$HYB" --seeds 0 1 2 --res ../results/ml)
fi
if [ "$STAGE" = "conformal" ]; then
  (cd python && "$PY" -m oxydrop_ml.conformal run --res ../results/ml && "$PY" -m oxydrop_ml.export_conformal build --res ../results/ml --out ../models/conformal.json && "$PY" -m oxydrop_ml.conformal report --res ../results/ml)
fi
if [ "$STAGE" = "openox-report" ]; then (cd python && "$PY" -m oxydrop_ml.openox_spo2 report --res ../results/ml); fi
if [ "$STAGE" = "hr-vote" ]; then (cd python && "$PY" -m oxydrop_ml.hr_vote run --res ../results/ml && "$PY" -m oxydrop_ml.hr_vote report --res ../results/ml); fi

if [ "$STAGE" = "docs" ]; then
  "$PY" scripts/check_artifacts.py
  "$PY" scripts/make_ml_figs.py
  "$PY" scripts/make_photon_figs.py
  "$PY" paper/make_numbers.py --winner distill2 --locked
  "$PY" scripts/render_docs.py
  "$PY" scripts/check_claims.py
fi
