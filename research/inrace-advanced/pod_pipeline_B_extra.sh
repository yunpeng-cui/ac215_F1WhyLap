#!/usr/bin/env bash
# Track B LightGBM tuning (8 configs x 2 dev folds), then 2024 h1/h3/h5 with the tuned trees.
set -u
export WLA_DEVICE=${WLA_DEVICE:-cuda} WLA_WANDB_MODE=disabled WLA_DATA_ROOT=${WLA_DATA_ROOT:-/workspace/data}
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
P=${P:-python}
W=${W:-4}
stage() { echo "=== $(date -u +%FT%TZ) $*" | tee -a logs/pipeline_B_extra.log; }
stage "waiting for the main B dev selection"
until grep -q "B val2024 h1" logs/pipeline.log; do sleep 30; done
stage "B dev2023 lgbm tuning (8 configs x 2 folds, seed 17)"
$P run_dynamics.py --scheme dev2023 --grid dev --families lgbm --seeds 17 --run-id B-dev2023-lgbm --workers $W >> logs/B-dev-lgbm.log 2>&1
$P select_configs.py B results/B-dev2023-lgbm lgbm >> logs/pipeline_B_extra.log 2>&1
$P - <<'PY'
import json
a = json.load(open("configs/dynamics_selected.json")); b = json.load(open("configs/dynamics_selected_lgbm.json"))
a["lgbm"] = b["lgbm"]; json.dump(a, open("configs/dynamics_selected.json", "w"), indent=1)
PY
stage "B val2024 tuned lgbm h1, h3, h5 (seed 17)"
$P run_dynamics.py --scheme val2024 --grid selected --horizons 1,3,5 --families lgbm --seeds 17 --run-id B-val2024-lgbm-tuned --workers $W >> logs/B-val-lgbm.log 2>&1
stage "DONE"
