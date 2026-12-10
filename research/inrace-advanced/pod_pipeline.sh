#!/usr/bin/env bash
# Full tuning + validation pipeline for a RunPod GPU pod (run from research/inrace-advanced).
# W&B is disabled on the pod (no credentials leave the laptop); runs are published to W&B
# afterwards from the laptop with `python -m wla.tracking results/<run_id>` using the saved logs.
set -u
export WLA_DEVICE=${WLA_DEVICE:-cuda} WLA_WANDB_MODE=disabled WLA_DATA_ROOT=${WLA_DATA_ROOT:-/workspace/data}
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
P=${P:-python}
W=${W:-8}
mkdir -p logs
stage() { echo "=== $(date -u +%FT%TZ) $*" | tee -a logs/pipeline.log; }
pack() { tar czf /workspace/results_snapshot.tgz results logs configs 2>/dev/null; stage "snapshot packed"; }

stage "tests"; $P -m pytest tests -q -x -p no:warnings >> logs/pipeline.log 2>&1

stage "A dev2023 tuning (8 configs/family x 2 folds x 3 seeds)"
$P run_outcome.py --scheme dev2023 --task won --grid dev --seeds 17,42,2026 --run-id A-dev2023-won --workers $W >> logs/A-dev.log 2>&1
$P select_configs.py A results/A-dev2023-won >> logs/pipeline.log 2>&1; pack

stage "A val2024 winner, selected configs, 3 seeds"
$P run_outcome.py --scheme val2024 --task won --grid selected --run-id A-val2024-won-selected --workers $W >> logs/A-val-sel.log 2>&1; pack

stage "B dev2023 tuning (8 configs x 2 folds x 2 seeds for lstm/gru/tft)"
$P run_dynamics.py --scheme dev2023 --grid dev --families lstm,gru,tft --seeds 17,42 --run-id B-dev2023 --workers $W >> logs/B-dev.log 2>&1
$P select_configs.py B results/B-dev2023 >> logs/pipeline.log 2>&1; pack

stage "B val2024 h1, selected configs (all families + events)"
$P run_dynamics.py --scheme val2024 --grid selected --horizons 1 --run-id B-val2024-h1-selected --workers $W >> logs/B-val-h1.log 2>&1; pack

stage "A val2024 winner, common config (same-input architecture comparison)"
$P run_outcome.py --scheme val2024 --task won --grid common --models condlogit,mlp_current,mlp_flat,lstm,gru,transformer,gnn --run-id A-val2024-won-common --workers $W >> logs/A-val-common.log 2>&1; pack

stage "B val2024 h3/h5 direct, selected, seed 17"
$P run_dynamics.py --scheme val2024 --grid selected --horizons 3,5 --seeds 17 --families arx,lgbm,kalman,lstm,gru,tft --run-id B-val2024-h35-selected --workers $W >> logs/B-val-h35.log 2>&1; pack

stage "A val2024 podium, selected configs, 3 seeds"
$P run_outcome.py --scheme val2024 --task podium --grid selected --run-id A-val2024-podium-selected --workers $W >> logs/A-val-podium.log 2>&1; pack

stage "DONE"
