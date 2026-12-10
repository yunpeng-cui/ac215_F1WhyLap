#!/usr/bin/env bash
# Identity-embedding ablation: neural models without DriverId/TeamId/EventName embeddings,
# tuned on dev2023 exactly like the main grid, then validated on 2024.
set -u
export WLA_DEVICE=${WLA_DEVICE:-cuda} WLA_WANDB_MODE=disabled WLA_DATA_ROOT=${WLA_DATA_ROOT:-/workspace/data}
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
P=${P:-python}
W=${W:-4}
NEURAL_A=mlp_current,mlp_flat,lstm,gru,transformer,gnn
stage() { echo "=== $(date -u +%FT%TZ) $*" | tee -a logs/pipeline_noids.log; }

stage "A dev2023 noids tuning (8 configs x 2 folds x 3 seeds)"
$P run_outcome.py --scheme dev2023 --task won --grid devnoids --models $NEURAL_A --seeds 17,42,2026 --run-id A-dev2023-won-noids --workers $W >> logs/A-dev-noids.log 2>&1
$P select_configs.py A results/A-dev2023-won-noids noids >> logs/pipeline_noids.log 2>&1

stage "A val2024 winner noids, selected, 3 seeds"
$P run_outcome.py --scheme val2024 --task won --grid selectednoids --models $NEURAL_A --run-id A-val2024-won-selected-noids --workers $W >> logs/A-val-noids.log 2>&1

stage "B dev2023 noids tuning (lstm/gru/tft, 2 folds x 2 seeds)"
$P run_dynamics.py --scheme dev2023 --grid devnoids --families lstm,gru,tft --seeds 17,42 --run-id B-dev2023-noids --workers $W >> logs/B-dev-noids.log 2>&1
$P select_configs.py B results/B-dev2023-noids noids >> logs/pipeline_noids.log 2>&1

stage "B val2024 h1 noids, selected"
$P run_dynamics.py --scheme val2024 --grid selectednoids --horizons 1 --families lstm,gru,tft,ev_lstm,ev_gru --run-id B-val2024-h1-selected-noids --workers $W >> logs/B-val-h1-noids.log 2>&1
stage "DONE"
