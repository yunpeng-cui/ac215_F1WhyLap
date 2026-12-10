#!/usr/bin/env bash
# Track A fairness re-test: per-race expanding folds over all 24 races of 2024, configs chosen on dev2023,
# early stopping on the latest 8 training races, then refit on ALL earlier races (same information as
# the production per-race refit). With and without identity embeddings.
# Baselines/trees: 3 seeds. Neural models: seed 17 only (compute priority moved to Track B).
set -u
export WLA_DEVICE=${WLA_DEVICE:-cuda} WLA_WANDB_MODE=disabled WLA_DATA_ROOT=${WLA_DATA_ROOT:-/workspace/data}
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
P=${P:-python}
W=${W:-3}
stage() { echo "=== $(date -u +%FT%TZ) $*" | tee -a logs/pipeline_A_final.log; }

stage "A val2024 per-race refit: baselines and trees, 3 seeds"
$P run_outcome.py --scheme val2024r --task won --grid selectedrefit --models leader,condlogit,lgbm_current,lgbm_lag \
  --run-id A-val2024r-won-refit --workers $W >> logs/A-val2024r-refit.log 2>&1
stage "A val2024 per-race refit: neural with ids, seed 17"
$P run_outcome.py --scheme val2024r --task won --grid selectedrefit --seeds 17 --models mlp_current,mlp_flat,lstm,gru,transformer,gnn \
  --run-id A-val2024r-won-refit --workers $W >> logs/A-val2024r-refit.log 2>&1

stage "waiting for noids selection"
until [ -f configs/outcome_selected_noids.json ]; do sleep 30; done
stage "A val2024 per-race refit: neural noids, seed 17"
$P run_outcome.py --scheme val2024r --task won --grid selectednoidsrefit --seeds 17 --models mlp_current,mlp_flat,lstm,gru,transformer,gnn \
  --run-id A-val2024r-won-refit-noids --workers $W >> logs/A-val2024r-refit-noids.log 2>&1
stage "DONE"
