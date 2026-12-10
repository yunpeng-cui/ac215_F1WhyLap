#!/usr/bin/env bash
# Re-run any job that failed (e.g. CUDA OOM while many workers shared the GPU). Finished jobs are skipped.
set -u
export WLA_DEVICE=${WLA_DEVICE:-cuda} WLA_WANDB_MODE=disabled WLA_DATA_ROOT=${WLA_DATA_ROOT:-/workspace/data}
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${P:-python}; W=${W:-3}
echo "=== $(date -u +%FT%TZ) retry pass" >> logs/pipeline_retry.log
for d in results/*/failures; do run=$(dirname $d); echo "$run: $(ls $d | wc -l) failures" >> logs/pipeline_retry.log; mv $d $d.$(date +%s); done
