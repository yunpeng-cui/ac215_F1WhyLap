#!/bin/bash
# Pipeline step "explain": rebuild the published replay explanation packs, now with SHAP factors.
#
# For every 2024 race with a published pack and every release model, refit the model on strictly
# earlier races (explain_race.py, the backtest's own factories), walk the race lap by lap, and
# write one pack per lap and driver - including `shap`, every input's SHAP part grouped into the
# viewer factors of src/model-trainer/explain/shap_view.py. Each run is checked against the
# published probabilities and refuses to write on any mismatch, so a pack that lands here
# provably explains the number the app shows.
#
#   bash scripts/regenerate_explanations.sh [OUT]      (default OUT: .cache/explanations-v3)
#   ROUNDS="08 15" MODELS=lightgbm bash scripts/regenerate_explanations.sh   (a subset)
#   then copy the files that were written into data/artifacts/explanations and `dvc add` them.
set -u
cd "$(dirname "$0")/.."
OUT=${1:-.cache/explanations-v3}
ROUNDS=${ROUNDS:-"01 02 03 04 05 06 07 09 10 11 12 13 14 16 17 19 20 24"}
MODELS=${MODELS:-"condlogit lightgbm ebm"}
for rnd in $ROUNDS; do
  for m in $MODELS; do
    P=$(python3 -c "import json;print(json.dumps(json.load(open('data/artifacts/inrace-$m-f0f1-v0.4/manifest.json'))['config'].get('params',{}),separators=(',',':')))")
    echo "=== $(date -u +%FT%TZ) 2024 round $rnd $m"
    start=$(date +%s)
    uv run --quiet --project src/model-trainer python scripts/explain_race.py data/processed/v0.4 \
      --season 2024 --round $((10#$rnd)) --model $m --features F1 --params "$P" \
      --verify-against data/artifacts/inrace-$m-f0f1-v0.4 --feature-cache .cache/features --out "$OUT" 2>&1
    echo "    exit=${PIPESTATUS[0]} seconds=$(( $(date +%s) - start ))"
  done
done
echo "=== done $(date -u +%FT%TZ)"
