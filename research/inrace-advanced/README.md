# In-race advanced study (Track A outcome models, Track B race dynamics)

Exploratory research round started 2026-12-09 from `research/CLAUDE_IMPLEMENTATION_HANDOFF.md`.
Read `AUDIT.md` (Phase 0), `PROTOCOL.md` (splits, rules) and `RESULTS.md` (what was actually run
and found). Nothing here replaces a production model.

## Layout

```
wla/config.py      paths, sealed-season constant, audited input allowlist, Track B target units
wla/data.py        guarded dev snapshot, loader, exact-join targets, windows, folds, preprocessor
wla/nets.py        MLP / LSTM / GRU / Transformer / GNN scorers, sequence regressor, TFT
wla/outcome.py     Track A fold data, training, calibration, tree and leader baselines
wla/dynamics.py    Track B persistence/trend/ARX, LightGBM, Kalman, LSTM/GRU, TFT, event models
wla/train.py       shared AdamW loop with early stopping on whole inner-validation races
wla/metrics.py     race-weighted metrics, calibration, paired race bootstrap
wla/inference.py   Track B fit/predict/save/load contract with persistence fallback
run_outcome.py     Track A jobs -> results/<run_id>/
run_dynamics.py    Track B jobs -> results/<run_id>/
report.py          summary.json / summary.md from saved predictions
replay.py          fit a Track B artifact, replay later races lap by lap, score, consistency check
tests/             data, model and inference invariants (synthetic data)
```

Large outputs (predictions, checkpoints, artifacts' model files) are git-ignored; each run directory
keeps `manifest.json` (code/data hashes, dependency versions, split race ids, seasons read),
`logs/*.json` (config, curves, timing, metrics) and `summary.*`.

## Environment (Windows, verified)

```powershell
cd research\inrace-advanced
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv\Scripts\python.exe numpy pandas pyarrow scikit-learn lightgbm pytest pyyaml wandb
```

Data root defaults to `..\..\..\whylap-data` (override with `WLA_DATA_ROOT`).

## Commands (each was run in this round)

Local (Windows, CPU):

```powershell
.venv\Scripts\python.exe -c "from wla import data; data.build_dev_snapshot()"
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe replay.py --cutoff 202419 --races 202419,202420,202421,202422,202423,202424
.venv\Scripts\python.exe report.py results\B-val2024-h1-combined
.venv\Scripts\python.exe -m wla.tracking results\B-val2024-h1-selected
```

GPU pod (RunPod, `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, code + dev copy shipped with
`runpodctl send`, then `pip install lightgbm==4.7.0 pandas pyarrow scikit-learn pytest pyyaml`):

```bash
W=7 bash pod_pipeline.sh            # A tuning + val (selected, common, podium); B tuning + val h1, h3/h5
W=4 bash pod_pipeline_noids.sh      # identity-embedding ablation, A and B
W=3 bash pod_pipeline_A_final.sh    # A per-race refit, with and without ids
W=4 bash pod_pipeline_B_extra.sh    # B LightGBM tuning, tuned h1/h3/h5
```

Each `run_outcome.py` / `run_dynamics.py` command is resumable (finished jobs are skipped);
`select_configs.py` writes the dev-chosen configs to `configs/`. Results: `RESULTS.md`.
W&B: project `whylap-inrace-advanced`, one group per run directory; the per-job links are in
`results/<run>/wandb_runs.jsonl`.

## Website artifact (Race Replay next-lap outlook)

```powershell
.venv\Scripts\python.exe export_dynamics.py
```

Writes `data/artifacts/dynamics-lgbm-v0.1/` (predictions for every replayable race: 2024 by the
≤2023 model, 2025 by the confirmed ≤2024 model, 2026 by a ≤2025 model as inference only; per-season
models under `models/`). Served by `GET /api/races/{id}/laps/{lap}/dynamics` and shown on the replay
page as tower arrows, a DriverCard "Next lap" line, a quiet-lap commentary outlook and, in the advanced
view, three timing columns.

## DVC

Tracked with the repo's GCS remote: `data/artifacts/dynamics-lgbm-v0.1/predictions.parquet.dvc`,
`data/artifacts/dynamics-lgbm-v0.1/models.dvc`, `research/inrace-advanced/results.dvc` (all run
outputs, predictions, checkpoints, W&B ledgers) and `research/inrace-advanced/artifacts.dvc`.
Restore with `uv run dvc pull <file>.dvc` from the repo root.
