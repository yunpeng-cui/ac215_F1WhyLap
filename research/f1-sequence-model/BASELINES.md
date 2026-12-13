# Frozen baseline ledger

Two questions have different baselines and must not be conflated. Every sequence run reports
both sets separately (`baseline_sets` in `run.json`).

## Deployment-comparable F0+F1 trio

One feature path (F0+F1), the configurations used by `src/model-trainer/live_explain.py`.

| Name in runs | Model | Fixed configuration | Row-level source |
|---|---|---|---|
| `condlogit` | Conditional logit | F0+F1, l2=1e-5 | `data/artifacts/inrace-condlogit-f0f1-v0.4/predictions.parquet` (repository export) |
| `lightgbm` | LightGBM | F0+F1, 100 trees, 31 leaves, min child 1120, lambda 1 | `data/artifacts/inrace-lightgbm-f0f1-v0.4/predictions.parquet` (repository export) |
| `ebm` | EBM | F0+F1, interactions 10, outer bags 1, lr .1, rounds 200, bins 64, early stop 20 | `results/baselines/ebm-f0f1-2024/` (this study, `export_fixed_baseline.py --preset ebm-f0f1`) |

## Validation-best configurations (docs/modeling/EXPERIMENTS.md)

| Name in runs | Model | Recorded 2024 row / late Brier | Row-level source |
|---|---|---|---|
| `ebm` | EBM F0+F1 (same config as above) | 0.01876 / 0.00940 | as above |
| `lightgbm_f2` | LightGBM F0+F1+F2, 100 trees, monotone | 0.01899 / 0.01020 | `results/baselines/lightgbm-f0f1f2-2024/` (`--preset lightgbm-f0f1f2`) |
| `condlogit` | Conditional logit F0+F1, l2=1e-5 | ≈0.01934 / 0.01068 | repository export |

No pair of these differed significantly in the recorded 24-race paired tests, so none of them is
"the" best model; the sequence candidate is compared with each.

## How the new exports were made and checked

`export_fixed_baseline.py` uses the repository's own `prepare_features`, model factory, race-order
holdout and per-lap `normalise`, fits only the winner target (the podium fit is irrelevant here),
and reads the source with predicate pushdown `Season <= 2024` without the repository feature
cache (cached tables were built over every season). Fidelity check: re-exporting the deployment
LightGBM F0+F1 for 2024 R1 with the same code reproduced the frozen repository artifact exactly
(1,129 rows, max |Δp| = 0.0; `results/baselines/fidelity-lightgbm-f0f1-r01/`).

The repository's condlogit/LightGBM artifacts were produced by `backtest.py`, which reads the
full table; their 2024 predictions only train on earlier races, but that process (not this one)
materialised the sealed seasons. The EBM and F0+F1+F2 exports here never did.

The earlier EBM blocker (`Could not find libebm shared library`) did not reproduce in the
model-trainer venv on 2026-10-30: `interpret-core 0.7.8` loads `libebm_win_x64.dll` and fits.
