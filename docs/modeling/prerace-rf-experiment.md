# Pre-race Random Forest experiment

This document describes the isolated `prerace-rf-v01` experiment. Comparisons with the completed
LightGBM and baseline evaluation are exploratory because those results were previously examined.

## Protocol

- Train on 2018–2022, select independently on 2023, and evaluate once on frozen 2024–2025 rows.
- Use the ten pre-race features from `train_prerace.py` with training-only median imputation.
- Fit a `RandomForestRegressor` for finishing position and a `RandomForestClassifier` for winner,
  other podium, and outside podium.
- Use `random_state=0`, `n_jobs=4`, `bootstrap=True`, and `class_weight=None`.
- Select regression settings by 2023 position MAE.
- Select classification settings by 2023 podium Brier, then win Brier, then candidate order.
- Align reused predictions by unique `(Season, Round, DriverId)` keys and verify key sets, split
  labels, and actual outcomes exactly.

Selected settings:

- Regression: `n_estimators=600`, `max_depth=12`, `min_samples_leaf=2`,
  `max_features="sqrt"`, `random_state=0`, `n_jobs=4`, `bootstrap=True`.
- Classification: the same forest settings, with `class_weight=None`.

## Reproduction

```text
uv sync --project src/model-trainer --frozen
cd src/model-trainer
.venv/bin/python run_prerace_rf_experiment.py
```

Focused checks:

```text
cd src/model-trainer
.venv/bin/pytest -q tests/test_prerace_rf_experiment.py tests/test_train_prerace.py tests/test_features.py
# 47 passed, 0 failed, 0 skipped
```

Outputs are written only to `data/experiments/prerace-rf-v01/`; the runner refuses to overwrite an
existing directory. The console log is captured after the directory is exclusively reserved, and a
failed command retains its nonzero exit status.

## Artifacts

```text
data/experiments/prerace-rf-v01/config.json
data/experiments/prerace-rf-v01/selected_settings.json
data/experiments/prerace-rf-v01/model_bundle.joblib
data/experiments/prerace-rf-v01/baseline_reference.json
data/experiments/prerace-rf-v01/predictions.parquet
data/experiments/prerace-rf-v01/metrics.json
data/experiments/prerace-rf-v01/feature_list.json
data/experiments/prerace-rf-v01/provenance.json
data/experiments/prerace-rf-v01/console.log
data/experiments/prerace-rf-v01/reload_check.json
```

The LightGBM and baseline comparisons are exploratory because those evaluation results were
previously examined. The RF run verifies reused prediction key sets, split labels, and outcomes
before combining them.

## Frozen evaluation comparison

The following values are read from the saved
`data/experiments/prerace-rf-v01/metrics.json` and the reused LightGBM prediction results. They
are not statistically significant claims.

| Method | Position MAE | Position RMSE | Win Brier | Podium Brier | Winner accuracy | Podium overlap | Podium exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 3.202576 | 4.129733 | 0.032355 | 0.066084 | 0.416667 | 0.687500 | 0.250000 |
| LightGBM selected | 3.174392 | 4.100733 | 0.032340 | 0.071043 | 0.500000 | 0.666667 | 0.208333 |
| Original linear-logistic | 3.121186 | 4.028295 | 0.032120 | 0.063687 | 0.583333 | 0.701389 | 0.270833 |
| Expanded linear-logistic | 3.147504 | 4.060246 | 0.032097 | 0.071650 | 0.541667 | 0.715278 | 0.312500 |
| Grid order | 3.118998 | 4.521117 | 0.043841 | 0.087683 | 0.562500 | 0.708333 | 0.270833 |
| Historical grid | 3.240515 | 4.126783 | 0.031528 | 0.064130 | 0.562500 | 0.708333 | 0.270833 |

On this evaluation, neither Random Forest nor LightGBM improved on the original linear/logistic
baseline across the reported metrics. Random Forest improved podium Brier, podium overlap, and
podium exact match relative to LightGBM, but remained worse than the original baseline on every
reported metric. These are exploratory comparisons because the evaluation results were previously
examined; no statistical significance is claimed.

The exact RF artifact directory is:

`data/experiments/prerace-rf-v01/`

Its inventory is:

```text
data/experiments/prerace-rf-v01/config.json
data/experiments/prerace-rf-v01/selected_settings.json
data/experiments/prerace-rf-v01/model_bundle.joblib
data/experiments/prerace-rf-v01/baseline_reference.json
data/experiments/prerace-rf-v01/predictions.parquet
data/experiments/prerace-rf-v01/metrics.json
data/experiments/prerace-rf-v01/feature_list.json
data/experiments/prerace-rf-v01/provenance.json
data/experiments/prerace-rf-v01/console.log
data/experiments/prerace-rf-v01/reload_check.json
```
