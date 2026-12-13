# Pre-race model report

This report consolidates the completed pre-race LightGBM, Random Forest, logistic, and grid
baseline experiments. Comparisons are exploratory because the evaluation results were previously
examined. No statistical significance is claimed.

## Data and protocol

Input data:

- `data/processed/prerace_v02_clean.parquet`
- 3,435 driver-race rows covering 2018–2025.
- SHA-256:
  `2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba`

Chronological splits:

- Training: 2018–2022, 2,038 rows and 102 races.
- Validation/selection: 2023, 439 rows and 22 races.
- Frozen evaluation: 2024–2025, 958 rows and 48 races.

The ten pre-race predictors are the existing `train_prerace.py` feature contract. Outcomes,
identifiers, stored predictions, and split labels are excluded from predictors. Winner probability
is the winner class probability; podium probability is winner plus other-podium class probability.
These are marginal probabilities and are not required to sum to one per race or to three across
the field.

## Frozen evaluation comparison

The values below are copied from the saved experiment metrics:

- `data/experiments/prerace-lgbm-v01/metrics.json`
- `data/experiments/prerace-rf-v01/metrics.json`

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
podium exact match relative to LightGBM, but remained worse than the original baseline on the
reported metrics.

## Model selection

LightGBM selected `num_leaves=7` and `min_child_samples=50` using 2023 podium Brier, then win
Brier, then position MAE.

Random Forest selected independently:

- Regression: 600 trees, depth 12, minimum leaf size 2, square-root feature sampling.
- Classification: the same forest settings, with `class_weight=None`.
- Both used `random_state=0`, `n_jobs=4`, and bootstrap sampling.
- Regression selection minimized 2023 position MAE.
- Classification selection minimized 2023 podium Brier, then win Brier, then deterministic
  candidate order.

The 2024–2025 results were not used for tuning.

## Sanity evidence

### Artifact identity and alignment

Saved diagnostics:

```text
data/experiments/prerace-diagnostics-v01/artifact_identity.json
```

The LightGBM and Random Forest prediction files each have 3,435 unique keys. Their
`(Season, Round, DriverId)` key sets, split labels, and `FinishPosition` values match exactly after
sorting, independent of original row order. The prediction file SHA-256 values are recorded in the
identity artifact.

### Calibration

Saved calibration data and plot:

```text
data/experiments/prerace-diagnostics-v01/calibration.json
data/experiments/prerace-diagnostics-v01/calibration.png
```

The JSON contains ten probability bins for LightGBM and Random Forest winner and podium
probabilities, including the count, mean predicted probability, and observed rate in each bin.
The plot is diagnostic; it does not establish statistical significance.

### Race-level probability totals

Saved diagnostics:

```text
data/experiments/prerace-diagnostics-v01/race_probability_totals.json
data/experiments/prerace-diagnostics-v01/race_probability_totals_summary.json
```

Across the 48 test races, mean marginal totals were:

- LightGBM: winner 1.013886, podium 3.069552.
- Random Forest: winner 1.044382, podium 3.117591.
- Original linear-logistic: winner 1.055376, podium 3.103225.
- Expanded linear-logistic: winner 1.009938, podium 3.277734.
- Grid order: winner 1.000000, podium 3.000000.
- Historical grid: winner 1.173693, podium 3.133137.

These are diagnostics only. The unconstrained marginal predictions are not required to sum to one
for winners or to three for podiums.

### Pole-sitter probabilities

All three inspected races below had `max_verstappen` as the pole-sitter and actual winner. Saved
pole-sitter values are in:

```text
data/experiments/prerace-diagnostics-v01/pole_sitter_probabilities.json
```

For 2024 Round 2, winner probabilities were LightGBM 0.456880, Random Forest 0.370083, original
linear-logistic 0.479939, and expanded linear-logistic 0.488545.

For 2024 Round 4, they were LightGBM 0.608055, Random Forest 0.692971, original linear-logistic
0.293247, and expanded linear-logistic 0.329939.

For 2024 Round 7, they were LightGBM 0.639680, Random Forest 0.703185, original linear-logistic
0.469545, and expanded linear-logistic 0.493380.

### Three named evaluation races

The saved race inspection is:

```text
data/experiments/prerace-diagnostics-v01/inspected_races.json
```

The artifact does not contain event-name fields, so the race names are the unambiguous
`Season Round` identifiers.

- 2024 Round 2: the actual podium was Leclerc, Verstappen, and Perez. All compared models selected
  that exact podium. Random Forest did not select the winner, while LightGBM and both linear models
  did. This is a success for podium selection and a Random Forest winner-pick miss; the saved
  predictions do not establish why.
- 2024 Round 4: the actual podium was Verstappen, Perez, and Sainz. Random Forest and LightGBM
  selected Verstappen, Norris, and Perez, giving two of three podium drivers and selecting the
  winner. The original model selected the exact podium but missed the winner. This is a partial
  podium result for the tree models; the saved predictions do not establish why the models
  differed.
- 2024 Round 7: the actual podium was Leclerc, Verstappen, and Norris. All compared models selected
  the exact podium, and all selected the winner. This is an exact-match success for every compared
  method; no causal explanation is inferred.

## Leakage and reproducibility checks

The existing trainer checks recorded in both experiment metrics passed:

- Past-only history.
- Season resets.
- Unique driver-race keys.
- Probability bounds and winner-probability ordering.
- Training-only imputation.

The diagnostics additionally verified identical prediction keys, split labels, and outcomes between
the LightGBM and Random Forest exports. Saved-model reload checks passed for both experiment
bundles.

## Limitations

- Evaluation results were previously examined; all comparisons here are exploratory.
- No statistical significance or uncertainty intervals are reported.
- Probability totals are diagnostics, not calibration guarantees or hard field-sum constraints.
- The three race inspections are illustrative and cannot replace aggregate evaluation.
- The saved prediction exports do not include event names, so inspections use season and round.
- This report does not claim DVC or GCS provenance for the locally generated experiment directories.
- In-race/per-lap behavior is outside this pre-race report.

## Reproduction and diagnostic commands

The original model reproduction commands are documented in the experiment reports. The diagnostic
inputs are the saved prediction exports; no model retraining is required to reproduce the identity,
calibration, totals, pole-sitter, or race-inspection artifacts. Matplotlib 3.11.2 was already
available in the environment; no plotting dependency was installed.
