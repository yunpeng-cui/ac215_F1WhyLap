# Pre-race Work Log

## Dataset

- Path: `data/processed/prerace_v02_clean.parquet`
- SHA-256: `2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba`
- Shape: 3,435 driver-race rows, 172 races, seasons 2018-2025.
- Driver-race keys are unique and key fields have no missing values.
- Git ignores the file through `data/.gitignore` (`/processed`).

## 2026-11-02: Locked trainer environment

Action:

```bash
uv sync --project src/model-trainer --frozen
```

Result: succeeded. Created `src/model-trainer/.venv` and installed the locked dependencies, including LightGBM 4.7.0. No dependency files or system packages were changed. No DVC pull, W&B initialization, GCS upload, commit, or push was performed.

## 2026-11-02: Synthetic multiclass LightGBM integration

Purpose: verify the existing `LightGBMModel` wrapper supports the pre-race three-class probability semantics before training on the real dataset. This test used eight synthetic rows only and saved no artifacts.

Configuration:

```python
model = LightGBMModel(
    list(X.columns),
    [],
    params={
        "objective": "multiclass",
        "num_class": 3,
        "n_estimators": 5,
        "num_leaves": 3,
        "min_child_samples": 1,
    },
    monotone=False,
    seed=0,
)
```

Command:

```bash
cd src/model-trainer
.venv/bin/python - <<'PY'
# eight synthetic rows; fit the configuration above and assert classes,
# probability shape/bounds/sums, and P(winner) <= P(podium)
PY
```

Result: passed with LightGBM 4.7.0.

- Classes: `[0, 1, 2]`, interpreted as winner, other podium, outside podium.
- Probability shape: `(8, 3)`.
- All probabilities were finite and in `[0, 1]`.
- Every probability row summed to one.
- Derived win probability `proba[:, 0]` did not exceed derived podium probability `proba[:, 0] + proba[:, 1]`.
- Shared LightGBM defaults and in-race behavior were unchanged.
- Actual-dataset training was not run in this step.

## Baseline availability

The saved pre-race metrics match the uploaded dataset's row/race counts, coverage, ten-feature contract, chronological splits, and probability semantics. The saved prediction Parquet is not materialized locally; only its DVC pointer is present, and the manifest does not record the uploaded dataset hash. The approved next step is therefore to rerun the original/expanded linear-logistic and grid/historical-grid baselines on the verified dataset before comparing LightGBM.

## 2026-11-02: Approved pre-race experiment proposal

Scope:

- Add a dedicated experiment runner under `src/model-trainer/`; do not change `gbm.py` defaults or
  the shared in-race code paths.
- Reuse `train_prerace.engineer`, `evaluate`, `grid_rate_baseline`, and `run_checks` so feature
  construction, probability semantics, scoring, and leakage checks remain identical.
- Read `data/processed/prerace_v02_clean.parquet` and write only to the new ignored directory
  `data/experiments/prerace-lgbm-v01/`.
- Save model bundles, feature lists, metrics, predictions, selected settings, and provenance,
  including the input hash and runtime versions. Never overwrite an existing output directory.

Candidate settings:

```text
num_leaves: [7, 15]
min_child_samples: [20, 50]
learning_rate: 0.05
n_estimators: 200
reg_lambda: 1.0
monotone: false
```

Protocol and selection:

- Fit every candidate on seasons 2018–2022 only.
- Select on 2023 only, minimizing podium Brier score, then win Brier score, then position MAE;
  no 2024–2025 value is used for selection.
- Freeze the selected 2018–2022 models and evaluate once on 2024–2025.
- Rerun original/expanded linear-logistic, grid-order, and historical-grid-rate baselines on the
  same engineered rows and chronological splits.
- Exclude `FinishPosition`, identifiers, stored predictions, and `Split` from every predictor
  matrix. Preserve baseline event probability semantics: winner is class 0 and podium is
  class 0 plus class 1, without per-race normalization.

The evaluation results in this experiment are not a first-look evaluation: prior saved pre-race
results were previously examined, and that fact will be disclosed in the final metrics/provenance
and this log. Reproduction will use the locked trainer environment and the command recorded below.

## Next step

## 2026-11-02: Runner and pre-training checks

Files changed:

- Added `src/model-trainer/run_prerace_lgbm_experiment.py`, an isolated runner with fixed
  chronological splits, candidate selection, baseline reruns, leakage/probability checks,
  provenance, and saved-model reload verification.
- Added `src/model-trainer/tests/test_prerace_lgbm_experiment.py` covering synthetic LightGBM
  regression output and three-class probability shape/order.
- Updated this log; no shared in-race defaults or dependency manifests changed.

Commands and results:

```bash
cd src/model-trainer
.venv/bin/pytest -q tests/test_prerace_lgbm_experiment.py tests/test_train_prerace.py
# 5 passed in 10.77s
.venv/bin/pytest -q tests/test_features.py
# 42 passed in 2.45s
```

The pre-training gate passed. No real-data artifacts had been created at this point. No dependency
installation, W&B initialization, GCS upload, commit, or push was performed.

Next: run the real-data command below once, then inspect metrics, saved files, reload consistency,
and the final worktree.

## 2026-11-02: First real-data attempt

Command:

```bash
cd src/model-trainer
.venv/bin/python run_prerace_lgbm_experiment.py
```

Result: stopped before output creation with a `KeyError` in candidate selection because the runner
looked for `validation_sort_key` at the selected-model wrapper level instead of its candidate
record. The issue was isolated and corrected in
`src/model-trainer/run_prerace_lgbm_experiment.py`; no output directory was created or overwritten.

## 2026-11-02: Real-data experiment completed

Command:

```bash
cd src/model-trainer
.venv/bin/python run_prerace_lgbm_experiment.py
```

Selected settings from 2023 validation:

- `num_leaves=7`, `min_child_samples=50`
- Selection key: podium Brier, then win Brier, then position MAE.
- Candidate validation sort keys were:
  - `(0.0724223, 0.0235605, 3.37933)` selected: `(7, 50)`
  - `(0.0730590, 0.0241867, 3.35526)`: `(7, 20)`
  - `(0.0747751, 0.0243611, 3.42569)`: `(15, 50)`
  - `(0.0767109, 0.0259641, 3.40171)`: `(15, 20)`

Frozen 2024–2025 test metrics:

| Method | MAE | Win Brier | Podium Brier | Podium overlap |
|---|---:|---:|---:|---:|
| LightGBM selected | 3.174392 | 0.032340 | 0.071043 | 0.666667 |
| Original linear-logistic | 3.121186 | 0.032120 | 0.063687 | 0.701389 |
| Expanded linear-logistic | 3.147504 | 0.032097 | 0.071650 | 0.715278 |
| Grid order | 3.118998 | 0.043841 | 0.087683 | 0.708333 |
| Historical grid | 3.240515 | 0.031528 | 0.064130 | 0.708333 |

The evaluation numbers above were previously examined saved pre-race results, as disclosed in the
experiment provenance; 2024–2025 was not used for tuning or selection in this run.

Checks:

```bash
cd src/model-trainer
.venv/bin/pytest -q tests/test_prerace_lgbm_experiment.py tests/test_train_prerace.py tests/test_features.py
# 47 passed in 2.46s
```

The runner also verified finite three-class probabilities, probability row sums, winner-probability
not exceeding podium-probability, past-only history, season resets, unique keys, training-only
imputation, and saved-model reload prediction equality. Every method used the same 2,038 training,
439 validation, and 958 test rows.

Outputs (ignored by `data/.gitignore`):

- `data/experiments/prerace-lgbm-v01/model_bundle.joblib`
- `data/experiments/prerace-lgbm-v01/baseline_bundles.joblib`
- `data/experiments/prerace-lgbm-v01/feature_list.json`
- `data/experiments/prerace-lgbm-v01/metrics.json`
- `data/experiments/prerace-lgbm-v01/predictions.parquet`
- `data/experiments/prerace-lgbm-v01/selected_settings.json`
- `data/experiments/prerace-lgbm-v01/provenance.json`

Reproduction requires the already locked environment:

```bash
uv sync --project src/model-trainer --frozen
cd src/model-trainer
.venv/bin/python run_prerace_lgbm_experiment.py
```

The runner refuses to overwrite an existing experiment directory. No dependency installation,
W&B initialization, GCS upload, commit, push, merge, or main-branch modification occurred.

## 2026-11-02: Final artifact verification

The first standalone reload probe was invoked from the repository root and failed with
`ModuleNotFoundError: No module named 'gbm'`; it did not modify any files. Re-running from the
trainer directory succeeded:

```bash
cd src/model-trainer
.venv/bin/python - <<'PY'
# load ../../data/experiments/prerace-lgbm-v01/model_bundle.joblib,
# re-engineer the input, predict all 3,435 rows, and assert finite probabilities,
# row sums of one, and finite regression outputs
PY
# reload check passed: 3435 rows
git diff --check
git check-ignore -q data/experiments/prerace-lgbm-v01/metrics.json
# diff and ignored-output checks passed
```

Final worktree changes are limited to this log, the isolated runner, and its focused test; the
generated experiment directory remains ignored.

## 2026-11-03: Random Forest implementation and training

Approved scope: add an isolated RF runner and focused test, preserve
`data/experiments/prerace-lgbm-v01/`, and do not modify shared or in-race defaults.

Files added:

```text
src/model-trainer/run_prerace_rf_experiment.py
src/model-trainer/tests/test_prerace_rf_experiment.py
docs/prerace-rf-experiment.md
```

The runner reserves `data/experiments/prerace-rf-v01/` with exclusive directory creation before
opening `console.log`. It refuses an existing directory. The resolved settings record
`class_weight=None`, `random_state=0`, `n_jobs=4`, `bootstrap=True`, and all resolved forest
parameters. Console output is tee'd while preserving the Python process exit status.

The first focused test attempt stopped before real-data training because `class_weight` was
initially passed to `RandomForestRegressor`, which does not accept that parameter. The constructor
was corrected to apply `class_weight=None` only to the classifier.

Focused gate after the correction:

```text
cd src/model-trainer
.venv/bin/pytest -q tests/test_prerace_rf_experiment.py tests/test_train_prerace.py tests/test_features.py
# 47 passed in 2.38s
```

The gate passed; real-data training is proceeding only after this check.

The first real-data invocation reserved `data/experiments/prerace-rf-v01/` and failed before
fitting because a provenance source path used `Path.with_name()` with a nested path. The reserved
directory contained only an empty `console.log`; that specific failed reservation was removed, the
path was corrected, and the protected run is being retried. The existing LightGBM experiment was
not touched.

## 2026-11-03: Random Forest real-data experiment completed

Command:

```text
cd src/model-trainer
.venv/bin/python run_prerace_rf_experiment.py
```

The run completed successfully with exit status 0. The output directory was exclusively reserved
before `console.log` was opened, and the runner refused overwrite semantics remained active.

Selected settings, independently:

```text
Regression: n_estimators=600, max_depth=12, min_samples_leaf=2,
            max_features="sqrt", random_state=0, n_jobs=4,
            bootstrap=True
Classification: n_estimators=600, max_depth=12, min_samples_leaf=2,
                max_features="sqrt", random_state=0, n_jobs=4,
                bootstrap=True, class_weight=None
```

Regression selection minimized 2023 position MAE. Classification selection minimized 2023 podium
Brier, then win Brier, then deterministic candidate order. Train/validation/test rows were
2,038/439/958 for every comparison.

Frozen 2024–2025 comparison:

| Method | Position MAE | Position RMSE | Win Brier | Podium Brier | Winner accuracy | Podium overlap | Podium exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 3.202576 | 4.129733 | 0.032355 | 0.066084 | 0.416667 | 0.687500 | 0.250000 |
| LightGBM selected | 3.174392 | 4.100733 | 0.032340 | 0.071043 | 0.500000 | 0.666667 | 0.208333 |
| Original linear-logistic | 3.121186 | 4.028295 | 0.032120 | 0.063687 | 0.583333 | 0.701389 | 0.270833 |
| Expanded linear-logistic | 3.147504 | 4.060246 | 0.032097 | 0.071650 | 0.541667 | 0.715278 | 0.312500 |
| Grid order | 3.118998 | 4.521117 | 0.043841 | 0.087683 | 0.562500 | 0.708333 | 0.270833 |
| Historical grid | 3.240515 | 4.126783 | 0.031528 | 0.064130 | 0.562500 | 0.708333 | 0.270833 |

These comparisons are exploratory because the prior LightGBM/baseline evaluation results had
already been examined. The RF run did not tune using 2024–2025.

Checks:

```text
cd src/model-trainer
.venv/bin/pytest -q tests/test_prerace_rf_experiment.py tests/test_train_prerace.py tests/test_features.py
# 47 passed in 2.38s before real-data training
```

The saved-model reload check passed for 3,435 rows. Shared checks passed for past-only history,
season resets, unique keys, probability bounds/order, and training-only imputation. Prediction
alignment verified identical unique `(Season, Round, DriverId)` keys, split labels, and actual
outcomes against the existing LightGBM prediction file without requiring row-order equality.

RF outputs:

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

Training-time provenance records the dataset hash, reused prediction hash, Git commit and dirty/
untracked state, runner hash, reused feature/evaluation source hashes, runtime versions, command,
and exploratory-comparison disclosure. The console log contains the successful command output;
exceptions are not converted to success and retain the Python process exit status.

## 2026-11-03: RF report comparison documentation update

Documentation-only update:

- Added the saved full evaluation comparison, selected regression/classification settings, test
  result, artifact inventory, and exploratory conclusion to `docs/prerace-rf-experiment.md`.
- Recorded that neither Random Forest nor LightGBM improved on the original linear/logistic
  baseline across the reported metrics.
- Recorded that Random Forest improved podium metrics relative to LightGBM but remained worse than
  the original baseline.
- Explicitly stated that the comparisons are exploratory because results were previously examined
  and that no statistical significance is claimed.

No training code or generated artifacts changed. No retraining, dependency installation, commit,
push, or upload occurred.

## 2026-11-03: Pre-race sanity diagnostics and model report

Approved diagnostics used only the existing saved predictions and metrics. No models were
retrained and the LightGBM/RF model or prediction artifacts were not modified.

Preparation checks:

- Matplotlib 3.11.2 was already installed; no plotting dependency was installed.
- Both prediction exports had 3,435 rows and unique `(Season, Round, DriverId)` keys.
- Key sets, split labels, and `FinishPosition` outcomes matched exactly after key sorting.
- Dataset and prediction hashes were saved in `data/experiments/prerace-diagnostics-v01/artifact_identity.json`.

Diagnostic command:

```text
python <saved-prediction diagnostic script>
```

Outputs:

```text
data/experiments/prerace-diagnostics-v01/artifact_identity.json
data/experiments/prerace-diagnostics-v01/calibration.json
data/experiments/prerace-diagnostics-v01/calibration.png
data/experiments/prerace-diagnostics-v01/race_probability_totals.json
data/experiments/prerace-diagnostics-v01/race_probability_totals_summary.json
data/experiments/prerace-diagnostics-v01/pole_sitter_probabilities.json
data/experiments/prerace-diagnostics-v01/inspected_races.json
```

The diagnostics cover calibration bin counts, race-level marginal probability totals for all 48
test races, pole-sitter probabilities, and three named evaluation races: 2024 Round 2, 2024 Round 4,
and 2024 Round 7. Probability totals are diagnostics only; no sum-to-one or sum-to-three assertion
was applied to unconstrained marginals.

Created:

```text
docs/model-report.md
```

The report consolidates saved comparison metrics, model-selection criteria, leakage checks,
limitations, artifact identity/alignment, calibration, probability-total diagnostics, pole-sitter
inspection, and the conclusion that neither new model improved on the original linear/logistic
baseline on this evaluation. Comparisons are explicitly exploratory because evaluation results were
previously examined; no statistical significance is claimed.

## 2026-11-03: Lineage, training interface, tracking, and publication preparation

Implemented:

- Added `src/model-trainer/train.py` as the repository-compatible pre-race entry point. It supports
  local and `gs://` `DATA_ROOT`, `DATA_VERSION`, `MODEL_VERSION` precedence over
  `PRERACE_MODEL_VERSION`, versioned output, explicit overwrite refusal, `model.joblib`,
  `features.json`, metrics, predictions, and provenance.
- Added `src/model-trainer/prerace_tracking.py` with explicit disabled/offline/online modes and
  configuration through `PRERACE_WANDB_MODE`, `WANDB_API_KEY`, `WANDB_PROJECT`, and `WANDB_ENTITY`.
- Moved W&B into project runtime dependencies and updated the lockfile; no package installation or
  W&B initialization was performed.
- Updated the pre-race Docker default and Compose command to use `train.py`.
- Updated publishing to include `features.json`, refuse an existing release directory, and fixed
  its missing standard-library imports.
- Updated Make logging to preserve the underlying command status through `PIPESTATUS`.
- Added `src/model-trainer/tests/test_train_entrypoint.py`.
- Added `docs/training.md` and updated `docs/data-versioning.md`.

Lineage status:

- `data/processed.dvc` is a directory pointer with DVC identity
  `6281fd0c019469d1b936debf629bd7bf.dir`.
- The cleaned experiment input SHA-256 is
  `2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba`.
- The exact relationship between that cleaned parquet and the directory pointer is not established
  locally. No DVC pointer was changed and no lineage match is claimed.

Not run / pending approval or access:

- No DVC pull/push or GCS read/write.
- No W&B initialization or upload.
- No real-data retraining.
- No integrated services or `make pipeline`/`make run`.
- No existing release or experiment artifact was overwritten.

Validation completed after implementation:

- `cd src/model-trainer && .venv/bin/pytest -q`: 318 passed, 0 failed, 0 skipped; one existing
  `interpret` warning about missing-value visualization.
- `python -m py_compile src/model-trainer/train.py src/model-trainer/prerace_tracking.py
  scripts/publish_artifacts.py`: passed.
- `PYTHONPATH=src/model-trainer PRERACE_WANDB_MODE=disabled ...`: passed without importing or
  initializing W&B.
- The online mode credential guard was corrected to reject missing `WANDB_API_KEY` before importing
  W&B; no W&B package installation or run was performed.
- `python scripts/publish_artifacts.py --help`: passed and documents overwrite refusal.
- A Bash `pipefail`/`PIPESTATUS` probe confirmed a failed upstream command remains nonzero through
  `tee`; no Docker command was started.
- `git diff --check`: passed.

Dependency note: `wandb>=0.31.0` is declared in `src/model-trainer/pyproject.toml` and locked in
`src/model-trainer/uv.lock`, but this environment was not synchronized or modified by package
installation.

## 2026-11-03: Preservation package captured before Random Forest

This step was documentation and metadata preservation only. No model was trained, no experiment was
rerun, and no existing output was overwritten.

### Exact experiment paths

```text
data/experiments/prerace-lgbm-v01/model_bundle.joblib
data/experiments/prerace-lgbm-v01/baseline_bundles.joblib
data/experiments/prerace-lgbm-v01/predictions.parquet
data/experiments/prerace-lgbm-v01/metrics.json
data/experiments/prerace-lgbm-v01/feature_list.json
data/experiments/prerace-lgbm-v01/selected_settings.json
data/experiments/prerace-lgbm-v01/provenance.json
data/experiments/prerace-lgbm-v01/preservation/source-snapshot-2026-11-03.json
data/experiments/prerace-lgbm-v01/preservation/git-state-2026-11-03.json
```

`model_bundle.joblib` contains the selected LightGBM multiclass event model and LightGBM position
regressor. `baseline_bundles.joblib` contains the original and expanded linear/logistic bundles.
Grid-order and historical-grid predictions are stored in `predictions.parquet` and scored in
`metrics.json`; they are not serialized model objects.

### Reproduction

```bash
uv sync --project src/model-trainer --frozen
cd src/model-trainer
.venv/bin/python run_prerace_lgbm_experiment.py
```

The runner refuses to overwrite an existing output directory. The focused verification command was:

```bash
cd src/model-trainer
.venv/bin/pytest -q tests/test_prerace_lgbm_experiment.py tests/test_train_prerace.py tests/test_features.py
# 47 passed
```

### Full frozen 2024–2025 comparison

| Method | Position MAE | Position RMSE | Win Brier | Podium Brier | Winner accuracy | Podium overlap | Podium exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM selected | 3.174392 | 4.100733 | 0.032340 | 0.071043 | 0.500000 | 0.666667 | 0.208333 |
| Original linear-logistic | 3.121186 | 4.028295 | 0.032120 | 0.063687 | 0.583333 | 0.701389 | 0.270833 |
| Expanded linear-logistic | 3.147504 | 4.060246 | 0.032097 | 0.071650 | 0.541667 | 0.715278 | 0.312500 |
| Grid order | 3.118998 | 4.521117 | 0.043841 | 0.087683 | 0.562500 | 0.708333 | 0.270833 |
| Historical grid | 3.240515 | 4.126783 | 0.031528 | 0.064130 | 0.562500 | 0.708333 | 0.270833 |

LightGBM underperformed the original linear-logistic baseline on every reported evaluation metric:
higher position MAE/RMSE and both Brier scores, plus lower winner accuracy, podium overlap, and
podium exact-match rate. This is a frozen evaluation finding, not a basis for retuning.

### Post-run source and Git snapshots

Captured now during this preservation inspection, not verified training-time provenance:

```text
data/experiments/prerace-lgbm-v01/preservation/source-snapshot-2026-11-03.json
data/experiments/prerace-lgbm-v01/preservation/git-state-2026-11-03.json
```

The source snapshot records SHA-256 hashes for the runner, focused test, and this work log. The Git
snapshot records branch `MS3/pre-race`, `HEAD` `05cb637861d5eb430c7466016b9f7039164878ef`, and the
three currently untracked documentation/code files. These metadata files are ignored with the
experiment directory and are not commits.

### Proposed later commit contents

Only these documentation/code files are proposed for a later Git commit:

```text
docs/prerace-work-log.md
src/model-trainer/run_prerace_lgbm_experiment.py
src/model-trainer/tests/test_prerace_lgbm_experiment.py
```

The proposal explicitly excludes secrets, `src/model-trainer/.venv/`, datasets under `data/processed`,
and all model binaries/predictions/metrics under `data/experiments/`.

### Downloading from the Codespace

No ZIP backup was created. To preserve the ignored experiment outputs locally, open the repository
in the VS Code Explorer, navigate to `data/experiments/prerace-lgbm-v01/`, and use **right-click >
Download** on the files or directories you need. Download the two preservation JSON files as well
if you need the post-run capture. The directory remains local to this Codespace and is not in Git.

## 2026-11-04: Local MS3 publication packaging

The existing `scripts/publish_artifacts.py` was minimally extended with an experiment-source mode.
The standard `DATA_ROOT/models/<version>` publisher and in-race behavior remain unchanged. The new
mode packages trusted outputs without retraining and refuses an existing destination.

Commands used:

```bash
uv run python scripts/publish_artifacts.py --task prerace \
  --experiment-source data/experiments/prerace-lgbm-v01 \
  --artifact-version prerace-lgbm-ms3-v01 --no-dvc
uv run python scripts/publish_artifacts.py --task prerace \
  --experiment-source data/experiments/prerace-rf-v01 \
  --artifact-version prerace-rf-ms3-v01 --no-dvc
```

The experiment prediction files did not contain `Driver` or `Team`. Packaging validates unique
`(Season, Round, DriverId)` keys and all required `Split`, outcome, original, and expanded
prediction columns, then performs a validated one-to-one join to the verified
`data/processed/prerace_v02_clean.parquet` to add those display columns.

Mappings:

```text
model_bundle.joblib              -> model.joblib
feature_list.json                -> features.json
predictions.parquet              -> features_and_predictions.parquet
metrics.json                     -> metrics.json
selected_settings.json           -> selected_settings.json
provenance.json                  -> provenance.json
```

LightGBM additionally publishes `baseline_bundles.joblib`; Random Forest additionally publishes
`config.json`. Both releases include the verified v0.2 `historical_grid_rates.csv`,
`cleaning_report.json`, and `excluded_entries.json`, plus a freshly hashed `manifest.json`.

The LightGBM bundle uses the custom `gbm.LightGBMModel` class and requires the locked
`src/model-trainer` environment with that directory on `PYTHONPATH`. The RF bundle contains
scikit-learn regressor/classifier pipelines and requires compatible sklearn/numpy/joblib
versions. Filenames are not treated as proof of compatibility.

No DVC pointers, DVC transfers, GCS access, retraining, commits, pushes, website changes, or
deployment were performed. The next approval may use these targeted commands:

```bash
dvc add \
  data/artifacts/prerace-lgbm-ms3-v01/model.joblib \
  data/artifacts/prerace-lgbm-ms3-v01/baseline_bundles.joblib \
  data/artifacts/prerace-lgbm-ms3-v01/features_and_predictions.parquet \
  data/artifacts/prerace-rf-ms3-v01/model.joblib \
  data/artifacts/prerace-rf-ms3-v01/features_and_predictions.parquet

dvc push \
  data/artifacts/prerace-lgbm-ms3-v01/model.joblib.dvc \
  data/artifacts/prerace-lgbm-ms3-v01/baseline_bundles.joblib.dvc \
  data/artifacts/prerace-lgbm-ms3-v01/features_and_predictions.parquet.dvc \
  data/artifacts/prerace-rf-ms3-v01/model.joblib.dvc \
  data/artifacts/prerace-rf-ms3-v01/features_and_predictions.parquet.dvc
```

The configured remote remains `gs://ac215-f1whylap-data/dvc`; DVC push does not create readable
`models/<version>/` paths, which require the publisher's explicit GCS-readable output flow.

## 2026-11-04: Local DVC tracking of MS3 release artifacts

The cached repository-compatible DVC executable was used because it was not on `PATH`:

```text
/home/codespace/.cache/uv/archive-v0/iV0FpKXd2tL-6A7U/bin/dvc
DVC 3.67.1
```

This matches the root `pyproject.toml` declaration `dvc[gs]>=3.60` and root `uv.lock`, which locks
`dvc` at 3.67.1 and `dvc-gs` at 3.1.0.

Before tracking, all five intended pointers were confirmed absent. The exact targeted command was:

```bash
dvc add \
  data/artifacts/prerace-lgbm-ms3-v01/model.joblib \
  data/artifacts/prerace-lgbm-ms3-v01/baseline_bundles.joblib \
  data/artifacts/prerace-lgbm-ms3-v01/features_and_predictions.parquet \
  data/artifacts/prerace-rf-ms3-v01/model.joblib \
  data/artifacts/prerace-rf-ms3-v01/features_and_predictions.parquet
```

It created these five local pointers:

```text
data/artifacts/prerace-lgbm-ms3-v01/model.joblib.dvc
  md5 7af84cf1ffaf8265d4275b8b54c41be7
  size 695518

data/artifacts/prerace-lgbm-ms3-v01/baseline_bundles.joblib.dvc
  md5 eb2e3ecf2a9c7ed48a68531cf64e75f2
  size 6537

data/artifacts/prerace-lgbm-ms3-v01/features_and_predictions.parquet.dvc
  md5 710dbd0a1a50cef77ed22084ec7e9156
  size 321929

data/artifacts/prerace-rf-ms3-v01/model.joblib.dvc
  md5 e1d7f2b78d4afee348c12b80d8444290
  size 42250376

data/artifacts/prerace-rf-ms3-v01/features_and_predictions.parquet.dvc
  md5 c658695375d110a5c2c3c8013b608bce
  size 410320
```

Verification passed: each pointer's MD5 and byte count match its local artifact. The existing root
`.gitignore` rules already ignore `data/artifacts/**/*.joblib` and `data/artifacts/**/*.parquet`;
no ignore file was changed. All small JSON and CSV release metadata remains Git-trackable.

No `dvc push` or `dvc pull` was run. Shared `data/processed.dvc`, `data/raw.dvc`,
`data/experiments.dvc`, the existing `prerace-v0.2` manifest, and `data/artifacts/release.json`
were unchanged. No commit or Git push was made.

## 2026-11-05: Isolated teammate retrieval verification

Action: verified the current branch and status, then confirmed that the five current (uncommitted)
pointers exist. Initial status was:

```text
## MS3/pre-race...origin/MS3/pre-race
 M .env.example
 M Makefile
 M docker-compose.yml
 M docs/data-versioning.md
 M scripts/publish_artifacts.py
 M src/model-trainer/Dockerfile
 M src/model-trainer/pyproject.toml
 M src/model-trainer/uv.lock
?? data/artifacts/prerace-lgbm-ms3-v01/
?? data/artifacts/prerace-rf-ms3-v01/
?? docs/model-report.md
?? docs/prerace-rf-experiment.md
?? docs/prerace-work-log.md
?? docs/training.md
?? scripts/test_publish_artifacts.py
?? src/model-trainer/prerace_tracking.py
?? src/model-trainer/run_prerace_lgbm_experiment.py
?? src/model-trainer/run_prerace_rf_experiment.py
?? src/model-trainer/tests/test_prerace_lgbm_experiment.py
?? src/model-trainer/tests/test_prerace_rf_experiment.py
?? src/model-trainer/tests/test_train_entrypoint.py
?? src/model-trainer/train.py
```

The five pointers were all present:

```text
data/artifacts/prerace-lgbm-ms3-v01/model.joblib.dvc
data/artifacts/prerace-lgbm-ms3-v01/baseline_bundles.joblib.dvc
data/artifacts/prerace-lgbm-ms3-v01/features_and_predictions.parquet.dvc
data/artifacts/prerace-rf-ms3-v01/model.joblib.dvc
data/artifacts/prerace-rf-ms3-v01/features_and_predictions.parquet.dvc
```

The existing DVC executable and default remote were inspected without printing credentials or
full configuration:

```bash
DVC=/home/codespace/.cache/uv/archive-v0/iV0FpKXd2tL-6A7U/bin/dvc
"$DVC" --version
"$DVC" remote default
"$DVC" remote list
```

Actual result:

```text
3.67.1
gcs
gcs     gs://ac215-f1whylap-data/dvc    (default)
```

The repository's pre-existing `.dvc/config` has a malformed line (targeted config parsing reported
`fatal: bad config line 5`), so it was not changed. The temporary workspace was configured
independently.

Exact isolated retrieval command:

```bash
TMP=$(mktemp -d /tmp/prerace-dvc-verify-XXXXXX)
CACHE="$TMP/cache"
mkdir -p "$CACHE" \
  "$TMP/data/artifacts/prerace-lgbm-ms3-v01" \
  "$TMP/data/artifacts/prerace-rf-ms3-v01"
cp data/artifacts/prerace-lgbm-ms3-v01/model.joblib.dvc "$TMP/data/artifacts/prerace-lgbm-ms3-v01/"
cp data/artifacts/prerace-lgbm-ms3-v01/baseline_bundles.joblib.dvc "$TMP/data/artifacts/prerace-lgbm-ms3-v01/"
cp data/artifacts/prerace-lgbm-ms3-v01/features_and_predictions.parquet.dvc "$TMP/data/artifacts/prerace-lgbm-ms3-v01/"
cp data/artifacts/prerace-rf-ms3-v01/model.joblib.dvc "$TMP/data/artifacts/prerace-rf-ms3-v01/"
cp data/artifacts/prerace-rf-ms3-v01/features_and_predictions.parquet.dvc "$TMP/data/artifacts/prerace-rf-ms3-v01/"
(cd "$TMP" && "$DVC" init --no-scm --quiet &&
  "$DVC" config cache.dir "$CACHE" &&
  "$DVC" remote add -d gcs gs://ac215-f1whylap-data/dvc &&
  "$DVC" pull \
    data/artifacts/prerace-lgbm-ms3-v01/model.joblib.dvc \
    data/artifacts/prerace-lgbm-ms3-v01/baseline_bundles.joblib.dvc \
    data/artifacts/prerace-lgbm-ms3-v01/features_and_predictions.parquet.dvc \
    data/artifacts/prerace-rf-ms3-v01/model.joblib.dvc \
    data/artifacts/prerace-rf-ms3-v01/features_and_predictions.parquet.dvc)
```

Actual retrieval result:

```text
TEMP_WORKSPACE=/tmp/prerace-dvc-verify-meAPAm
CACHE=/tmp/prerace-dvc-verify-meAPAm/cache
CACHE_ENTRIES_BEFORE=0
5 files fetched and 5 files added
CACHE_ENTRIES_AFTER=12
```

The cache has five DVC object files (the 12 entries include DVC cache directory metadata). The
temporary workspace and cache were retained for inspection. No bucket-wide scan or other download
was performed.

Hash verification was performed with `stat`, `md5sum`, and `sha256sum`; model bundles were not
loaded or executed. Each result passed both the pointer MD5/size and its release manifest
SHA-256/size checks:

| Pointer and downloaded file | Bytes | Pointer MD5 | Manifest SHA-256 | Result |
|---|---:|---|---|---|
| `prerace-lgbm-ms3-v01/model.joblib` | 695518 | `7af84cf1ffaf8265d4275b8b54c41be7` | `d4d751f49d2543af2fdd28fc249cc741457d2dffc1fcdb2ce961d862b44a665e` | PASS |
| `prerace-lgbm-ms3-v01/baseline_bundles.joblib` | 6537 | `eb2e3ecf2a9c7ed48a68531cf64e75f2` | `4a5b8ce27a1d14acc429164d1de15a44a171b17148ce7a54f1b31a270dbabbae` | PASS |
| `prerace-lgbm-ms3-v01/features_and_predictions.parquet` | 321929 | `710dbd0a1a50cef77ed22084ec7e9156` | `d8b67b24282db57a644a6af298df12799e5e31109b4db93b4986f17bd308a931` | PASS |
| `prerace-rf-ms3-v01/model.joblib` | 42250376 | `e1d7f2b78d4afee348c12b80d8444290` | `f09691ca8d7d25e94df5eca00f9c4e1447949b2f39060b93fe899435ffdaeaef` | PASS |
| `prerace-rf-ms3-v01/features_and_predictions.parquet` | 410320 | `c658695375d110a5c2c3c8013b608bce` | `9a043bde29ebf08f57e659f328c0608e650e0e64424194b9bd350fa7ee379bc5` | PASS |

The temporary copies of all five pointers byte-match the current repository pointers. Final Git
status matched the initial status above. The original repository configuration, cache, pointers,
downloaded artifacts, shared pointers, and application defaults were not changed. No retraining,
upload, package installation, commit, push, or website/integration verification was performed.
This verifies cloud retrieval only; it does not claim complete teammate setup or website
integration.
