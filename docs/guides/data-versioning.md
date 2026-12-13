# Data and model versioning

Two mechanisms, used together:

* Version names in `.env` (`DATA_VERSION`, `PRERACE_MODEL_VERSION`, `INRACE_MODEL_VERSION`) label every path the pipeline writes and every container (compose labels).
* DVC pointer files (`*.dvc`, in git) pin the exact content of the Parquet and joblib files in `data/artifacts/`. Contents live in `gs://ac215-f1whylap-data/dvc`; git only stores the hash.

## Lineage

| Step | Reads | Writes | Version |
|---|---|---|---|
| `collector` | FastF1 | `raw/<DATA_VERSION>/{results,quali,laps,weather,track_status,race_control,event}/<season>_<round>.parquet` + `_meta.json` | `DATA_VERSION` |
| `processor-prerace` | raw results, quali | `processed/<DATA_VERSION>/prerace.parquet`, `prerace_excluded.json`, `_meta_prerace.json` | `DATA_VERSION` |
| `processor-inrace` | raw laps, results, quali, weather, track_status, event | `processed/<DATA_VERSION>/inrace.parquet`, `race_quality.parquet`, `_meta_inrace.json` | `DATA_VERSION` |
| `trainer-prerace` | `prerace.parquet` | `models/<MODEL_VERSION>/features_and_predictions.parquet`, `model.joblib`, `features.json`, `metrics.json`, `historical_grid_rates.csv`, `provenance.json` | `MODEL_VERSION` (falls back to `PRERACE_MODEL_VERSION`) |
| `trainer-inrace` | `inrace.parquet`, `_meta_inrace.json` | `models/<INRACE_MODEL_VERSION>/predictions.parquet`, `model.joblib`, `metrics.json` | `INRACE_MODEL_VERSION` |
| `make publish` | `models/<version>/` in `DATA_ROOT` | `data/artifacts/<version>/` + `manifest.json` (SHA-256 per file) + `.dvc` pointers | same |
| `api` | `data/artifacts/<version>/` | JSON endpoints | folder name = version, `.dvc` hash |
| `frontend` | API | UI | deployed git SHA |

All paths are under `DATA_ROOT`: a local Docker volume (`/data`) or the bucket. The bucket keeps old copies of every object (object versioning), so mistakes are recoverable.

## Rules

* Never overwrite a shared version. New data or new model code means a new version name in `.env` and a new row in the README table.
* The collector skips a `DATA_VERSION` that already has `_meta.json`. To re-download, bump the version.
* Publish only models whose `metrics.json` checks passed (`train_prerace.py` asserts them before writing).
* Commit the `.dvc` pointer, `manifest.json`, `metrics.json`, the code change and the `.env.example` version bump together.

## What is tracked per file, and what per directory

Most `.dvc` pointers name one file: a Parquet artifact, a joblib model, one race's explanation
pack. That suits anything published deliberately, one version at a time.

`data/artifacts/replay-tracks/` is tracked as a **directory** instead, because it grows on its
own. `build_replay_track.py` writes `replay-tracks/<season>_<round>/{manifest.json,
progress.bin}` for each race someone builds, and `progress.bin` is around a megabyte. Per-file
pointers would mean a `dvc add` after every race, and the step that catches a forgotten one -
the `check-added-large-files` hook, capped at 1000 KB - does not catch it: of the three built so
far only one is over the limit, at 1082 KB. The other two are 958 and 864 KB and would have gone
into git unnoticed. A directory pointer has no per-race step to forget.

The cost is that the manifests leave git too, so they are no longer diffable there. They are
generated files under `data/artifacts/`, so that is where they belong anyway.

Note that the three files already committed before this change stay in the repository's history.
Tracking them with DVC stops the directory growing; it does not remove what is already there.

## Commands

```bash
make data-pull      # restore the files the .dvc pointers describe (needs gcloud auth application-default login)
make publish        # copy models from DATA_ROOT into data/artifacts, dvc add
make data-push      # upload the added contents to the bucket
make data-status    # which local files differ from the bucket
```

`make publish` accepts `--task prerace|inrace` and `--no-dvc` when called directly: `uv run python scripts/publish_artifacts.py --task prerace`.

Trusted pre-race experiment results can use the same publisher without retraining:

```bash
uv run python scripts/publish_artifacts.py --task prerace \
  --experiment-source data/experiments/prerace-lgbm-v01 \
  --artifact-version prerace-lgbm-ms3-v01 --no-dvc
uv run python scripts/publish_artifacts.py --task prerace \
  --experiment-source data/experiments/prerace-rf-v01 \
  --artifact-version prerace-rf-ms3-v01 --no-dvc
```

This mode validates the experiment prediction keys and required original/expanded columns, joins
`Driver` and `Team` from the verified `data/processed/prerace_v02_clean.parquet`, and writes the
standard `model.joblib`, `features.json`, `metrics.json`, and
`features_and_predictions.parquet` contract. It also preserves the model-specific bundle/config,
selected settings, provenance, historical grid rates, cleaning report, excluded entries, and a
fresh manifest. LightGBM's `baseline_bundles.joblib` is included as an additional artifact.

The LightGBM bundle contains `events` (custom `gbm.LightGBMModel`), `position` (`LGBMRegressor`),
features, settings, and split metadata; loading it requires the model-trainer environment with
`src/model-trainer` on `PYTHONPATH` and its locked LightGBM/scikit-learn dependencies. The RF
bundle contains scikit-learn `Pipeline` objects for `regressor` and `classifier`, feature names,
and resolved settings; loading requires compatible scikit-learn/numpy/joblib versions.

The experiment mode refuses an existing release. With `--no-dvc` it changes only the local release
directory. A later targeted `dvc add` should include every packaged `.joblib` and
`features_and_predictions.parquet`; it must not add `data/processed.dvc`, `data/raw.dvc`, or
`data/experiments.dvc`.
