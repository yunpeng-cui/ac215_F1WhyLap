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
| `trainer-prerace` | `prerace.parquet` | `models/<PRERACE_MODEL_VERSION>/features_and_predictions.parquet`, `model.joblib`, `metrics.json`, `historical_grid_rates.csv` | `PRERACE_MODEL_VERSION` |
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

## Commands

```bash
make data-pull      # restore the files the .dvc pointers describe (needs gcloud auth application-default login)
make publish        # copy models from DATA_ROOT into data/artifacts, dvc add
make data-push      # upload the added contents to the bucket
make data-status    # which local files differ from the bucket
```

`make publish` accepts `--task prerace|inrace` and `--no-dvc` when called directly: `uv run python scripts/publish_artifacts.py --task prerace`.
