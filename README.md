# F1 WhyLap

Who's winning, and why, every lap. AC215 project (Kyle Wang, Leo Li, Sia Sheng, Yunpeng Cui).

```
collector  ->  processor-prerace  ->  trainer-prerace  \
FastF1         1 row/driver/race      position + win/podium   publish    api (:8000)  ->  frontend (:8080)
           ->  processor-inrace   ->  trainer-inrace   /   (DVC)       FastAPI          React app
               1 row/driver/lap       win/podium per lap
```

Each step is its own Docker container (`src/<name>/`). The app serves frozen, DVC tracked model outputs in `data/artifacts/`; the pipeline writes new versions to `DATA_ROOT` (local volume or the team bucket), and `make publish` moves a version into `data/artifacts/`.

## Quickstart (app only, 5 minutes)

```bash
brew install uv git node                # Mac. Also install Docker Desktop and the Google Cloud SDK
git clone https://github.com/yunpeng-cui/ac215_F1WhyLap.git && cd ac215_F1WhyLap
uv sync && uv run pre-commit install    # root env: dvc, pre-commit, ruff hooks
gcloud auth application-default login   # access to the team bucket (ask Yunpeng for Editor access)
make data-pull                          # dvc pull: the two Parquet exports the API serves
cp .env.example .env
make app                                # api on http://localhost:8000/docs, app on http://localhost:8080
```

Without Docker: `uv sync --project src/api-service`, `cd src/api-service && uv run uvicorn main:app --reload --port 8000`, and in another terminal `cd frontend && npm ci && npm run dev` (http://127.0.0.1:5173). See [docs/demo.md](docs/demo.md) for the demo flow.

## Full pipeline

```bash
make pipeline     # collect -> process -> train, writes to DATA_ROOT from .env
make publish      # models/<version> from DATA_ROOT -> data/artifacts/<version> + dvc add
make data-push    # upload the new Parquet / joblib contents to the bucket
git add data/artifacts && git commit    # the .dvc pointers and manifests
make run          # pipeline and app together (log in logs/)
```

* `DATA_ROOT=/data` (default) keeps everything in a local Docker volume. `DATA_ROOT=gs://ac215-f1whylap-data` uses the shared bucket, which already holds `raw/v0.2` (2018 to 2025), so the collector skips the download.
* The collector only works from a laptop: F1's timing server blocks cloud IPs. A full download is 2 to 3 hours (FastF1 rate limit); it is resumable.
* Needs `../secrets/whylap-pipeline.json` (service account key, see [docs/SETUP.md](docs/SETUP.md)) when `DATA_ROOT` is the bucket.

## Versions

Every path carries a version and every version folder has a `_meta*.json`. Never overwrite a shared version: bump it in `.env` and add a row here.

| Version | What | Rows | Where |
|---|---|---|---|
| raw `v0.2` | 2018 to 2025, all rounds, 7 FastF1 tables per race | 172 races | bucket `raw/v0.2/` |
| processed `v0.2` | `prerace.parquet` (driver x race), `inrace.parquet` (driver x lap) | 3,435 / 187,139 | bucket `processed/v0.2/` |
| model `prerace-v0.2` | original (3 features) and expanded (10 features): linear position, 3-class logistic win / podium. Train 2018 to 2022, validate 2023, test 2024 to 2025 | 3,435 | `data/artifacts/prerace-v0.2/` |
| model `inrace-logreg-v0.2` | logistic win and podium per lap, 124 train / 46 test races | 187,139 | `data/artifacts/inrace-logreg-v0.2/` |

Older `v0.1` / `baseline-v0.1` runs (6 races of 2024) stay in the bucket. Their code is at git tag `ms2-evidence`, together with the MS2 reproduction scripts and evidence logs.

## Commands

| Command | Does |
|---|---|
| `make app` | api + frontend from `data/artifacts` |
| `make pipeline` | collector, both processors, both trainers |
| `make explain` | rebuild the replay explanation packs with SHAP factors, each verified against the published probabilities |
| `make publish` | copy a trained version into `data/artifacts`, write `manifest.json`, `dvc add` |
| `make run` | pipeline then app, log saved in `logs/` |
| `make test` | pytest in data-processor, model-trainer, api-service |
| `make verify` | validate the compose configuration |
| `make logs-errors` / `make monitoring-setup` | last ERROR lines from Cloud Logging / create the error alert once |
| `make data-pull` / `data-push` / `data-status` | `dvc pull` / `dvc push` / compare with the bucket |
| `make down` / `make clean` | stop containers / stop and delete the local data volume |

## Working on it

* One branch per change: `git checkout -b <name>/<topic>` from `main`, PR, one review, merge. `main` deploys to Cloud Run automatically ([docs/deployment.md](docs/deployment.md)).
* Each container is a uv project: `cd src/model-trainer && uv add lightgbm`, commit `pyproject.toml` and `uv.lock` together. Never `pip install`.
* Pre-commit runs ruff (lint + format, line length 120) and file hygiene on every commit. By hand: `uv run pre-commit run --all-files`.
* Tests: `make test`. The api tests need the artifacts (`make data-pull`).
* Never commit `.env`, `secrets/`, `.venv/`, `logs/`, Parquet or joblib files (the last two go through DVC).

| Folder | Owner | Writes |
|---|---|---|
| `src/data-collector` | data lead | `raw/<DATA_VERSION>/` |
| `src/data-processor` | data lead | `processed/<DATA_VERSION>/prerace.parquet`, `inrace.parquet` |
| `src/model-trainer` | modeling lead | `models/<PRERACE_MODEL_VERSION>/`, `models/<INRACE_MODEL_VERSION>/` |
| `src/api-service` | infra (Yunpeng) | REST on :8000, serves `data/artifacts/` |
| `frontend/` | frontend lead | UI on :8080 |

## Explainability (SHAP)

Every probability on screen can be explained. In-race, the change since the last lap is split exactly between the driver and the rest of the field, and the driver's part over every input by its SHAP value (TreeSHAP for LightGBM, exact from the coefficients / shape functions for the conditional logit and EBM), grouped into seven factors a viewer recognises. Pre-race, `train_prerace.py` writes exact SHAP values of each win probability (`shap.parquet`). The Why panel, the live commentary and the Race Agent all read these, in plain words; Settings → Machine learning chooses between plain labels (Simple / Complex / More complex, default) and the model names. Details: [docs/INTERPRETABILITY_DESIGN.md](docs/INTERPRETABILITY_DESIGN.md) section 8; the MS3 run that produced them: [evidence/ms3-shap-pipeline](evidence/ms3-shap-pipeline/README.md).

## Monitoring

Every step and the API log one JSON line per event (requests, errors with traceback, artifact loads, predictions served, pipeline step summaries with row counts and metrics). Locally they are in `logs/<target>_<time>.log`; on Cloud Run they are in Cloud Logging. `GET /api/metrics` has the live counters. What is watched and the queries to read it: [docs/monitoring.md](docs/monitoring.md).

## Cloud costs

50 USD of credits for the whole team. The bucket costs almost nothing; VMs and Cloud Run instances spend money. Don't create a VM without telling the team; `gcloud compute instances list` should be empty when nobody is working.

## More

* [docs/SETUP.md](docs/SETUP.md): tools, GCP project, bucket, service account key, running on a VM, common problems
* [docs/data-versioning.md](docs/data-versioning.md): DVC and version rules, container lineage
* [docs/deployment.md](docs/deployment.md): Cloud Run, Cloud Build trigger, Race Agent key
* [docs/monitoring.md](docs/monitoring.md): what is logged, how to read logs and metrics, alerts
* [docs/demo.md](docs/demo.md): demo flow through the app
* [docs/frontend-data-contract.md](docs/frontend-data-contract.md): API endpoints and DTOs the frontend relies on
* [frontend/README.md](frontend/README.md): frontend only
