# Evidence of a running system (MS3)

Everything here was produced by running the system, on 2026-11-10/11. Commands are in each log;
credentials never are (the demo password is passed as `$WHYLAP_DEMO_PASSWORD`).

## Screenshots

| | |
|---|---|
| [screenshots/wandb_run.png](screenshots/wandb_run.png) | a training run tracked in Weights & Biases: the released LightGBM configuration, refit before each of the 24 validation races of 2024, one logged row per race |
| [screenshots/vertex_jobs.png](screenshots/vertex_jobs.png) | training on Vertex AI: the one-off `whylap-train-once` job, its configuration, state `JOB_STATE_SUCCEEDED` and its Cloud Logging output (start → three models fitted → done in 102 s) |
| [screenshots/cloud_run_curl.png](screenshots/cloud_run_curl.png) | the deployed Cloud Run service answering curl calls (health, catalog, pre-race forecast, a lap's probabilities, Race Agent status; 401 without credentials) |
| [ms3-shap-pipeline/screenshots/](ms3-shap-pipeline/screenshots/) | the app: ML-familiarity setting, the Why panel with SHAP bars, commentary, pre-race SHAP, Monaco explained by LightGBM |

## Logs

**Cloud** ([ms3-cloud/](ms3-cloud/))

| Log | Shows |
|---|---|
| [01_vertex_train_once.log](ms3-cloud/01_vertex_train_once.log) | submitting `deploy/train-once.json` to Vertex AI, `gcloud ai custom-jobs describe`, and the job's Cloud Logging output |
| [02_wandb_backtest.log](ms3-cloud/02_wandb_backtest.log) | the W&B-tracked backtest: per-race progress and the summary (win Brier 0.0200 vs 0.0280 baseline) |
| [03_cloud_run_curl.log](ms3-cloud/03_cloud_run_curl.log) | the curl calls in the screenshot, as text |
| [04_cloud_build_and_run_revisions.log](ms3-cloud/04_cloud_build_and_run_revisions.log) | Cloud Build runs of the `whylap-main-deploy` trigger and the Cloud Run revisions they created |
| [05_vertex_schedule_and_jobs.log](ms3-cloud/05_vertex_schedule_and_jobs.log) | the Cloud Scheduler job and the Vertex AI job history |
| [06_gcs_candidates.log](ms3-cloud/06_gcs_candidates.log) | what the weekly job writes: candidate bundles in GCS, `gate.json` (passed) and the bundle manifest for 2026 R20 |
| [07_tests.log](ms3-cloud/07_tests.log) | API tests (54 pass), trainer tests (334 pass, 1 failure that also fails on `main`), frontend build, with the commit |

**Pipeline, SHAP, app, agent** ([ms3-shap-pipeline/](ms3-shap-pipeline/README.md)): the full Docker Compose pipeline (collect → process → train), the explanation packs and their verification, the pre-race reproduction, all test suites, browser checks and real Race Agent answers.
