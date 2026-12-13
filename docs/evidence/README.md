# Evidence of a running system

## MS3

Everything in this section was produced by running the system, on 2026-11-10/11. Commands are in each log;
credentials never are (the demo password is passed as `$WHYLAP_DEMO_PASSWORD`).

## Screenshots

| | |
|---|---|
| [wandb_run.png](ms3-cloud/screenshots/wandb_run.png) | training runs tracked in Weights & Biases: the three released configurations (conditional logit, EBM, LightGBM), each refit before every one of the 24 validation races of 2024, side by side with their config and Brier scores |
| [wandb_prerace.png](ms3-prerace/screenshots/wandb_prerace.png) | a pre-race training run tracked in W&B (`train.py`, project `whylap-prerace`): metrics for every split and method, calibration table, model artifact |
| [wandb_prerace_calibration.png](ms3-prerace/screenshots/wandb_prerace_calibration.png) | the same run's calibration table in W&B (validation, original model): predicted vs observed win rate per probability bin |
| [cloud_run_prerace_checks.png](ms3-prerace/screenshots/cloud_run_prerace_checks.png) | the deployed service after the pre-race and monitoring merges: a pre-race forecast with its SHAP factors, `/api/checks` (every served model re-scored against real results, all ok), an in-race explanation |
| [vertex_jobs.png](ms3-cloud/screenshots/vertex_jobs.png) | training on Vertex AI: the one-off `whylap-train-once` job, its configuration, state `JOB_STATE_SUCCEEDED` and its Cloud Logging output (start → three models fitted → done in 102 s) |
| [cloud_run_curl.png](ms3-cloud/screenshots/cloud_run_curl.png) | the deployed Cloud Run service answering curl calls (health, catalog, pre-race forecast, a lap's probabilities, Race Agent status; 401 without credentials) |
| [ms3-shap-pipeline/screenshots/](ms3-shap-pipeline/screenshots/) | the app: ML-familiarity setting, the Why panel with SHAP bars, commentary, pre-race SHAP, Monaco explained by LightGBM |

## Logs

**Cloud** ([ms3-cloud/](ms3-cloud/))

| Log | Shows |
|---|---|
| [01_vertex_train_once.log](ms3-cloud/01_vertex_train_once.log) | submitting `deploy/train-once.json` to Vertex AI, `gcloud ai custom-jobs describe`, and the job's Cloud Logging output |
| [02_wandb_backtest.log](ms3-cloud/02_wandb_backtest.log) | the three W&B-tracked backtests: progress, summaries and run links (race-weighted win Brier 0.01855 / 0.01800 / 0.01925 vs 0.02799 for the baseline) |
| [03_cloud_run_curl.log](ms3-cloud/03_cloud_run_curl.log) | the curl calls in the screenshot, as text |
| [04_cloud_build_and_run_revisions.log](ms3-cloud/04_cloud_build_and_run_revisions.log) | Cloud Build runs of the `whylap-main-deploy` trigger and the Cloud Run revisions they created |
| [05_vertex_schedule_and_jobs.log](ms3-cloud/05_vertex_schedule_and_jobs.log) | the Cloud Scheduler job and the Vertex AI job history |
| [06_gcs_candidates.log](ms3-cloud/06_gcs_candidates.log) | what the weekly job writes: candidate bundles in GCS, `gate.json` (passed) and the bundle manifest for 2026 R20 |
| [07_tests.log](ms3-cloud/07_tests.log) | API tests (54 pass), trainer tests (334 pass, 1 failure that also fails on `main`), frontend build, with the commit |

**Pre-race, after the merges** ([ms3-prerace/](ms3-prerace/))

| Log | Shows |
|---|---|
| [01_prerace_train_wandb.log](ms3-prerace/01_prerace_train_wandb.log) | `train.py` with W&B online: the first attempt stopping at `wandb.log`, the two-line fix, and the tracked run |
| [02_tests.log](ms3-prerace/02_tests.log) | every test suite on the merged main (api 57, trainer 341/342, processor 67, collector 75, frontend build); the failures explained |
| [03_deployed_prerace_and_checks.log](ms3-prerace/03_deployed_prerace_and_checks.log) | the curl calls in the screenshot, as text |

**Pipeline, SHAP, app, agent** ([ms3-shap-pipeline/](ms3-shap-pipeline/README.md)): the full Docker Compose pipeline (collect → process → train), the explanation packs and their verification, the pre-race reproduction, all test suites, browser checks and real Race Agent answers.

## MS4

| Folder | Shows |
|---|---|
| [ms4-testing/](ms4-testing/README.md) | the automated testing deliverable: every suite with its counts, the three levels run apart by marker, per-package coverage against the 50% floor, the Playwright browser suite, the CI runs, and a green run that tested nothing |
| [ms4-k8s/](ms4-k8s/) | the Kubernetes deliverable: deploy, scale up and down, self-healing, container restart, one-command up and down |
| [ms4-integration/](ms4-integration/README.md) | the one-command local start on a fresh clone (`make up`), the app checked through the frontend, compose profiles, every image building, screenshots of the locally started app |

## MS5

| Folder | Shows |
|---|---|
| [ms5-k8s/](ms5-k8s/README.md) | the app on GKE on its fixed HTTPS address, scaling by hand from 2 to 3 pods and back with the commands and screenshots, and a merge to `main` deployed to Cloud Run and to the cluster by GitHub Actions |
| [ms5-testing/](ms5-testing/README.md) | a green run of the `tests` workflow on `main`: every job, the tests passed and the coverage per package against the 70% floor, the API integration suite |
| [ms5-prerace-nn/](ms5-prerace-nn/README.md) | a pre-race experiment from the MS5 period: a neural conditional logit, tried against the served models and not adopted |
| [ms5-ml-workflow/](ms5-ml-workflow/README.md) | the retraining loop in the cloud: the weekly schedule and its last five Vertex AI runs, a gate that passed and one that refused a model, and a full run of the code-change trigger (GitHub Actions to Vertex AI, both gate rules, the schedule moved to the new code) |
