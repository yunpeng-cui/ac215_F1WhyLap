# F1 WhyLap

Who's winning, and why, every lap. AC215 project (Kyle Wang, Leo Li, Sia Sheng, Yunpeng Cui).

WhyLap shows win and podium probabilities for every Formula 1 driver before a race and after every lap of it, explains each number in plain words (SHAP), and answers questions about it through a Race Agent. It replays historical races lap by lap without spoilers and follows a live session when one is running.

```
                    LOCAL / DOCKER COMPOSE                               GOOGLE CLOUD (us-east1)
collector  ->  processor-prerace  ->  trainer-prerace  \                 Cloud Scheduler (Mon 09:00 UTC)
FastF1         1 row/driver/race      position + win/podium   publish         -> Vertex AI custom job (retrain image)
           ->  processor-inrace   ->  trainer-inrace   /   (DVC + GCS)        -> candidate bundle in GCS
               1 row/driver/lap       win/podium per lap        |        GitHub main -> Actions: tests, then deploy
                                                                v                   -> Cloud Build: image
                                                 api (FastAPI) + frontend (React)   -> Cloud Run and/or GKE
```

Each step is its own Docker container (`src/<name>/`). The app serves frozen, DVC-tracked model outputs in `data/artifacts/`; the pipeline writes new versions to `DATA_ROOT` (a local volume or the team bucket `gs://ac215-f1whylap-data`), and `make publish` moves a version into `data/artifacts/`.

**Deployed:** https://whylap-demo-533259670870.us-east1.run.app (Cloud Run `whylap-demo`, HTTP basic auth, user `whylap`; ask the team for the password). Evidence of it running: [docs/evidence](docs/evidence/README.md).

**On Kubernetes:** https://whylap.endpoints.ac215-f1whylap.cloud.goog (GKE, same image and login). It answers only while a cluster is up: the cluster costs money, so a person starts it (`make k8s-up`) and deletes it (`make k8s-down`). Either platform can be switched off; a merge to `main` is deployed to every one that is on ([docs/deployment.md](docs/deployment.md)).

| Section | What it covers |
|---|---|
| [Run it locally: one command](#run-it-locally-one-command) | `make up` on a fresh clone: prerequisites, what it does, stopping, problems |
| [Milestone 4](#milestone-4) | the deliverables and where each one is |
| [Application design](docs/APPLICATION_DESIGN.md) | screens, wireframe, user flows, architecture, data flow, sequence diagrams, API contract, code organization |
| [How to run the ML pipeline](#how-to-run-the-ml-pipeline) | collect → process → train → explain → publish, locally and on Vertex AI |
| [How to reproduce training runs](#how-to-reproduce-training-runs) | W&B experiment tracking and the Vertex AI job configuration |
| [How to deploy the service](#how-to-deploy-the-service) | GitHub Actions → Cloud Build → Cloud Run and GKE: configuration and commands |
| [Kubernetes and continuous deployment](#kubernetes-and-continuous-deployment-ms5) | the cluster, the fixed HTTPS address, deploy on merge, switching platforms |
| [How to access the API](#how-to-access-the-api) | endpoints and example calls |
| [Evidence of a running system](#evidence-of-a-running-system) | screenshots and logs |

## Run it locally: one command

**Prerequisites** (once per machine):

| Need | Why | Check |
|---|---|---|
| [Docker Desktop](https://docs.docker.com/get-docker/) (Compose v2.20 or newer) | every part runs in a container; nothing else is installed on the laptop | `docker compose version` |
| A Google account with read access to `gs://ac215-f1whylap-data` and the [Google Cloud SDK](https://cloud.google.com/sdk/docs/install) | the app serves ~480 MB of versioned model outputs that live in the bucket, not in git (ask the team for access) | `gcloud auth application-default login` once |

Then:

```bash
git clone https://github.com/yunpeng-cui/ac215_F1WhyLap.git && cd ac215_F1WhyLap
make up                    # same as: docker compose up --build --wait
```

Open **http://localhost:8080** (the app) and **http://localhost:8000/docs** (the API). No `.env`, `uv`, `npm` or `dvc` install is needed, and nothing has to be edited first.

What `make up` does ([`scripts/up.sh`](scripts/up.sh)), in order, each step starting only after the one before it succeeded:

| Step | Container | Does |
|---|---|---|
| 1 | `artifacts` | compares every `.dvc` pointer under `data/artifacts` (and `data/processed.dvc`) with the files on disk; if anything is missing or out of date, `dvc pull`s it with your Google login ([`scripts/ensure_artifacts.sh`](scripts/ensure_artifacts.sh)); exits 0. Up to date: no download, no credential needed |
| 2 | `api` | FastAPI on :8000 over the restored files; checks every file against its manifest and re-scores every model at start-up; healthy once `/api/health` answers |
| 3 | `frontend` | nginx on :8080 with the built React app; forwards `/api` to the api container, so the browser talks to one origin |
| 4 | (script) | calls `/api/health` and `/api/races` through :8080, the same path the browser takes, and prints the addresses |

Measured on a fresh clone ([log](docs/evidence/ms4-integration/01_fresh_clone_make_up.log)): 78 s including the 480 MB download; building the three images with no cache takes about 60 s more on a new machine ([log](docs/evidence/ms4-integration/02_no_cache_build.log)). Later runs start in about 20 s ([log](docs/evidence/ms4-integration/04_profiles_down_and_rerun.log)).

| | |
|---|---|
| Stop | `make down` (the restored files stay) |
| Logs | `docker compose logs -f api frontend`, and `logs/up_<time>.log` |
| In the foreground instead | `make app` (Ctrl-C stops it) |
| Race Agent | needs a DeepSeek key: put `DEEPSEEK_API_KEY=...` in a `.env` file (`cp .env.example .env`) and run `make up` again. Without it the app runs and the agent page says it is not configured |
| Live page | shows the next sessions from the OpenF1 calendar; race data appears only while the live runner is writing a session (cloud), see [docs/LIVE_AUTOMATION.md](docs/LIVE_AUTOMATION.md) |

If something goes wrong:

| Message | Fix |
|---|---|
| `No Google Cloud credential found` | `gcloud auth application-default login`, then `make up` again (or put a service account key at `../secrets/whylap-pipeline.json`) |
| `dvc pull failed` with 403 | the account has no read access to the bucket; ask the team. A partial download is kept and resumed |
| `Docker is installed but not running` | start Docker Desktop (on a Mac `make up` starts it itself) |
| port 8000 or 8080 already in use | stop whatever holds it (`lsof -i :8080`), or `make down` in another checkout |
| `data_check ... FAILED` in the api log | the files on disk are older than the pointers in git (e.g. after `git pull`); `make up` restores them, or `make data-pull` |

**Developing without Docker:** `uv sync && uv run pre-commit install` (root tools: dvc, pre-commit), `make data-pull`, then `cd src/api-service && uv run uvicorn main:app --reload --port 8000` and in another terminal `cd frontend && npm ci && npm run dev` (http://127.0.0.1:5173). See [docs/demo.md](docs/demo.md) for the demo flow.

## Milestone 4

| Deliverable | What was built | Read | Evidence |
|---|---|---|---|
| Application design | screens and wireframe, five primary user flows, solution and technical architecture, data flow, sequence diagrams, API contract, code organization (frontend / backend / data science), design decisions | [docs/APPLICATION_DESIGN.md](docs/APPLICATION_DESIGN.md) | [screenshots of the local app](docs/evidence/ms4-integration/screenshots/) |
| Frontend and API | the React app (Overview, Pre-Race, Replay, Live, Race Agent, Evaluation, Settings) over 25 read-only routes and the agent's question route | [frontend/README.md](frontend/README.md), [How to access the API](#how-to-access-the-api), [docs/frontend-data-contract.md](docs/frontend-data-contract.md) | [ms4-integration](docs/evidence/ms4-integration/README.md) |
| Continuous integration | GitHub Actions on every push and PR: ruff + ESLint, every Docker image builds, every test suite with a 50% coverage floor, Playwright in Chromium; Cloud Build deploys `main` | [.github/workflows/tests.yml](.github/workflows/tests.yml), [docs/CI_CHANGELOG.md](docs/CI_CHANGELOG.md) | [ms4-testing/06_ci_runs.log](docs/evidence/ms4-testing/06_ci_runs.log) |
| Automated testing | unit, integration and system tests by pytest marker, frontend unit tests (Vitest), end-to-end in a browser (Playwright), coverage per package | [docs/TESTING.md](docs/TESTING.md) | [ms4-testing](docs/evidence/ms4-testing/README.md) |
| Kubernetes | the release image on GKE: cluster, Secret, Deployment (2+ pods), Service, PodDisruptionBudget, one Pulumi program; `make k8s-up` / `make k8s-down` | [docs/kubernetes.md](docs/kubernetes.md) | [ms4-k8s](docs/evidence/ms4-k8s/) |
| Race-day automation | a weekly planner sets timers that start the live runner and the cluster; the runner stops itself after the flag and takes the cluster down | [docs/LIVE_AUTOMATION.md](docs/LIVE_AUTOMATION.md), [deploy/LIVE_AUTOMATION_SETUP.md](deploy/LIVE_AUTOMATION_SETUP.md) | [ms4-live-automation](docs/evidence/ms4-live-automation/LIVE_DEPLOY_LOG.md) |
| Integration, one-command start | `make up` on a fresh clone; the pipeline steps moved to a compose profile so `docker compose up` starts the app only; the local API gets the same files as the cloud image (live calendar, driver profiles) | [Run it locally](#run-it-locally-one-command), [docker-compose.yml](docker-compose.yml) | [ms4-integration](docs/evidence/ms4-integration/README.md) |

### Known issues and limitations

* **Data access.** The app's data is in a private bucket; running it needs a Google account with read access (graders: ask the team). The deployed site needs no setup: https://whylap-demo-533259670870.us-east1.run.app (basic auth).
* **Driver profiles on the deployed site.** The Cloud Run and GKE image does not include the processed table, so `/api/drivers/{id}/profile` and the agent's profile tool answer 503 there; they work locally (`make up` restores the table).
* **Live race data** exists only during a race weekend and only in the cloud; locally the Live page shows the calendar.
* **The Kubernetes site** answers only while a cluster is up, and the very first start waits up to an hour for its HTTPS certificate ([docs/kubernetes.md](docs/kubernetes.md#limits)).
* **Retraining** leaves a candidate for a person to promote; no candidate has been promoted automatically, by design ([docs/AUTO_RETRAIN.md](docs/AUTO_RETRAIN.md)).

## Kubernetes and continuous deployment (MS5)

| What | How it works | Read |
|---|---|---|
| The app on a cluster | GKE, 2 nodes, 2 or more pods, one Pulumi program; `make k8s-up` / `make k8s-down` | [docs/kubernetes.md](docs/kubernetes.md) |
| A fixed HTTPS address | Gateway with a Google managed certificate on a free `cloud.goog` name; the address used to be plain HTTP and new with every cluster | [docs/kubernetes.md](docs/kubernetes.md#the-address-fixed-and-https) |
| Scaling by hand | `make k8s-scale REPLICAS=3`, commands and recordings | [docs/kubernetes.md](docs/kubernetes.md#scaling-by-hand), [evidence/ms5-k8s](docs/evidence/ms5-k8s/README.md) |
| Deploy on merge | GitHub Actions `deploy` runs after `tests` pass on `main`: builds the release once, deploys it to Cloud Run and to the cluster, checks the rollout | [.github/workflows/deploy.yml](.github/workflows/deploy.yml), [docs/deployment.md](docs/deployment.md#continuous-deployment-from-github) |
| Platforms are switches | Cloud Run on/off (`make cloudrun-on` / `cloudrun-off`), GKE up/down; a merge goes to whichever is on, `make deploy-status` shows which | [docs/deployment.md](docs/deployment.md#continuous-deployment-from-github) |
| Live races on both | one automatic live run writes to the bucket; every platform that is on shows it. The automation no longer starts or deletes the cluster | [docs/LIVE_AUTOMATION.md](docs/LIVE_AUTOMATION.md) |
| One-time cloud setup | sign-in from GitHub without a key, permissions, the name and its certificate | [deploy/K8S_CD_SETUP.md](deploy/K8S_CD_SETUP.md) |

Not recorded yet: the MS5 runs themselves (scaling on two nodes, a deploy of a real merge to the cluster). What to record and where it goes: [docs/evidence/ms5-k8s](docs/evidence/ms5-k8s/README.md).

## How to run the ML pipeline

### Locally, with Docker Compose

```bash
make pipeline     # collector -> both processors -> both trainers (writes to DATA_ROOT from .env)
make explain      # SHAP explanation packs for the replays, each verified against the published probabilities
make publish      # models/<version> from DATA_ROOT -> data/artifacts/<version>, manifest.json, dvc add
make data-push    # upload the new Parquet / joblib / JSON contents to the bucket
git add data/artifacts && git commit    # the .dvc pointers and manifests are the review
make run          # pipeline and app together (log in logs/)
```

| Step | Container / script | Reads | Writes |
|---|---|---|---|
| collect | `src/data-collector` | FastF1 / F1 timing | `raw/<DATA_VERSION>/` (7 tables per race) |
| process | `src/data-processor` | raw | `processed/<v>/prerace.parquet` (driver × race), `inrace.parquet` (driver × lap) |
| train pre-race | `src/model-trainer/train_prerace.py` | prerace.parquet | `models/prerace-<v>/` predictions, metrics, **`shap.parquet`** |
| train in-race | `src/model-trainer/train_inrace.py` | inrace.parquet | `models/inrace-<v>/` |
| explain | `scripts/regenerate_explanations.sh` (`make explain`) | processed + published artifacts | `data/artifacts/explanations/<season>-<round>-<model>.json` |
| publish | `scripts/publish_artifacts.py` (`make publish`) | DATA_ROOT | `data/artifacts/` + DVC |

* `DATA_ROOT=/data` (default) keeps everything in a local Docker volume. `DATA_ROOT=gs://ac215-f1whylap-data` uses the shared bucket, which already holds `raw/v0.2` (2018 to 2025), so the collector skips the download.
* The collector only works from a laptop: F1's timing server blocks cloud IPs. A full download is 2 to 3 hours (FastF1 rate limit); it is resumable.
* Needs `../secrets/whylap-pipeline.json` (service account key, see [docs/SETUP.md](docs/SETUP.md)) when `DATA_ROOT` is the bucket.
* `make explain` refits each model on the races before each replayed race and refuses to write a pack unless it reproduces every published probability to 1e-6; `ROUNDS="08 15" MODELS=lightgbm bash scripts/regenerate_explanations.sh` runs a subset.

### In the cloud: the weekly loop on Vertex AI

After every race weekend Cloud Scheduler starts a Vertex AI custom job that collects the newest race, checks it has settled (`scripts/race_ready.py`), refits the three in-race models on every race up to it (`scripts/retrain_job.py`), and writes a candidate bundle with its quality gate to `gs://ac215-f1whylap-data/candidates/<season>-<round>/`. Promotion to the served bundle is a reviewed commit, never automatic. A push to `main` that changes the training code starts the same job through [.github/workflows/retrain.yml](.github/workflows/retrain.yml), and the weekly schedule switches to the new code only if that run passes the gate. **The whole workflow, with every metric and threshold a model must meet before it can be deployed: [docs/ml-workflow.md](docs/ml-workflow.md).** Configuration and commands: [deploy/README.md](deploy/README.md), design: [docs/AUTO_RETRAIN.md](docs/AUTO_RETRAIN.md).

```
Cloud Scheduler  whylap-retrain-weekly   0 9 * * MON (UTC) -> POST to the Vertex AI REST API
  body           deploy/weekly-retrain.json  n1-standard-4, image whylap/retrain:loop
  entry          scripts/weekly_job.py       collect -> race_ready -> retrain -> candidate + gate.json
```

```bash
gcloud scheduler jobs run whylap-retrain-weekly --location=us-east1          # run it now
gcloud ai custom-jobs list --region=us-east1 --limit=5                       # see the runs
```

## How to reproduce training runs

### Experiment tracking (Weights & Biases)

Model selection is recorded in [docs/MS3_LIVE_EXPERIMENT_RECORD.md](docs/MS3_LIVE_EXPERIMENT_RECORD.md) (protocol, sweeps, final comparison) and the full notebook [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). The team's W&B projects:

* classical sweeps: [`whylap-inrace`](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-inrace)
* three-model comparison over all 24 folds: [`whylap-sequence`, suite `hcjgy42x`](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-sequence/runs/hcjgy42x)
* run map: `research/f1-sequence-model/results/full-2024-24folds/wandb_runs.json`

| Model (deployed, F0+F1) | Selected configuration | Race-weighted win Brier, 2024 (24 folds): team record | Re-run 2026-11-10, W&B |
|---|---|---:|---:|
| Conditional logit | `l2=1e-5` | 0.01853 | 0.01855 ([`backtest-ms3-condlogit`](https://forge.coreweave.com/wandb/kyleewang-harvard-univesity/whylap-inrace/runs/bnp1n1c0)) |
| EBM | 10 interactions, learning rate 0.10, 200 rounds, 64 bins, 1 outer bag, early-stopping patience 20 | 0.01819 | 0.01800 ([`backtest-ms3-ebm`](https://forge.coreweave.com/wandb/kyleewang-harvard-univesity/whylap-inrace/runs/uyejcswy)) |
| LightGBM | 100 trees, 31 leaves, `min_child_samples=1120`, `reg_lambda=1` | research-best on F0+F1+F2: 0.01818 | 0.01925 ([`backtest-ms3-lightgbm`](https://forge.coreweave.com/wandb/kyleewang-harvard-univesity/whylap-inrace/runs/5n9pm4ed)) |
| Current-leader baseline | | | 0.02799 |

No paired bootstrap interval between the leading candidates excludes zero, so the app keeps all three side by side. The re-run reproduces the record to within EBM's run-to-run variation; the three runs side by side are in W&B project [`whylap-inrace`](https://forge.coreweave.com/wandb/kyleewang-harvard-univesity/whylap-inrace) (about 1 min for the conditional logit and LightGBM, 10 min for the EBM on a laptop).

Every in-race training run is an expanding-window backtest: before each validation race the model is refit on strictly earlier races and scored on that race, so 24 races of 2024 give 24 fits. `backtest.py --wandb` logs the configuration (model, feature sets, hyperparameters, seed, weighting) as the run config and the results (Brier, race-weighted Brier, late-race Brier, top pick, by season, for the model and the current-leader baseline) as the run summary, so runs can be compared side by side in the project table. A local `run.json` holds the same numbers, so W&B is the comparison view rather than the only record. Project: `whylap-inrace` (`WANDB_PROJECT` overrides it).

```bash
cd src/model-trainer
uv run wandb login                                   # once; or WANDB_MODE=offline and `wandb sync` later
# the released LightGBM configuration, refit before each of the 24 validation races
uv run python backtest.py --data ../../data/processed/v0.4 --period validation \
  --model lightgbm --features F1 \
  --params '{"n_estimators":100,"num_leaves":31,"min_child_samples":1120,"reg_lambda":1.0}' \
  --wandb --out ../../.cache/backtest-lightgbm
uv run python backtest.py ... --model condlogit      # or ebm / logreg: same flags
uv run python sweep.py --data ../../data/processed/v0.4 --model condlogit --out ../../.cache/sweeps   # grid sweep, one W&B run per point
uv run python tracking.py --backfill ../../.cache/sweeps                                            # upload runs recorded without W&B
```

The released configurations (feature sets, hyperparameters, seed, training cut, data version, sha256 of every file) are in `data/artifacts/release.json`; `data/artifacts/<model>/manifest.json` has the same per model. Expected result of the command above: win Brier **0.0200** per row (0.0193 race-weighted) against 0.0280 for the current-leader baseline. Re-run on 2026-11-10 and tracked as W&B run [`backtest-ms3-lightgbm`](https://forge.coreweave.com/wandb/kyleewang-harvard-univesity/whylap-inrace/runs/5n9pm4ed) ([log](docs/evidence/ms3-cloud/02_wandb_backtest.log)).

#### Pre-race

`make pipeline` runs `train.py` (the pre-race entry point): it trains both served variants (original and expanded linear-logistic) on 2018-2022, validates on 2023, tests on 2024-2025, and checks that the SHAP values add back up to every probability. The re-run reproduces the published `prerace-v0.2` predictions to 1e-11 ([log](docs/evidence/ms3-shap-pipeline/03_prerace_reproduction_and_shap.log)). With W&B (config, every metric per split and method, the calibration table, and the bundle as a model artifact):

```bash
cd src/model-trainer
DATA_ROOT=/path/to/data DATA_VERSION=v0.2 MODEL_VERSION=prerace-v0.3 \
PRERACE_WANDB_MODE=online WANDB_PROJECT=whylap-prerace WANDB_API_KEY=... \
uv run python train.py        # refuses to overwrite an existing MODEL_VERSION; about 10 s
```

Tracked run: [`prerace-train-ms3`](https://forge.coreweave.com/wandb/kyleewang-harvard-univesity/whylap-prerace/runs/qvmmbnd9) (test win Brier 0.0321 against 0.0438 for grid order, as in the model report; [log](docs/evidence/ms3-prerace/01_prerace_train_wandb.log)). Random Forest and LightGBM were compared as alternatives (`run_prerace_rf_experiment.py`, `run_prerace_lgbm_experiment.py`, artifacts `data/artifacts/prerace-{rf,lgbm}-ms3-v01/`); neither beat the linear models on win Brier, so the served pre-race models are unchanged. Details: [docs/training.md](docs/training.md), [docs/model-report.md](docs/model-report.md), [docs/prerace-rf-experiment.md](docs/prerace-rf-experiment.md).

### Vertex AI job configuration

Training runs in the cloud as a Vertex AI **custom job** on the image built from `Dockerfile.retrain` (trainer, collector and processor code, plus the `.dvc` pointers; data is `dvc pull`ed at start).

| File | What it configures |
|---|---|
| `Dockerfile.retrain` | the training image; default entry `scripts/retrain_job.py` |
| `cloudbuild.retrain.yaml` | builds and pushes it to `us-east1-docker.pkg.dev/ac215-f1whylap/whylap/retrain:<tag>` |
| `deploy/train-once.json` | one training run: fit the three in-race models on every race before 2024 R20 and score them (`n1-standard-4`, nothing published) |
| `deploy/weekly-retrain.json` | the scheduled job: `scripts/weekly_job.py --season 2026 --out-prefix gs://ac215-f1whylap-data/candidates` |

```bash
# 1. build the training image
gcloud builds submit --config cloudbuild.retrain.yaml \
  --ignore-file .gcloudignore.retrain --substitutions=_TAG=loop

# 2. submit one training job (the same REST call Cloud Scheduler makes)
curl -X POST -H "Authorization: Bearer $(gcloud auth print-access-token)" -H "Content-Type: application/json" \
  https://us-east1-aiplatform.googleapis.com/v1/projects/ac215-f1whylap/locations/us-east1/customJobs \
  -d @deploy/train-once.json

# 3. follow it
gcloud ai custom-jobs list --region=us-east1 --limit=5
gcloud ai custom-jobs stream-logs <JOB_ID> --region=us-east1
```

A run costs one `n1-standard-4` for a few minutes, under a cent. The `train-once` run on 2026-11-11 fitted the three models on 156,226 rows (142 races) in 102 s, after about 7 minutes of Vertex provisioning ([log and Cloud Logging output](docs/evidence/ms3-cloud/01_vertex_train_once.log)).

## How to deploy the service

The API and the built frontend ship as one container (`Dockerfile`). It runs on **Cloud Run** (service `whylap-demo` in `us-east1`) and on **GKE** (cluster `whylap-k8s`, while one is up). Every merge to `main` is deployed to each platform that is on, by the GitHub Actions workflow [`deploy`](.github/workflows/deploy.yml), which starts once the `tests` workflow has passed for that commit:

| Step of the workflow | Does |
|---|---|
| sign in | Workload Identity Federation: no key is stored in GitHub |
| image | starts the Cloud Build trigger `whylap-main-deploy` (`cloudbuild.yaml`, steps below) and waits for it |
| Cloud Run | the last step of that build, if the Cloud Run site is on; then checks the revision serves the new image |
| GKE | starts the Cloud Build trigger `whylap-k8s` (`cloudbuild.k8s.yaml`: `make k8s-deploy`, a `pulumi up`), if a cluster is running; then `kubectl rollout status` and the pods |
| summary | one row per platform: deployed, or skipped because it is off |

`cloudbuild.yaml`:

| Step | Does |
|---|---|
| `restore-versioned-artifacts` | `dvc pull`: the model outputs and explanation packs named by the committed pointers |
| `test-api` | the API test suite; a failing test stops the deploy |
| `build-demo-image`, `push-demo-image` | `us-east1-docker.pkg.dev/$PROJECT_ID/whylap/demo:$SHORT_SHA`, also tagged `demo:release` (what `make k8s-up` and `make cloudrun-on` start from) |
| `deploy-demo` | `gcloud run deploy whylap-demo` with the settings below; skipped while Cloud Run is off |

Switching platforms (`make cloudrun-off`, `make k8s-up`, ...) and what each state costs: [docs/deployment.md](docs/deployment.md#continuous-deployment-from-github). The cluster: [docs/kubernetes.md](docs/kubernetes.md).

| Cloud Run setting | Value |
|---|---|
| region / port | `us-east1` / 8080 |
| CPU / memory | 1 vCPU / 1 GiB |
| concurrency | 20 requests per instance |
| scaling | min 0 (scales to zero, no idle cost), max 3 |
| environment | `WHYLAP_EXPLANATION_ROOT`, `WHYLAP_DEMO_USER`, `WHYLAP_DEMO_PASSWORD_SHA256` (basic auth), `DEEPSEEK_API_KEY` (Race Agent), `OPENF1_*` and `WHYLAP_LIVE_ROOT` (live session); set once on the service and kept by later deploys, never in the repository |

Manual deploy (same result as the trigger):

```bash
make data-pull
gcloud builds submit --tag us-east1-docker.pkg.dev/ac215-f1whylap/whylap/demo:manual
gcloud run deploy whylap-demo --image=us-east1-docker.pkg.dev/ac215-f1whylap/whylap/demo:manual \
  --region=us-east1 --port=8080 --cpu=1 --memory=1Gi --concurrency=20 --min-instances=0 --max-instances=3
gcloud run services update whylap-demo --region=us-east1 --update-env-vars=DEEPSEEK_API_KEY=...   # once
```

One-time project setup (APIs, Artifact Registry, the trigger, Secret Manager option): [docs/deployment.md](docs/deployment.md). One-time setup of the deploy workflow and the GKE address: [deploy/K8S_CD_SETUP.md](deploy/K8S_CD_SETUP.md).

## How to access the API

Base URL: `https://whylap-demo-533259670870.us-east1.run.app` (deployed, basic auth) or `http://localhost:8000` (local, no auth). Interactive docs: `/docs`. Probabilities are fractions (0.309 = 30.9%); race ids are `<season>_<round>` with a two-digit round.

| Endpoint | Returns |
|---|---|
| `GET /api/health` | status and which artifacts loaded |
| `GET /api/races?season=2024` | race catalog with capabilities (pre-race, replay, track, which models are explained) |
| `GET /api/models?task=inRace` | model registry (`preRace` / `inRace`) |
| `GET /api/races/{raceId}/prerace?model_id=original` | pre-race forecast per driver, with its SHAP factors |
| `GET /api/races/{raceId}/laps` | lap numbers available for the replay |
| `GET /api/races/{raceId}/laps/{lap}?model_id=...` | timing and win/podium probabilities at one lap (no future data) |
| `GET /api/races/{raceId}/explanation?lap=N&driver_id=...&model_id=...` | why one driver's win chance is what it is: plain sentences, SHAP factor bars, technical lines |
| `GET /api/races/{raceId}/drivers/{driverId}/probs?through_lap=N` | one driver's probability history up to lap N |
| `GET /api/races/{raceId}/results?context=historical-analysis` | the actual result (only on request) |
| `GET /api/evaluation?task=inRace&model_id=...&split=validation` | held-out metrics |
| `GET /api/live/status`, `/api/live/snapshot` | the live session being followed, if any |
| `GET /api/agent/status`, `POST /api/agent/query` | the Race Agent |
| `GET /api/metrics` | request and error counters, latency percentiles, check summary |
| `GET /api/checks` | data and model check results (`?refresh=1` reruns them) |

```bash
export WHYLAP=https://whylap-demo-533259670870.us-east1.run.app   # or http://localhost:8000
export AUTH="whylap:$WHYLAP_DEMO_PASSWORD"                         # omit -u for local

curl -s -u $AUTH $WHYLAP/api/health
# {"status":"ok","artifacts":{"preRace":true,"inRace":true}}

curl -s -u $AUTH "$WHYLAP/api/races/2024_20/prerace?model_id=original" \
  | jq -c '.drivers[0:3][] | {code, grid, winProbability}'
# {"code":"VER","grid":2.0,"winProbability":0.3086...}

curl -s -u $AUTH "$WHYLAP/api/races/2024_20/laps/9?model_id=inrace-lightgbm-f0f1-v0.4" \
  | jq -c '.drivers[0:3][] | {position, code, winProbability}'

curl -s -u $AUTH "$WHYLAP/api/races/2024_20/explanation?lap=9&driver_id=sainz&model_id=inrace-condlogit-f0f1-v0.4" \
  | jq '.plain'
# ["Sainz: 26.5% → 30.9% chance to win (+4.4 pts).", "Main reason: Verstappen's and Norris's chances fell.", ...]

curl -s -u $AUTH -X POST $WHYLAP/api/agent/query -H 'Content-Type: application/json' \
  -d '{"question": "Why is Sainz the favourite?", "context": {"raceId": "2024_20", "lap": 9, "mode": "replay"}}' \
  | jq -r '.answer'
```

The explanation sentences above are from this branch; the deployed revision serves them once it is merged to `main`. Full request and response shapes: [docs/frontend-data-contract.md](docs/frontend-data-contract.md).

## Evidence of a running system

Screenshots and logs are in [docs/evidence/](docs/evidence/README.md).

| What | Screenshot | Log |
|---|---|---|
| A training run tracked in W&B | [wandb_run.png](docs/evidence/screenshots/wandb_run.png) | [02_wandb_backtest.log](docs/evidence/ms3-cloud/02_wandb_backtest.log) |
| Training on Vertex AI | [vertex_jobs.png](docs/evidence/screenshots/vertex_jobs.png) | [01_vertex_train_once.log](docs/evidence/ms3-cloud/01_vertex_train_once.log), [05_vertex_schedule_and_jobs.log](docs/evidence/ms3-cloud/05_vertex_schedule_and_jobs.log) |
| The deployed service responding to curl | [cloud_run_curl.png](docs/evidence/screenshots/cloud_run_curl.png) | [03_cloud_run_curl.log](docs/evidence/ms3-cloud/03_cloud_run_curl.log) |
| Continuous deployment (Cloud Build → Cloud Run) | | [04_cloud_build_and_run_revisions.log](docs/evidence/ms3-cloud/04_cloud_build_and_run_revisions.log) |
| Weekly job output: candidate bundle and quality gate in GCS | | [06_gcs_candidates.log](docs/evidence/ms3-cloud/06_gcs_candidates.log) |
| Tests at the submitted commit | | [07_tests.log](docs/evidence/ms3-cloud/07_tests.log) |
| A pre-race training run tracked in W&B | [wandb_prerace.png](docs/evidence/screenshots/wandb_prerace.png) | [01_prerace_train_wandb.log](docs/evidence/ms3-prerace/01_prerace_train_wandb.log) |
| Deployed pre-race forecast with SHAP, and the data/model checks | [cloud_run_prerace_checks.png](docs/evidence/screenshots/cloud_run_prerace_checks.png) | [03_deployed_prerace_and_checks.log](docs/evidence/ms3-prerace/03_deployed_prerace_and_checks.log) |
| Tests on the merged main | | [02_tests.log](docs/evidence/ms3-prerace/02_tests.log) |
| Full pipeline, SHAP, tests, app and agent | [screenshots](docs/evidence/ms3-shap-pipeline/screenshots/) | [ms3-shap-pipeline](docs/evidence/ms3-shap-pipeline/README.md) |

![curl against the deployed service](docs/evidence/screenshots/cloud_run_curl.png)

## Changes since MS2

* **Cloud training:** weekly Vertex AI custom job (collect → settle check → refit → candidate with a quality gate), Cloud Scheduler, a separate training image.
* **Models:** three in-race candidates (conditional logit, EBM, LightGBM, data v0.4) evaluated by expanding-window backtest and tracked in W&B; pre-race `prerace-v0.5`: five models refitted (and calibrated) before every race, 2018-2026 ([docs/prerace-expanding.md](docs/prerace-expanding.md)).
* **Explainability:** exact SHAP in plain words for every probability; the Race Agent answers "why" from it.
* **Deployment:** Cloud Build trigger on `main` (tests → image → Cloud Run), basic auth, scale to zero. (Since MS5 the trigger is started by the GitHub Actions `deploy` workflow, which also updates GKE.)
* **Product:** live session following, spoiler-free replays with track animation, commentary, an ML-familiarity setting.
* **Monitoring:** structured JSON logs, `/api/metrics`, a Cloud Logging error alert.

## Versions

Every path carries a version and every version folder has a `_meta*.json`. Never overwrite a shared version: bump it in `.env` and add a row here.

| Version | What | Rows | Where |
|---|---|---|---|
| raw `v0.2` | 2018 to 2025, all rounds, 7 FastF1 tables per race | 172 races | bucket `raw/v0.2/` |
| processed `v0.2` | `prerace.parquet` (driver x race), `inrace.parquet` (driver x lap) | 3,435 / 187,139 | bucket `processed/v0.2/` |
| model `prerace-v0.5` | original, expanded, conditional logit, LightGBM, ensemble (default), each refitted before every race on every earlier race (2017 warm-up); conditional logit and LightGBM calibrated on their own earlier forecasts. Validate 2018 to 2024, test 2025 to 2026; per-race scores in `race_metrics.parquet` | 3,960 | `data/artifacts/prerace-v0.5/` ([details](docs/prerace-expanding.md)) |
| model `prerace-v0.4` | the same without calibration. Superseded, kept for comparison | 3,960 | `data/artifacts/prerace-v0.4/` |
| model `prerace-v0.2` | original (3 features) and expanded (10 features): linear position, 3-class logistic win / podium. Train 2018 to 2022, validate 2023, test 2024 to 2025. Superseded, kept for reproduction | 3,435 | `data/artifacts/prerace-v0.2/` |
| model `inrace-logreg-v0.2` | logistic win and podium per lap, 124 train / 46 test races | 187,139 | `data/artifacts/inrace-logreg-v0.2/` |

Older `v0.1` / `baseline-v0.1` runs (6 races of 2024) stay in the bucket. Their code is at git tag `ms2-evidence`, together with the MS2 reproduction scripts and evidence logs.

## Commands

| Command | Does |
|---|---|
| `make up` | **one command**: restore the artifacts if missing, build, start api + frontend, wait until healthy, print the addresses |
| `make app` | the same app in the foreground (Ctrl-C stops it) |
| `make pipeline` | collector, both processors, both trainers (compose profile `pipeline`) |
| `make explain` | rebuild the replay explanation packs with SHAP factors, each verified against the published probabilities |
| `make publish` | copy a trained version into `data/artifacts`, write `manifest.json`, `dvc add` |
| `make run` | pipeline then app, log saved in `logs/` |
| `make test` / `make test-cov` | every suite (collector, processor, trainer, api, frontend) / with the 50% coverage floor CI enforces |
| `make test-e2e` | Playwright end-to-end in Chromium |
| `make lint` | ruff and ESLint, as CI runs them |
| `make k8s-up` / `make k8s-down` | the release image on GKE, on its fixed HTTPS address / delete the cluster ([docs/kubernetes.md](docs/kubernetes.md)) |
| `make k8s-scale REPLICAS=3` / `make k8s-status` | more or fewer copies / what runs and where |
| `make cloudrun-off` / `make cloudrun-on` | close the Cloud Run site (for running on GKE only) / open it again on the newest release |
| `make deploy-status` | which platform is on, which image each serves, both addresses |
| `make verify` | validate the compose configuration |
| `make checks` | data and model checks on the installed artifacts (manifest, nulls, probabilities, prediction vs outcome) |
| `make monitoring-setup` | create or update the Cloud Monitoring metrics, four alert policies and the dashboard |
| `make logs-errors` / `make logs-checks` | last ERROR lines / last check results from Cloud Logging |
| `make data-pull` / `data-push` / `data-status` | `dvc pull` / `dvc push` / compare with the bucket |
| `make down` / `make clean` | stop every container / also delete the pipeline's local data volume |

## Working on it

* One branch per change: `git checkout -b <name>/<topic>` from `main`, PR, one review, merge. Once the tests have passed on `main`, the merge is deployed automatically to every platform that is on: Cloud Run, and GKE while a cluster is up ([docs/deployment.md](docs/deployment.md)).
* Each container is a uv project: `cd src/model-trainer && uv add lightgbm`, commit `pyproject.toml` and `uv.lock` together. Never `pip install`.
* Pre-commit runs ruff (lint + format, line length 120) and file hygiene on every commit. By hand: `uv run pre-commit run --all-files`.
* CI ([.github/workflows/tests.yml](.github/workflows/tests.yml)) runs on every push and pull request: **lint** (ruff check + format check on `src/`, ESLint on `frontend/`), **docker build** (`docker compose --profile pipeline build`, every image), **tests** (pytest per package with a 50% coverage floor, Vitest + production build, Playwright end to end), and an **all tests** summary table on the run page. Details: [docs/TESTING.md](docs/TESTING.md#what-ci-does), change log: [docs/CI_CHANGELOG.md](docs/CI_CHANGELOG.md).
* Before pushing, the same lint locally: `make lint` (auto-fix Python with `uvx ruff@0.17.0 check --fix src && uvx ruff@0.17.0 format src`).
* Tests: `make test`. The api tests need the artifacts (`make up` or `make data-pull` restores them).
* Never commit `.env`, `secrets/`, `.venv/`, `logs/`, Parquet or joblib files (the last two go through DVC).

| Folder | Owner | Writes |
|---|---|---|
| `src/data-collector` | data lead | `raw/<DATA_VERSION>/` |
| `src/data-processor` | data lead | `processed/<DATA_VERSION>/prerace.parquet`, `inrace.parquet` |
| `src/model-trainer` | modeling lead | `models/<PRERACE_MODEL_VERSION>/`, `models/<INRACE_MODEL_VERSION>/` |
| `src/api-service` | infra (Yunpeng) | REST on :8000, serves `data/artifacts/` |
| `frontend/` | frontend lead | UI on :8080 |

## Explainability (SHAP)

Every probability on screen can be explained. In-race, the change since the last lap is split exactly between the driver and the rest of the field, and the driver's part over every input by its SHAP value (TreeSHAP for LightGBM, exact from the coefficients / shape functions for the conditional logit and EBM), grouped into seven factors a viewer recognises. Pre-race, `train_prerace.py` writes exact SHAP values of each win probability (`shap.parquet`). The Why panel, the live commentary and the Race Agent all read these, in plain words; Settings → Machine learning chooses between plain labels (Simple / Complex / More complex, default) and the model names. Details: [docs/INTERPRETABILITY_DESIGN.md](docs/INTERPRETABILITY_DESIGN.md) section 8; the MS3 run that produced them: [evidence/ms3-shap-pipeline](docs/evidence/ms3-shap-pipeline/README.md).

## Monitoring

Three layers, all as JSON log lines (locally in `logs/<target>_<time>.log`, in the cloud in Cloud Logging):

* **Data quality:** every served artifact is checked at API start against its `manifest.json` (rows, races, SHA-256), for missing values and for probability sanity (`data_check`); the processors log what they loaded and the null share per feature.
* **Model performance:** every served model is re-scored at API start on its held-out races, prediction against real result, and must beat its naive baseline and match `metrics.json` (`model_check`); the weekly training job logs its quality gate; every forecast served is logged.
* **System health:** every request with status and latency, every unhandled error with its traceback, every pipeline step with duration; `GET /api/metrics` has the counters, `GET /api/checks` the check results.

`make monitoring-setup` creates five email alerts (errors, data check failed, model check failed, latency p95 above 10 s on Cloud Run and on the GKE load balancer) and the "WhyLap monitoring" dashboard in Cloud Monitoring. The log based ones count the API on both platforms, so they keep working when one is switched off. Details and queries: [docs/monitoring.md](docs/monitoring.md).

## Cloud costs

50 USD of credits for the whole team. The bucket costs almost nothing; VMs and Cloud Run instances spend money. Don't create a VM without telling the team; `gcloud compute instances list` should be empty when nobody is working.

## More

* [docs/SETUP.md](docs/SETUP.md): tools, GCP project, bucket, service account key, running on a VM, common problems
* [docs/data-versioning.md](docs/data-versioning.md): DVC and version rules, container lineage
* [docs/deployment.md](docs/deployment.md): Cloud Run, Cloud Build trigger, Race Agent key
* [docs/monitoring.md](docs/monitoring.md): what is logged, how to read logs and metrics, alerts
* [docs/kubernetes.md](docs/kubernetes.md): the app on a GKE cluster, its fixed HTTPS address, deploy on merge, manual scaling and what happens when a copy fails, with the commands and recorded logs
* [deploy/K8S_CD_SETUP.md](deploy/K8S_CD_SETUP.md): one-time Google Cloud setup of the deploy workflow and the GKE address
* [docs/demo.md](docs/demo.md): demo flow through the app
* [docs/frontend-data-contract.md](docs/frontend-data-contract.md): API endpoints and DTOs the frontend relies on
* [frontend/README.md](frontend/README.md): frontend only
