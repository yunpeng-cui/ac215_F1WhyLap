# F1 WhyLap

Who's winning, and why, every lap. AC215 project (Kyle Wang, Leo Li, Sia Sheng, Yunpeng Cui).

WhyLap shows win and podium probabilities for every Formula 1 driver before a race and after every lap of it, explains each number in plain words (SHAP), and answers questions about it through a Race Agent. It replays historical races lap by lap without spoilers and follows a live session when one is running.

```
                    LOCAL / DOCKER COMPOSE                               GOOGLE CLOUD (us-east1)
collector  ->  processor-prerace  ->  trainer-prerace  \                 Cloud Scheduler (Mon 09:00 UTC), or retrain.yml on a training code change
FastF1         1 row/driver/race      position + win/podium   publish         -> Vertex AI custom job (retrain image)
           ->  processor-inrace   ->  trainer-inrace   /   (DVC + GCS)        -> candidate bundle in GCS
               1 row/driver/lap       win/podium per lap        |        GitHub main -> Actions: tests, then deploy
                                                                v                   -> Cloud Build: image
                                                 api (FastAPI) + frontend (React)   -> Cloud Run and/or GKE
```

Each step is its own Docker container (`src/<name>/`). The app serves frozen, DVC-tracked model outputs in `data/artifacts/`; the pipeline writes new versions to `DATA_ROOT` (a local volume or the team bucket `gs://ac215-f1whylap-data`), and `make publish` moves a version into `data/artifacts/`.

**Deployed:** https://whylap-demo-533259670870.us-east1.run.app (Cloud Run `whylap-demo`, HTTP basic auth, user `whylap`; ask the team for the password). Evidence of it running: [docs/evidence](docs/evidence/README.md). Final milestone: [Milestone 5](#milestone-5).

**On Kubernetes:** https://whylap.endpoints.ac215-f1whylap.cloud.goog (GKE, same image and login). It answers only while a cluster is up: the cluster costs money, so a person starts it (`make k8s-up`) and deletes it (`make k8s-down`). Either platform can be switched off; a merge to `main` is deployed to every one that is on ([docs/guides/deployment.md](docs/guides/deployment.md)).

| Section | What it covers |
|---|---|
| [Run it locally: one command](#run-it-locally-one-command) | prerequisites and setup: `make up` on a fresh clone, what it does, stopping, problems |
| [Using the app](#using-the-app) | the pages and what to do on each |
| [Milestone 5](#milestone-5) | every MS5 requirement: how it is met, where to read, where the evidence is |
| [ML workflow](#ml-workflow-retraining-validation-and-thresholds) | the retraining loop, the validation checks and their thresholds |
| [Known issues and limitations](#known-issues-and-limitations) | what does not work, or works only under conditions |
| [How to run the ML pipeline](#how-to-run-the-ml-pipeline) | collect → process → train → explain → publish, locally and on Vertex AI |
| [How to reproduce training runs](#how-to-reproduce-training-runs) | W&B experiment tracking and the Vertex AI job configuration |
| [How to deploy the service](#how-to-deploy-the-service) | deployment: GitHub Actions → Cloud Build → Cloud Run and GKE, configuration and commands |
| [How to access the API](#how-to-access-the-api) | endpoints and example calls |
| [Evidence of a running system](#evidence-of-a-running-system) | screenshots and logs |
| [Commands](#commands), [Working on it](#working-on-it) | every `make` target; branches, CI, who owns which folder |
| [Milestone 4](#milestone-4) | the MS4 deliverables and where each one is |
| [More](#more) | the documents behind each section ([docs/README.md](docs/README.md) is the index) |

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
| Live page | shows the next sessions from the OpenF1 calendar; race data appears only while the live runner is writing a session (cloud), see [docs/guides/LIVE_AUTOMATION.md](docs/guides/LIVE_AUTOMATION.md) |

If something goes wrong:

| Message | Fix |
|---|---|
| `No Google Cloud credential found` | `gcloud auth application-default login`, then `make up` again (or put a service account key at `../secrets/whylap-pipeline.json`) |
| `dvc pull failed` with 403 | the account has no read access to the bucket; ask the team. A partial download is kept and resumed |
| `Docker is installed but not running` | start Docker Desktop (on a Mac `make up` starts it itself) |
| port 8000 or 8080 already in use | stop whatever holds it (`lsof -i :8080`), or `make down` in another checkout |
| `data_check ... FAILED` in the api log | the files on disk are older than the pointers in git (e.g. after `git pull`); `make up` restores them, or `make data-pull` |

**Developing without Docker:** `uv sync && uv run pre-commit install` (root tools: dvc, pre-commit), `make data-pull`, then `cd src/api-service && uv run uvicorn main:app --reload --port 8000` and in another terminal `cd frontend && npm ci && npm run dev` (http://127.0.0.1:5173). See [docs/guides/demo.md](docs/guides/demo.md) for the demo flow.

## Using the app

Open the deployed site, or http://localhost:8080 after `make up`. The top bar has six places:

| Page | What you do there |
|---|---|
| Home | pick a race from the catalog; see the next sessions on the calendar |
| Pre-Race | win and podium chance per driver before the start, with the reasons behind each number; compare models; show the real result only when you ask for it |
| Live | follows a session while one is running; otherwise shows what is coming next |
| Race Replay | replays a past race lap by lap without spoilers: track map, timing tower, probability chart, the Why panel and commentary. Play, change the speed, or step with Next lap |
| Race Agent | ask about the race on screen ("why is VER dropping?"); it answers from the same numbers and never from a lap you have not reached |
| Settings | how much ML wording you want (plain labels or model names). Dark / light is at the top right of every page |

Two more pages sit outside the navigation: `/evaluation` (held-out metrics per model) and `/about` (data lineage and limits). A scripted walk through: [docs/guides/demo.md](docs/guides/demo.md). The same data over HTTP: [How to access the API](#how-to-access-the-api).

## Milestone 5

| MS5 requirement | How it is met | Read | Evidence |
|---|---|---|---|
| Deploy the app to a Kubernetes cluster | GKE, 2 nodes, 2 or more pods, one Pulumi program (`make k8s-up` / `make k8s-down`), on a fixed HTTPS address with a Google managed certificate | [docs/guides/kubernetes.md](docs/guides/kubernetes.md) | [01_deploy_https.log](docs/evidence/ms5-k8s/01_deploy_https.log) |
| Scale by hand, with the commands | `make k8s-scale REPLICAS=3`: 2 to 3 pods and back | [docs/guides/kubernetes.md](docs/guides/kubernetes.md#scaling-by-hand) | [02_scale_up_down.log](docs/evidence/ms5-k8s/02_scale_up_down.log), [ms5-k8s](docs/evidence/ms5-k8s/README.md) |
| Unit tests across every container | GitHub Actions `tests`, on every push and pull request: one job per package (collector, processor, trainer, API), the frontend, and the `scripts/` code the retrain and live images run | [docs/guides/TESTING.md](docs/guides/TESTING.md#what-ci-does), [tests.yml](.github/workflows/tests.yml) | [ms5-testing](docs/evidence/ms5-testing/README.md): a green run on `main`, every job |
| Integration tests of the exposed API on every pull request | job `api-integration`: starts the real API and calls every route over HTTP on a small synthetic data set. It needs no secret, so it is never skipped | [docs/guides/TESTING.md](docs/guides/TESTING.md#api-integration-over-http--srcapi-serviceintegration_tests) | [ms5-testing](docs/evidence/ms5-testing/README.md) (44 passed) |
| Deploy to the cluster on merge to `main` | GitHub Actions `deploy` starts once `tests` pass: builds the release once, deploys it to Cloud Run and to GKE, checks the rollout | [deploy.yml](.github/workflows/deploy.yml), [docs/guides/deployment.md](docs/guides/deployment.md#continuous-deployment-from-github) | [03_cd_deploy_on_merge.log](docs/evidence/ms5-k8s/03_cd_deploy_on_merge.log) |
| At least 70% line coverage on API and backend | a 70% floor per package, enforced in CI with `--cov-fail-under` (in CI: collector 83.2%, processor 93.1%, trainer 73.5%, API 79.3%) | [docs/guides/TESTING.md](docs/guides/TESTING.md) | [01_ci_run.log](docs/evidence/ms5-testing/01_ci_run.log) |
| Document what lacks tests | module by module, function by function, with the reason | [docs/guides/TESTING.md](docs/guides/TESTING.md#modules-and-functions-without-tests) | |
| ML workflow: preprocessing, training and evaluation in one pipeline | `make pipeline` locally; one Vertex AI job in the cloud (`scripts/weekly_job.py`) | [ML workflow](#ml-workflow-retraining-validation-and-thresholds) | [ms5-ml-workflow](docs/evidence/ms5-ml-workflow/README.md) |
| Automated retraining and deployment, on new data or a code change | new data: Cloud Scheduler starts that job every Monday, after each race weekend. Code: a push to `main` that changes the training code starts the same job through [retrain.yml](.github/workflows/retrain.yml). A retrained model goes live once a person approves it ([why that step is manual](#what-is-automatic-and-the-one-step-that-is-not)) | same | [01_weekly_job.log](docs/evidence/ms5-ml-workflow/01_weekly_job.log): the schedule and the last five weekly runs; [04_retrain_on_code_change.log](docs/evidence/ms5-ml-workflow/04_retrain_on_code_change.log): a full run of the code-change trigger |
| Validation checks with thresholds before a model is deployed | data gates, the retrain gate (a 5% tripwire and a floor against the leader rule) and the serving checks, each with a number (table below, full list in [docs/guides/ml-workflow.md](docs/guides/ml-workflow.md)) | same | [05_gate_code_change.json](docs/evidence/ms5-ml-workflow/05_gate_code_change.json) (both rules passed), [02_gate.json](docs/evidence/ms5-ml-workflow/02_gate.json) (a weekly run, passed), [03_gate_refused_2026-11-30.log](docs/evidence/ms5-ml-workflow/03_gate_refused_2026-11-30.log) (a model refused) |

Also part of MS5: either platform can be switched off (`make cloudrun-off` / `cloudrun-on`, `make k8s-up` / `k8s-down`) and a merge goes to whichever is on ([docs/guides/deployment.md](docs/guides/deployment.md#continuous-deployment-from-github)); the one-time cloud setup is in [deploy/K8S_CD_SETUP.md](deploy/K8S_CD_SETUP.md).

### ML workflow: retraining, validation and thresholds

```
new race data                          change to the training code            any merge to main
Cloud Scheduler, Mon 09:00 UTC         push to main -> retrain.yml             -> tests.yml (70% floor, model check)
        |                              trainer tests, build retrain:<sha>      -> Cloud Build: restore data,
        +------> Vertex AI job <-------+                                          API tests again
                 scripts/weekly_job.py                                         -> image -> Cloud Run and GKE
                 collect + process the newest race                             -> rollout check
                 settle check (race_ready.py)
                 retrain the three in-race models
                 gate: 5% tripwire + floor against the leader rule
        -> candidate + gate.json in the bucket
           (code change: the weekly schedule moves to the new code only if the gate passed)
        -> a person approves it: one reviewed commit of the
           model pointer, then one build of the runner image
```

| Step | Code | What happens |
|---|---|---|
| Preprocess | `scripts/collect_job.py` (`src/data-collector`, `src/data-processor`) | the newest race is collected, processed, added to the training table and pushed with DVC |
| Settle check | `scripts/race_ready.py` | the race is refused until 6 hours after it ended and until OpenF1 and Ergast agree on the classification (a late disqualification changes the label) |
| Train | `scripts/retrain_job.py` | the three in-race models are refitted on every race up to the newest one |
| Evaluate | `scripts/retrain_job.py` | the new models, the served ones and the leader rule are scored the same way on the 2024 season; the result is written to `gate.json` |
| Deploy | `.github/workflows/deploy.yml`, `cloudbuild.retrain.yaml` | every model is named by a DVC pointer in git. The models the app serves itself (pre-race, replays) reach the site through a merge to `main`, which runs every test before it deploys. The live bundle reaches the race-day runner when its image is rebuilt from the approved pointer |

The checks a model has to pass, and their thresholds (the full reference, with the data gates before training and the reason for each value, is [docs/guides/ml-workflow.md](docs/guides/ml-workflow.md)):

| Check | Metric | Threshold | Runs | If it fails |
|---|---|---|---|---|
| Retrain gate: tripwire (`REGRESSION` in `scripts/retrain_job.py`) | race-weighted win Brier over the 2024 season, new model against the served one, per model | no model may be more than **5% worse** | every retrain (weekly, and on a change to the training code) | the job fails, the served models stay, no candidate is written |
| Retrain gate: floor (`floor_check` in `scripts/retrain_job.py`) | the same score against the leader rule ("whoever leads now wins") | every model must score **strictly better than the leader rule** over all laps; the primary model (conditional logit) also over the closing quarter of the race | same | same |
| Model check (`src/api-service/checks.py`) | win Brier on the held-out races, recomputed from the files to be served | must **beat the naive baseline** (pole wins before the race, the leader wins during it) and match the published `metrics.json` **within 0.002** | in the API tests (GitHub Actions, then Cloud Build before the image is built) and at every API start | the tests fail and the deploy stops; at run time an ERROR log line and an email alert |
| Data check (`src/api-service/checks.py`) | rows, races and SHA-256 against `manifest.json`; missing values; probability sanity | no key column over **5% missing**; probabilities in [0, 1]; win chances of a lap add up to 1 **within 0.15** | same as the model check | same |

### What is automatic, and the one step that is not

| | Automatic | By a person |
|---|---|---|
| Live (in-race) models | retraining on new race data every week and on a change to the training code, behind the gate; on race days the runner starts, scores every lap, publishes and stops on its own | approving a retrained model: one reviewed commit that changes the DVC pointer `data/artifacts/inrace-live.dvc`, then one command that rebuilds the runner image (`cloudbuild.retrain.yaml`) |
| The app and the models it serves (pre-race, replays) | from a merge onward: every test, the model check against held-out races, the image, the rollout to Cloud Run and GKE | retraining and publishing a new version (`make pipeline`, `make publish`, a reviewed commit) |

The approval is a deliberate choice, not a missing piece:

* **The automatic gate cannot judge quality on its own.** Both of its rules score races the models were fitted on, so it catches a broken pipeline (a changed column, a bad join) or a model that cannot beat the leader rule, and not a slightly weaker model. A pass means "not broken", not "better"; that second judgment is left to a person.
* **A live probability is public.** A wrong win chance shown during a race cannot be taken back, so a person looks before a new model goes on screen. A scheduled job has no write access to the repository for the same reason.
* **It has already mattered.** On 2026-11-30 the refitted EBM scored 19.1% worse than the served one. The gate stopped it, the job failed and nothing was published; a week later all three models passed ([evidence](docs/evidence/ms5-ml-workflow/README.md)).
* **Pre-race is refreshed by hand** because it is needed once per race weekend, and every version so far (`prerace-v0.2`, `v0.4`, `v0.5`) changed the method as well as the data. That is a modelling decision, not a routine refit.

The full reasoning is in [docs/design/AUTO_RETRAIN.md](docs/design/AUTO_RETRAIN.md); the gate is tested in `src/model-trainer/tests/test_retrain_gate.py`.

## Known issues and limitations

* **Data access.** The app's data is in a private bucket; running it locally needs a Google account with read access (graders: ask the team). The deployed site needs no setup.
* **Login.** Both deployed sites ask for a user name and password (HTTP basic auth, user `whylap`); ask the team for the password.
* **The Kubernetes site** answers only while a cluster is up (a person starts and deletes it, because it costs money), and the very first start waits up to an hour for its HTTPS certificate ([docs/guides/kubernetes.md](docs/guides/kubernetes.md#limits)). The Cloud Run site is always available.
* **Scaling on two nodes stops at three pods.** A fourth stays `Pending` for lack of CPU ([docs/guides/kubernetes.md](docs/guides/kubernetes.md#scaling-by-hand)).
* **Driver profiles on the deployed site.** The Cloud Run and GKE image does not include the processed table, so `/api/drivers/{id}/profile` and the agent's profile tool answer 503 there; they work locally (`make up` restores the table).
* **Live race data** exists only during a race weekend and only in the cloud; locally the Live page shows the calendar.
* **Retraining** of the live models is automatic and stops at a candidate; putting it in front of viewers takes a reviewed commit and a rebuild of the runner image by a person, by design ([why](#what-is-automatic-and-the-one-step-that-is-not)). Pre-race models are retrained by hand.
* **The weekly job does not retry a failed calendar call.** On 2026-11-23 the Ergast API timed out and that week's run failed without publishing anything; the next Monday's run picks the race up ([evidence](docs/evidence/ms5-ml-workflow/README.md)).
* **Collecting historical data** works only from a laptop: F1's timing server blocks cloud addresses. The weekly job uses OpenF1 instead, which covers 2023 onwards.
* **Tests.** `scripts/` is measured but not held to the 70% floor (25.9%: the retrain and race-day paths are tested, the hand-run tools are not). Two CI jobs (the API suite on real data, the browser suite) need the `GCP_SA_KEY` secret and are skipped without it. The full list of untested code: [docs/guides/TESTING.md](docs/guides/TESTING.md#modules-and-functions-without-tests).
* **The Race Agent** needs a DeepSeek key; without one the app runs and the agent page says it is not configured.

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
* Needs `../secrets/whylap-pipeline.json` (service account key, see [docs/guides/SETUP.md](docs/guides/SETUP.md)) when `DATA_ROOT` is the bucket.
* `make explain` refits each model on the races before each replayed race and refuses to write a pack unless it reproduces every published probability to 1e-6; `ROUNDS="08 15" MODELS=lightgbm bash scripts/regenerate_explanations.sh` runs a subset.

### In the cloud: the weekly loop on Vertex AI

After every race weekend Cloud Scheduler starts a Vertex AI custom job that collects the newest race, checks it has settled (`scripts/race_ready.py`), refits the three in-race models on every race up to it (`scripts/retrain_job.py`), and writes a candidate bundle with its quality gate to `gs://ac215-f1whylap-data/candidates/<season>-<round>/`. Promotion to the served bundle is a reviewed commit, never automatic. A push to `main` that changes the training code starts the same job through [.github/workflows/retrain.yml](.github/workflows/retrain.yml), and the weekly schedule switches to the new code only if that run passes the gate. **The whole workflow, with every metric and threshold a model must meet before it can be deployed: [docs/guides/ml-workflow.md](docs/guides/ml-workflow.md).** Configuration and commands: [deploy/README.md](deploy/README.md), design: [docs/design/AUTO_RETRAIN.md](docs/design/AUTO_RETRAIN.md).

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

Model selection is recorded in [docs/modeling/MS3_LIVE_EXPERIMENT_RECORD.md](docs/modeling/MS3_LIVE_EXPERIMENT_RECORD.md) (protocol, sweeps, final comparison) and the full notebook [docs/modeling/EXPERIMENTS.md](docs/modeling/EXPERIMENTS.md). The team's W&B projects:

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

Tracked run: [`prerace-train-ms3`](https://forge.coreweave.com/wandb/kyleewang-harvard-univesity/whylap-prerace/runs/qvmmbnd9) (test win Brier 0.0321 against 0.0438 for grid order, as in the model report; [log](docs/evidence/ms3-prerace/01_prerace_train_wandb.log)). Random Forest and LightGBM were compared as alternatives (`run_prerace_rf_experiment.py`, `run_prerace_lgbm_experiment.py`, artifacts `data/artifacts/prerace-{rf,lgbm}-ms3-v01/`); neither beat the linear models on win Brier, so the served pre-race models are unchanged. Details: [docs/guides/training.md](docs/guides/training.md), [docs/modeling/model-report.md](docs/modeling/model-report.md), [docs/modeling/prerace-rf-experiment.md](docs/modeling/prerace-rf-experiment.md).

### Vertex AI job configuration

Training runs in the cloud as a Vertex AI **custom job** on the image built from `Dockerfile.retrain` (trainer, collector and processor code, plus the `.dvc` pointers; data is `dvc pull`ed at start).

| File | What it configures |
|---|---|
| `Dockerfile.retrain` | the training image; default entry `scripts/retrain_job.py` |
| `cloudbuild.retrain.yaml` | builds and pushes it to `us-east1-docker.pkg.dev/ac215-f1whylap/whylap/retrain:<tag>` |
| `deploy/train-once.json` | one training run: fit the three in-race models on every race before 2024 R20 and score them (`n1-standard-4`, nothing published) |
| `deploy/weekly-retrain.json` | the scheduled job: `scripts/weekly_job.py --season 2026 --out-prefix gs://ac215-f1whylap-data/candidates` |
| `.github/workflows/retrain.yml` | the same job started by a push to `main` that changes the training code: trainer tests, image `retrain:<commit>`, refit with `--refit`, and the `loop` tag moves to the new image only if the gate passed |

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

Switching platforms (`make cloudrun-off`, `make k8s-up`, ...) and what each state costs: [docs/guides/deployment.md](docs/guides/deployment.md#continuous-deployment-from-github). The cluster: [docs/guides/kubernetes.md](docs/guides/kubernetes.md).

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

One-time project setup (APIs, Artifact Registry, the trigger, Secret Manager option): [docs/guides/deployment.md](docs/guides/deployment.md). One-time setup of the deploy workflow and the GKE address: [deploy/K8S_CD_SETUP.md](deploy/K8S_CD_SETUP.md).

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

Full request and response shapes: [docs/design/frontend-data-contract.md](docs/design/frontend-data-contract.md).

## Evidence of a running system

Screenshots and logs are in [docs/evidence/](docs/evidence/README.md).

| What | Screenshot | Log |
|---|---|---|
| A training run tracked in W&B | [wandb_run.png](docs/evidence/ms3-cloud/screenshots/wandb_run.png) | [02_wandb_backtest.log](docs/evidence/ms3-cloud/02_wandb_backtest.log) |
| Training on Vertex AI | [vertex_jobs.png](docs/evidence/ms3-cloud/screenshots/vertex_jobs.png) | [01_vertex_train_once.log](docs/evidence/ms3-cloud/01_vertex_train_once.log), [05_vertex_schedule_and_jobs.log](docs/evidence/ms3-cloud/05_vertex_schedule_and_jobs.log) |
| The deployed service responding to curl | [cloud_run_curl.png](docs/evidence/ms3-cloud/screenshots/cloud_run_curl.png) | [03_cloud_run_curl.log](docs/evidence/ms3-cloud/03_cloud_run_curl.log) |
| Continuous deployment at MS3 (Cloud Build → Cloud Run) | | [04_cloud_build_and_run_revisions.log](docs/evidence/ms3-cloud/04_cloud_build_and_run_revisions.log) |
| Weekly job output: candidate bundle and quality gate in GCS | | [06_gcs_candidates.log](docs/evidence/ms3-cloud/06_gcs_candidates.log) |
| Tests at the submitted commit (MS3) | | [07_tests.log](docs/evidence/ms3-cloud/07_tests.log) |
| A pre-race training run tracked in W&B | [wandb_prerace.png](docs/evidence/ms3-prerace/screenshots/wandb_prerace.png) | [01_prerace_train_wandb.log](docs/evidence/ms3-prerace/01_prerace_train_wandb.log) |
| Deployed pre-race forecast with SHAP, and the data/model checks | [cloud_run_prerace_checks.png](docs/evidence/ms3-prerace/screenshots/cloud_run_prerace_checks.png) | [03_deployed_prerace_and_checks.log](docs/evidence/ms3-prerace/03_deployed_prerace_and_checks.log) |
| Tests on the merged main | | [02_tests.log](docs/evidence/ms3-prerace/02_tests.log) |
| Full pipeline, SHAP, tests, app and agent | [screenshots](docs/evidence/ms3-shap-pipeline/screenshots/) | [ms3-shap-pipeline](docs/evidence/ms3-shap-pipeline/README.md) |
| The app on GKE over HTTPS (MS5) | | [01_deploy_https.log](docs/evidence/ms5-k8s/01_deploy_https.log) |
| Scaling by hand, 2 to 3 pods and back (MS5) | [screenshots](docs/evidence/ms5-k8s/screenshots/) | [02_scale_up_down.log](docs/evidence/ms5-k8s/02_scale_up_down.log) |
| Deploy on merge to Cloud Run and GKE (MS5) | [deploy_successful.png](docs/evidence/ms5-k8s/screenshots/deploy_successful.png) | [03_cd_deploy_on_merge.log](docs/evidence/ms5-k8s/03_cd_deploy_on_merge.log) |
| Every test job green on `main`, with coverage (MS5) | [ci_run_summary.png](docs/evidence/ms5-testing/ci_run_summary.png) | [01_ci_run.log](docs/evidence/ms5-testing/01_ci_run.log) |
| Retraining: the weekly schedule and its runs, a gate passed and a gate refused, a run started by a code change (MS5) | | [ms5-ml-workflow](docs/evidence/ms5-ml-workflow/README.md) |

![curl against the deployed service](docs/evidence/ms3-cloud/screenshots/cloud_run_curl.png)

## What each milestone added

* **MS3: models in the cloud.** Weekly Vertex AI job (collect → settle check → refit → candidate with a quality gate) on Cloud Scheduler; three in-race candidates (conditional logit, EBM, LightGBM) compared by expanding-window backtest and tracked in W&B; exact SHAP in plain words for every probability, which the Race Agent answers "why" from; Cloud Run deploy with basic auth and scale to zero; live session following; spoiler-free replays with track animation; JSON logs, `/api/metrics` and a first alert.
* **MS4: the application.** The React app over the read-only API; GitHub Actions for lint, image builds, every test suite and the browser suite; `make up` on a fresh clone; the first GKE cluster; race days that run without a person.
* **MS5: production.** The cluster on a fixed HTTPS address; deploy on merge to Cloud Run and GKE after the tests pass; the 70% coverage floor and the API integration suite; retraining on a change to the training code and a second gate rule, a floor against the leader rule ([docs/guides/ml-workflow.md](docs/guides/ml-workflow.md)); pre-race `prerace-v0.5` (five models refitted and calibrated before every race, 2018 to 2026, [docs/modeling/prerace-expanding.md](docs/modeling/prerace-expanding.md)); one race workspace with the Race Agent up front, a dark / light theme and a phone layout.

## Versions

Every path carries a version and every version folder has a `_meta*.json`. Never overwrite a shared version: bump it in `.env` and add a row here.

| Version | What | Rows | Where |
|---|---|---|---|
| raw `v0.2` | 2018 to 2025, all rounds, 7 FastF1 tables per race | 172 races | bucket `raw/v0.2/` |
| processed `v0.2` | `prerace.parquet` (driver x race), `inrace.parquet` (driver x lap) | 3,435 / 187,139 | bucket `processed/v0.2/` |
| model `prerace-v0.5` | original, expanded, conditional logit, LightGBM, ensemble (default), each refitted before every race on every earlier race (2017 warm-up); conditional logit and LightGBM calibrated on their own earlier forecasts. Validate 2018 to 2024, test 2025 to 2026; per-race scores in `race_metrics.parquet` | 3,960 | `data/artifacts/prerace-v0.5/` ([details](docs/modeling/prerace-expanding.md)) |
| model `prerace-v0.4` | the same without calibration. Superseded, kept for comparison | 3,960 | `data/artifacts/prerace-v0.4/` |
| model `prerace-v0.2` | original (3 features) and expanded (10 features): linear position, 3-class logistic win / podium. Train 2018 to 2022, validate 2023, test 2024 to 2025. Superseded, kept for reproduction | 3,435 | `data/artifacts/prerace-v0.2/` |
| processed `v0.4` | `v0.2` joined with the 2026 races (`v0.3`), plus sectors, speeds, weather, pit lane time and race control counts; the table the weekly retrain adds to | see `_meta_inrace.json` | bucket `processed/v0.4/` |
| models `inrace-{condlogit,ebm,lightgbm}-f0f1-v0.4` | the three served in-race models (win and podium per lap), listed in `data/artifacts/release.json` with their settings and file hashes | | `data/artifacts/inrace-*-f0f1-v0.4/` |
| model `inrace-logreg-v0.2` | logistic win and podium per lap, 124 train / 46 test races. The first in-race model, kept as a reference | 187,139 | `data/artifacts/inrace-logreg-v0.2/` |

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
| `make test` / `make test-cov` | every suite (collector, processor, trainer, api, frontend) / with the 70% coverage floor CI enforces |
| `make test-api-integration` | the API over HTTP on synthetic data: no data, no credentials |
| `make test-e2e` | Playwright end-to-end in Chromium |
| `make lint` | ruff and ESLint, as CI runs them |
| `make k8s-up` / `make k8s-down` | the release image on GKE, on its fixed HTTPS address / delete the cluster ([docs/guides/kubernetes.md](docs/guides/kubernetes.md)) |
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

* One branch per change: `git checkout -b <name>/<topic>` from `main`, PR, one review, merge. Once the tests have passed on `main`, the merge is deployed automatically to every platform that is on: Cloud Run, and GKE while a cluster is up ([docs/guides/deployment.md](docs/guides/deployment.md)).
* Each container is a uv project: `cd src/model-trainer && uv add lightgbm`, commit `pyproject.toml` and `uv.lock` together. Never `pip install`.
* Pre-commit runs ruff (lint + format, line length 120) and file hygiene on every commit. By hand: `uv run pre-commit run --all-files`.
* CI ([.github/workflows/tests.yml](.github/workflows/tests.yml)) runs on every push and pull request: **lint** (ruff check + format check on `src/`, ESLint on `frontend/`), **docker build** (`docker compose --profile pipeline build`, every image), **tests** (pytest per package with a 70% coverage floor, the API over HTTP with no secrets, the `scripts/` suites, Vitest + production build, Playwright end to end), and an **all tests** summary table on the run page. Details: [docs/guides/TESTING.md](docs/guides/TESTING.md#what-ci-does).
* Two more workflows start from `main`: [deploy.yml](.github/workflows/deploy.yml) once the tests have passed, and [retrain.yml](.github/workflows/retrain.yml) when a push changes the training code (trainer, processor, the retrain scripts or `Dockerfile.retrain`).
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

Every probability on screen can be explained. In-race, the change since the last lap is split exactly between the driver and the rest of the field, and the driver's part over every input by its SHAP value (TreeSHAP for LightGBM, exact from the coefficients / shape functions for the conditional logit and EBM), grouped into seven factors a viewer recognises. Pre-race, `train_prerace.py` writes exact SHAP values of each win probability (`shap.parquet`). The Why panel, the live commentary and the Race Agent all read these, in plain words; Settings → Machine learning chooses between plain labels (Simple / Complex / More complex, default) and the model names. Details: [docs/design/INTERPRETABILITY_DESIGN.md](docs/design/INTERPRETABILITY_DESIGN.md) section 8; the MS3 run that produced them: [evidence/ms3-shap-pipeline](docs/evidence/ms3-shap-pipeline/README.md).

## Monitoring

Three layers, all as JSON log lines (locally in `logs/<target>_<time>.log`, in the cloud in Cloud Logging):

* **Data quality:** every served artifact is checked at API start against its `manifest.json` (rows, races, SHA-256), for missing values and for probability sanity (`data_check`); the processors log what they loaded and the null share per feature.
* **Model performance:** every served model is re-scored at API start on its held-out races, prediction against real result, and must beat its naive baseline and match `metrics.json` (`model_check`); the weekly training job logs its quality gate; every forecast served is logged.
* **System health:** every request with status and latency, every unhandled error with its traceback, every pipeline step with duration; `GET /api/metrics` has the counters, `GET /api/checks` the check results.

`make monitoring-setup` creates five email alerts (errors, data check failed, model check failed, latency p95 above 10 s on Cloud Run and on the GKE load balancer) and the "WhyLap monitoring" dashboard in Cloud Monitoring. The log based ones count the API on both platforms, so they keep working when one is switched off. Details and queries: [docs/guides/monitoring.md](docs/guides/monitoring.md).

## Cloud costs

50 USD of credits for the whole team. The bucket costs almost nothing; VMs and Cloud Run instances spend money. Don't create a VM without telling the team; `gcloud compute instances list` should be empty when nobody is working.

## Milestone 4

| Deliverable | What was built | Read | Evidence |
|---|---|---|---|
| Application design | screens and wireframe, five primary user flows, solution and technical architecture, data flow, sequence diagrams, API contract, code organization (frontend / backend / data science), design decisions | [docs/design/APPLICATION_DESIGN.md](docs/design/APPLICATION_DESIGN.md) | [screenshots of the local app](docs/evidence/ms4-integration/screenshots/) |
| Frontend and API | the React app (Overview, Pre-Race, Replay, Live, Race Agent, Evaluation, Settings) over 26 read-only routes and the agent's question route | [frontend/README.md](frontend/README.md), [How to access the API](#how-to-access-the-api), [docs/design/frontend-data-contract.md](docs/design/frontend-data-contract.md) | [ms4-integration](docs/evidence/ms4-integration/README.md) |
| Continuous integration | GitHub Actions on every push and PR: ruff + ESLint, every Docker image builds, every test suite with a coverage floor (50% then, 70% since MS5), Playwright in Chromium | [.github/workflows/tests.yml](.github/workflows/tests.yml) | [ms4-testing/06_ci_runs.log](docs/evidence/ms4-testing/06_ci_runs.log) |
| Automated testing | unit, integration and system tests by pytest marker, frontend unit tests (Vitest), end-to-end in a browser (Playwright), coverage per package | [docs/guides/TESTING.md](docs/guides/TESTING.md) | [ms4-testing](docs/evidence/ms4-testing/README.md) |
| Kubernetes | the release image on GKE: cluster, Secret, Deployment (2+ pods), Service, PodDisruptionBudget, one Pulumi program; `make k8s-up` / `make k8s-down` | [docs/guides/kubernetes.md](docs/guides/kubernetes.md) | [ms4-k8s](docs/evidence/ms4-k8s/) |
| Race-day automation | a weekly planner sets timers that start the live runner; the runner stops itself after the flag (since MS5 the automation no longer starts or deletes the cluster) | [docs/guides/LIVE_AUTOMATION.md](docs/guides/LIVE_AUTOMATION.md), [deploy/LIVE_AUTOMATION_SETUP.md](deploy/LIVE_AUTOMATION_SETUP.md) | [ms4-live-automation](docs/evidence/ms4-live-automation/LIVE_DEPLOY_LOG.md) |
| Integration, one-command start | `make up` on a fresh clone; the pipeline steps moved to a compose profile so `docker compose up` starts the app only; the local API gets the same files as the cloud image (live calendar, driver profiles) | [Run it locally](#run-it-locally-one-command), [docker-compose.yml](docker-compose.yml) | [ms4-integration](docs/evidence/ms4-integration/README.md) |

## More

* [docs/README.md](docs/README.md): index of every document. `docs/` has four folders: `guides/` (run, deploy, test, operate), `design/` (how it is built and why), `modeling/` (experiments and results), `evidence/` (logs and screenshots by milestone)
* [docs/guides/TESTING.md](docs/guides/TESTING.md): every test suite, the coverage floor, what CI does, what has no test
* [scripts/README.md](scripts/README.md): what each script is for and what calls it
* [docs/guides/SETUP.md](docs/guides/SETUP.md): tools, GCP project, bucket, service account key, running on a VM, common problems
* [docs/guides/data-versioning.md](docs/guides/data-versioning.md): DVC and version rules, container lineage
* [docs/guides/deployment.md](docs/guides/deployment.md): Cloud Run, Cloud Build trigger, Race Agent key
* [docs/guides/monitoring.md](docs/guides/monitoring.md): what is logged, how to read logs and metrics, alerts
* [docs/guides/kubernetes.md](docs/guides/kubernetes.md): the app on a GKE cluster, its fixed HTTPS address, deploy on merge, manual scaling and what happens when a copy fails, with the commands and recorded logs
* [deploy/K8S_CD_SETUP.md](deploy/K8S_CD_SETUP.md): one-time Google Cloud setup of the deploy workflow and the GKE address
* [docs/guides/demo.md](docs/guides/demo.md): demo flow through the app
* [docs/design/frontend-data-contract.md](docs/design/frontend-data-contract.md): API endpoints and DTOs the frontend relies on
* [frontend/README.md](frontend/README.md): frontend only
