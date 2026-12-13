# Application design

How WhyLap is put together: what the user sees, which component does what, how data moves from a
race to a number on the page, and the contract between the frontend and the API. Every box here is
a file or a cloud resource in this repository; the links go to it.

| Section | |
|---|---|
| [1. The application](#1-the-application) | what it does, the screens, the wireframe, the primary user flows |
| [2. Solution architecture](#2-solution-architecture) | the parts and who uses them |
| [3. Technical architecture](#3-technical-architecture) | containers, cloud resources, how they are started |
| [4. Data flow](#4-data-flow) | from race data to a published, served prediction |
| [5. Sequence diagrams](#5-sequence-diagrams) | page load, a Why panel, an agent question, a live race, a retrain and release |
| [6. API contract](#6-api-contract) | routes, identifiers, errors |
| [7. Design decisions](#7-design-decisions) | the choices that shape the rest |
| [8. Code organization](#8-code-organization) | where the frontend, the backend, the data science and the deployment live, and how they are kept apart |

---

## 1. The application

WhyLap answers two questions about a Formula 1 race: *who is likely to win*, before the start and
after every lap, and *why that number moved*. It replays historical races lap by lap without
spoilers, follows a live race when one is running, and answers questions through a Race Agent that
can only see what the viewer has already seen.

| Screen | Route | What it shows | Screenshot (local `make up`) |
|---|---|---|---|
| Overview | `/` | what the app is, entry points | [01_overview.png](../evidence/ms4-integration/screenshots/01_overview.png) |
| Pre-Race | `/pre-race` | win/podium forecast per driver before the start, "Why these favourites" (SHAP), actual result on demand | [02_prerace.png](../evidence/ms4-integration/screenshots/02_prerace.png) |
| Replay | `/replay` | a past race lap by lap: track map, running order with win chance, three model curves, Why panel, commentary, Race Agent | [03_replay.png](../evidence/ms4-integration/screenshots/03_replay.png) |
| Live | `/live` | the session being raced now (same layout as Replay), or the next sessions on the calendar | [04_live.png](../evidence/ms4-integration/screenshots/04_live.png) |
| Race Agent | `/agent` | free questions about any finished race | [05_agent.png](../evidence/ms4-integration/screenshots/05_agent.png) |
| Evaluation | `/evaluation` | held-out metrics of every served model against its baseline | [06_evaluation.png](../evidence/ms4-integration/screenshots/06_evaluation.png) |
| Settings | `/settings` | machine-learning familiarity (plain labels or model names), agent preferences | |

### Wireframe

The Replay and Live pages, the core of the app. The built page keeps this layout; compare the
screenshot [03_replay.png](../evidence/ms4-integration/screenshots/03_replay.png).

```
+--------------------------------------------------------------------------------+
| WhyLap                                  [home][pre-race][live][replay][agent][⚙] |
+--------------------------------------------------------------------------------+
| Race [2024 R20 Mexico City v]  [Play] [Next lap] [1x 2x 4x 8x]   Lap 9 / 71     |
| Model: (Simple) (Complex) (More complex)                                        |
+------------------------------------------------+-------------------------------+
| On track: circuit map, a dot per car           | Running order                 |
|                                                |  1 SAI  Ferrari        31%    |
|                                                |  2 VER  Red Bull       27%    |
|                                                |  ...                          |
+------------------------------------------------+-------------------------------+
| Win chance by lap: one curve per driver,       | Commentary (one line per lap) |
| highlighted model in colour                    |                               |
+------------------------------------------------+-------------------------------+
| Why (selected driver, selected model)          | Race Agent                    |
|  26.5% -> 30.9% (+4.4 pts)                     |  [ask about the race so far]  |
|  bars: own situation | other cars, sum = +4.4  |                               |
+------------------------------------------------+-------------------------------+
```

### Primary user flows

Each flow names the screen, what the viewer does, and the API calls behind it. Browser tests in
[`frontend/e2e/`](../../frontend/e2e) run in CI: flows 2 and 3 step by step (`replay.spec.js`,
`agent.spec.js`), and every page in the navigation opening against the real API, the Live page
included (`shell.spec.js`).

**Flow 1: Who is favourite before the start** (Pre-Race)

1. The viewer opens *Pre-Race* and picks a race → `GET /api/races`, then `GET /api/races/{race}/prerace?model_id=original`.
2. The page lists each driver's win and podium chance, with a *Why these favourites* card for the top three (SHAP: qualifying position, grid position, recent form).
3. *Simple* / *Complex* switches between the 3-feature and the 10-feature forecast (stored predictions, no retraining).
4. *Show actual results* adds the real finishing order and the error per driver → `GET /api/races/{race}/results`.

**Flow 2: Follow a past race lap by lap, without spoilers** (Replay)

1. The viewer opens *Replay*, picks a race and presses *Play* or *Next lap* → `GET /api/races/{race}/laps/{lap}` and the track routes, one lap at a time; nothing after the current lap is requested.
2. The running order, the map and the win-probability curves move with the lap; *Simple / Complex / More complex* switches the model.
3. The *Why* panel explains the leader's (or a clicked driver's) change since the last lap: one sentence, factor bars that add up to the change → `GET /api/races/{race}/explanation?lap=&driver_id=&model_id=`.
4. The commentary feed adds one line per lap.

**Flow 3: Ask why** (Race Agent, inside Replay or Live, or on its own page)

1. The viewer types a question, e.g. *"Why is Sainz the favourite now?"* → `POST /api/agent/query` with the page's race, lap and mode.
2. The answer quotes numbers from the agent's tools; the tools it called are listed under the answer.
3. In Replay and Live, a question about a later lap or the result is refused by the tools (sequence diagram 5.2). On the Race Agent page (analysis of finished races) nothing is withheld.
4. Without a DeepSeek key the agent says it is not configured; the rest of the app works.

**Flow 4: Watch a live race** (Live)

1. Between sessions the page lists the next sessions from the OpenF1 calendar → `GET /api/live/status`.
2. During a session it shows the same layout as Replay, refreshed from the files the live runner writes (snapshot every 10 s, track every 8 s, history every 20 s) → `GET /api/live/snapshot`, `/api/live/track`, `/api/live/history`; a feed that stops updating is labelled *Not updating* rather than hidden.

**Flow 5: Check the models** (Evaluation, Settings)

1. *Evaluation* shows the held-out metrics of every served model against its baseline → `GET /api/evaluation`.
2. *Settings → Machine learning* chooses plain labels (*Simple / Complex / More complex*, the default) or the model names and technical detail.

Loading, empty and error states: the pages that request data (Pre-Race, Replay, Live, Race Agent,
Evaluation) show a loading state while a request runs, say so when a race has no forecast, replay or
explanation (passing on the API's reason rather than guessing one), and show the error when a request
fails; no page substitutes a made-up number. The e2e suite checks two of these: the Why panel
explains the lap or says why it cannot, and an unreachable agent is reported in the chat.

## 2. Solution architecture

```mermaid
flowchart LR
  viewer([Viewer in a browser])
  team([Team member])

  subgraph app[WhyLap application]
    fe[React frontend<br/>pages, charts, Why panel]
    api[FastAPI service<br/>read-only, serves stored predictions]
    agent[Race Agent<br/>DeepSeek + 11 read-only tools]
  end

  subgraph data[Data and models]
    art[(Published artifacts<br/>predictions, explanations, tracks<br/>DVC + GCS)]
    live[(Live session files<br/>bucket live/)]
  end

  subgraph pipeline[ML pipeline]
    collect[Collect<br/>FastF1, OpenF1]
    process[Process<br/>features per race / per lap]
    train[Train + backtest<br/>pre-race, 3 in-race models]
    explain[Explain<br/>SHAP packs, verified]
  end

  runner[Live runner<br/>scores a race every 15 s]

  viewer --> fe --> api
  api --> agent
  agent -->|tool calls, lap-gated| api
  api --> art
  api --> live
  collect --> process --> train --> explain --> art
  runner --> live
  team -->|reviews and promotes a candidate| art
```

| Part | Role | Code |
|---|---|---|
| Frontend | every screen; never computes a prediction | [`frontend/src`](../../frontend/src) |
| API | reads published files and live files, checks them at start-up, routes agent questions | [`src/api-service/main.py`](../../src/api-service/main.py) |
| Race Agent | turns a question into tool calls over the same API functions; the lap gate is in the tools | [`src/api-service/agent.py`](../../src/api-service/agent.py) |
| Pipeline | collect → process → train → explain → publish, one container per step | [`src/data-collector`](../../src/data-collector), [`src/data-processor`](../../src/data-processor), [`src/model-trainer`](../../src/model-trainer) |
| Live runner | rebuilds the race so far with the training feature code and scores three models | [`scripts/live_runner.py`](../../scripts/live_runner.py) |
| Weekly retrain | refits after each race weekend and leaves a gated candidate | [`scripts/weekly_job.py`](../../scripts/weekly_job.py) |

## 3. Technical architecture

```mermaid
flowchart TB
  subgraph laptop[Laptop: docker compose / make]
    direction LR
    a0[artifacts<br/>dvc pull if missing] --> a1[api :8000] --> a2[frontend :8080<br/>nginx, /api -> api]
    p1[collector] --> p2[processor-prerace / -inrace] --> p3[trainer-prerace / -inrace]
  end

  subgraph github[GitHub]
    gha[Actions: lint, docker build,<br/>tests + coverage, e2e]
    main[main branch]
  end

  subgraph gcp[Google Cloud, project ac215-f1whylap, us-east1]
    cb[Cloud Build<br/>dvc pull, API tests, image]
    ar[(Artifact Registry<br/>whylap/demo, retrain, live)]
    run[Cloud Run service<br/>whylap-demo, 0-3 instances]
    gke[GKE whylap-k8s<br/>Deployment, 2+ pods, LoadBalancer]
    gcs[(GCS gs://ac215-f1whylap-data<br/>dvc/, live/, candidates/)]
    sched[Cloud Scheduler]
    vertex[Vertex AI custom job<br/>weekly retrain]
    planner[Cloud Run Job<br/>live planner]
    tasks[Cloud Tasks timers]
    runner[Cloud Run Job<br/>live runner]
    log[Cloud Logging + Monitoring<br/>4 alerts, dashboard]
  end

  main --> gha
  main --> cb --> ar --> run
  ar --> gke
  sched -->|Mon 09:00 UTC| vertex --> gcs
  sched -->|Mon 10:00 UTC| planner --> tasks
  tasks -->|race start - 45 min| runner --> gcs
  tasks -->|start - 40 min / + 5 h| gke
  gcs -->|mounted live/| run
  gcs -->|mounted live/| gke
  run --> log
  vertex --> log
```

| Concern | How | Where |
|---|---|---|
| One-command local start | `make up` = `docker compose up --build --wait`: `artifacts` restores the DVC files if missing, the api starts after it exits 0, the frontend after the api is healthy | [`docker-compose.yml`](../../docker-compose.yml), [`scripts/up.sh`](../../scripts/up.sh), [`scripts/ensure_artifacts.sh`](../../scripts/ensure_artifacts.sh) |
| Pipeline locally | compose profile `pipeline`: `make pipeline`, `make run` | [`docker-compose.yml`](../../docker-compose.yml) |
| CI | every push and PR: ruff + ESLint, every image builds, every suite with a 70% coverage floor, the API over HTTP with no secrets, Playwright in Chromium | [`.github/workflows/tests.yml`](../../.github/workflows/tests.yml), [TESTING.md](../guides/TESTING.md) |
| CD | merge to `main` → Cloud Build → Cloud Run | [`cloudbuild.yaml`](../../cloudbuild.yaml) |
| Kubernetes | Pulumi program: cluster, Secret, Deployment, Service, PodDisruptionBudget; `make k8s-up` / `make k8s-down` | [kubernetes.md](../guides/kubernetes.md), [`deploy/pulumi`](../../deploy/pulumi), [`k8s/`](../../k8s) |
| Race-day automation | weekly planner sets timers; timers start the runner and the cluster; the runner stops itself after the flag | [LIVE_AUTOMATION.md](../guides/LIVE_AUTOMATION.md) |
| Retraining | Vertex AI custom job, weekly; candidate + `gate.json`, promoted by a reviewed commit | [AUTO_RETRAIN.md](AUTO_RETRAIN.md) |
| Monitoring | one JSON line per event; data and model checks at every API start; 4 alerts | [monitoring.md](../guides/monitoring.md) |
| Data versioning | `.dvc` pointers in git, files in GCS | [data-versioning.md](../guides/data-versioning.md) |

The same image (root [`Dockerfile`](../../Dockerfile): API + built frontend in one container) runs on
Cloud Run and on GKE. Locally, compose runs the API and the frontend as two containers so the
frontend talks to the API exactly as a browser does, through `/api`.

## 4. Data flow

```mermaid
flowchart LR
  subgraph sources[Sources]
    ff1[FastF1<br/>2018-2025]
    of1[OpenF1 + Ergast<br/>2023 onwards, live]
  end
  raw[(raw/version<br/>7 tables per race)]
  proc[(processed/version<br/>prerace.parquet: driver x race<br/>inrace.parquet: driver x lap)]
  models[(models/version<br/>predictions, metrics, manifest)]
  packs[(explanations/<br/>SHAP pack per race x model)]
  artifacts[(data/artifacts<br/>.dvc pointers in git<br/>files in GCS)]
  image[[Container image<br/>Cloud Run / GKE]]
  page[Page]

  ff1 --> raw
  of1 --> raw
  raw -->|process_prerace.py<br/>process_inrace.py| proc
  proc -->|train.py, train_inrace.py,<br/>backtest.py| models
  models -->|regenerate_explanations.sh<br/>refit must reproduce to 1e-6| packs
  models -->|publish_artifacts.py, dvc add/push| artifacts
  packs --> artifacts
  artifacts -->|dvc pull in Cloud Build,<br/>COPY into the image| image
  artifacts -->|dvc pull by make up| local[[Local api container]]
  image --> page
  local --> page
```

Rules the flow keeps:

* **Time.** Every in-race prediction for a race comes from a model refit on strictly earlier races
  (expanding window). Features at lap *n* use only laps up to *n*.
* **Versions.** A version folder is never overwritten; a new model is a new folder and a new
  pointer. `data/artifacts/release.json` names what is served, with sha256 of every file.
* **Verification before serving.** The explain step refuses a pack that does not reproduce the
  published probabilities; Cloud Build runs the API tests on the real restored files; the API
  re-checks every file against its manifest and re-scores every model when it starts.
* **Live is the exception.** During a session the runner writes snapshot files to `live/` in the
  bucket (written elsewhere, swapped in whole); the API reads them through a mounted volume. No new
  image is needed for a live number.

## 5. Sequence diagrams

### 5.1 Opening a replay and stepping a lap

```mermaid
sequenceDiagram
  actor V as Viewer
  participant FE as Frontend
  participant API as API
  participant A as data/artifacts
  V->>FE: open /replay, pick 2024 R20
  FE->>API: GET /api/races
  API->>A: race_catalog.json
  FE->>API: GET /api/races/2024_20/laps?model_id=...
  FE->>API: GET /api/races/2024_20/track
  API-->>FE: lap list, track geometry
  V->>FE: Next lap (lap 9)
  FE->>API: GET /api/races/2024_20/laps/9?model_id=...
  API->>A: predictions.parquet (lap 9 rows only)
  API-->>FE: every car: position, gaps, tyres, win %, podium %
  FE->>API: GET /api/races/2024_20/explanation?lap=9&driver_id=sainz&model_id=...
  API->>A: explanations/2024-20-condlogit.json
  API-->>FE: plain sentences, factor bars (sum = change), technical lines
  FE-->>V: map, running order, curves, Why panel for lap 9
```

The page asks only for the lap it is on; nothing later is requested.

### 5.2 A question to the Race Agent during a replay

```mermaid
sequenceDiagram
  actor V as Viewer
  participant FE as Frontend (RaceChat)
  participant API as API /api/agent/query
  participant AG as Agent loop
  participant LLM as DeepSeek
  participant T as Tools
  V->>FE: "Why is Sainz the favourite now?"
  FE->>API: POST question + context {mode: simulatedLive, raceId: 2024_20, lap: 9}
  API->>AG: answer(question, context)
  AG->>AG: store gate = lap 9 for this request (ContextVar)
  AG->>LLM: system prompt, context note, question, tool schemas
  LLM-->>AG: call get_driver_explanation(2024_20, sainz, lap 9)
  AG->>T: run tool
  T->>T: lap 9 <= gate 9: allowed
  T-->>AG: SHAP pack for lap 9
  LLM-->>AG: call get_lap_snapshot(2024_20, lap 50)
  AG->>T: run tool
  T-->>AG: error: withheld, lap 50 not reached (visible through lap 9)
  LLM-->>AG: final answer (numbers from the tools)
  AG->>AG: wording check ("the model thinks" -> one rewrite)
  AG-->>API: answer + steps
  API-->>FE: answer, tool steps shown to the viewer
```

At most 6 LLM calls per question. Without `DEEPSEEK_API_KEY` the route answers 503 and the rest of
the app is unaffected.

### 5.3 A live race

```mermaid
sequenceDiagram
  participant S as Cloud Scheduler
  participant P as Live planner (Cloud Run Job)
  participant Q as Cloud Tasks
  participant R as Live runner (Cloud Run Job)
  participant O as OpenF1
  participant B as Bucket live/
  participant K as GKE (Cloud Build make k8s-up)
  participant API as API (Cloud Run, GKE)
  actor V as Viewer
  S->>P: Monday 10:00 UTC
  P->>O: sessions in the next 8 days
  P->>Q: three timers per race
  Q->>R: start - 45 min
  Q->>K: start - 40 min: cluster up
  loop every 15 s until the flag + 10 min
    R->>O: 8 timing endpoints
    R->>R: rebuild race so far with process_race, score 3 models
    R->>B: snapshot + track files, swapped in whole
  end
  V->>API: GET /api/live/snapshot
  API->>B: read mounted files
  API-->>V: odds, Why, commentary (stale after 3 min)
  R->>K: after the flag: cluster down
  Q->>K: start + 5 h: cluster down (backstop)
```

### 5.4 Retrain, release and deploy

```mermaid
sequenceDiagram
  participant S as Cloud Scheduler
  participant VX as Vertex AI job
  participant G as GCS candidates/
  actor M as Team member
  participant GH as GitHub
  participant CI as GitHub Actions
  participant CB as Cloud Build
  participant CR as Cloud Run
  S->>VX: Monday 09:00 UTC
  VX->>VX: settle check, collect, refit 3 models, gate (2024 win Brier within 5%)
  VX->>G: bundle + gate.json (production untouched)
  M->>G: read gate.json
  M->>GH: dvc add + push, PR with pointer files only
  GH->>CI: lint, build, tests, e2e on the PR
  M->>GH: merge to main
  GH->>CB: trigger
  CB->>CB: dvc pull, API tests on the real files, build image
  CB->>CR: deploy new revision
  CR->>CR: start-up checks: manifests, re-score every model
```

## 6. API contract

The API is read-only except for the agent's question route. Probabilities are fractions
(`0.309` = 30.9%). Race ids are `<season>_<round>` with a two-digit round (`2024_20`). Model ids
are the folder names in `data/artifacts` (`inrace-condlogit-f0f1-v0.4`, `original`, ...). Full
field-level contract: [frontend-data-contract.md](frontend-data-contract.md); interactive schema at
`/docs` on any running API.

| Group | Route | Returns |
|---|---|---|
| Operations | `GET /api/health` | status and which artifacts loaded |
| | `GET /api/checks` | result of the data and model checks run at start-up |
| | `GET /api/release` | the served release: models, versions, sha256 |
| Catalog | `GET /api/races` | every race with its capabilities (pre-race, replay, explained models) |
| | `GET /api/models` | served models with labels |
| | `GET /api/evaluation` | held-out metrics per model and baseline |
| One race | `GET /api/races/{race}/prerace` | pre-race forecast per driver, SHAP factors |
| | `GET /api/races/{race}/results` | official classification (the outcome) |
| | `GET /api/races/{race}/laps` | laps with predictions |
| | `GET /api/races/{race}/laps/{lap}` | every car at the end of one lap |
| | `GET /api/races/{race}/explanation?lap=&driver_id=&model_id=` | Why: sentences, factor bars, technical lines |
| | `GET /api/races/{race}/drivers/{driver}/probs` | one driver's win/podium by lap |
| | `GET /api/races/{race}/track`, `/track/events`, `/track/progress` | circuit geometry and car positions for the map |
| Drivers | `GET /api/drivers/{driver}/profile` | record before a race |
| Live | `GET /api/live/status`, `/snapshot`, `/history`, `/qualifying`, `/track`, `/track/head`, `/track/progress` | the session being collected now |
| Agent | `GET /api/agent/status` | configured or not, tool list |
| | `POST /api/agent/query` | `{question, context: {mode, raceId, lap, inRaceModelId, mlFamiliarity}, history}` → `{answer, steps}` |

| Status | Meaning |
|---|---|
| 200 | answer |
| 401 | deployed service without basic-auth credentials (local runs have no auth) |
| 404 | unknown race, lap, driver or model; no live session right now |
| 422 | malformed parameter (FastAPI validation) |
| 502 / 503 | Race Agent: LLM upstream failed / no API key configured; live: a live file could not be read |

## 7. Design decisions

| Decision | Why | Record |
|---|---|---|
| The API serves stored predictions; it does no inference for replays or pre-race | every number on a page is traceable to a commit and a file that was tested before deploy | [DECISIONS.md](DECISIONS.md) |
| Three in-race models shown side by side | no paired interval between them excludes zero | [MS3_LIVE_EXPERIMENT_RECORD.md](../modeling/MS3_LIVE_EXPERIMENT_RECORD.md) |
| Explanations come from the model's own additive parts (coefficients, shape functions, TreeSHAP) and are written by templates | an explanation an LLM paraphrases is no longer an explanation of the model | [INTERPRETABILITY_DESIGN.md](INTERPRETABILITY_DESIGN.md) |
| The spoiler gate is in the agent's tools, not its prompt | data the LLM never receives cannot leak | [`agent.py`](../../src/api-service/agent.py) |
| Live scoring reuses the training feature code | no train/serve skew; a whole race rebuild costs ~1 s against a 90 s lap | [LIVE_AND_REPLAY_DESIGN.md](LIVE_AND_REPLAY_DESIGN.md) |
| Retrained models are promoted by a person | the gate is in-sample: a tripwire, not a performance estimate | [AUTO_RETRAIN.md](AUTO_RETRAIN.md) |
| Cloud Run is the permanent address; GKE is started for race days and demos | GKE costs money while it exists; Cloud Run scales to zero | [kubernetes.md](../guides/kubernetes.md) |
| Local start needs Docker and a Google login, nothing else | the app's data is 450 MB of versioned files that cannot live in git | this document, §3 |

## 8. Code organization

Frontend, backend, data science and deployment are separate folders with their own dependencies,
their own container, and their own tests. They meet only through files with a contract (the
published artifacts) or over HTTP (the API).

```
ac215_F1WhyLap/
├── frontend/                  FRONTEND  React 19 + Vite, served by nginx (Dockerfile, nginx.conf)
│   ├── src/pages/             one file per screen (Overview, PreRace, SimulatedLive = Race Replay, Live, Agent, Settings, Evaluation, DataPage)
│   ├── src/components/        charts, track map, Why panel (Explanations.jsx), chat (RaceChat.jsx), commentary
│   ├── src/data/api.js        the only file that calls the API
│   ├── src/data/*.test.js     unit tests (Vitest)
│   └── e2e/                   browser tests (Playwright)
├── src/api-service/           BACKEND  FastAPI: main.py (routes), agent.py (Race Agent and its tools),
│   │                          checks.py (start-up data and model checks), monitoring.py (JSON logs, /api/metrics)
│   ├── tests/                 unit, integration and system tests on the real artifacts (pytest markers)
│   └── integration_tests/     the API over HTTP on synthetic data, no secrets (runs on every pull request)
├── src/data-collector/        DATA SCIENCE  FastF1 / OpenF1 collection, live session tables
├── src/data-processor/        DATA SCIENCE  features per race (pre-race) and per lap (in-race)
├── src/model-trainer/         DATA SCIENCE  training, expanding-window backtest, sweeps, W&B tracking,
│   └── explain/               SHAP explanations (scores.py per model, shap_view.py factors and sentences)
├── research/                  DATA SCIENCE  experiments outside the served pipeline (sequence model, in-race dynamics)
├── data/artifacts/            CONTRACT  published model outputs: .dvc pointers in git, files in GCS
├── scripts/                   PIPELINE JOBS  weekly retrain, live runner and planner, publish, explain, make up (scripts/README.md)
├── docker-compose.yml         LOCAL  artifacts -> api -> frontend; pipeline steps under the `pipeline` profile
├── Dockerfile                 DEPLOY  one image: API + built frontend (Cloud Run and GKE)
├── cloudbuild*.yaml           DEPLOY  Cloud Build: app image and deploy, retrain image, k8s up
├── k8s/, deploy/pulumi/       DEPLOY  Kubernetes manifests and the Pulumi program that applies them
├── deploy/                    DEPLOY  Vertex AI job specs, live automation setup, local artifacts image
├── .github/workflows/         CI/CD  tests.yml (lint, image builds, tests with coverage, end-to-end), deploy.yml (deploy on merge), retrain.yml (retrain on a training code change)
└── docs/                      guides/ (run, deploy, test, operate), design/, modeling/ (experiments), evidence/ (README.md is the index)
```

| Rule | How it is kept |
|---|---|
| The frontend never computes or invents a prediction | it only calls `src/data/api.js`; the data contract is [frontend-data-contract.md](frontend-data-contract.md) |
| The backend does no training and imports no training code | the API reads published files; the two trainer modules it needs at request time (`explain/render.py`, `explain/shap_view.py`, standard library only) and `driver_profile.py` (pandas) are loaded by path, not installed with the trainer's dependencies |
| Data science code does not know about HTTP | the pipeline writes versioned files (`raw/`, `processed/`, `models/`); `make publish` turns a model version into an artifact the API can serve |
| Each Python package is its own uv project | `pyproject.toml` + `uv.lock` per folder under `src/`, one Dockerfile each; no shared virtual environment |
| One place for secrets | environment variables (`.env` locally, never committed; Cloud Run env and a Kubernetes Secret in the cloud) |
