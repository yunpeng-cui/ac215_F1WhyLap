# Testing

Every suite runs on every push and every pull request, by
[`.github/workflows/tests.yml`](../../.github/workflows/tests.yml). Since MS5 the floor is **70%
of lines per package** (it was 50% at MS4), and the exposed API has an integration suite that
needs no credentials, so it runs on every pull request without exception.

| suite | tests | coverage, MS4 | coverage, MS5 | floor |
|---|---|---|---|---|
| `src/data-collector` | 172 | 53.6% | **83.2%** | 70% |
| `src/data-processor` | 90 | 55.3% | **93.1%** | 70% |
| `src/model-trainer` | 419 | 65.7% | **73.5%** | 70% |
| `src/api-service` — real artifacts (`tests/`) | 85 | 74.7% | **79.3%** | 70% |
| `src/api-service` — HTTP integration, no secrets (`integration_tests/`) | 44 | — | **79.3%** | 70% |
| `scripts/` (retrain and live-automation images) | 76 | not measured | 25.9% (reported) | — |
| `frontend` | 34 | not counted | not counted | — |
| `frontend/e2e` (browser) | 17 | not counted | not counted | — |

The MS4 column is read off CI run 45915200803 (commit `3a3d0b3`, in
[`evidence/ms4-testing/06_ci_runs.log`](../evidence/ms4-testing/06_ci_runs.log)). The MS5 column is
read off CI run 49156744392 on `main` (2026-12-13, commit `d3ee110`): its result lines and a
screenshot of the run are in [`evidence/ms5-testing`](../evidence/ms5-testing/README.md). The figures
per module further down this page were measured with the same commands when the MS5 tests were
written (2026-12-11) and can differ from that run by a few tenths of a point. Eight tests of the
retrain gate's floor rule were merged after that run (`test_retrain_gate.py`, 15 to 23 tests), so the
trainer suite now has 427 tests and the `scripts` job 84.

## What MS5 added

| MS5 requirement | How it is met |
|---|---|
| Unit tests across every container, in GitHub Actions | `packages` matrix (collector, processor, trainer images), `api-service` and `api-integration` (API image), `frontend` (frontend image), and a new `scripts` job for the code the retrain and live-automation images run (`scripts/`). |
| Integration tests on the exposed API on every pull request | New `api-integration` job: `src/api-service/integration_tests/` starts the real service with uvicorn and calls every route over HTTP against a synthetic artifact tree. No `GCP_SA_KEY`, so it can never be skipped. |
| At least 70% line coverage for API and backend | `COVERAGE_FLOOR` raised from 50 to 70 in CI and in `make test-cov`; every package and the API integration suite pass it (table above). |
| Document which functions and modules lack tests | [Modules and functions without tests](#modules-and-functions-without-tests), below. |

New test files: `src/api-service/integration_tests/` (`conftest.py`, `fixture_data.py`,
`test_http_api.py`), `src/data-collector/tests/test_collector_pipelines.py` (with
`fake_sources.py`), `src/data-processor/tests/test_processor_entrypoints.py`,
`src/model-trainer/tests/test_trainer_entrypoints.py` and `src/model-trainer/tests/test_retrain_gate.py`.

**Local coverage reads higher than CI, and CI is the one to believe.** `data-collector` measures
55.7% on this laptop against 53.6% on a runner, and `api-service` 76.0% against 74.7%. In both
cases the difference is credential-loading branches — in `openf1_client.py` and `agent.py` —
that execute only because an untracked `.env` exists on the machine. Quoting the local number
would be quoting coverage that only one computer in the world can reproduce.

The floor is enforced **per package** rather than on an aggregate. An aggregate lets a large,
well-tested package carry a small untested one; this repository has exactly that shape, with
`model-trainer` nearly three times the size of `data-collector`, so before this work the
aggregate read 66% while `data-collector` sat at 41.6%.

## Tools

| | |
|---|---|
| Python test runner | **pytest** |
| Python coverage | **pytest-cov** / coverage.py, configured by [`.coveragerc`](../../.coveragerc) |
| Frontend unit | **Vitest** with jsdom |
| Browser end-to-end | **Playwright** driving Chromium |
| Lint | **ruff** (Python: `check` + `format --check`), **ESLint** (frontend) |
| CI | **GitHub Actions** |

Each of the four Python packages is its own `uv` project with its own lock file, so each is
installed and run separately — `uv sync --frozen` then `uv run pytest`. The CI matrix mirrors
that rather than flattening it, because a single shared environment would test a dependency set
no container actually ships.

## What is measured, and what is not

`.coveragerc` omits the test files themselves. A test file is nearly fully covered by definition
— it is the code being executed — so including the suite in its own measurement inflates the
number by exactly the amount of test code written. Measured both ways on the same commit (locally, so
comparable with each other rather than with the table above), `api-service` reads 81% with its
suite counted and 76% without; `data-collector` reads 57% and 41.6%. The second number is the one reported here and the one CI enforces, and it is the one
that put `data-collector` under the floor and prompted the tests that now carry it over.

Branch coverage is on (`branch = True`): a line that only ever runs down one side of an `if` is
half-tested, and statement coverage cannot say so.

## The levels

They are separated by **pytest markers**, so each can be run on its own, and live in the package
whose dependencies they need.

### Unit — unmarked, the default

One function or class, with inputs the test builds. No network, no artifacts, no clock.

Most of the 626 are these. Examples worth reading:

- `src/data-processor/tests/test_process_inrace.py` — the feature contract, column by column.
- `src/model-trainer/tests/test_weekly_job.py` — which races the scheduled loop offers the
  collector, including the regression where a race deferred one week was deferred for ever.
- `src/data-collector/tests/test_collect_cli.py` — retry behaviour, and whether a lap ran under a
  safety car, judged on its own clock rather than its lap number.
- `src/api-service/tests/test_api.py` — one endpoint at a time against known inputs.

### Integration — `-m integration`

Two or more components meeting, with real code on both sides.

`src/data-collector/tests/test_integration_live_to_features.py` is the one that matters: a real
`SessionStore` is filled with the rows OpenF1 would send during a race, `live_tables.build_tables`
turns them into the batch collector's layout, and `process_inrace.process_race` turns *those* into
the 23 features the model reads.

Both sides were already unit-tested, and both suites built their own inputs — so nothing had ever
executed the join between them. That join is the whole of ADR-012: a race in progress must reach
the model through the same code that produced every row it was trained on. A column renamed on
one side of it breaks only during a race.

```bash
make test-integration
```

### API integration over HTTP — `src/api-service/integration_tests/`

The exposed API, started for real and called the way a browser calls it. `conftest.py` builds a
small artifact tree in a temporary folder (`fixture_data.py`: two races, four drivers, six laps,
an explanation pack, a replay track and a live session in progress, in the same file names,
columns and JSON layout `main.py` reads), points `main.py` at it through the usual `WHYLAP_*`
variables, and starts uvicorn on a free localhost port. `test_http_api.py` then calls every
route with httpx: health and the Kubernetes probe, the demo password, the catalog and its
filters, both model registries, pre-race forecasts and scores, replay laps and probability
history, race dynamics, replay tracks and their time slices, explanations, driver profiles, every
live endpoint, evaluation, the data and model checks, the Race Agent (with a scripted language
model, as in `test_agent.py`), the SPA fallback and the JSON 404 for an unknown `/api` path.

Why it exists next to the real-artifact suite rather than instead of it: the real-artifact suite
needs `GCP_SA_KEY`, and without the secret its job is skipped, which would leave a pull request
with no API test at all. This one needs nothing, so it always runs. The expected values come
from the fixture, so a failure names a change in behaviour rather than a change in the data.

Two things are replaced, and only two: OpenF1's session calendar (a call to the public internet)
and the language model behind the Race Agent. uvicorn runs in a thread of the pytest process so
that coverage.py measures the running server.

It runs in a process of its own (`pytest integration_tests`), because `main.py` reads its paths
at import time and `tests/` imports it with the real ones. `pyproject.toml` sets
`testpaths = ["tests"]`, so a bare `pytest` still means the real-artifact suite.

```bash
make test-api-integration
```

### System — `-m system`

A whole journey through the running service, called in the order a page calls it, each request
built from the previous response.

`src/api-service/tests/test_system_user_flows.py` covers the Replay journey (catalog → lap
manifest → one lap → the Why panel), the Live page opening with no session running, and the
operator's `/api/checks`. A race id the catalog offers but the lap endpoint rejects passes every
unit test and fails here.

These run against the **real restored artifacts**, not fixtures. `dvc pull` is a prerequisite,
exactly as it is for the deploy, because "the page works when the data is there" is the claim
being tested.

```bash
make test-system
```

### End-to-end — Playwright, in a real browser

`frontend/e2e/`, fourteen specs driving Chromium through the pages a viewer actually uses.

Served the way the deploy serves it: `npm run build` produces `dist/`, and the **API serves that
bundle itself** on one origin, which is what `FRONTEND_DIST` in `main.py` is for. Driving the
Vite dev server and its `/api` proxy instead would be testing a shape that is never shipped, and
would hide anything the production build does differently from the dev transform.
`playwright.config.js` does the build, starts uvicorn on port 8111 and waits for `/api/health`,
so one command covers production build, real API, real restored artifacts, real browser.

Port 8111 rather than 8000, and `reuseExistingServer: false`: a server already listening is a
server whose `dist/` was built from other code, and silently testing that is the one failure
this level exists to prevent.

What only a browser can see:

- **The bundle boots at all.** A component that throws during render, or a build whose API base
  URL is wrong, produces a page that looks structurally perfect and is empty. Every spec also
  fails on any uncaught exception in the page and on any 5xx behind it — `e2e/fixtures.js`
  attaches that check automatically rather than leaving it to be opted into.
- **A deep link.** `/replay` typed into the address bar never touches the client router; it works
  only because the API's catch-all returns `index.html`. Break the static mount and every spec
  that navigates by clicking still passes.
- **The replay journey.** Pick a race, step a lap, and the lap counter, the rail's top five and
  the full timing tower must all agree — three separate requests, each built from the one before.
- **Layout that is load-bearing.** The rail is `position: sticky` above 1180px and static below.
  Whether sticky *takes effect* depends on `align-items: start` three rules away: an element
  stretched to its container's height has nothing to stick within, so the CSS reads correct and
  the rail scrolls away anyway. Only a browser computes that.
- **What the page tells the agent.** The API's tool layer refuses anything past `context.lap` —
  but for *the lap the page sent*. A page sending a stale lap is gated perfectly against the
  wrong number, and every server test still passes. The spec steps two laps and asserts the
  outgoing request carries lap 2 and the gated mode, with the agent stubbed so the assertion is
  about the request rather than about a sentence that varies per run.

```bash
make data-pull          # the artifacts, as for the system tests
npm --prefix frontend run e2e:install   # once per machine: the Chromium build, ~130 MB
make test-e2e
```

A failure leaves a trace, a screenshot and a video under `frontend/e2e-results/`, uploaded by
CI as a run artifact. `npx playwright show-trace <path>` replays it step by step.

### Frontend unit

`frontend/src/data/*.test.js`, run by Vitest. Logic rather than pixels: the replay clock and lap
arithmetic, the deterministic commentary layer that the page falls back to when the language
model is slow or wrong, and `agentContext` — the client half of the limit that keeps the agent
honest. The API's tool layer refuses anything past the lap *this object carries*, so sending the
wrong lap gates correctly against the wrong number, which is indistinguishable from not gating.

## Running them

```bash
make data-pull      # once: the api-service, system and browser tests read real artifacts
make test           # every Python suite, plus the frontend unit tests
make test-cov       # the same, with the 70% floor CI enforces
make test-api-integration   # the API over HTTP on synthetic data: no data-pull, no credentials
make test-scripts-cov       # coverage of scripts/ (retrain + live-automation), reported only
make test-e2e       # the browser suite (see the one-off install above)
```

One package at a time:

```bash
cd src/data-collector && uv run pytest -q
cd src/model-trainer  && uv run pytest -q
cd src/data-processor && uv run pytest -q

# api-service needs to be told where the explanation packs are. They are DVC-tracked inside the
# repository; the default points at a directory beside it, which exists on a laptop and in no
# clean checkout.
cd src/api-service && WHYLAP_EXPLANATION_ROOT=$PWD/../../data/artifacts/explanations uv run pytest -q

cd frontend && npm run test:run     # or `npm test` to watch
```

One test, with output:

```bash
cd src/api-service && uv run pytest tests/test_api.py::test_catalog_uses_real_prerace_artifact -q -s
```

Coverage for one package, with the uncovered lines listed:

```bash
cd src/data-collector
uv run pytest tests --cov=. --cov-config=../../.coveragerc --cov-report=term-missing
```

## What CI does

Nine jobs, on every push and pull request, defined in
[`.github/workflows/tests.yml`](../../.github/workflows/tests.yml):

1. **`lint`** — `ruff check` and `ruff format --check` over `src/` (ruff 0.17.0, the same version
   and `[tool.ruff]` settings as the pre-commit hook), then ESLint over `frontend/`
   (`npm run lint`, rules in `frontend/eslint.config.js`). Ruff findings show up as annotations on
   the pull request's diff. Fix locally with `uvx ruff@0.17.0 check --fix src && uvx ruff@0.17.0
   format src`, and `cd frontend && npm run lint`.
2. **`docker build`** — `docker compose --profile pipeline build`: every image in
   `docker-compose.yml` (the pipeline steps, the API, the frontend) must build. Nothing is pushed; deploying stays with Cloud
   Build. Needs no credentials.
3. **`packages`** — a matrix over `data-collector`, `data-processor`, `model-trainer`. These need
   no credentials and no data: their tests build their own inputs. `fail-fast` is off so one
   failing package does not hide the others.
4. **`api-service (HTTP integration, no secrets)`** — new in MS5. Starts the API with uvicorn
   against the synthetic artifacts in `integration_tests/` and calls every route over HTTP. Needs
   no credentials, so it runs on every pull request, and it carries the same 70% floor.
5. **`scripts (retrain + live-automation images)`** — new in MS5. Runs the tests that exercise
   `scripts/` (in the trainer and collector environments, which is what that code imports) with
   coverage measured on `scripts/` and written to the run summary. Reported, not enforced; see
   [Modules and functions without tests](#modules-and-functions-without-tests).
6. **`api-service`** — restores the DVC artifacts, then runs the suite. See below.
7. **`frontend`** — Vitest, then a production `vite build`, because a suite that passes against
   code that does not compile is not a gate.
8. **`e2e (browser)`** — restores the artifacts, installs Chromium, and runs Playwright, which
   builds the bundle and starts the API itself. Same credential requirement as `api-service`:
   there is no page worth testing without the predictions behind it. The HTML report, carrying
   the trace, screenshot and video of anything that failed, is uploaded as a run artifact.
9. **`summary`** (`all tests`) — a table of every job's result and one status to require in
   branch protection. It fails if lint, build, the packages, the API integration suite, the
   scripts job or the frontend fail, or if
   `api-service` / `e2e` fail (skipped is allowed when `GCP_SA_KEY` is not set).

Each test job fails on `--cov-fail-under=70` (`COVERAGE_FLOOR`, raised from 50 for MS5) and uploads `coverage.xml` and `junit.xml` as run
artifacts, so a failing run is readable without reproducing it.

**After the tests, on `main`: deploy.** A second workflow,
[`.github/workflows/deploy.yml`](../../.github/workflows/deploy.yml), starts when this one has
finished green for a push to `main`. It builds the release image once and deploys it to every
platform that is on (Cloud Run, and the GKE cluster while one is up), then checks the rollout from
the runner. A failing test job therefore stops the deploy; before MS5 Cloud Build deployed every
push to `main` without waiting for these jobs. Details: [deployment.md](deployment.md).

**On `main`, when the training code changed: retrain.** A third workflow,
[`.github/workflows/retrain.yml`](../../.github/workflows/retrain.yml), starts on a push that touches the
trainer, the processor, the retrain scripts or `Dockerfile.retrain`. It runs the trainer suite
again (the gate's own tests among them) and only then builds the training image and starts the
retrain job. Details: [ml-workflow.md](ml-workflow.md).

### The credential CI needs, and what it can do

24 of the 65 api-service tests, and all 14 browser tests, read the DVC-tracked artifacts - real
predictions, explanation packs, the processed table. Restoring them needs read access to
`gs://ac215-f1whylap-data`, which means a service-account key in a repository secret named
`GCP_SA_KEY`.

**This is configured.** The identity is `whylap-ci-reader@ac215-f1whylap.iam.gserviceaccount.com`,
and it holds exactly one role: `roles/storage.objectViewer`, bound **on that bucket** rather than
at project level. It can read the artifacts and nothing else - it cannot write to the bucket,
cannot see any other bucket, and has no permission anywhere else in the project. The pipeline's
own account (`whylap-pipeline`, `objectAdmin`) is the one that writes, and it is deliberately not
the one CI holds: a key in a repository secret is a key on every runner that builds a branch.

**If the secret is absent, the `api-service` and `e2e` jobs skip themselves** and annotate the run
saying so, rather than running a crippled version and reporting a coverage figure for a third of
the service. The other three packages and the frontend unit tests still run and still enforce
their floors. To rotate it:

```bash
gcloud iam service-accounts keys create key.json \
  --iam-account=whylap-ci-reader@ac215-f1whylap.iam.gserviceaccount.com
gh secret set GCP_SA_KEY --repo yunpeng-cui/ac215_F1WhyLap < key.json
rm key.json

# then retire the previous one, which is still valid until it is deleted
gcloud iam service-accounts keys list \
  --iam-account=whylap-ci-reader@ac215-f1whylap.iam.gserviceaccount.com
```

Setting the secret needs **admin** on the repository, which is a different permission from being
able to push to it.

## Things these tests have caught

Worth recording, because the argument for a test is what it found rather than what it covers.

- **`QualiGapPct` was capped differently in two places.** The processor clips it at 7 — the
  ceiling under which every training row was produced — and the live entry list clipped it at
  10.0, with a comment claiming the two matched. A car qualifying between those numbers reached
  the model with a feature value outside anything it had seen, and nothing reported it.
  `test_entry_list.py::test_the_quali_gap_cap_matches_the_one_the_model_was_trained_under` is the
  first thing that compared them; the cap is now 7 on both sides.
- **`manifest.rows` / `manifest.races` went stale after the 2025-2026 publish.** `/api/checks`
  reported all three in-race models broken immediately after a deploy, which is what that
  endpoint is for.
- **Both test jobs reported success while running nothing.** `api-service` and `e2e` finished in
  six and five seconds with every real step skipped, on a repository that had the credential.
  `${{ secrets.X }}` interpolates literally into a `run` block, and a service-account key holds a
  value with spaces in it, so `[ -n "..." ]` was handed a dozen words and answered
  `[: too many arguments` — a false condition, the else branch, exit 0. Nothing on the run page
  said so; the giveaway was that five seconds cannot install a browser. The secret now arrives
  through `env:`, and each job states in the run summary which branch it took. The moment the
  jobs actually ran, they failed — twice, for unrelated real reasons. A suite that does not run
  is not a passing suite, and it shows the same green tick.
- **The commentary feed and the chat share the agent endpoint, and nothing checked they share
  its limits.** Found because a browser spec stubbed `/api/agent/query` and caught the feed's
  request as well as its own. `RaceChat`'s comment says the two must send the same context — a
  feed gated more loosely would be the way to ask for what the chat is refused — and that is now
  asserted for every request the page makes, not just the one the test typed.
- **One car missing from a typed grid crashed the whole entry list.** Found by MS5's
  `test_collector_pipelines.py`. `entry_list.build` reports cars without a grid position in a
  `noGridPosition` warning, but it never got there: the grid column is a nullable integer, so for
  the missing car `GridPosition == 0` is `<NA>` rather than `False`, and `.astype(int)` stopped
  the build with `cannot convert NA to integer`. On a race Saturday that is a typo in `--grid`
  taking the live entry list down. Fixed with `fillna(False)` on that comparison; the test
  `test_entry_list_build_joins_identity_grid_quali_and_form` holds it.
- **A race deferred one week was deferred for ever.** 2026 round 19 was correctly refused twice
  while a stewards' decision settled; the scheduled loop then asked only for the newest race and
  never looked back. `test_weekly_job.py` now holds the catch-up behaviour still.

## Known gaps

Stated rather than left to be discovered:

- **The FastF1 and Ergast calls themselves are not exercised.** Since MS5, `collect.py`,
  `collect_sessions.py`, `collect_openf1.py` and `entry_list.py` are run end to end against a fake
  OpenF1 and a fake Ergast (`tests/fake_sources.py`), so everything around the network call is
  tested; the call is not, because testing it would mean asserting that a mock was called.
- **The frontend's components have no isolated render tests.** They are exercised end to end by
  the browser suite, which is the better check for this app, but there is nothing in between: a
  component cannot be driven through its props without standing up the whole page. The brief
  puts the coverage floor on the API and backend, and that is where the measured effort went.
- **One browser, two viewports.** Chromium at 1440 and 1024 wide. Firefox, WebKit and a phone
  viewport are a `projects` entry away in `playwright.config.js` and are not currently run;
  nothing in the suite would catch a bug specific to Safari.
- **The browser suite does not exercise a real language model.** The agent is stubbed, so the
  assertion is about the request the page sends - the half the server cannot check. That the
  server then refuses a future lap is covered by `test_agent.py` and the system tests; no single
  test spans both halves.
- **`src/api-service/agent.py` is at 76.9%** with real artifacts (63.9% in the synthetic HTTP suite), with the uncovered part being the branches that need
  a live language-model response. The tool layer's gate — the part that matters — is covered by
  `test_agent.py` and by the system tests.
- **Nothing tests the Kubernetes manifests, the Pulumi program or the deploy workflow.** They are
  exercised by deploying. The deploy scripts (`deploy/platforms.sh`, `deploy/run_build.sh`) were
  run against a stand-in `gcloud` while they were written, and the stand-in had `python3` where
  Cloud Build's image has none: the first real deploy failed on that, the second was green.

## Modules and functions without tests

Generated from the MS5 coverage runs (`coverage json`, function by function), and listed so that
nobody has to discover them. "No test" means no line of the function runs under any suite.

### API and backend packages (floor enforced)

| module | coverage | functions with no test | why |
|---|---|---|---|
| `api-service/agent.py` | 76.9% real / 63.9% synthetic | `chat` (the DeepSeek HTTP call), parts of `dsml_tool_calls`, `RaceAgent._say_it_directly` | Need a live language-model response; the tests replace `chat` with a scripted model. The tool layer and its lap gate are covered. |
| `api-service/checks.py` | 78.0% | `main` (CLI), `run_in_background`, `sha256_file` | The CLI and the startup thread; the checks themselves are covered through `/api/checks`. |
| `api-service/main.py` | 87.3% | `_openf1` | Builds the real OpenF1 client; the integration suite replaces it with a fake calendar. |
| `data-collector/openf1_client.py` | 59.1% | `OpenF1Client._fetch_token`, `session_key`, most of `load_env` | The OAuth token exchange and `.env` loading need real credentials. Retry and rate-limit logic is covered. |
| `data-collector/live_session.py` | 70.0% | `follow`, `main`, `location_window`, `SessionStore.drain` | The live polling loop against OpenF1 during a session. The store and its tables are covered. |
| `data-collector/collect_openf1.py` | 87.8% | `ergast_round`, `ergast_rounds` | Thin wrappers around the FastF1 Ergast client (network); replaced by fakes in tests. |
| `data-collector/collect_ergast_prerace.py` | 94.6% | `rounds_of` | Same: an Ergast schedule call. |
| `data-processor/live_track.py` | 78.8% | most of `find_centreline` | Fitting a centre line from live positions; the replay equivalent in `build_replay_track.py` is covered. |
| `model-trainer/train_prerace.py` | 35.4% | `train`, `evaluate`, `calibration`, `grid_rate_baseline`, `run_checks`, `main` | The **frozen** pre-race trainer (prerace-v0.2). The deployed protocol is `train_prerace_expanding.py`; the frozen path is kept for reproducing v0.2. |
| `model-trainer/train_prerace_expanding.py` | 71.0% | `main`, `report`, `summarise`, `select`, `select_robustness`, `validation_score`, `calibration`, `row_metrics` | The CLI and reporting around the expanding-window fit; the fit, features and per-race scoring are covered. |
| `model-trainer/backtest.py` | 73.9% | `main`, `summarise`, `lambdarank_factory` | CLI and console summary; `run`, the metrics and the race-weighted Brier are covered. |
| `model-trainer/prerace_shap.py` | 62.0% | `shap_frame`, `importance` | Batch SHAP export for the pre-race models. |
| `model-trainer/explain/shap_view.py` | 71.5% | `prerace_plain`, `_join` | Pre-race sentences; covered indirectly in the API suites. |
| `model-trainer/sweep.py` | 0% | all | W&B hyper-parameter sweep driver (research tooling, needs a W&B account). |
| `model-trainer/run_prerace_nn_experiment.py` | 0% | all | MS3 research experiment, not part of the served pipeline. |
| `model-trainer/run_prerace_rf_experiment.py`, `run_prerace_lgbm_experiment.py` | ~30% | `run`, `main` and their helpers | MS3 research experiments; their packaging contract is tested, the full runs are not. |

### `scripts/` (reported, not enforced)

`scripts/` is the code the retrain image (`Dockerfile.retrain`) and the live-automation jobs run,
plus one-off operator tooling. It is measured by the `scripts` CI job at **25.9%** overall. The
race-day and retraining paths are the tested part:

| module | coverage | notes |
|---|---|---|
| `live_auto.py` | 85.3% | Race-day runner: start, stop rules, bucket lock, heartbeat. |
| `gcp_rest.py` | 82.2% | Cloud Tasks / Cloud Build / Cloud Storage calls, against a mock transport. Untested: `metadata_token` (needs the GCP metadata server). |
| `live_planner.py` | 69.9% | Weekly planner. Untested: `main`. |
| `race_ready.py` | 54.7% | Settled-result check; the network fetches are not tested. |
| `retrain_job.py` | 52.6% | The publish gate, both rules (`compare` for the 5% tripwire, `floor_check` for the floor against the leader rule, `race_brier`, `score_bundle`), and the cut (`resolve_auto`, `already_trained_to`) are tested (`test_retrain_gate.py`); `main`, `upload` and `pull_processed` (DVC and GCS) are not. |
| `live_runner.py` | 35.1% | `auto` mode and the stop rules are tested; the live polling loop and the model refit are not. |
| `weekly_job.py` | 23.1% | Catch-up logic tested; `main` (runs collectors and the retrain) not. |
| `backfill_replay_assets.py`, `backtest_job.py`, `collect_job.py`, `compare_configs.py`, `compare_sources.py`, `explain_race.py`, `merge_processed.py`, `monitoring_config.py`, `publish_artifacts.py`, `publish_backtest.py`, `publish_inrace_release.py`, `release_manifest.py`, `summarise_sweeps.py` | 0% | Operator tools run by hand or by a one-off Cloud Build/Vertex job ([scripts/README.md](../../scripts/README.md) says which is which). |

### Not measured at all

- **Frontend components** (`frontend/src`): exercised by the 17 Playwright tests and the Vitest
  unit tests of the data layer; no line coverage is collected. The brief makes this optional.
- **Infrastructure**: `k8s/`, `deploy/pulumi/`, the shell scripts in `deploy/` and `scripts/*.sh`,
  `cloudbuild*.yaml` and the workflows themselves. Exercised by deploying, not by a test.
