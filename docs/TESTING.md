# Testing

612 tests across five suites, run on every push and every pull request by
[`.github/workflows/tests.yml`](../.github/workflows/tests.yml).

| suite | tests | coverage | floor |
|---|---|---|---|
| `src/model-trainer` | 342 | **65.7%** | 50% |
| `src/data-processor` | 67 | **55.3%** | 50% |
| `src/data-collector` | 116 | **53.6%** | 50% |
| `src/api-service` | 65 | **76.0%** (measured locally — see below) | 50% |
| `frontend` | 22 | not counted | — |

The first three figures are read off a CI run, not a laptop, because they are the ones that are
reproducible. `api-service` is measured locally: without the `GCP_SA_KEY` secret CI skips that
job, so there is no CI figure to quote for it yet.

**Local coverage can read higher than CI.** `data-collector` measures 55.7% here and 53.6% on a
runner, and the 19 statements are credential-loading branches in `openf1_client.py` that execute
only because an untracked `.env` exists on the machine. Where the two disagree the CI number is
the one to believe.

The floor is enforced **per package** rather than on an aggregate. An aggregate lets a large,
well-tested package carry a small untested one; this repository has exactly that shape, with
`model-trainer` nearly three times the size of `data-collector`, so before this work the
aggregate read 66% while `data-collector` sat at 41.6%.

## Tools

| | |
|---|---|
| Python test runner | **pytest** |
| Python coverage | **pytest-cov** / coverage.py, configured by [`.coveragerc`](../.coveragerc) |
| Frontend | **Vitest** with jsdom |
| CI | **GitHub Actions** |

Each of the four Python packages is its own `uv` project with its own lock file, so each is
installed and run separately — `uv sync --frozen` then `uv run pytest`. The CI matrix mirrors
that rather than flattening it, because a single shared environment would test a dependency set
no container actually ships.

## What is measured, and what is not

`.coveragerc` omits the test files themselves. A test file is nearly fully covered by definition
— it is the code being executed — so including the suite in its own measurement inflates the
number by exactly the amount of test code written. Measured both ways on the same commit,
`api-service` reads 81% with its suite counted and 76% without; `data-collector` reads 57% and
41.6%. The second number is the one reported here and the one CI enforces, and it is the one
that put `data-collector` under the floor and prompted the tests that now carry it over.

Branch coverage is on (`branch = True`): a line that only ever runs down one side of an `if` is
half-tested, and statement coverage cannot say so.

## The three levels

They are separated by **pytest markers**, so each can be run on its own, and live in the package
whose dependencies they need.

### Unit — unmarked, the default

One function or class, with inputs the test builds. No network, no artifacts, no clock.

Most of the 612 are these. Examples worth reading:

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

### Frontend

`frontend/src/data/*.test.js`, run by Vitest. Logic rather than pixels: the replay clock and lap
arithmetic, the deterministic commentary layer that the page falls back to when the language
model is slow or wrong, and `agentContext` — the client half of the limit that keeps the agent
honest. The API's tool layer refuses anything past the lap *this object carries*, so sending the
wrong lap gates correctly against the wrong number, which is indistinguishable from not gating.

## Running them

```bash
make data-pull      # once: 24 api-service tests read real artifacts
make test           # every suite, including the frontend
make test-cov       # the same, with the 50% floor CI enforces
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

Four jobs, on every push and pull request:

1. **`packages`** — a matrix over `data-collector`, `data-processor`, `model-trainer`. These need
   no credentials and no data: their tests build their own inputs. `fail-fast` is off so one
   failing package does not hide the others.
2. **`api-service`** — restores the DVC artifacts, then runs the suite. See below.
3. **`frontend`** — Vitest, then a production `vite build`, because a suite that passes against
   code that does not compile is not a gate.
4. **`summary`** — one status to require in branch protection.

Each job fails on `--cov-fail-under=50` and uploads `coverage.xml` and `junit.xml` as run
artifacts, so a failing run is readable without reproducing it.

### The one thing CI needs that is not in the repository

24 of the 65 api-service tests read the DVC-tracked artifacts — real predictions, explanation
packs, the processed table. Restoring them needs read access to
`gs://ac215-f1whylap-data`, which means a service-account key in a repository secret named
`GCP_SA_KEY`.

**Without it the `api-service` job skips itself** and annotates the run saying so, rather than
running a crippled version and reporting a coverage figure for a third of the service. The other
three packages and the frontend still run and still enforce their floors. To turn it on:

```bash
gcloud iam service-accounts keys create key.json \
  --iam-account=<reader>@ac215-f1whylap.iam.gserviceaccount.com
# GitHub → Settings → Secrets and variables → Actions → New repository secret
#   name: GCP_SA_KEY     value: the contents of key.json
rm key.json
```

A read-only account is enough; nothing in CI writes to the bucket.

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
- **A race deferred one week was deferred for ever.** 2026 round 19 was correctly refused twice
  while a stewards' decision settled; the scheduled loop then asked only for the newest race and
  never looked back. `test_weekly_job.py` now holds the catch-up behaviour still.

## Known gaps

Stated rather than left to be discovered:

- **`collect.py` and `collect_sessions.py` are download loops** and are covered only where their
  logic is — parsing, retry, flag derivation. The FastF1 calls themselves are not exercised;
  testing them would mean asserting that a mock was called.
- **The frontend's components are not rendered in tests.** The logic they read is covered; the
  rendering is checked by the production build and by hand. The brief puts the coverage floor on
  the API and backend, and that is where the effort went.
- **`src/api-service/agent.py` is at 76.9%**, with the uncovered part being the branches that need
  a live language-model response. The tool layer's gate — the part that matters — is covered by
  `test_agent.py` and by the system tests.
- **Nothing tests the Kubernetes manifests or the Pulumi program.** They are exercised by
  deploying.
