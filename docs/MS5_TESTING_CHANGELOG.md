# MS5 testing: change log

**Date:** 2026-12-11 · **Patch:** `ms5-testing.patch` (14 files, made against the MS5-More-Testing zip) · **Owner:** Leo

MS5 asks for four things on testing. This is how each is met, then what changed file by file.

| MS5 requirement | Before (MS4) | After this patch |
|---|---|---|
| Unit tests across every container, in GitHub Actions | Collector, processor, trainer, API and frontend tested. The retrain and live-automation images' code (`scripts/`) was tested, but its coverage was never measured. | Same jobs, plus a new **`scripts`** job that runs the retrain and race-day tests with coverage measured on `scripts/` and shown in the run summary. |
| Integration tests of the exposed API on every pull request | The API job needs the `GCP_SA_KEY` secret to restore data and is **skipped** without it. | New **`api-integration`** job. It starts the real API with uvicorn and calls every route over HTTP against a small synthetic data set. It needs no secrets, so it always runs. |
| At least 70% line coverage for API and backend | Floor 50%. Collector 53.6%, processor 55.3%, trainer 65.7%, API 74.7%. | Floor **70%**. Collector **83.2%**, processor **93.1%**, trainer **73.6%**, API HTTP suite **79.3%** (real-data API suite unchanged at 74.7%). |
| Document which functions and modules lack tests | Short "Known gaps" list | New section **"Modules and functions without tests"** in `docs/TESTING.md`, module by module, with the reason for each. |

The new figures come from my local runs of the CI commands, with no `.env` and no DVC data, which is what CI has for these suites. The logs are in `evidence/`. Replace the numbers in `docs/TESTING.md` with the first green CI run's numbers.

**Tests added: 140.** That's 44 API HTTP integration tests, 33 collector, 21 processor and 42 trainer tests.

**Cost, logins, secrets:** none. Nothing new calls GCP, OpenF1, Ergast, W&B or DeepSeek. Every external service is replaced by a fake inside the tests.

## One real bug found and fixed (please review)

`src/data-collector/entry_list.py`: if a car was missing from the typed `--grid` (for example a typo on race Saturday), `entry_list.build` crashed with `ValueError: cannot convert NA to integer` instead of listing the car under the `noGridPosition` warning, which is what it was written to do. The cause is that the grid column is a nullable integer, so `GridPosition == 0` gives `<NA>` for the missing car, and `.astype(int)` fails on `<NA>`. The fix is `fillna(False)` on that comparison (4 changed lines plus a comment). This is the only change to application code in the patch. If you'd rather keep code changes out, drop it and the test `test_entry_list_build_joins_identity_grid_quali_and_form` will fail, which shows the bug.

## CI after this patch (`.github/workflows/tests.yml`)

| Job | Runs | Secrets? | Floor | New? |
|---|---|---|---|---|
| `lint` | ruff + ESLint | No | n/a | unchanged |
| `docker build` | `docker compose --profile pipeline build` | No | n/a | unchanged |
| `data-collector` / `data-processor` / `model-trainer` | pytest per package | No | **70%** (was 50) | floor raised |
| `api-service (HTTP integration, no secrets)` | uvicorn + httpx against synthetic artifacts | No | **70%** | **New** |
| `scripts (retrain + live-automation images)` | retrain and race-day tests, coverage of `scripts/` | No | reported only | **New** |
| `api-service` | real DVC artifacts | `GCP_SA_KEY` | **70%** (was 50) | floor raised |
| `frontend` | Vitest + `vite build` | No | n/a | unchanged |
| `e2e (browser)` | Playwright | `GCP_SA_KEY` | n/a | unchanged |
| `all tests` (summary) | result table, single required status | No | n/a | now includes the two new jobs |

`deploy.yml` waits for the `tests` workflow by name, so a red integration suite now also blocks the deploy to K8s.

## Files, one by one

### CI and tooling

| File | Change |
|---|---|
| `.github/workflows/tests.yml` | `COVERAGE_FLOOR` 50 → 70. New jobs `api-integration` and `scripts`. `summary` needs both, shows them, and fails if either fails. |
| `Makefile` | `COVERAGE_FLOOR ?= 70`. New targets `make test-api-integration` (same as the CI job) and `make test-scripts-cov`. |
| `.coveragerc` | Omits `*/integration_tests/*` so the test suite and its data builder don't count towards the API's own coverage. This follows the existing rule that test files are never measured. |
| `src/api-service/pyproject.toml` | `testpaths = ["tests"]`, so a bare `pytest` (and `make test`) still runs only the real-data suite. The two API suites must run in separate processes (explained in `docs/TESTING.md`). |

### New API integration suite: `src/api-service/integration_tests/`

| File | What it is |
|---|---|
| `fixture_data.py` | Builds a small artifact tree in a temp folder, with the same file names, columns and JSON layout `main.py` reads. It covers two races (2024 R1 train, 2025 R1 test), four drivers and six laps. Files: pre-race predictions, SHAP and per-race scores; two in-race models (both metrics layouts); dynamics; race catalog; `release.json`; a replay track; an explanation pack (`.json.gz`); a live session (snapshot, history, qualifying, collecting note, track); and the processed table for driver profiles. |
| `conftest.py` | Sets the `WHYLAP_*` variables, imports `main`, swaps OpenF1's calendar for a fake one, and starts uvicorn in a thread on a free port. That way coverage measures the running server. |
| `test_http_api.py` | 44 tests over HTTP. Health/probe, demo password, metrics, CORS, catalog and filters, both model registries, pre-race forecast/results/scores, replay laps, lap snapshot (field allowlist), probability history (stops at the lap asked), dynamics (no outcome before it's reached), replay track and time-sliced progress, explanations (+ errors), driver profile (earlier races only), every live endpoint (including a half-written file → 503, not 500), evaluation (both metric layouts), `/api/checks`, Race Agent (status, 503 without key, validation, and two full tool-calling conversations with a scripted model), SPA fallback, JSON 404 for unknown `/api/*`, and OpenAPI. |

### New backend unit tests

| File | Covers |
|---|---|
| `src/data-collector/tests/fake_sources.py` | A fake race weekend shaped like OpenF1 and Ergast data, plus a fake OpenF1 client. |
| `src/data-collector/tests/test_collector_pipelines.py` | Full runs of `collect_openf1.main`/`collect_race` (incl. date-mismatch and empty-laps refusals, round filter, resume), `collect_sessions.build_lap_state`/`main`, `entry_list.build`/`main`/`load`/`grid_from_session` (this is what found the bug), `collect_ergast_prerace` (incl. the 429 back-off), and `collect.py` with a fake FastF1. |
| `src/data-processor/tests/test_processor_entrypoints.py` | `process_inrace.main` (three races written to disk; one excluded), `process_prerace.main` (two raw sources merged), `build_replay_track.build` from a synthetic car lapping a circle (centre line, progress.bin, pit events, missing car, cache top-up, refusals), `export_inrace_artifact`, `export_race_catalog`, `pipeline_log`. |
| `src/model-trainer/tests/test_trainer_entrypoints.py` | `train_inrace.train`/`main`, `correction` (walk-forward, paired score, `main` both modes), `tracking` and `prerace_tracking` with a fake `wandb`, `train.main` (expanding + frozen, provenance, refuses to overwrite), `pipeline_log`. |
| `src/model-trainer/tests/test_retrain_gate.py` | The retrain job's **publish gate** (`scripts/retrain_job.py`): refuses a model more than 5% worse, race-weighted Brier, "already current, nothing to do", and waits for a provisional result. This is also the threshold-gated deploy that the MS5 ML-pipeline item asks for, so the teammate doing that part can point to it. |

### Docs

`docs/TESTING.md` now has a new coverage table (MS4 vs MS5), a "What MS5 added" table mapping each requirement to its job, a section on the HTTP integration suite, updated run commands and CI list (nine jobs, 70% floor), the entry-list bug under "Things these tests have caught", and the new **"Modules and functions without tests"** section.

## Things to know

- **The real-data `api` job is now also held to 70%.** It measured 74.7% in CI at MS4 and this patch doesn't change its tests, so it should pass. If a later change drops it below 70, that job fails.
- **`model-trainer` sits at 73.6%,** the closest to the floor. Most of the remaining gap is MS3 research scripts (`sweep.py`, `run_prerace_*_experiment.py`) and the frozen v0.2 trainer. They are listed in the docs.
- **`scripts/` is reported, not enforced (25.9%).** The race-day code you wrote is well covered: `live_auto.py` 85%, `gcp_rest.py` 82%, `live_planner.py` 70%. The 0% files are tools that are run by hand. If the graders count `scripts/` as backend, the next step would be tests for `retrain_job.main` and `weekly_job.main`.

## Applied and verified (Leo, 2026-12-11, GitHub Codespace)

Branch: `MS5/More-Testing` (up to date with `origin/MS5/More-Testing` before applying).

### 1. Apply the patch

```bash
git pull
git status                            # clean apart from the untracked ms5-testing.patch
git apply --check ms5-testing.patch   # dry run
git apply --3way ms5-testing.patch
rm ms5-testing.patch
```

Result: every changed file applied cleanly (`.coveragerc`, `tests.yml`, `Makefile`, `docs/TESTING.md`,
`src/api-service/pyproject.toml`, `src/data-collector/entry_list.py`). The new files were added by direct
application, which is expected for new files.

### 2. Check what changed

```bash
git status
```

Result: 14 files staged, 6 modified and 8 new, matching "Files, one by one" above.

### 3. Lint

```bash
make lint
```

Result: `ruff check src` passed, and `ruff format --check src` reported 99 files already formatted.
ESLint first failed with `eslint: not found` because the Codespace had no frontend packages installed,
which is unrelated to the patch. Fix: `cd frontend && npm ci && cd ..`, then `make lint` again.

### 4. API integration tests (no secrets, no data)

```bash
make test-api-integration
```

Result: **44 passed** in 3.6 s. Coverage was **79.27%**, so the 70% floor was reached.

| Module | Coverage |
|---|---|
| `agent.py` | 63.9% |
| `checks.py` | 78.0% |
| `main.py` | 87.3% |
| `monitoring.py` | 91.1% |
| **Total** | **79.3%** |

The two warnings were FastAPI's `on_event` deprecation in existing `main.py` code. They don't affect the result.

### 5. Commit, push and open the PR

```bash
git add -A
git commit -m "MS5 testing: API integration suite, 70% coverage floor, backend tests"
git push
```

Then open a PR from `MS5/More-Testing` into `main` and record the first green CI run's numbers here and in `docs/TESTING.md`.
