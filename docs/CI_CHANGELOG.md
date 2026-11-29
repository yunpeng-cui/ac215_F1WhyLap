# CI change log: MS4 lint and build jobs

**Date:** 2026-11-28 · **Branch:** `MS4--CI-&-Live` · **Workflow:** [`.github/workflows/tests.yml`](../.github/workflows/tests.yml)

MS4 asks for a GitHub Actions pipeline that, on every push and pull request, **builds**, **lints** and
**tests** the code and reports the result. Tests (with the 50% coverage floor) were already in place.
This change adds the two missing pieces, lint and build, and puts them in the summary.

## What the pipeline does now

| Job | What it runs | Needs secrets? | New? |
|---|---|---|---|
| `lint` | `ruff check src`, `ruff format --check src`, then `npm run lint` (ESLint) in `frontend/` | No | **New** |
| `docker build` | `docker compose build`: all six services in `docker-compose.yml` | No | **New** |
| `data-collector` / `data-processor` / `model-trainer` | pytest per package, 50% coverage floor | No | unchanged |
| `api-service` | DVC pull, then pytest, 50% floor | `GCP_SA_KEY` (skipped without it) | unchanged |
| `frontend` | Vitest, then `vite build` | No | unchanged |
| `e2e (browser)` | Playwright against the built bundle and real API | `GCP_SA_KEY` (skipped without it) | unchanged |
| `all tests` (summary) | Result table on the run page; fails if any job failed | No | **now includes lint and build** |

All jobs start in parallel; `all tests` waits for them and is the single status to require in branch
protection.

## Changes, file by file

### CI and tooling

| File | Change | Why |
|---|---|---|
| `.github/workflows/tests.yml` | Added `lint` job and `docker build` job; added `RUFF_VERSION: "0.17.0"`; `summary` now `needs` lint and build, shows them in its table, and fails if either fails. | The two MS4 requirements that were missing. |
| `frontend/eslint.config.js` | **New.** ESLint flat config: `@eslint/js` recommended rules, `react-hooks/rules-of-hooks` (error), `react-hooks/exhaustive-deps` (warning), `react-refresh/only-export-components` (warning). | The frontend had no linter. |
| `frontend/package.json` | New script `"lint": "eslint ."`; new dev dependencies `eslint`, `@eslint/js`, `globals`, `eslint-plugin-react-hooks`, `eslint-plugin-react-refresh`. | So `npm run lint` works locally and in CI. |
| `frontend/package-lock.json` | Updated by `npm install` for the new dev dependencies (about 1,600 added lines, all ESLint packages). npm tried to rewrite the whole file with Windows line endings to match `package.json`; it was converted back to the original Unix line endings so the diff stays small. | `npm ci` in CI needs the lock to match `package.json`. |
| `Makefile` | New `make lint` target (same three commands CI runs). | One command to check before pushing. |

### Python lint fixes (`src/`)

Ruff, pinned to **0.17.0** (the version in `.pre-commit-config.yaml`) with the existing
`[tool.ruff]` settings in the root `pyproject.toml` (line length 120; rules E, F, I, B). It found
33 lint problems and 18 files not formatted.

| Fix | Count | How |
|---|---|---|
| Unsorted imports (I001) | 12 | `ruff check --fix` (safe auto-fix: reorders imports only) |
| Unused imports (F401) | 6 | `ruff check --fix` (removes `import json`, `os`, `Path`, `LightGBMModel`, `LogisticRegression` lines that nothing used) |
| Lines over 120 chars (E501) | 14 | `ruff format` wrapped them |
| Mutable `ContextVar` default (B039) | 1 | Manual, see below |
| Formatting | 18 files | `ruff format` (about 350 lines touched in total, mostly wrapping long calls and dict literals) |

Files touched by the Python fixes:

- `src/api-service/agent.py`, `tests/test_agent.py`, `tests/test_system_user_flows.py`
- `src/data-collector/openf1_client.py`, `tests/test_collect_cli.py`, `tests/test_entry_list.py`,
  `tests/test_integration_live_to_features.py`, `tests/test_live_session.py`, `tests/test_live_tables.py`
- `src/data-processor/build_replay_track.py`
- `src/model-trainer/explain/shap_view.py`, `gbm.py`, `prerace_tracking.py`,
  `run_prerace_lgbm_experiment.py`, `run_prerace_rf_experiment.py`, `train.py`,
  `tests/test_explain_render.py`, `tests/test_prerace_lgbm_experiment.py`,
  `tests/test_prerace_rf_experiment.py`, `tests/test_train_entrypoint.py`, `tests/test_weekly_job.py`

**The one manual fix (`src/api-service/agent.py`).** The per-request agent context was declared as
`ContextVar("whylap_agent_request", default={})`. A `{}` default is one shared dictionary: if any
code ever wrote into the value returned when nothing was set, the next request would see it. The
default is removed and `request_context()` now calls `_REQUEST.get(None) or {}`, which returns a fresh
empty dict each time. Behavior for callers is identical (they still get `{}` when no request is set).

Files that use Windows line endings (CRLF) kept them; ruff preserves line endings.

### Docs

| File | Change |
|---|---|
| `README.md` | Two bullets under "Working on it": what CI runs, and `make lint` before pushing. |
| `docs/TESTING.md` | "Tools" table lists ruff and ESLint; "What CI does" now describes seven jobs, including lint, docker build and the summary's failure rule. |
| `docs/CI_CHANGELOG.md` | This file. |

## Decisions worth knowing

- **Ruff runs on `src/` only.** That is the application code the brief grades. `deploy/`, `scripts/`
  and `research/` are not checked in CI (they have 33 more findings). Widening it later is a one-word
  change in the workflow.
- **ESLint uses the classic React hook rules, not the full v7 preset.** `eslint-plugin-react-hooks` v7's
  `recommended` preset also enables the React Compiler rules (`refs`, `set-state-in-effect`,
  `immutability`, ...). They reported 49 errors, almost all in the replay and live pages, and fixing
  them means restructuring how those pages use refs and effects: a behavior risk with no MS4 benefit.
  The app does not use the React Compiler. They can be turned on later.
- **ESLint warnings do not fail CI, errors do.** There are 9 warnings: 8 "fast refresh" notes (a file
  exports both a component and a constant, which only affects hot reload in `npm run dev`) and one
  possible missing effect dependency in `src/pages/Live.jsx:170`, left as is because changing
  dependencies changes when the effect runs.
- **`docker compose build` builds everything, pushes nothing.** No registry login, no Artifact
  Registry, no Cloud Build. Deployment stays MS5.
- **Ruff is pinned to 0.17.0** in both pre-commit and CI (`RUFF_VERSION`). Bump the two together, or a
  file can pass on commit and fail in CI.

## How it was verified

All in a clean local copy of the repository (snapshot of `main`, 2026-11-28):

| Check | Result |
|---|---|
| `uvx ruff@0.17.0 check src` | All checks passed |
| `uvx ruff@0.17.0 format --check src` | 82 files already formatted |
| `cd frontend && npm run lint` | 0 errors, 9 warnings |
| `data-collector` pytest, 50% floor | 116 passed, coverage 53.7% |
| `data-processor` pytest, 50% floor | 67 passed, coverage 55.3% |
| `model-trainer` pytest, 50% floor | 342 passed, coverage 65.7% |
| `api-service` pytest | 42 passed, 23 failed **both before and after** the change (same 23 tests); they need the DVC artifacts, which CI restores with `GCP_SA_KEY` |
| `npm run test:run` (Vitest) | 22 passed |
| `npm run build` | Built |
| `actionlint` on the workflow | No problems |
| `docker compose build` | **Not verified locally**: the sandbox could not pull base images (Docker Hub rate limit, ghcr.io blocked). The Dockerfiles were not changed; the first CI run (or `docker compose build` in a Codespace) confirms it. |

## Running it yourself

```bash
make lint                                   # ruff + ESLint, exactly as CI
uvx ruff@0.17.0 check --fix src && uvx ruff@0.17.0 format src   # auto-fix Python
docker compose build                        # the build job
make test                                   # the test jobs
```
