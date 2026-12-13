# MS5 evidence: testing and CI

What MS5 asks for on testing, shown by one green run of the `tests` workflow on `main`:
run [49156744392](https://github.com/yunpeng-cui/ac215_F1WhyLap/actions/runs/49156744392), 2026-12-13,
for the merge of pull request #41 (commit `d3ee110`).

| File | Shows |
|---|---|
| [ci_run_summary.png](ci_run_summary.png) | the run page: all ten jobs green, the "all tests" table, and the line "Coverage floor: 70% per package, enforced by `--cov-fail-under`" |
| [01_ci_run.log](01_ci_run.log) | the result lines of every test job in that run, taken from its log: tests passed, total coverage, and "Required test coverage of 70% reached" per package |

The log was made with:

```bash
gh run view 49156744392 --log | grep -E "TOTAL|Required test coverage|passed" > docs/evidence/ms5-testing/01_ci_run.log
```

| MS5 requirement | Job in the run | Result |
|---|---|---|
| Unit tests across every container | `data-collector`, `data-processor`, `model-trainer`, `api-service`, `frontend`, `scripts (retrain + live-automation images)` | 172, 90, 419, 85, 34 and 76 tests passed |
| Integration tests of the exposed API on every pull request | `api-service (HTTP integration, no secrets)` | 44 passed |
| At least 70% of lines, API and backend | the same jobs, each with `--cov-fail-under=70` | collector 83.2%, processor 93.1%, trainer 73.5%, API 79.3% (both suites) |
| End to end, in a browser | `e2e (browser)` | 17 passed |

The CI figures count lines and branches together (`branch = True` in `.coveragerc`), which is
stricter than the 70% of lines MS5 asks for. Lines only, from the `TOTAL` rows of the log
(statements and misses): collector 85.1%, processor 94.9%, trainer 75.7%, API 82.8%, and **81.3%
over the four packages together** (5,755 of 7,076 statements).

`scripts/` is measured and reported (25.9%), not held to the floor. Which modules and functions have
no test, and why: [docs/guides/TESTING.md](../../guides/TESTING.md#modules-and-functions-without-tests). Deploy on
merge, which starts only after this workflow is green: [../ms5-k8s](../ms5-k8s/README.md).
