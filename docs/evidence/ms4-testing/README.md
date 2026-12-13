# Evidence: automated testing (MS4)

Produced by running the suites on `sia/ms4-testing`. Each log carries the commands and the
commit it was produced at. Commits made after a log was captured touch workflow comments and
documentation only, not code under test.

The deliverable itself is described in [`docs/guides/TESTING.md`](../../guides/TESTING.md); this folder is the
proof that it runs.

## Logs

| Log | Shows |
|---|---|
| [01_all_suites.log](01_all_suites.log) | every suite with its count: data-collector 116, data-processor 67, model-trainer 342, api-service 65, frontend 22 |
| [02_levels_by_marker.log](02_levels_by_marker.log) | the three levels selected apart by pytest marker — integration 6, system 7, and the unit level alone 110 with 6 deselected |
| [03_coverage.log](03_coverage.log) | per-package coverage with `--cov-fail-under=50`, the floor CI enforces, and the `TOTAL` line for each |
| [04_e2e_browser.log](04_e2e_browser.log) | the Playwright suite: 14 specs driving Chromium against the built bundle served by the real API over real artifacts |
| [05_green_run_that_tested_nothing.log](05_green_run_that_tested_nothing.log) | a CI run that reported success while both data-backed jobs skipped themselves, what actually caused it, and the fix |
| [06_ci_runs.log](06_ci_runs.log) | the four CI runs in order: green and worthless, then two real failures the fix made reachable, then green and meaning something — with the coverage the runner measured |

## Two things worth reading rather than counting

**05 is the one to read.** A run went green in under a minute with the api-service and e2e jobs
skipping themselves on a repository that had the credential. The first explanation — that a
multi-line secret cannot survive `${{ secrets.X }}` interpolation — was checked against a short
key and turned out to be false. The real cause is that a service-account key has a value with
spaces in it, the shell re-pairs the JSON's quotes, and `[` is handed a dozen words:
`[: too many arguments`, which reads as false. Both reproductions are in the log.

A test suite that silently does not run is worse than no test suite, because it reports the same
green tick. Both jobs now say in the run summary which branch they took.

**Coverage differs between this laptop and the runner, and the runner is right.** `data-collector`
reads 55.7% here and 53.6% in CI; the 19 statements are credential-loading branches that execute
only because an untracked `.env` exists locally. `docs/guides/TESTING.md` quotes the CI figures.
