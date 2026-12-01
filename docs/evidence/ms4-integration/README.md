# Evidence: integration and one-command start (MS4)

Produced on 2026-11-30 on a Mac (Docker Desktop 29.7, Compose v5.5) from branch
`kyle/ms4-integration`. Each log carries its commands and the commit it ran at. The Google
credential was a `gcloud auth application-default login` with read access to the bucket; no
password or key is in any file.

## What was integrated

| Before | Now |
|---|---|
| A fresh clone needed `uv sync`, a Google login, `make data-pull` and `cp .env.example .env` before `make app` worked | `make up` (or `docker compose up --build --wait`) on a fresh clone; the `artifacts` step restores the files, and `.env` is optional |
| A plain `docker compose up` also started the collector: a 2-3 hour FastF1 download that F1 now blocks | the five pipeline steps are the compose profile `pipeline`; `make pipeline` and `make run` pass it |
| The frontend's healthcheck asked `localhost`, which is `::1` in its Alpine image while nginx listens on IPv4: it failed on every try, and nothing noticed because nothing waited for it | `127.0.0.1`; `make up` waits for both services to be healthy |
| The local API lacked two files the cloud image has, so the Live page's calendar was empty and driver profiles answered 503 | the OpenF1 client and `driver_profile.py` are mounted, and the processed table is restored with the artifacts |
| A stale `data/artifacts` (pointers updated by a merge, files not) served old predictions; the start-up checks reported it as 5 failed checks | the `artifacts` step compares every pointer with the files and pulls what differs |

## Logs

| Log | Shows |
|---|---|
| [01_fresh_clone_make_up.log](01_fresh_clone_make_up.log) | `git clone`, then `make up` and nothing else: no `.env`, no data, no tool installs. 352 files restored, both services healthy, `/api/health` and 192 races through :8080, 78 s in all; the `artifacts` step's own output at the end |
| [02_no_cache_build.log](02_no_cache_build.log) | the three app images built with `--no-cache --pull`, as on a new machine: 58 s |
| [03_app_checks_through_frontend.log](03_app_checks_through_frontend.log) | the started app through :8080 (the browser's path): page and a React route, the 13 start-up data and model checks (all ok), a pre-race forecast, a lap, a Why explanation whose bars add up to the change, a driver profile, the live calendar, the agent's status without a key |
| [04_profiles_down_and_rerun.log](04_profiles_down_and_rerun.log) | which services a plain `up` starts and which the `pipeline` profile adds, `make verify`, `make down`, and a second `make up` on the same clone: nothing to restore, 19 s |
| [05_ci_build_all_images.log](05_ci_build_all_images.log) | the CI build job's command after this change, `docker compose --profile pipeline build`: all eight images build |

## Screenshots of the locally started app

| | |
|---|---|
| [01_overview.png](screenshots/01_overview.png) | Overview |
| [02_prerace.png](screenshots/02_prerace.png) | Pre-Race forecast |
| [03_replay.png](screenshots/03_replay.png) | Replay of the 2024 Mexico City GP at lap 9: track, running order, curves, Why panel (bars sum to +4.4 pts), commentary, Race Agent box, timing tower |
| [04_live.png](screenshots/04_live.png) | Live page between sessions: the next sessions from the OpenF1 calendar (empty before the client was mounted) |
| [05_agent.png](screenshots/05_agent.png) | Race Agent page (no DeepSeek key locally: it says so) |
| [06_evaluation.png](screenshots/06_evaluation.png) | Evaluation |

## Not covered here

* The pipeline steps themselves were not re-run for this change: only how they are selected
  changed (the profile), and `make pipeline` / `make run` pass it. Their images build (05).
* The Race Agent was not exercised locally (no DeepSeek key in a fresh clone); its answers are in
  [ms3-shap-pipeline](../ms3-shap-pipeline/README.md).
