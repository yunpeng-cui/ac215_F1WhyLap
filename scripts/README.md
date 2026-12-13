# scripts/

Everything here runs from the repository root. Three groups: what the app and the pipeline call on
their own, what the cloud jobs call, and tools a person runs by hand. Tests for this folder live in
`src/model-trainer/tests` and `src/data-collector/tests` (that is whose environment the code
imports); coverage per file is in [docs/guides/TESTING.md](../docs/guides/TESTING.md#scripts-reported-not-enforced).

## Called by `make` or Docker Compose

| File | Called by | Does |
|---|---|---|
| `up.sh` | `make up` | starts the app from a fresh clone: Docker check, build, wait until healthy, print the addresses |
| `ensure_artifacts.sh` | the `artifacts` service in `docker-compose.yml` | restores `data/artifacts` and `data/processed` with DVC when they are missing or out of date |
| `regenerate_explanations.sh`, `explain_race.py` | `make explain` | rebuilds the replay explanation packs with SHAP factors and checks each against the published probabilities |
| `publish_artifacts.py` | `make publish` | copies a trained version into `data/artifacts`, writes `manifest.json`, `dvc add` |
| `setup_monitoring.sh`, `monitoring_config.py` | `make monitoring-setup` | creates or updates the Cloud Monitoring metrics, alerts and dashboard |

## Called by cloud jobs

| File | Called by | Does |
|---|---|---|
| `weekly_job.py` | Cloud Scheduler, Mondays (`deploy/weekly-retrain.json`); `.github/workflows/retrain.yml` on a change to the training code | the weekly ML loop: collect the newest race, check it has settled, retrain, write a candidate |
| `collect_job.py` | `weekly_job.py` | one finished race into the training table: collect, process, merge, publish |
| `race_ready.py` | `weekly_job.py` | has the result settled (OpenF1 and Ergast agree)? |
| `retrain_job.py` | `weekly_job.py`, `deploy/train-once.json` | refits the three in-race models and applies the retrain gate (5% tripwire and a floor against the leader rule) |
| `live_planner.py` | Cloud Scheduler, Mondays (`make live-plan-now` by hand) | sets the race-day timers for the coming week |
| `live_job.sh`, `live_runner.py`, `live_auto.py` | the Cloud Run Job `whylap-live-runner` | follows a live session lap by lap and stops itself after the flag |
| `gcp_rest.py` | the two live scripts above | the few Google Cloud calls the race-day automation makes |

## Run by hand (one-off tools)

| File | When |
|---|---|
| `backtest_job.py`, `publish_backtest.py` | extending a released model's predictions to a new period ([docs/guides/REPLAY_BACKFILL.md](../docs/guides/REPLAY_BACKFILL.md)) |
| `backfill_replay_assets.py` | building replay tracks and explanations for more races (`deploy/replay-backfill.json`) |
| `publish_inrace_release.py`, `release_manifest.py` | publishing the three in-race models and `data/artifacts/release.json` |
| `merge_processed.py` | joining processed tables from several data versions into one training table |
| `compare_configs.py`, `summarise_sweeps.py` | model selection: paired race-by-race comparison, sweep leaderboard ([docs/modeling/EXPERIMENTS.md](../docs/modeling/EXPERIMENTS.md)) |
| `compare_sources.py` | checking the OpenF1 collector against the FastF1 tables |
