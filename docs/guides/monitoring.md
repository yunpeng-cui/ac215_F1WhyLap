# Monitoring

What is watched, where the logs are, how to read them, and what emails you. Follows the three layers of lecture 17: data quality, model performance, system health.

## How it works

Every pipeline step, the weekly training job and the API print one JSON line per event to stdout:

```json
{"severity": "INFO", "message": "[model_check] original: ok (win Brier 0.0321 vs baseline 0.0438, top pick 58.3%)", "event": "model_check", "model_id": "original", "win_brier": 0.03212, "baseline_brier": 0.04384, "published_brier": 0.03212, "status": "ok"}
```

* `severity` INFO / WARNING / ERROR, `message` is readable, `event` is the filter key, the rest are fields to search or chart.
* Locally: `make run`, `make app`, `make pipeline`, `make explain`, `make publish` save everything to `logs/<target>_<time>.log` (git ignored). `docker compose logs -f api` streams the api.
* Cloud: stdout goes to Cloud Logging by itself. The API (Cloud Run `whylap-demo`) lands as `resource.type="cloud_run_revision"` with the fields under `jsonPayload`; the weekly Vertex AI job as `resource.type="ml_job"`. Nothing to install.
* GKE: while a cluster is up, the same image writes the same JSON lines there, and they land as `resource.type="k8s_container"` (namespace `whylap`, container `app`). The metrics and alerts below count both platforms, so they keep working when Cloud Run is switched off ([deployment.md](deployment.md)). One difference: GKE marks everything a container writes to stderr as ERROR, including uvicorn's ordinary start-up lines, so for GKE only lines with a `jsonPayload.event` (the app's own) are counted.
* Code: `src/api-service/monitoring.py` (request log, error log, counters), `src/api-service/checks.py` (data and model checks), `src/data-processor/pipeline_log.py` and `src/model-trainer/pipeline_log.py` (identical helper for the steps and the training job), `scripts/monitoring_config.py` + `scripts/setup_monitoring.sh` (Cloud Monitoring metrics, alerts, dashboard).
* The containers run uvicorn with `--no-access-log`, so the JSON lines are the only request log.

## What is monitored

### Data quality

| Event | When | Fields | Fails when |
|---|---|---|---|
| `raw_loaded` | processors, after reading `raw/` | rows per table, races, missing tables | never (information) |
| `step_done` of a processor | end of process-prerace / process-inrace | rows kept, excluded races with reasons, `null_share` per feature | never (information; compare against the previous version) |
| `artifact_loaded` | api, first read of each prediction file | rows, races, null share of key columns | WARNING above 5% missing |
| `data_check` | api start, `GET /api/checks`, `make checks`; one per served artifact | `rows` / `races` vs `manifest_rows` / `manifest_races`, `sha256_ok`, `null_share`, `lap_win_sum`, `problems`, `warnings` | rows or races differ from `manifest.json`; SHA-256 differs from the manifest; a key column has more than 5% missing values; a probability outside [0, 1]; win above podium by more than 0.01 on more than 5% of rows (below that it is a WARNING: the LightGBM and EBM exports disagree on 1 to 2% of rows because the two targets are modelled separately); in-race win probabilities per lap not summing to 1 ± 0.15 |

### Model performance

| Event | When | Fields | Fails when |
|---|---|---|---|
| `input_loaded`, `step_done` of a trainer | training | rows and races used, split counts, test metrics (MAE, Brier, AUC, winner pick), checks passed | never (information) |
| `gate`, `gate_done` | weekly Vertex AI job (`scripts/retrain_job.py`) | per-model Brier of the new bundle vs the incumbent, threshold | ERROR when a refit regresses past the threshold; the candidate is not promoted |
| `model_check` | api start, `GET /api/checks`, `make checks`; one per served model (pre-race original and expanded, each in-race model) | `win_brier` and `winner_top_pick` recomputed from the served predictions against the real result on the held-out races, `baseline_brier` (pole position before the race, the current leader during it), `published_brier` from `metrics.json` | the model does not beat its naive baseline, or the recomputed Brier differs from `metrics.json` by more than 0.002 (wrong, stale or corrupted file) |
| `prediction` | api, every pre-race forecast and lap snapshot served | task, model_id, race_id, split, lap, top driver and its win probability | never (information) |
| `agent_query` | api, every Race Agent question | outcome, tools called, tokens, duration | WARNING unless ok |

Because the served models are frozen on historical seasons, "prediction vs outcome" is checked on the held-out races every time the API starts instead of on a live stream; a new data or model version changes the numbers and the alert says so. Drift tests on live inputs (KS per feature) are not needed until a model is served on data it was not trained on.

### System health and error tracking

| Event | When | Fields | Fails when |
|---|---|---|---|
| `http_request` | api, every `/api/*` call except health and metrics | method, path, query, status, duration_ms | WARNING for 4xx, ERROR for 5xx |
| `http_error` | api, unhandled exception | `error`, `traceback`; the client gets a 500 | always ERROR |
| `step_start` / `step_done` / `step_failed` | processors, trainers, publish, the weekly job | step, versions, duration_s, summary | `step_failed` is ERROR with the traceback |
| `checks_done` | after every run of the checks | number of checks, failed count, duration | ERROR when any check failed |
| Cloud Run built-in metrics | always | request count by status class, latency percentiles, instances, memory | alert when latency p95 is above 10 s for 10 minutes (a cold start is 3 to 5 s and does not count) |

## Where to see it

| Where | What | How |
|---|---|---|
| Terminal / log file | everything, locally | `make app` then click around; `grep '"data_check"' logs/app_*.log`, `grep ERROR logs/*.log`, `make checks` |
| `GET /api/checks` | full results of the data and model checks, `?refresh=1` reruns them | browser or `curl -s -u whylap:<pw> <url>/api/checks \| jq` |
| `GET /api/metrics` | counters since the instance started (requests, errors, latency p50/p95/p99, predictions, agent) plus a `checks` summary | browser |
| Logs Explorer | every line, with filters | queries below |
| Cloud Monitoring dashboard "WhyLap monitoring" | requests by status, latency p95, ERROR lines, data checks failed, model checks failed, win Brier per model over time | Monitoring > Dashboards |
| Monitoring > Alerting | the five policies and any open incident | |

Logs Explorer queries (project `ac215-f1whylap`, set the time range to 7 days for the one-off events):

```
jsonPayload.event="data_check"                                     data quality, one line per artifact
jsonPayload.event="model_check"                                    model performance, one line per model
jsonPayload.event="model_check" AND jsonPayload.status="failed"    what the model alert fires on
jsonPayload.event="prediction"                                     every forecast served
jsonPayload.event="http_request" AND jsonPayload.status>=400       client and server errors
jsonPayload.event="http_error"                                     unhandled exceptions with traceback
severity>=ERROR AND resource.type="cloud_run_revision"             anything wrong on the API (Cloud Run)
severity>=ERROR AND resource.type="k8s_container" AND jsonPayload.event:*    the same on GKE
resource.type="k8s_container" AND resource.labels.namespace_name="whylap"    everything the GKE pods wrote
resource.type="ml_job"                                             the weekly training job
```

From a shell: `make logs-errors` (last ERROR lines, API and training), `make logs-checks` (last check results), or

```bash
gcloud logging read 'resource.labels.service_name="whylap-demo" AND jsonPayload.event="model_check"' \
  --project ac215-f1whylap --limit 20 --format='value(timestamp,jsonPayload.message)'
```

## Alerts and dashboard

`make monitoring-setup` (rerunnable, needs Editor) creates in Cloud Monitoring:

| Log based metric | Counts | Alert policy (email to the team channel) |
|---|---|---|
| `whylap_errors` | ERROR lines from the API (Cloud Run or GKE) or a Vertex AI job | **WhyLap errors (api + training)**: more than 0 in 5 minutes |
| `whylap_data_check_failed` | `data_check` lines with `status=failed` | **WhyLap data check failed** |
| `whylap_model_check_failed` | `model_check` lines with `status=failed` | **WhyLap model check failed** |
| `whylap_model_win_brier` (distribution, label `model_id`) | the recomputed win Brier from every `model_check` line | charted on the dashboard, no alert (the check itself alerts) |
| Cloud Run `request_latencies` | built in | **WhyLap API latency p95 > 10s** for 10 minutes |
| GKE load balancer `https/total_latencies` | built in | **WhyLap GKE latency p95 > 10s** for 10 minutes (no data while the cluster is down) |

Dashboard "WhyLap monitoring": eight charts, one per row above plus requests by status class for Cloud Run and for the GKE load balancer. Both are defined in `scripts/monitoring_config.py`. After a change there, run `make monitoring-setup` again: it replaces the metrics, policies and dashboard in place.

## Retention and privacy

Cloud Logging keeps 30 days by default. Agent questions are logged (first 300 characters); set `WHYLAP_AGENT_LOG=0` to stop that. `WHYLAP_STARTUP_CHECKS=0` skips the checks at start (tests do this). No API keys or passwords are ever logged.
