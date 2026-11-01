# Monitoring

What is watched, where the logs are, and how to read them. Follows the three layers from lecture 17: data quality, model performance, system health.

## How it works

Every step and the API print one JSON line per event to stdout:

```json
{"severity": "INFO", "message": "[api] GET /api/races/2025_01/prerace 200 12.3ms", "event": "http_request", "method": "GET", "path": "/api/races/2025_01/prerace", "query": "model_id=original", "status": 200, "duration_ms": 12.3}
```

* `severity` INFO / WARNING / ERROR, `message` is readable, `event` is the filter key, the rest are fields to search on.
* Locally: `make run`, `make app`, `make pipeline` and `make publish` save everything to `logs/<target>_<time>.log` (git ignored). `docker compose logs -f api` streams the api.
* Cloud Run: stdout goes to Cloud Logging automatically and each line becomes `jsonPayload`. Nothing to install.
* The containers run uvicorn with `--no-access-log`, so the JSON lines are the only request log (no duplicates, no healthcheck noise). When running `uv run uvicorn` by hand you also get uvicorn's plain access lines.
* Code: `src/api-service/monitoring.py` (API), `src/data-processor/pipeline_log.py` and `src/model-trainer/pipeline_log.py` (identical helper for the steps), `scripts/publish_artifacts.py` (publish step).

## What is monitored

| Layer | Event | Where | Fields |
|---|---|---|---|
| System health | `http_request` | api, every `/api/*` call except health and metrics | method, path, query, status, duration_ms. Severity WARNING for 4xx, ERROR for 5xx |
| Error tracking | `http_error` | api, unhandled exception | ERROR with `error` and `traceback`; the client gets a 500 |
| System health | `step_start` / `step_done` / `step_failed` | process-prerace, process-inrace, train-prerace, train-inrace, publish | step, versions, duration_s, summary fields; `step_failed` is ERROR with the traceback |
| Data quality | `raw_loaded` | processors, right after reading raw/ | rows per table, races, missing tables |
| Data quality | `step_done` of the processors | | rows kept, excluded races with reasons, `null_share` per feature |
| Data quality | `artifact_loaded` | api, first read of each prediction file | path, rows, races, null share of key columns (WARNING above 5%) |
| Model performance | `input_loaded`, `step_done` of the trainers | | rows and races used, split counts, test metrics (MAE, Brier, AUC, winner pick), checks |
| Model performance | `prediction` | api, every pre-race forecast and lap snapshot | task, model_id, race_id, split, lap, top driver and its win probability |
| Model performance | `agent_query` | api, every Race Agent question | outcome, tools called, tokens, duration (see deployment.md) |
| Counters | `GET /api/metrics` | api | requests by route and status, errors by route, latency p50 / p95 / p99, predictions served, agent outcomes, artifacts loaded, uptime. Per instance, since start |

Not monitored on purpose: the collector (one-off laptop download) and the frontend (nginx access log goes to stdout as before). Data drift tests (KS per feature) are not needed yet: the served models are frozen on historical seasons, so there is no live input stream. When a new `DATA_VERSION` is published, compare the `null_share` and split counts in the processor and trainer `step_done` lines against the previous version.

## How to access the logs

Local file:

```bash
grep '"step_done"' logs/pipeline_*.log          # one summary line per step
grep '"severity": "ERROR"' logs/*.log           # anything that failed
grep '"prediction"' logs/app_*.log | tail        # last forecasts served
curl -s localhost:8000/api/metrics | python -m json.tool
```

Cloud Logging (console: Logging > Logs Explorer, project `ac215-f1whylap`, resource Cloud Run Revision, service `whylap-demo`):

```
jsonPayload.event="http_request" AND jsonPayload.status>=500
jsonPayload.event="http_error"
jsonPayload.event="prediction" AND jsonPayload.race_id="2025_24"
jsonPayload.event="agent_query"
severity>=ERROR
```

From a shell:

```bash
make logs-errors                                   # last 20 ERROR lines
gcloud logging read 'resource.labels.service_name="whylap-demo" AND jsonPayload.event="http_request"' \
  --project ac215-f1whylap --limit 50 --format='value(timestamp,jsonPayload.message)'
curl -s -u whylap:<password> https://<cloud-run-url>/api/metrics
```

## Dashboards and alerts

`make monitoring-setup` (once per project, needs Editor) creates in Cloud Monitoring:

* a log based metric `whylap_api_errors`: every ERROR line on the service (`http_error`, `step_failed`, 5xx requests)
* an alert policy that emails the team when that metric is above 0 in a 5 minute window (Monitoring > Alerting)
* a dashboard "WhyLap API": requests per minute by status class, latency p95, 5xx per minute, ERROR log lines (Monitoring > Dashboards)

Without any setup, Cloud Run > `whylap-demo` > Metrics already shows request count, latency percentiles, 4xx / 5xx rate, instance count and memory. Logs Explorer can chart any of the queries above.

## Pipeline runs on a VM or laptop

Steps run through `docker compose`, so their lines are in `logs/pipeline_*.log`. On a GCP VM with the Ops Agent installed, Docker stdout also reaches Cloud Logging; filter on `jsonPayload.step`.

## Retention and privacy

Cloud Logging keeps 30 days by default. Agent questions are logged (first 300 characters); set `WHYLAP_AGENT_LOG=0` to stop that. No API keys or passwords are ever logged.
