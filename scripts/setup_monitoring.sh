#!/usr/bin/env bash
# One-time Cloud Monitoring setup for the Cloud Run demo: a log based metric that counts API errors and an
# email alert when it fires. Run: make monitoring-setup   (needs gcloud, logged in, Editor on the project)
# Everything else (request logs, latency, 5xx rate, instance count) is built into Cloud Run; see docs/monitoring.md.
set -euo pipefail

PROJECT="${PROJECT:-ac215-f1whylap}"
SERVICE="${SERVICE:-whylap-demo}"
EMAIL="${EMAIL:-ycui1@g.harvard.edu}"

# 1. Log based metric: every line our code logs with severity ERROR (http_error, step_failed) on the demo service
gcloud logging metrics create whylap_api_errors \
  --project "$PROJECT" \
  --description "F1 WhyLap: API unhandled errors and pipeline step failures" \
  --log-filter "resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"$SERVICE\" AND severity>=ERROR" \
  2>/dev/null || echo "metric whylap_api_errors already exists"

# 2. Email channel for the alert
CHANNEL=$(gcloud beta monitoring channels list --project "$PROJECT" --filter "labels.email_address=\"$EMAIL\"" --format "value(name)" | head -1)
if [[ -z "$CHANNEL" ]]; then
  CHANNEL=$(gcloud beta monitoring channels create --project "$PROJECT" --display-name "WhyLap team email" \
    --type email --channel-labels "email_address=$EMAIL" --format "value(name)")
fi

# 3. Alert policy: more than 0 errors in any 5 minute window -> email
cat > /tmp/whylap-alert.json <<JSON
{
  "displayName": "WhyLap API errors",
  "combiner": "OR",
  "conditions": [{
    "displayName": "ERROR log lines on $SERVICE",
    "conditionThreshold": {
      "filter": "resource.type=\"cloud_run_revision\" AND metric.type=\"logging.googleapis.com/user/whylap_api_errors\"",
      "comparison": "COMPARISON_GT",
      "thresholdValue": 0,
      "duration": "0s",
      "aggregations": [{"alignmentPeriod": "300s", "perSeriesAligner": "ALIGN_SUM"}]
    }
  }],
  "notificationChannels": ["$CHANNEL"],
  "documentation": {"content": "See docs/monitoring.md. Query: jsonPayload.event=\"http_error\" OR jsonPayload.event=\"step_failed\""}
}
JSON
gcloud alpha monitoring policies create --project "$PROJECT" --policy-from-file /tmp/whylap-alert.json

# 4. Dashboard: request rate, latency p95, error rate and our ERROR log metric on one page
cat > /tmp/whylap-dashboard.json <<JSON
{
  "displayName": "WhyLap API",
  "gridLayout": {"columns": "2", "widgets": [
    {"title": "Requests per minute", "xyChart": {"dataSets": [{"timeSeriesQuery": {"timeSeriesFilter": {
      "filter": "metric.type=\"run.googleapis.com/request_count\" resource.type=\"cloud_run_revision\" resource.label.service_name=\"$SERVICE\"",
      "aggregation": {"alignmentPeriod": "60s", "perSeriesAligner": "ALIGN_RATE", "crossSeriesReducer": "REDUCE_SUM", "groupByFields": ["metric.label.response_code_class"]}}}}]}},
    {"title": "Latency p95 (ms)", "xyChart": {"dataSets": [{"timeSeriesQuery": {"timeSeriesFilter": {
      "filter": "metric.type=\"run.googleapis.com/request_latencies\" resource.type=\"cloud_run_revision\" resource.label.service_name=\"$SERVICE\"",
      "aggregation": {"alignmentPeriod": "60s", "perSeriesAligner": "ALIGN_PERCENTILE_95", "crossSeriesReducer": "REDUCE_MEAN"}}}}]}},
    {"title": "5xx responses per minute", "xyChart": {"dataSets": [{"timeSeriesQuery": {"timeSeriesFilter": {
      "filter": "metric.type=\"run.googleapis.com/request_count\" resource.type=\"cloud_run_revision\" resource.label.service_name=\"$SERVICE\" metric.label.response_code_class=\"5xx\"",
      "aggregation": {"alignmentPeriod": "60s", "perSeriesAligner": "ALIGN_RATE", "crossSeriesReducer": "REDUCE_SUM"}}}}]}},
    {"title": "ERROR log lines (whylap_api_errors)", "xyChart": {"dataSets": [{"timeSeriesQuery": {"timeSeriesFilter": {
      "filter": "metric.type=\"logging.googleapis.com/user/whylap_api_errors\" resource.type=\"cloud_run_revision\"",
      "aggregation": {"alignmentPeriod": "300s", "perSeriesAligner": "ALIGN_SUM", "crossSeriesReducer": "REDUCE_SUM"}}}}]}}
  ]}
}
JSON
gcloud monitoring dashboards create --project "$PROJECT" --config-from-file /tmp/whylap-dashboard.json

echo "done. Dashboards: https://console.cloud.google.com/monitoring/dashboards?project=$PROJECT (WhyLap API)"
echo "Cloud Run built-in: https://console.cloud.google.com/run/detail/us-east1/$SERVICE/metrics?project=$PROJECT"
