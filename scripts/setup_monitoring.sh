#!/usr/bin/env bash
# Cloud Monitoring setup for F1 WhyLap, safe to rerun: log based metrics, alert policies and a dashboard.
# Run: make monitoring-setup   (gcloud logged in as an Editor of the project; installs the alpha/beta components once)
#
# What it creates (what each one watches: docs/monitoring.md; the definitions: scripts/monitoring_config.py):
#   metrics    whylap_errors, whylap_data_check_failed, whylap_model_check_failed (counters),
#              whylap_model_win_brier (distribution of the recomputed win Brier per model)
#   policies   WhyLap errors (api + training), WhyLap data check failed, WhyLap model check failed,
#              WhyLap API latency p95 > 10s             -> each emails EMAIL
#   dashboard  WhyLap monitoring
# -e stop at the first failing command, -u fail on an unset variable, pipefail: a pipe fails if any part fails
set -euo pipefail

# Defaults; override on the command line, e.g.  EMAIL=someone@example.com make monitoring-setup
PROJECT="${PROJECT:-ac215-f1whylap}"
SERVICE="${SERVICE:-whylap-demo}"
EMAIL="${EMAIL:-ycui1@g.harvard.edu}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"   # the folder this script is in
TMP="$(mktemp -d)"                                            # scratch folder for the generated JSON

# 1. email channel (reused when it exists)
# look for an existing channel with this address; `|| create` it only when none is found
CHANNEL=$(gcloud beta monitoring channels list --project "$PROJECT" --filter "labels.email_address=\"$EMAIL\"" --format "value(name)" 2>/dev/null | head -1)
if [[ -z "$CHANNEL" ]]; then
  CHANNEL=$(gcloud beta monitoring channels create --project "$PROJECT" --display-name "WhyLap team email" \
    --type email --channel-labels "email_address=$EMAIL" --format "value(name)")
  echo "email channel created for $EMAIL"
fi

# 2. the JSON definitions
# monitoring_config.py writes metric-*.json, policy-N.json, policies.txt and dashboard.json into $TMP
python3 "$HERE/monitoring_config.py" "$TMP" "$SERVICE" "$CHANNEL"

# 3. log based metrics: create, or update in place
for file in "$TMP"/metric-*.json; do
  # file name "metric-whylap_errors.json" -> metric name "whylap_errors"
  name=$(basename "$file" .json); name=${name#metric-}
  if gcloud logging metrics describe "$name" --project "$PROJECT" >/dev/null 2>&1; then
    gcloud logging metrics update "$name" --project "$PROJECT" --config-from-file "$file" >/dev/null && echo "metric $name updated"
  else
    gcloud logging metrics create "$name" --project "$PROJECT" --config-from-file "$file" >/dev/null && echo "metric $name created"
  fi
done

# 4. alert policies: replace any with the same display name (and the MS3 v1 policy "WhyLap API errors")
# policies cannot be updated by name, so delete any policy with the same display name and create it again
i=0
while IFS= read -r display; do
  i=$((i + 1))   # line i of policies.txt belongs to policy-i.json
  for name in $(gcloud alpha monitoring policies list --project "$PROJECT" --filter "displayName=\"$display\"" --format "value(name)"); do
    gcloud alpha monitoring policies delete "$name" --project "$PROJECT" --quiet
  done
  gcloud alpha monitoring policies create --project "$PROJECT" --policy-from-file "$TMP/policy-$i.json" >/dev/null && echo "policy '$display' created"
done < "$TMP/policies.txt"
for name in $(gcloud alpha monitoring policies list --project "$PROJECT" --filter 'displayName="WhyLap API errors"' --format "value(name)"); do
  gcloud alpha monitoring policies delete "$name" --project "$PROJECT" --quiet && echo "old policy 'WhyLap API errors' removed"
done

# 5. dashboard: replace the previous one
for name in $(gcloud monitoring dashboards list --project "$PROJECT" --filter 'displayName="WhyLap monitoring" OR displayName="WhyLap API"' --format "value(name)"); do
  gcloud monitoring dashboards delete "$name" --project "$PROJECT" --quiet
done
gcloud monitoring dashboards create --project "$PROJECT" --config-from-file "$TMP/dashboard.json" >/dev/null && echo "dashboard 'WhyLap monitoring' created"
rm -rf "$TMP"   # the generated JSON is not kept; the source of truth is monitoring_config.py

echo
echo "Dashboard:  https://console.cloud.google.com/monitoring/dashboards?project=$PROJECT"
echo "Alerts:     https://console.cloud.google.com/monitoring/alerting?project=$PROJECT"
echo "Logs:       https://console.cloud.google.com/logs/query?project=$PROJECT"
echo "Cloud Run:  https://console.cloud.google.com/run/detail/us-east1/$SERVICE/metrics?project=$PROJECT"
