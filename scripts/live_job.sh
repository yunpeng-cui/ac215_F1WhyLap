#!/bin/sh
# What the Cloud Run Job whylap-live-runner runs on race day (deploy/LIVE_AUTOMATION_SETUP.md, step 4).
#
# The race-day timer starts the job with WHYLAP_SESSION_KEY set (scripts/live_planner.py). The model
# bundle is not in the image - only its DVC pointer is - so it is pulled first, as the job did
# before (deploy/LIVE_CLOUD.md). Then `auto` follows the Race and stops by itself after the flag.
#
# Arguments, when given, replace `auto`, so the same job can still run a rehearsal by hand:
#   gcloud run jobs execute whylap-live-runner --region us-east1 \
#     --args run,--entry,/live-share/config/9636_entry.json,--replay,--speed,20,--max-ticks,40
set -eu
export DVC_NO_ANALYTICS=1   # DVC's usage report once crashed a Cloud Build step (cloudbuild.yaml)
dvc pull data/artifacts/inrace-live.dvc
# (An empty single argument is what `gcloud run jobs update --args=""` leaves; it means none.)
if [ "$#" -gt 0 ] && [ -n "$1" ]; then
  exec python scripts/live_runner.py "$@"
fi
exec python scripts/live_runner.py auto
