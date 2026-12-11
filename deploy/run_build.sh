#!/usr/bin/env bash
# Start a Cloud Build trigger at one commit, wait for the build, show its log, and exit with its result.
#
#   bash deploy/run_build.sh <trigger> <commit sha> [substitutions]
#   bash deploy/run_build.sh whylap-main-deploy "$(git rev-parse origin/main)"
#   bash deploy/run_build.sh whylap-k8s "$(git rev-parse origin/main)" _ACTION=deploy
#
# Used by the deploy workflow (.github/workflows/deploy.yml), so that a build which runs inside
# Google Cloud is still waited for, shown and judged on the GitHub Actions page. Works the same
# from a laptop. The commit must be on GitHub: the trigger checks it out from there.

set -euo pipefail

PROJECT=${WHYLAP_PROJECT:-ac215-f1whylap}
REGION=${WHYLAP_REGION:-us-east1} # the only region where the GitHub repository is connected to Cloud Build
TRIGGER=${1:?usage: run_build.sh <trigger> <commit sha> [substitutions]}
SHA=${2:?usage: run_build.sh <trigger> <commit sha> [substitutions]}
SUBSTITUTIONS=${3:-}
TIMEOUT_MIN=${BUILD_TIMEOUT_MIN:-45}

export CLOUDSDK_CORE_DISABLE_PROMPTS=1
g() { gcloud --project "$PROJECT" "$@"; }

args=(builds triggers run "$TRIGGER" --region "$REGION" --sha "$SHA" --format='value(metadata.build.id)')
if [ -n "$SUBSTITUTIONS" ]; then args+=(--substitutions "$SUBSTITUTIONS"); fi
id=$(g "${args[@]}")
[ -n "$id" ] || { echo "the trigger $TRIGGER did not return a build id" >&2; exit 1; }
echo "build $id started by trigger $TRIGGER at ${SHA:0:7}${SUBSTITUTIONS:+ ($SUBSTITUTIONS)}"
echo "https://console.cloud.google.com/cloud-build/builds;region=$REGION/$id?project=$PROJECT"

status=""
last=""
polls=$((TIMEOUT_MIN * 4))
for _ in $(seq "$polls"); do
  status=$(g builds describe "$id" --region "$REGION" --format='value(status)' 2>/dev/null || true)
  if [ "$status" != "$last" ]; then
    echo "$(date -u +%H:%M:%S) UTC  ${status:-waiting for the build to appear}"
    last=$status
  fi
  case "$status" in
    SUCCESS | FAILURE | INTERNAL_ERROR | TIMEOUT | CANCELLED | EXPIRED) break ;;
  esac
  sleep 15
done

echo
echo "---------- build log ----------"
# The build writes to Cloud Logging only, where lines can arrive a few seconds after the build ends
sleep 5
g builds log "$id" --region "$REGION" 2>/dev/null || echo "(the log could not be read here; open the link above)"
echo "---------- end of build log ----------"

if [ "$status" = SUCCESS ]; then
  echo "build $id: SUCCESS"
else
  echo "build $id: ${status:-no result after $TIMEOUT_MIN minutes}" >&2
  exit 1
fi
