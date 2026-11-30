#!/usr/bin/env bash
# Make sure ./data/artifacts (and ./data/processed) hold what the API serves, restoring them with DVC
# when they are missing. Runs as the `artifacts` service of docker-compose.yml (image
# deploy/local/artifacts.Dockerfile), before the API starts; it also runs on a laptop with
# `uv run bash scripts/ensure_artifacts.sh`.
#
#   up to date already   -> exits 0 at once, no network, no credentials needed
#   missing or changed   -> dvc pull from gs://ac215-f1whylap-data/dvc, with the first credential found:
#                             1. GOOGLE_APPLICATION_CREDENTIALS, if it points at a file
#                             2. ../secrets/whylap-pipeline.json (the pipeline's service account key)
#                             3. gcloud application-default login (~/.config/gcloud)
#                           and fails with what to do if there is none.
set -euo pipefail

cd "$(dirname "$0")/.."
export DVC_NO_ANALYTICS=1

# The repository is bind-mounted, so its owner is not this container's user. Git refuses to
# read such a repository unless it is marked safe, and DVC reads it through git.
if [ -f /.dockerenv ]; then
  git config --global --add safe.directory "$(pwd)" 2>/dev/null || true
fi

step() { printf '[artifacts] %s\n' "$*"; }

# What the API reads: data/artifacts (predictions, explanations, tracks; ~450 MB) and the
# processed training tables (data/processed.dvc, ~30 MB), which the driver-profile route and the
# agent's get_driver_profile tool read. Nothing else in the repository is pulled.
TARGETS=(-R data/artifacts data/processed.dvc)

# Local comparison of every .dvc pointer under data/artifacts with the files on disk and the
# local DVC cache; no network. Clean only when every file is present, matches its pointer and is
# in the cache. "not in cache" is NOT taken as clean: DVC prints it whenever the pointer's object
# is absent from the cache, including when the file on disk is an older version (found on a
# checkout whose predictions were 24 races behind the pointers merged since).
# (`-q` is what makes the exit status mean "up to date": without it dvc status exits 0 either way.)
if dvc status -q "${TARGETS[@]}" >/dev/null 2>&1; then
  step "data/artifacts and data/processed match the committed .dvc pointers; nothing to restore"
  exit 0
fi
status=$(dvc status "${TARGETS[@]}" 2>&1) || true
if grep -q "ERROR" <<<"$status"; then
  printf '%s\n' "$status" >&2
  step "dvc status failed; see the message above" >&2
  exit 1
fi
grep -E '^[[:space:]]+(deleted|modified|not in cache):' <<<"$status" | sed 's/^[[:space:]]*/[artifacts]   /' || true

step "files are missing or out of date; restoring them with dvc pull (about 480 MB the first time)"

if [ -n "${GOOGLE_APPLICATION_CREDENTIALS:-}" ] && [ -f "${GOOGLE_APPLICATION_CREDENTIALS}" ]; then
  step "credential: GOOGLE_APPLICATION_CREDENTIALS"
elif [ -f /secrets/whylap-pipeline.json ]; then
  export GOOGLE_APPLICATION_CREDENTIALS=/secrets/whylap-pipeline.json
  step "credential: service account key ../secrets/whylap-pipeline.json"
elif [ -f "${HOME}/.config/gcloud/application_default_credentials.json" ]; then
  unset GOOGLE_APPLICATION_CREDENTIALS
  step "credential: gcloud application-default login"
else
  cat >&2 <<'EOF'
[artifacts] No Google Cloud credential found, so the model outputs cannot be downloaded.
[artifacts] The API serves files restored from gs://ac215-f1whylap-data/dvc. Do ONE of these, then run the same command again:
[artifacts]   gcloud auth application-default login          (an account with read access to the bucket)
[artifacts]   or put a service account key at ../secrets/whylap-pipeline.json
EOF
  exit 1
fi

if ! dvc pull "${TARGETS[@]}"; then
  cat >&2 <<'EOF'
[artifacts] dvc pull failed. If the message above says 403 or "permission", the account needs read
[artifacts] access to gs://ac215-f1whylap-data (ask the team). Anything already restored is kept;
[artifacts] running the command again continues where this stopped.
EOF
  exit 1
fi

step "restored; data/artifacts and data/processed match the committed .dvc pointers"
