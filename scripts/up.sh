#!/usr/bin/env bash
# `make up`: the app from a fresh clone with one command.
#
#   1. Docker is running (on a Mac, Docker Desktop is started if it is not)
#   2. docker compose up --build --wait
#        artifacts  restores ./data/artifacts from DVC if files are missing, then exits 0
#        api        FastAPI on :8000, starts after artifacts, healthy once /api/health answers
#        frontend   nginx on :8080 with the React app, forwards /api to the api; starts once the api is healthy
#   3. the app answers through the frontend, the same path a browser takes
#
# Nothing to edit first: no .env is needed (compose reads .env.example and an optional .env).
# The Race Agent needs DEEPSEEK_API_KEY in .env; without it the app runs and the agent says so.
set -euo pipefail
cd "$(dirname "$0")/.."

say() { printf '\n==> %s\n' "$*"; }

say "Checking Docker"
if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed. Install Docker Desktop (https://docs.docker.com/get-docker/) and run make up again." >&2
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  if [ "$(uname)" = "Darwin" ] && open -a Docker 2>/dev/null; then
    printf 'Starting Docker Desktop'
    for _ in $(seq 1 60); do
      docker info >/dev/null 2>&1 && break
      printf '.'; sleep 2
    done
    echo
  fi
  docker info >/dev/null 2>&1 || { echo "Docker is installed but not running. Start it and run make up again." >&2; exit 1; }
fi
docker compose version

say "Building and starting artifacts -> api -> frontend (first build takes a few minutes)"
if ! docker compose up --build --wait --wait-timeout 600 artifacts api frontend; then
  echo >&2
  echo "Start-up failed. The last lines of each step:" >&2
  docker compose logs --no-color --tail 25 artifacts api frontend >&2 || true
  exit 1
fi

say "Checking the app through the frontend (browser path: :8080 -> nginx -> api)"
health=$(curl -fsS --retry 10 --retry-delay 2 --retry-all-errors http://localhost:8080/api/health)
echo "GET http://localhost:8080/api/health -> $health"
races=$(curl -fsS http://localhost:8080/api/races | python3 -c 'import json,sys; print(len(json.load(sys.stdin)))')
echo "GET http://localhost:8080/api/races -> $races races"

docker compose ps

cat <<'EOF'

WhyLap is running.
  App            http://localhost:8080
  API docs       http://localhost:8000/docs
  Logs           docker compose logs -f api frontend
  Stop           make down
EOF
