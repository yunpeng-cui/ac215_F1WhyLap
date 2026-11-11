# Shortcuts for the commands we use most. Each one is just the command underneath.

.PHONY: run app pipeline explain publish checks monitoring-setup logs-errors logs-checks verify test data-pull data-push data-status down clean

SHELL := /bin/bash

# Every run, app and pipeline command saves its output to logs/<target>_<time>.log (see docs/monitoring.md)
#   $$ is a literal $ for the shell. make sees tee's exit code, so a failed run is not a make error
LOG = 2>&1 | tee logs/$@_$$(date +%Y%m%d_%H%M%S).log; test $${PIPESTATUS[0]} -eq 0

# Everything: pipeline (collect, process, train) and the app (api + frontend)
run:
	mkdir -p logs
	docker compose up --build $(LOG)

# Only the app: api on :8000 and frontend on :8080, serving ./data/artifacts (run `make data-pull` first)
app:
	mkdir -p logs
	docker compose up --build api frontend $(LOG)

# Only the data and model steps (compose starts the collector and processors they depend on)
pipeline:
	mkdir -p logs
	docker compose up --build trainer-prerace trainer-inrace $(LOG)

# SHAP explanation packs for the published replays (refit per race, verified against the artifacts)
explain:
	mkdir -p logs
	bash scripts/regenerate_explanations.sh $(LOG)

# Copy the trained models from DATA_ROOT into ./data/artifacts and track the big files with DVC
publish:
	mkdir -p logs
	uv run python scripts/publish_artifacts.py $(LOG)

# Data and model checks on the installed artifacts (manifest, nulls, probabilities, prediction vs outcome)
checks:
	cd src/api-service && WHYLAP_STARTUP_CHECKS=0 uv run python checks.py

# Cloud Monitoring: log based metrics, alert policies (errors, data check, model check, latency) and the dashboard
monitoring-setup:
	bash scripts/setup_monitoring.sh

# Last 20 ERROR lines from the API (Cloud Run) and the training jobs (Vertex AI)
logs-errors:
	gcloud logging read '(resource.type="cloud_run_revision" OR resource.type="ml_job") AND severity>=ERROR' --project ac215-f1whylap --limit 20 --format='value(timestamp,jsonPayload.message,textPayload)'

# Last data and model check results from Cloud Logging
logs-checks:
	gcloud logging read 'jsonPayload.event=("data_check" OR "model_check" OR "checks_done")' --project ac215-f1whylap --limit 30 --format='value(timestamp,severity,jsonPayload.message)'

# Validate the resolved compose configuration
verify:
	docker compose config --quiet

# Unit tests of every container that has them
test:
	cd src/data-processor && uv run pytest -q
	cd src/model-trainer && uv run pytest -q
	cd src/api-service && uv run pytest -q

# Frozen artifacts: restore from GCS, publish to GCS, compare with GCS
data-pull:
	uv run dvc pull

data-push:
	uv run dvc push

data-status:
	uv run dvc status --cloud

# Stop all containers (local data is kept)
down:
	docker compose down

# Stop all containers AND delete the local data volume
clean:
	docker compose down -v
