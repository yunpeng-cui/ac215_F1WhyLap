# Shortcuts for the commands we use most. Each one is just the command underneath.

.PHONY: up run app pipeline explain publish checks monitoring-setup logs-errors logs-checks verify lint test test-cov test-integration test-api-integration test-scripts-cov test-system test-e2e data-pull data-push data-status down clean \
        k8s-up k8s-down k8s-preview k8s-init k8s-status k8s-scale k8s-deploy k8s-cert-status k8s-cert-reset \
        cloudrun-off cloudrun-on deploy-status \
        live-plan-now live-plan-dry live-auto-off live-auto-on

SHELL := /bin/bash

# Every run, app and pipeline command saves its output to logs/<target>_<time>.log (see docs/guides/monitoring.md)
#   $$ is a literal $ for the shell. make sees tee's exit code, so a failed run is not a make error
LOG = 2>&1 | tee logs/$@_$$(date +%Y%m%d_%H%M%S).log; test $${PIPESTATUS[0]} -eq 0

# ONE COMMAND on a fresh clone: restore the model outputs if missing, build, start the api and the
# frontend, wait until both are healthy, then return. App on http://localhost:8080, API on :8000.
# Same as `docker compose up --build --wait`; stop with `make down`. See scripts/up.sh.
up:
	mkdir -p logs
	bash scripts/up.sh $(LOG)

# Everything: pipeline (collect, process, train) and the app (api + frontend), in the foreground
run:
	mkdir -p logs
	docker compose --profile pipeline up --build $(LOG)

# Only the app, in the foreground (Ctrl-C stops it): api on :8000 and frontend on :8080, serving
# ./data/artifacts (restored automatically by the `artifacts` step when files are missing)
app:
	mkdir -p logs
	docker compose up --build artifacts api frontend $(LOG)

# Only the data and model steps (compose starts the collector and processors they depend on)
pipeline:
	mkdir -p logs
	docker compose --profile pipeline up --build trainer-prerace trainer-inrace $(LOG)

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

# Last 20 ERROR lines from the API (Cloud Run, and the GKE pods' own JSON lines) and the training jobs (Vertex AI)
logs-errors:
	gcloud logging read '(resource.type="cloud_run_revision" OR (resource.type="k8s_container" AND resource.labels.namespace_name="whylap" AND jsonPayload.event:*) OR resource.type="ml_job") AND severity>=ERROR' --project ac215-f1whylap --limit 20 --format='value(timestamp,jsonPayload.message,textPayload)'

# Last data and model check results from Cloud Logging
logs-checks:
	gcloud logging read 'jsonPayload.event=("data_check" OR "model_check" OR "checks_done")' --project ac215-f1whylap --limit 30 --format='value(timestamp,severity,jsonPayload.message)'

# --- Kubernetes on GKE (docs/guides/kubernetes.md). The cluster costs money while it exists: `make k8s-down` ---
# Everything in the cluster is one Pulumi program, deploy/pulumi/__main__.py: the cluster, the secret, the app
# (k8s/*.yaml) and its public entry (k8s/gateway.yaml). The fixed name and its certificate live outside the
# cluster so they survive k8s-down; deploy/platforms.sh looks after them.
K8S_PROJECT ?= ac215-f1whylap
K8S_STATE_BUCKET ?= ac215-f1whylap-pulumi-state
# The fixed address of the GKE site: https://$(K8S_HOST). A free name on Google's shared cloud.goog domain.
K8S_HOST ?= whylap.endpoints.$(K8S_PROJECT).cloud.goog
REPLICAS ?= 2

# How every Pulumi command below is called:
#   PULUMI_BACKEND_URL        the bucket where Pulumi records what it created (shared by the team, no `pulumi login`)
#   PULUMI_CONFIG_PASSPHRASE  empty: the state bucket is private and no secret is typed into Pulumi config
#   PATH                      adds the folder gcloud installs gke-gcloud-auth-plugin into (the cluster login)
PULUMI_CLI = PULUMI_BACKEND_URL=gs://$(K8S_STATE_BUCKET) PULUMI_CONFIG_PASSPHRASE= PULUMI_SKIP_UPDATE_CHECK=1 \
             PATH="$$PATH:$$HOME/google-cloud-sdk/bin" pulumi --cwd deploy/pulumi --color never
PULUMI = $(PULUMI_CLI) --stack dev
# The platform switches and the fixed name (see the head of deploy/platforms.sh for every command)
PLATFORMS = WHYLAP_PROJECT=$(K8S_PROJECT) K8S_HOST=$(K8S_HOST) PATH="$$PATH:$$HOME/google-cloud-sdk/bin" bash deploy/platforms.sh

# ONE COMMAND: latest release (the image tagged `release` by the last merge to main) -> cluster, secret, app,
# HTTPS entry on the fixed name. Creates what is missing and changes only what differs, so it is safe to run
# again; after a new release it rolls the new image out pod by pod.  Another image: K8S_IMAGE=...
#   line 2 points kubectl at the cluster, for the scale commands below
#   line 3 waits for the load balancer and points the name at it (the address is new with every new cluster)
k8s-up:
	K8S_IMAGE=$(K8S_IMAGE) K8S_HOST=$(K8S_HOST) $(PULUMI) up --yes
	@eval "$$($(PULUMI) stack output get_credentials)"
	@$(PLATFORMS) dns-point

# ONE COMMAND: delete the app, its load balancer and the cluster, so nothing keeps costing money.
# The name is pointed away first, so it never leads to an address that is no longer ours.
k8s-down:
	-@$(PLATFORMS) dns-park
	$(PULUMI) destroy --yes

# What the deploy after a merge to main runs (cloudbuild.k8s.yaml, _ACTION=deploy): update the cluster if there
# is one, and do nothing if there is none. It never creates a cluster: only a person does, with `make k8s-up`.
k8s-deploy:
	@state="$$($(PLATFORMS) k8s-state)" || exit 1; \
	if [ "$$state" = on ]; then \
	  $(MAKE) k8s-up K8S_IMAGE=$(K8S_IMAGE); \
	else \
	  echo "GKE: the cluster is down, so nothing was deployed there (make k8s-up starts it, on the newest release)"; \
	fi

# Show what `make k8s-up` would create, change or delete, without doing it
k8s-preview:
	K8S_IMAGE=$(K8S_IMAGE) K8S_HOST=$(K8S_HOST) $(PULUMI) preview

# Once per Google Cloud project: the state bucket, the `dev` stack, the fixed name and its certificate
k8s-init:
	gcloud storage buckets describe gs://$(K8S_STATE_BUCKET) --project $(K8S_PROJECT) >/dev/null 2>&1 || \
	  gcloud storage buckets create gs://$(K8S_STATE_BUCKET) --project $(K8S_PROJECT) --location us-east1 --uniform-bucket-level-access
	$(PULUMI_CLI) stack select dev --create
	@$(PLATFORMS) edge-init

# The HTTPS certificate: its state and expiry / throw it away and ask Google for a new one
k8s-cert-status:
	@$(PLATFORMS) cert-status
k8s-cert-reset:
	@$(PLATFORMS) cert-reset

# What runs, how many copies, on which node, and the public entry with its address
k8s-status:
	kubectl get deployment,pods,service,gateway,httproute -n whylap -o wide

# Ask for more or fewer copies by hand:  make k8s-scale REPLICAS=5
k8s-scale:
	kubectl scale deployment whylap-app -n whylap --replicas=$(REPLICAS)
	kubectl rollout status deployment/whylap-app -n whylap --timeout=300s
	kubectl get pods -n whylap -o wide

# --- Which platform serves the app (docs/guides/deployment.md) ---
# A merge to main is deployed to every platform that is on: Cloud Run while its site is open, GKE while a
# cluster exists. Each is switched separately; with both off a merge still builds and tags the release.
# Close the Cloud Run site: the address answers 404, nothing runs, nothing is billed. Settings are kept.
cloudrun-off:
	@$(PLATFORMS) cloudrun-off
# Open it again, on the newest release
cloudrun-on:
	@$(PLATFORMS) cloudrun-on
# Which platform is on, which image each serves, and both addresses
deploy-status:
	@$(PLATFORMS) status

# --- Race-day automation (deploy/LIVE_AUTOMATION_SETUP.md) ---
# Run the weekly planner now instead of waiting for Monday: sets the timers for races in the next 8 days.
live-plan-now:
	gcloud run jobs execute whylap-live-planner --region us-east1 --project $(K8S_PROJECT) --wait

# Print the timers the planner would set, without creating anything (reads the OpenF1 calendar only)
live-plan-dry:
	cd src/data-collector && uv run python ../../scripts/live_planner.py --dry-run

# Switch the automation off / on again (the manual commands keep working either way)
live-auto-off:
	gcloud scheduler jobs pause whylap-live-planner-weekly --location us-east1 --project $(K8S_PROJECT)
live-auto-on:
	gcloud scheduler jobs resume whylap-live-planner-weekly --location us-east1 --project $(K8S_PROJECT)

# Validate the resolved compose configuration
verify:
	docker compose --profile pipeline config --quiet

# The same lint CI runs: ruff (pinned to the pre-commit version) on src/, ESLint on frontend/
lint:
	uvx ruff@0.17.0 check src
	uvx ruff@0.17.0 format --check src
	cd frontend && npm run lint

# Every suite in the repository. This is what CI runs; see docs/guides/TESTING.md.
#
# `data-collector` was missing from this list, so the package with the lowest coverage was also
# the one nobody ran by habit.
#
# The api-service suite reads the DVC-tracked artifacts - run `make data-pull` first, or 24 of
# its tests fail on data that is simply not there.
test:
	cd src/data-collector && uv run pytest -q
	cd src/data-processor && uv run pytest -q
	cd src/model-trainer && uv run pytest -q
	cd src/api-service && WHYLAP_EXPLANATION_ROOT=$(PWD)/data/artifacts/explanations uv run pytest -q
	cd frontend && npm run test:run

# The same runs with coverage, and the same floor CI enforces, so a surprise happens here rather
# than on a pull request.
# MS5 raised it from 50 to 70 (the brief: at least 70% of lines for API and backend code).
COVERAGE_FLOOR ?= 70
test-cov:
	cd src/data-collector && uv run pytest tests -q --cov=. --cov-config=$(PWD)/.coveragerc --cov-fail-under=$(COVERAGE_FLOOR)
	cd src/data-processor && uv run pytest tests -q --cov=. --cov-config=$(PWD)/.coveragerc --cov-fail-under=$(COVERAGE_FLOOR)
	cd src/model-trainer  && uv run pytest tests -q --cov=. --cov-config=$(PWD)/.coveragerc --cov-fail-under=$(COVERAGE_FLOOR)
	cd src/api-service    && WHYLAP_EXPLANATION_ROOT=$(PWD)/data/artifacts/explanations uv run pytest tests -q --cov=. --cov-config=$(PWD)/.coveragerc --cov-fail-under=$(COVERAGE_FLOOR)

# One category at a time, for when a seam or a journey is what you are working on.
test-integration:
	cd src/data-collector && uv run pytest -q -m integration

# The API started for real (uvicorn, real HTTP) against a synthetic artifact tree it builds itself.
# Needs no `make data-pull` and no credentials - this is the suite CI runs on every pull request.
test-api-integration:
	cd src/api-service && uv run pytest integration_tests -q --cov=. --cov-config=$(PWD)/.coveragerc --cov-fail-under=$(COVERAGE_FLOOR)

# Coverage of scripts/ (the retrain and live-automation images' code), from the tests that exercise
# it in the trainer and collector suites. Reported, not enforced: see docs/guides/TESTING.md.
test-scripts-cov:
	cd src/model-trainer  && COVERAGE_FILE=$(PWD)/.coverage.scripts uv run pytest -q tests/test_live_runner_auto.py tests/test_weekly_job.py tests/test_race_ready.py tests/test_retrain_gate.py --cov=$(PWD)/scripts --cov-config=$(PWD)/.coveragerc --cov-report=
	cd src/data-collector && COVERAGE_FILE=$(PWD)/.coverage.scripts uv run pytest -q tests/test_live_automation.py --cov=$(PWD)/scripts --cov-config=$(PWD)/.coveragerc --cov-append --cov-report=term
test-system:
	cd src/api-service && WHYLAP_EXPLANATION_ROOT=$(PWD)/data/artifacts/explanations uv run pytest -q -m system

# Browser-level end-to-end. Builds the bundle, starts the API on 8111 and drives a real
# Chromium through it - `frontend/playwright.config.js` does all three. Needs the artifacts
# (make data-pull) and, once per machine, `npm run e2e:install` for the browser itself.
test-e2e:
	cd frontend && npx playwright test

# Frozen artifacts: restore from GCS, publish to GCS, compare with GCS
data-pull:
	uv run dvc pull

data-push:
	uv run dvc push

data-status:
	uv run dvc status --cloud

# Stop all containers (local data is kept)
down:
	docker compose --profile pipeline down

# Stop all containers AND delete the local data volume
clean:
	docker compose --profile pipeline down -v
