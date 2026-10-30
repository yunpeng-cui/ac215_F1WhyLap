# Shortcuts for the commands we use most. Each one is just the command underneath.

.PHONY: run app pipeline publish verify test data-pull data-push data-status down clean

# Everything: pipeline (collect, process, train) and the app (api + frontend). Log saved in logs/
#   $$ is a literal $ for the shell. make sees tee's exit code, so a failed run is not a make error
run:
	mkdir -p logs
	docker compose up --build 2>&1 | tee logs/run_$$(date +%Y%m%d_%H%M%S).log

# Only the app: api on :8000 and frontend on :8080, serving ./data/artifacts (run `make data-pull` first)
app:
	docker compose up --build api frontend

# Only the data and model steps (compose starts the collector and processors they depend on)
pipeline:
	docker compose up --build trainer-prerace trainer-inrace

# Copy the trained models from DATA_ROOT into ./data/artifacts and track the big files with DVC
publish:
	uv run python scripts/publish_artifacts.py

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
