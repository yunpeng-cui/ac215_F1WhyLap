# Shortcuts for the docker compose commands we use most.
# Each one is just the command underneath, you can always type that instead.

.PHONY: run pipeline verify data-pull data-push data-status down clean

# Run everything (collect, process, train, then serve api + app). Log saved in logs/
#   --build    rebuild images if a Dockerfile or the code changed
#   2>&1 | tee merge errors into the output, print it and save it to a timestamped log
#   $$         a literal $ for the shell ($ alone would be a make variable)
#   Note: make sees tee's exit code, so a failed run is not reported as a make error
run:
	mkdir -p logs
	docker compose up --build 2>&1 | tee logs/run_$$(date +%Y%m%d_%H%M%S).log

# Only the data and model steps, no api or app
pipeline:
	docker compose up --build collector processor trainer

# Validate the fully resolved multi-container configuration
verify:
	docker compose config --quiet

# Versioned frozen artifacts (requires: pip install "dvc[gs]")
data-pull:
	dvc pull

data-push:
	dvc push

data-status:
	dvc status --cloud

# Stop all containers (local data is kept)
down:
	docker compose down

# Stop all containers AND delete the local data volume
clean:
	docker compose down -v
