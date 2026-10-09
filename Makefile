# Shortcuts for the docker compose commands we use most.
# Each one is just the command underneath, you can always type that instead.

.PHONY: run pipeline down clean

# Run everything (collect, process, train, then serve api + app). Log saved in logs/
run:
	mkdir -p logs
	docker compose up --build 2>&1 | tee logs/run_$$(date +%Y%m%d_%H%M%S).log

# Only the data and model steps, no api or app
pipeline:
	docker compose up --build collector processor trainer

# Stop all containers (local data is kept)
down:
	docker compose down

# Stop all containers AND delete the local data volume
clean:
	docker compose down -v
