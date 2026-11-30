# The `artifacts` step of `docker compose up`: restores the DVC-tracked model outputs into
# ./data/artifacts before the API starts, so a fresh clone needs Docker and nothing else
# (no uv, no dvc, no `make data-pull` by hand). See scripts/ensure_artifacts.sh.
#
# dvc and dvc-gs are pinned to the versions in the root uv.lock, so this container and
# `make data-pull` restore with the same DVC.
FROM python:3.12-slim

# git: DVC reads the repository it runs in (the .dvc pointers are tracked by git)
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "dvc==3.67.1" "dvc-gs==3.1.0"

# DVC would otherwise start a telemetry daemon after each command (see .github/workflows/tests.yml)
ENV DVC_NO_ANALYTICS=1

# The repository is mounted here by docker-compose.yml; the script comes with it
WORKDIR /repo
CMD ["bash", "scripts/ensure_artifacts.sh"]
