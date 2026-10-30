# One pipeline step = one image. The 4 Python images share this recipe; only CMD differs.
# Build: docker compose build <service>   Run alone: docker compose run --rm --no-deps <service>

# Small Debian image with Python 3.12 (matches requires-python in pyproject.toml)
FROM python:3.12-slim

# Copy only the uv binary out of uv's official image (version pinned so builds repeat)
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv

# All later paths are relative to /app
WORKDIR /app
# Dependency files first, code later: editing the script reuses the cached install layer
COPY pyproject.toml uv.lock ./
# Install exactly what uv.lock says into /app/.venv (--frozen: never re-resolve, --no-dev: skip dev tools)
RUN uv sync --frozen --no-dev
# Put the venv first on PATH, so `python` and `uvicorn` mean the venv versions
ENV PATH="/app/.venv/bin:$PATH"

# Copy the code (.dockerignore keeps out .venv and __pycache__)
COPY . .
# Serve main.py's FastAPI app; 0.0.0.0 = reachable from outside the container (port mapping, nginx).
# --no-access-log: monitoring.py logs every request as JSON, uvicorn's own access log would duplicate it
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
