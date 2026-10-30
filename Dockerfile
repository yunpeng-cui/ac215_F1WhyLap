# Production image for Cloud Run (built by cloudbuild.yaml): ONE container serves API + React app.
# Stage 1 builds the frontend; stage 2 installs the API with uv and copies the built files in.
FROM node:22-slim AS frontend-build
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python 3.12 image that already contains uv
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
# Compile .pyc at build time (faster start); paths main.py reads for artifacts and the frontend
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    WHYLAP_ARTIFACT_ROOT=/app/data/artifacts \
    WHYLAP_FRONTEND_DIST=/app/frontend-dist
COPY src/api-service/pyproject.toml src/api-service/uv.lock ./
RUN uv sync --frozen --no-dev
COPY src/api-service/main.py src/api-service/agent.py src/api-service/monitoring.py src/api-service/agent_knowledge.md ./
# Frozen v0.2 predictions and metrics (restored by dvc pull in Cloud Build before docker build)
COPY data/artifacts/ ./data/artifacts/
COPY --from=frontend-build /frontend/dist ./frontend-dist
# Cloud Run sets $PORT (8080); exec so uvicorn receives stop signals
CMD ["sh", "-c", "exec /app/.venv/bin/uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --no-access-log"]
