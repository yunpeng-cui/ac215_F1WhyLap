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
COPY src/api-service/main.py src/api-service/agent.py src/api-service/monitoring.py src/api-service/checks.py src/api-service/agent_knowledge.md ./
# Explanation sentences are rendered at request time from the stored evidence packs. `main.py`
# loads this file directly from `src/model-trainer/explain` to avoid importing the trainer's
# heavy scientific dependencies, so the production image must preserve that repository path.
# It was previously absent from the image: prediction endpoints worked, but every Why request
# failed with a 500 as soon as `_renderer()` tried to open the missing file.
COPY src/model-trainer/explain/render.py ./src/model-trainer/explain/render.py
# SHAP factors and the plain sentences built from them, loaded the same way (standard library only)
COPY src/model-trainer/explain/shap_view.py ./src/model-trainer/explain/shap_view.py
RUN test -f /app/src/model-trainer/explain/render.py && test -f /app/src/model-trainer/explain/shap_view.py
# The live page's calendar. `main._openf1()` imports the collector's client by putting
# src/data-collector on sys.path - a path that exists in a checkout and not in this image, where
# everything is copied flat into /app. The import therefore raised ModuleNotFoundError, and
# `_session_calendar` catches every exception and returns an empty list, so the deployed page
# said "No upcoming sessions on the calendar" with the next race four hours away. Copied flat,
# which is where that import finds it; it needs only httpx and the standard library.
COPY src/data-collector/openf1_client.py ./openf1_client.py
# Frozen v0.2 predictions and metrics (restored by dvc pull in Cloud Build before docker build)
COPY data/artifacts/ ./data/artifacts/
COPY --from=frontend-build /frontend/dist ./frontend-dist
# Cloud Run sets $PORT (8080); exec so uvicorn receives stop signals
CMD ["sh", "-c", "exec /app/.venv/bin/uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --no-access-log"]
