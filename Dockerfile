FROM node:22-slim AS frontend-build
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    WHYLAP_ARTIFACT_ROOT=/app/data/artifacts \
    WHYLAP_FRONTEND_DIST=/app/frontend-dist
COPY src/api-service/pyproject.toml src/api-service/uv.lock ./
RUN uv sync --frozen --no-dev
COPY src/api-service/main.py src/api-service/agent.py src/api-service/agent_knowledge.md ./
COPY data/artifacts/ ./data/artifacts/
COPY --from=frontend-build /frontend/dist ./frontend-dist
CMD ["sh", "-c", "exec /app/.venv/bin/uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}"]
