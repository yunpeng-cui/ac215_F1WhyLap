# Demo

## Start

Docker: `make data-pull` once, then `make app`, open http://localhost:8080.

Without Docker (hot reload), from the repo root:

```bash
uv sync --project src/api-service
cd src/api-service && uv run uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Second terminal:

```bash
cd frontend && npm ci && npm run dev
```

Open http://127.0.0.1:5173. Set `DEEPSEEK_API_KEY` in the shell (or in `.env` for Docker) to enable the Race Agent.

## Flow

1. Home: the race catalog (2018 to 2026) with independent Pre-Race and Replay badges, upcoming calendar.
2. Pre-Race: pick 2025 R1, keep the default model (the ensemble), turn on model comparison, then actual results. Position is a continuous score; probabilities are per driver marginals.
3. Race Replay: pick 2025 R24, step through laps, select a driver, use Play and the speed control. The probability history stops at the displayed lap: no future laps, no outcome.
4. Race Agent: ask a question in replay context ("why is VER dropping?"). The working flow shows every endpoint the agent called.
5. Developer Center (`/evaluation`, `/about`, not in the main navigation): the pre-race models on their held-out races against the grid baselines, in-race metrics by race stage against the leader / top-3 baselines, data lineage and limits.

## Checks before a demo

```bash
make test                      # api tests need the artifacts
cd frontend && npm run build
```
