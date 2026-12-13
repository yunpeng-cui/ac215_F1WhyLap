# WhyLap frontend

React / Vite app for historical F1 pre-race forecasts, lap by lap replay and the Race Agent. Pages only call the read-only FastAPI endpoints under `/api` ([data contract](../docs/design/frontend-data-contract.md)); no mock probability is substituted when an artifact is unavailable.

## Run locally

Terminal 1, API from the repo root (`make data-pull` first so the artifacts exist):

```bash
uv sync --project src/api-service
cd src/api-service && uv run uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
cd frontend && npm ci && npm run dev
```

Open http://127.0.0.1:5173. Vite proxies `/api` to port 8000. Node 20.19 or newer.

## Structure

* `src/App.jsx`: layout, navigation, shared state (selected race, lap, models) via `useApp()`
* `src/pages/`: Overview (home), PreRace, Live, SimulatedLive (Race Replay, `/replay`), Agent, Settings, plus the Developer Center pages Evaluation and DataPage (`/about`), which are outside the main navigation
* `src/components/ui.jsx`: Card, Notice, DriverTag, Bar and small helpers; `Markdown.jsx` renders agent answers
* `src/data/api.js`: the only place that calls the API; `agentPrefs.js` and `upcoming.js` hold browser-local defaults and the calendar snapshot

## Production build

```bash
npm run build
```

The root `Dockerfile` builds this bundle and FastAPI serves it with the API (Cloud Run and GKE); `frontend/Dockerfile` serves it with nginx for `docker compose`. See [docs/guides/deployment.md](../docs/guides/deployment.md).
