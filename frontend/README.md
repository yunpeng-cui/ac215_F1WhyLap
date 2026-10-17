# WhyLap frontend

React/Vite frontend for historical F1 pre-race forecasts and lap-by-lap replay. Product pages consume the read-only FastAPI endpoints under `/api`; no mock probability is substituted when an artifact is unavailable.

## Run locally

Start the API from the repository root in terminal 1:

```powershell
uv sync --project src/api-service --python 3.12
cd src/api-service
uv run uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Start the frontend in terminal 2:

```powershell
cd frontend
npm ci
npm run dev
```

Open <http://127.0.0.1:5173>. Vite proxies `/api` to port 8000. Node 20.19 or newer is required.

If Race Replay is unavailable after a fresh clone, install the ignored GCS export from the repository root:

```powershell
.\scripts\install-demo-artifacts.ps1
```

This requires Google Cloud CLI access to `gs://ac215-f1whylap-data`.

## Product structure

- Home: onboarding workflows, upcoming calendar snapshot, historical catalog.
- Pre-Race: frozen Original and Expanded forecasts plus opt-in actual results.
- Race Replay: cached and prefetched lap snapshots with spoiler-safe history.
- Race Agent: honest preview until a grounded explanation endpoint is connected.
- Settings: browser-local model and replay defaults.
- Developer Center: evaluation exports, data lineage, limitations and roadmap. It is intentionally outside the public primary navigation.

## Production build

```powershell
npm run build
```

The root Dockerfile builds this bundle and lets FastAPI serve it with the API. See [`docs/deployment.md`](../docs/deployment.md) for the password-protected Cloud Run path.
