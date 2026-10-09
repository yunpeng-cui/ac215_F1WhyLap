# F1 WhyLap

Who's winning, and why, every lap. AC215 project (Kyle Wang, Leo Li, Sia Sheng, Yunpeng Cui).

## Run it

```bash
cp .env.example .env
make run        # same as: docker compose up --build
```

API docs: http://localhost:8000/docs   App: http://localhost:8080
Full setup (uv, GCP, VM): [docs/SETUP.md](docs/SETUP.md)

## Containers

| Container | Folder | Does | Writes |
|---|---|---|---|
| collector | `src/data-collector` | downloads races from FastF1 | `raw/<DATA_VERSION>/` |
| processor | `src/data-processor` | cleans and builds features | `processed/<DATA_VERSION>/prerace.parquet` |
| trainer | `src/model-trainer` | grid baseline vs linear regression | `models/<MODEL_VERSION>/` |
| api | `src/api-service` | serves predictions (FastAPI) | |
| frontend | `frontend/` | React app, nginx forwards `/api` | |

## Data versions

| Version | What | Used by |
|---|---|---|
| raw v0.1 | 2024 rounds 1 to 6 (results, quali, laps, weather) | processor |
| processed v0.1 | one row per driver per race | trainer |
| model baseline-v0.1 | linear regression on grid, quali, driver form | api |
