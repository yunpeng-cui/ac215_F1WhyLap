"""Step 4: small API that serves the model's predictions to the frontend.

Run locally: uv run uvicorn main:app --reload   then open http://localhost:8000/docs
"""

import os

import pandas as pd
from fastapi import FastAPI, HTTPException

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
MODEL_VERSION = os.getenv("MODEL_VERSION", "baseline-v0.1")

app = FastAPI(title="F1 WhyLap API")


def load_predictions() -> pd.DataFrame:
    return pd.read_parquet(f"{DATA_ROOT}/models/{MODEL_VERSION}/predictions.parquet")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/api/races")
def races():
    df = load_predictions()[["Season", "Round"]].drop_duplicates()
    return [{"race_id": f"{s}_{r:02d}", "season": int(s), "round": int(r)} for s, r in df.itertuples(index=False)]


@app.get("/api/races/{race_id}/prerace")
def prerace(race_id: str):
    """race_id looks like 2024_03."""
    season, rnd = race_id.split("_")
    df = load_predictions()
    race = df[(df["Season"] == int(season)) & (df["Round"] == int(rnd))]
    if race.empty:
        raise HTTPException(404, f"race {race_id} not found")
    cols = ["Driver", "Team", "GridPosition", "PredictedPosition", "FinishPosition"]
    drivers = race.sort_values("PredictedPosition")[cols].round(2).to_dict(orient="records")
    return {"race_id": race_id, "model_version": MODEL_VERSION, "drivers": drivers}
