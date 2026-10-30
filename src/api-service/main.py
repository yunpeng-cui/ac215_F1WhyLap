"""Read-only API for WhyLap's exported MS2 prediction artifacts.

Replay DTOs use explicit allowlists. Final outcomes are exposed only by the
separate historical-analysis endpoint and never enter replay responses.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import monitoring
import pandas as pd
from agent import AgentNotConfigured, AgentUpstreamError, RaceAgent
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

# === Paths: where the served artifacts and the built frontend live ===
MODULE_PATH = Path(__file__).resolve()
# In local development this file lives under src/api-service. The production
# image copies it to /app/main.py, where only two parent entries exist.
REPO_ROOT = MODULE_PATH.parents[2] if len(MODULE_PATH.parents) > 2 else MODULE_PATH.parent
ARTIFACT_ROOT = Path(os.getenv("WHYLAP_ARTIFACT_ROOT", REPO_ROOT / "data" / "artifacts"))
# Folder names match the model versions written by the trainers and published with `make publish`
PRERACE_DIR = ARTIFACT_ROOT / os.getenv("PRERACE_MODEL_VERSION", "prerace-v0.2")
INRACE_DIR = ARTIFACT_ROOT / os.getenv("INRACE_MODEL_VERSION", "inrace-logreg-v0.2")
RACE_CATALOG_PATH = ARTIFACT_ROOT / "race_catalog.json"
FRONTEND_DIST = Path(os.getenv("WHYLAP_FRONTEND_DIST", REPO_ROOT / "frontend" / "dist"))

# Pre-race model registry: id -> display info + feature list (returned by /api/models)
PRERACE_MODELS = {
    "original": {
        "id": "original",
        "name": "Original",
        "version": "prerace-v0.2",
        "features": ["GridPosition", "QualiPosition", "DriverForm3"],
        "default": True,
    },
    "expanded": {
        "id": "expanded",
        "name": "Expanded",
        "version": "prerace-v0.2",
        "features": [
            "GridPosition",
            "QualiPosition",
            "DriverForm3",
            "QualiGapPct",
            "DriverPodiumRate3",
            "TeamForm3",
            "PitLaneStart",
            "PriorRaceCount",
            "QualiPositionMissing",
            "Q1Missing",
        ],
        "default": False,
    },
}

# === App and middleware ===
app = FastAPI(title="F1 WhyLap historical predictions API", version="0.2")
# Monitoring: JSON log line per request / error / prediction / artifact load, counters at GET /api/metrics
monitoring.install(app)


# Optional password for the public demo (HTTP Basic auth); off unless the env var is set
@app.middleware("http")
async def optional_demo_password(request: Request, call_next):
    """Protect a deployed demo when WHYLAP_DEMO_PASSWORD is configured.

    Local development remains unchanged because the password is opt-in. Cloud
    Run terminates TLS before this application, so Basic credentials are never
    sent over plaintext in the recommended deployment.
    """
    expected_password = os.getenv("WHYLAP_DEMO_PASSWORD")
    expected_password_hash = os.getenv("WHYLAP_DEMO_PASSWORD_SHA256")
    if not expected_password and not expected_password_hash:
        return await call_next(request)
    expected_user = os.getenv("WHYLAP_DEMO_USER", "whylap")
    header = request.headers.get("authorization", "")
    try:
        scheme, encoded = header.split(" ", 1)
        username, password = base64.b64decode(encoded).decode("utf-8").split(":", 1)
    except (ValueError, UnicodeDecodeError):
        scheme, username, password = "", "", ""
    if expected_password_hash:
        supplied_hash = hashlib.sha256(password.encode("utf-8")).hexdigest()
        password_allowed = hmac.compare_digest(supplied_hash, expected_password_hash.lower())
    else:
        password_allowed = hmac.compare_digest(password, expected_password)
    allowed = scheme.lower() == "basic" and hmac.compare_digest(username, expected_user) and password_allowed
    if not allowed:
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="WhyLap demo"'})
    return await call_next(request)


# CORS: let the Vite dev server (5173) and the nginx container (8080) call this API from a browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8080"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# === Helpers ===
# numpy/pandas value -> plain JSON value (NaN -> None)
def clean(value):
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


# (2025, 1) -> "2025_01"; parse_race_id does the reverse and returns 422 on bad input
def race_id(season, round_number) -> str:
    return f"{int(season)}_{int(round_number):02d}"


def parse_race_id(value: str) -> tuple[int, int]:
    try:
        season, round_number = value.split("_")
        return int(season), int(round_number)
    except (ValueError, AttributeError) as exc:
        raise HTTPException(422, "race_id must use YYYY_RR, for example 2025_01") from exc


# Race names from race_catalog.json, read once and cached
@lru_cache(maxsize=1)
def load_race_names() -> dict[str, str]:
    if not RACE_CATALOG_PATH.exists():
        return {}
    return json.loads(RACE_CATALOG_PATH.read_text(encoding="utf-8"))


def race_name(season, round_number) -> str:
    return load_race_names().get(race_id(season, round_number), f"Round {int(round_number)}")


# Fail fast with 503 if an artifact is missing expected columns
def require_columns(df: pd.DataFrame, required: set[str], label: str) -> pd.DataFrame:
    missing = sorted(required - set(df.columns))
    if missing:
        raise HTTPException(503, f"{label} artifact is missing columns: {', '.join(missing)}")
    return df


# === Artifact loaders: each file is read once per process, then cached by lru_cache ===
# Pre-race predictions: one row per driver per race, columns for both models
@lru_cache(maxsize=1)
def load_prerace() -> pd.DataFrame:
    path = PRERACE_DIR / "features_and_predictions.parquet"
    if not path.exists():
        raise HTTPException(503, f"pre-race artifact unavailable: {path}")
    df = require_columns(
        pd.read_parquet(path),
        {
            "Season",
            "Round",
            "DriverId",
            "Driver",
            "Team",
            "GridPosition",
            "FinishPosition",
            "Split",
            "original_Position",
            "original_WinProbability",
            "original_PodiumProbability",
            "expanded_Position",
            "expanded_WinProbability",
            "expanded_PodiumProbability",
        },
        "pre-race",
    )
    if df.duplicated(["Season", "Round", "DriverId"]).any():
        raise HTTPException(503, "pre-race artifact contains duplicate race-driver keys")
    monitoring.log_artifact(
        "preRace",
        df,
        ["GridPosition", "original_WinProbability", "expanded_WinProbability", "FinishPosition"],
        str(path),
    )
    return df


# In-race predictions: one row per driver per lap
@lru_cache(maxsize=1)
def load_inrace() -> pd.DataFrame:
    path = INRACE_DIR / "predictions.parquet"
    if not path.exists():
        raise HTTPException(503, "in-race predictions are not installed; replay is unavailable")
    df = require_columns(
        pd.read_parquet(path),
        {
            "Season",
            "Round",
            "LapNumber",
            "DriverId",
            "Driver",
            "TeamName",
            "Position",
            "win_prob",
            "podium_prob",
            "split",
        },
        "in-race",
    )
    if df.duplicated(["Season", "Round", "LapNumber", "DriverId"]).any():
        raise HTTPException(503, "in-race artifact contains duplicate race-lap-driver keys")
    monitoring.log_artifact("inRace", df, ["Position", "win_prob", "podium_prob", "GapToLeader", "Compound"], str(path))
    return df


# Rows of one race, or 404
def race_rows(df: pd.DataFrame, selected_race_id: str) -> pd.DataFrame:
    season, round_number = parse_race_id(selected_race_id)
    rows = df[(df["Season"] == season) & (df["Round"] == round_number)]
    if rows.empty:
        raise HTTPException(404, f"race {selected_race_id} not found")
    return rows


# One catalog entry per race, flagged with what it supports (pre-race forecast or replay)
def catalog_rows(df: pd.DataFrame, capability: str) -> dict[str, dict]:
    result = {}
    for season, round_number in df[["Season", "Round"]].drop_duplicates().itertuples(index=False):
        key = race_id(season, round_number)
        result[key] = {
            "raceId": key,
            "season": int(season),
            "round": int(round_number),
            "name": race_name(season, round_number),
            "capabilities": {"preRace": capability == "preRace", "replay": capability == "replay"},
        }
    return result


# === Endpoints ===
# Liveness + whether the artifacts are installed (used by the compose healthcheck)
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "artifacts": {
            "preRace": (PRERACE_DIR / "features_and_predictions.parquet").exists(),
            "inRace": (INRACE_DIR / "predictions.parquet").exists(),
        },
    }


# Race list: merges both artifacts, optional task/season filters, newest first
@app.get("/api/races")
def races(task: Literal["preRace", "inRace"] | None = None, season: int | None = None):
    catalog = {}
    for loader, capability in ((load_prerace, "preRace"), (load_inrace, "replay")):
        try:
            branch = catalog_rows(loader(), capability)
        except HTTPException as exc:
            if exc.status_code == 503:
                continue
            raise
        for key, value in branch.items():
            if key in catalog:
                catalog[key]["capabilities"][capability] = True
            else:
                catalog[key] = value
    rows = list(catalog.values())
    if season is not None:
        rows = [row for row in rows if row["season"] == season]
    if task:
        capability = "preRace" if task == "preRace" else "replay"
        rows = [row for row in rows if row["capabilities"][capability]]
    return sorted(rows, key=lambda row: (row["season"], row["round"]), reverse=True)


# Models available for a task
@app.get("/api/models")
def models(task: Literal["preRace", "inRace"]):
    if task == "preRace":
        return list(PRERACE_MODELS.values())
    return [
        {
            "id": "inrace-logreg-v0.2",
            "name": "In-race logistic regression",
            "version": "inrace-logreg-v0.2",
            "available": (INRACE_DIR / "predictions.parquet").exists(),
        }
    ]


# Pre-race forecast for one race, sorted by win probability
@app.get("/api/races/{selected_race_id}/prerace")
def prerace(selected_race_id: str, model_id: str = "original"):
    model = PRERACE_MODELS.get(model_id)
    if not model:
        raise HTTPException(422, f"unknown pre-race model: {model_id}")
    rows = race_rows(load_prerace(), selected_race_id).sort_values(
        [f"{model_id}_WinProbability", "DriverId"], ascending=[False, True]
    )
    drivers = [
        {
            "driverId": str(row.DriverId),
            "code": str(row.Driver),
            "team": str(row.Team),
            "grid": clean(row.GridPosition),
            "predictedFinish": clean(getattr(row, f"{model_id}_Position")),
            "winProbability": clean(getattr(row, f"{model_id}_WinProbability")),
            "podiumProbability": clean(getattr(row, f"{model_id}_PodiumProbability")),
        }
        for row in rows.itertuples(index=False)
    ]
    first = rows.iloc[0]
    split = str(first["Split"]).lower()
    monitoring.log_prediction("preRace", model_id, selected_race_id, split, drivers)
    return {
        "raceId": selected_race_id,
        "season": int(first["Season"]),
        "round": int(first["Round"]),
        "name": race_name(first["Season"], first["Round"]),
        "model": model,
        "split": split,
        "driverCount": len(drivers),
        "drivers": drivers,
    }


# Official finish order. Needs ?context=historical-analysis so replay views can't leak the outcome by accident
@app.get("/api/races/{selected_race_id}/results")
def results(selected_race_id: str, context: str = Query(..., pattern="^historical-analysis$")):
    del context
    rows = race_rows(load_prerace(), selected_race_id).sort_values(["FinishPosition", "DriverId"])
    return {
        "raceId": selected_race_id,
        "results": [
            {
                "driverId": str(row.DriverId),
                "code": str(row.Driver),
                "finishPosition": clean(row.FinishPosition),
            }
            for row in rows.itertuples(index=False)
        ],
    }


# Which laps have in-race predictions (drives the replay slider)
@app.get("/api/races/{selected_race_id}/laps")
def laps(selected_race_id: str, model_id: str = "inrace-logreg-v0.2"):
    if model_id != "inrace-logreg-v0.2":
        raise HTTPException(422, f"unknown in-race model: {model_id}")
    rows = race_rows(load_inrace(), selected_race_id)
    available = sorted(int(value) for value in rows["LapNumber"].dropna().unique())
    return {
        "raceId": selected_race_id,
        "modelId": model_id,
        "availableLaps": available,
        "firstAvailableLap": available[0],
        "lastAvailableLap": available[-1],
        "plannedLaps": None,
        "complete": None,
    }


# Every driver at the end of one lap: position, gaps, tyres, stops, win/podium probability
@app.get("/api/races/{selected_race_id}/laps/{lap}")
def lap_snapshot(selected_race_id: str, lap: int, model_id: str = "inrace-logreg-v0.2"):
    if model_id != "inrace-logreg-v0.2":
        raise HTTPException(422, f"unknown in-race model: {model_id}")
    snapshot = race_rows(load_inrace(), selected_race_id)
    snapshot = snapshot[snapshot["LapNumber"] == lap].sort_values(["Position", "DriverId"])
    if snapshot.empty:
        raise HTTPException(404, f"lap {lap} is unavailable for {selected_race_id}")
    fields = (
        ("gapToLeader", "GapToLeader"),
        ("compound", "Compound"),
        ("tyreLife", "TyreLife"),
        ("stops", "Stops"),
        ("raceProgress", "RaceProgress"),
    )
    drivers = []
    for row in snapshot.itertuples(index=False):
        item = {
            "driverId": str(row.DriverId),
            "code": str(row.Driver),
            "team": str(row.TeamName),
            "position": clean(row.Position),
            "winProbability": clean(row.win_prob),
            "podiumProbability": clean(row.podium_prob),
        }
        item.update({target: clean(getattr(row, source, None)) for target, source in fields})
        drivers.append(item)
    # Top driver by probability (the list is sorted by track position)
    top = max(drivers, key=lambda d: d["winProbability"] or 0)
    monitoring.log_prediction("inRace", model_id, selected_race_id, str(snapshot.iloc[0]["split"]), [top], lap=lap)
    return {"raceId": selected_race_id, "lap": lap, "modelId": model_id, "drivers": drivers}


# One driver's win/podium probability lap by lap, up to through_lap (never future laps)
@app.get("/api/races/{selected_race_id}/drivers/{driver_id}/probs")
def driver_probabilities(
    selected_race_id: str,
    driver_id: str,
    through_lap: int = Query(..., ge=0),
    model_id: str = "inrace-logreg-v0.2",
):
    if model_id != "inrace-logreg-v0.2":
        raise HTTPException(422, f"unknown in-race model: {model_id}")
    rows = race_rows(load_inrace(), selected_race_id)
    rows = rows[(rows["DriverId"].astype(str) == driver_id) & (rows["LapNumber"] <= through_lap)]
    rows = rows.sort_values("LapNumber")
    if rows.empty:
        raise HTTPException(404, f"driver {driver_id} has no data through lap {through_lap}")
    return {
        "raceId": selected_race_id,
        "driverId": driver_id,
        "throughLap": through_lap,
        "history": [
            {
                "lap": int(row.LapNumber),
                "winProbability": clean(row.win_prob),
                "podiumProbability": clean(row.podium_prob),
            }
            for row in rows.itertuples(index=False)
        ],
    }


# Held-out metrics + baselines, read from each model's metrics.json
@app.get("/api/evaluation")
def evaluation(task: Literal["preRace", "inRace"], model_id: str, split: str = "test"):
    if split not in {"train", "validation", "test"}:
        raise HTTPException(422, "split must be train, validation, or test")
    if task == "preRace":
        if model_id not in PRERACE_MODELS:
            raise HTTPException(422, f"unknown pre-race model: {model_id}")
        path = PRERACE_DIR / "metrics.json"
        if not path.exists():
            raise HTTPException(503, "pre-race metrics are unavailable")
        data = json.loads(path.read_text(encoding="utf-8"))
        if split not in data["metrics"]:
            raise HTTPException(404, f"split {split} is unavailable")
        return {
            "task": task,
            "modelId": model_id,
            "modelVersion": "prerace-v0.2",
            "split": split,
            "sampleUnit": "driver-race",
            "counts": data["split_counts"].get(split),
            "metrics": data["metrics"][split][model_id],
            "baselines": {
                "grid": data["metrics"][split].get("grid"),
                "historicalGrid": data["metrics"][split].get("historical_grid"),
            },
            "protocol": data["protocol"],
        }
    if split == "validation":
        raise HTTPException(404, "the in-race handoff has no validation split")
    if model_id != "inrace-logreg-v0.2":
        raise HTTPException(422, f"unknown in-race model: {model_id}")
    path = INRACE_DIR / "metrics.json"
    if not path.exists():
        raise HTTPException(503, "in-race metrics are not installed")
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data[split]
    overall = metrics.get("all", metrics)
    return {
        "task": task,
        "modelId": model_id,
        "modelVersion": "inrace-logreg-v0.2",
        "split": split,
        "sampleUnit": "driver-lap snapshot",
        "counts": {"rows": overall.get("rows")},
        "metrics": metrics,
        "trainRaces": data.get("train_races"),
        "testRaces": data.get("test_races"),
        "protocol": (
            "Chronological race split: 124 training races and 46 held-out test races. No validation split was exported."
        ),
    }


# === Race Agent (logic in agent.py) ===
# Request schemas: pydantic checks types and length limits before the agent runs
class AgentContext(BaseModel):
    raceId: str | None = Field(default=None, max_length=16)
    raceName: str | None = Field(default=None, max_length=80)
    lap: int | None = Field(default=None, ge=0, le=200)
    driverId: str | None = Field(default=None, max_length=64)
    preRaceModelId: str | None = Field(default=None, max_length=32)


class AgentTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=6000)


class AgentQuery(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    context: AgentContext | None = None
    history: list[AgentTurn] = Field(default_factory=list, max_length=12)


# The agent's tools call these same endpoint functions, so it sees exactly what the UI sees
race_agent = RaceAgent(
    {
        "races": races,
        "prerace": prerace,
        "results": results,
        "laps": laps,
        "lap_snapshot": lap_snapshot,
        "driver_probabilities": driver_probabilities,
        "evaluation": evaluation,
    }
)


@app.get("/api/agent/status")
def agent_status():
    return race_agent.status()


@app.post("/api/agent/query")
def agent_query(query: AgentQuery):
    """Gateway to the Race Agent: answers with the tools it called, so the UI can show the working flow."""
    try:
        return race_agent.answer(
            query.question.strip(),
            context=query.context.model_dump(exclude_none=True) if query.context else None,
            history=[turn.model_dump() for turn in query.history],
        )
    except AgentNotConfigured as exc:
        raise HTTPException(503, "The Race Agent is not configured on this server (missing DEEPSEEK_API_KEY).") from exc
    except AgentUpstreamError as exc:
        raise HTTPException(502, f"The language model service failed: {exc}") from exc


# === Frontend (production image only) ===
# Catch-all: serve built React files; unknown paths get index.html so React Router can route them
@app.get("/{frontend_path:path}", include_in_schema=False)
def frontend(frontend_path: str):
    """Serve the production React bundle and fall back to the SPA entrypoint."""
    if not FRONTEND_DIST.exists():
        raise HTTPException(404, "frontend bundle is not installed; run the Vite dev server locally")
    root = FRONTEND_DIST.resolve()
    candidate = (root / frontend_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise HTTPException(404, "frontend asset not found")
    if candidate.is_file():
        return FileResponse(candidate)
    return FileResponse(root / "index.html")
