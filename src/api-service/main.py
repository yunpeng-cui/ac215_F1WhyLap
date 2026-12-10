"""Read-only API for WhyLap's exported MS2 prediction artifacts.

Replay DTOs use explicit allowlists. Final outcomes are exposed only by the
separate historical-analysis endpoint and never enter replay responses.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import json
import os
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal

import checks
import monitoring
import pandas as pd
from agent import AgentNotConfigured, AgentUpstreamError, RaceAgent
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

# === Paths: where the served artifacts and the built frontend live ===
MODULE_PATH = Path(__file__).resolve()
# In local development this file lives under src/api-service. The production
# image copies it to /app/main.py, where only two parent entries exist.
REPO_ROOT = MODULE_PATH.parents[2] if len(MODULE_PATH.parents) > 2 else MODULE_PATH.parent


def _load_credentials() -> None:
    """Put `.env` into the environment before anything reads it.

    This used to happen as a side effect of the first calendar lookup, which imports the OpenF1
    client. That made the Race Agent's configured/unconfigured state depend on whether anyone had
    asked for the calendar yet: `/api/agent/status` answered "not configured" on a fresh process
    holding a perfectly good key. Credentials are startup work, not request work.
    """
    import sys

    collector = str(REPO_ROOT / "src" / "data-collector")
    if collector not in sys.path:
        sys.path.insert(0, collector)
    try:
        from openf1_client import load_env

        load_env()
    except Exception as exc:  # noqa: BLE001 - a service that cannot read .env still serves artifacts
        # Carrying on is right; saying nothing is not. This swallowed a `UnicodeDecodeError` from a
        # `.env` that had been appended to in the system codepage, and the cost was every credential
        # in the process - OpenF1's as well as the agent's - with a clean startup log and an agent
        # that simply called itself unconfigured. The exception type and message are printed; no
        # value from the file is, and none is in the exception.
        print(f"  [env] could not read .env ({type(exc).__name__}: {str(exc)[:160]}); "
              f"continuing without it - OpenF1 and the Race Agent will report themselves "
              f"unconfigured unless the shell already exports their keys", flush=True)  # fmt: skip


_load_credentials()

ARTIFACT_ROOT = Path(os.getenv("WHYLAP_ARTIFACT_ROOT", REPO_ROOT / "data" / "artifacts"))
# Per-lap, per-driver explanation packs, one file per race and model. They sit beside the data
# rather than under `data/artifacts` because they are generated from it and are large - ten
# megabytes for one race and one model - so they are versioned with the data, not the code.
#
# Without the variable, the packs in this checkout are used when they are there - every deployment
# (Dockerfile, docker-compose, Cloud Build, k8s, CI) already points at that directory. The old
# sibling `whylap-data` folder is only the fallback: a local server defaulting to it served one
# race's packs and left every other race with an empty reasons panel.
_IN_REPO_EXPLANATIONS = REPO_ROOT / "data" / "artifacts" / "explanations"
EXPLANATION_ROOT = Path(
    os.getenv(
        "WHYLAP_EXPLANATION_ROOT",
        _IN_REPO_EXPLANATIONS if _IN_REPO_EXPLANATIONS.exists() else REPO_ROOT.parent / "whylap-data" / "explanations",
    )
)
# Folder names match the model versions written by the trainers and published with `make publish`
PRERACE_DIR = ARTIFACT_ROOT / os.getenv("PRERACE_MODEL_VERSION", "prerace-v0.5")
INRACE_DIR = ARTIFACT_ROOT / os.getenv("INRACE_MODEL_VERSION", "inrace-logreg-v0.2")
TRACK_ROOT = ARTIFACT_ROOT / "replay-tracks"
# Where the cloud live runner publishes its growing session files. Kept separately configurable
# from ARTIFACT_ROOT: production mounts a shared GCS volume here, while the frozen historical
# artifacts remain inside the image. Mounting the bucket over ARTIFACT_ROOT would hide every
# replay and pre-race artifact as soon as live storage was enabled.
LIVE_ROOT = Path(os.getenv("WHYLAP_LIVE_ROOT", ARTIFACT_ROOT / "live"))
# A snapshot older than this means the collector stopped, not that the race is quiet.
LIVE_STALE_AFTER = timedelta(minutes=3)
# OpenF1 serves a session as live from 30 minutes before it starts until 30 after it ends.
LIVE_MARGIN = timedelta(minutes=30)
RACE_CATALOG_PATH = ARTIFACT_ROOT / "race_catalog.json"

# In-race models are a registry rather than one hard-coded id, because they do not cover the same
# races: the deployed v0.2 model scores 187 races from 2018 on, while a backtest run scores only
# the period it was run over. Each carries its own race list, and `/api/races` unions them.
INRACE_MODELS = {
    "inrace-logreg-v0.2": {
        "id": "inrace-logreg-v0.2",
        "name": "Logistic regression (deployed)",
        "version": "inrace-logreg-v0.2",
        "description": "The MS2 model: 23 features, one fixed split, 2018-2025.",
        "dir": ARTIFACT_ROOT / "inrace-logreg-v0.2",
        "default": True,
        "release": False,
    },
    "inrace-logreg-f0f1-v0.4": {
        "id": "inrace-logreg-f0f1-v0.4",
        "name": "Logistic regression, F0+F1 (expanding window)",
        "version": "inrace-logreg-f0f1-v0.4",
        "description": (
            "Retrained before every race on all earlier ones, with the neutralisation, pit-cost "
            "and field-strategy features. The only set measured so far that beats the "
            "whoever-leads-now baseline in the last quarter of a race."
        ),
        "dir": ARTIFACT_ROOT / "inrace-logreg-f0f1-v0.4",
        "default": False,
        "release": False,
    },
    # The three the backtest shortlisted and could not separate - every paired bootstrap interval
    # contains zero. They are registered together, including any whose artifact has not been
    # exported yet: `/api/races` skips a model it cannot load and `/api/models` reports
    # `available`, so an absent one shows as "not installed" rather than breaking the catalog.
    "inrace-condlogit-f0f1-v0.4": {
        "id": "inrace-condlogit-f0f1-v0.4",
        "name": "Conditional logit, F0+F1 (expanding window)",
        "version": "inrace-condlogit-f0f1-v0.4",
        "description": (
            "One softmax over the cars in a lap, so the probabilities are a distribution by "
            "construction rather than by rescaling afterwards. Its explanation is read straight "
            "off the coefficients."
        ),
        "dir": ARTIFACT_ROOT / "inrace-condlogit-f0f1-v0.4",
        "default": False,
        "release": True,
        # The name this model's explanation files are written under. Stated rather than parsed
        # out of the id, so renaming an artifact cannot silently serve another model's reasons.
        "explains": "condlogit",
    },
    "inrace-lightgbm-f0f1-v0.4": {
        "id": "inrace-lightgbm-f0f1-v0.4",
        "name": "LightGBM, F0+F1 (expanding window)",
        "version": "inrace-lightgbm-f0f1-v0.4",
        "description": (
            "Gradient-boosted trees. Scored marginally better on F0+F1+F2, but F2 needs circuit "
            "history at serving time and the paired test could not tell the two apart (t = 0.23), "
            "so it runs on the same feature path as the other two. Explained with TreeSHAP."
        ),
        "dir": ARTIFACT_ROOT / "inrace-lightgbm-f0f1-v0.4",
        "default": False,
        "release": True,
        # The name this model's explanation files are written under. Stated rather than parsed
        # out of the id, so renaming an artifact cannot silently serve another model's reasons.
        "explains": "lightgbm",
    },
    "inrace-ebm-f0f1-v0.4": {
        "id": "inrace-ebm-f0f1-v0.4",
        "name": "EBM, F0+F1 (expanding window)",
        "version": "inrace-ebm-f0f1-v0.4",
        "description": (
            "An explainable boosting machine: additive shape functions per feature, so its "
            "explanation is exact by construction like the conditional logit's rather than an "
            "attribution method applied afterwards."
        ),
        "dir": ARTIFACT_ROOT / "inrace-ebm-f0f1-v0.4",
        "default": False,
        "release": True,
        # The name this model's explanation files are written under. Stated rather than parsed
        # out of the id, so renaming an artifact cannot silently serve another model's reasons.
        "explains": "ebm",
    },
}
DEFAULT_INRACE_MODEL = next(k for k, v in INRACE_MODELS.items() if v.get("default"))
FRONTEND_DIST = Path(os.getenv("WHYLAP_FRONTEND_DIST", REPO_ROOT / "frontend" / "dist"))

# Pre-race model registry: id -> display info + feature list (returned by /api/models).
# The names and descriptions are the page's; which models exist, their inputs and the default come
# from the artifact's own manifest and metrics, so publishing a new version cannot leave the page
# offering a model whose columns are not in the file.
PRERACE_DESCRIPTIONS = {
    "original": ("Original", "Grid, qualifying and recent form; 3-class logistic regression."),
    "expanded": ("Expanded", "Ten pre-race inputs; 3-class logistic regression."),
    "condlogit": (
        "Conditional logit",
        "One softmax over the race's drivers (Plackett-Luce); probabilities add up to one winner and three podiums.",
    ),
    "lightgbm": ("LightGBM", "Gradient-boosted trees on twelve inputs, normalised within the race."),
    # prerace-v0.5 onwards: both of the above are calibrated before every race on their own earlier
    # forecasts (a temperature), which is what lifted the ensemble; see docs/prerace-expanding.md
    "ensemble": ("Ensemble", "Average of the conditional logit and LightGBM."),
}
LEGACY_PRERACE_FEATURES = {
    "original": ["GridPosition", "QualiPosition", "DriverForm3"],
    "expanded": [
        "GridPosition", "QualiPosition", "DriverForm3", "QualiGapPct", "DriverPodiumRate3", "TeamForm3",
        "PitLaneStart", "PriorRaceCount", "QualiPositionMissing", "Q1Missing",
    ],
}  # fmt: skip


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def prerace_registry(directory: Path) -> dict[str, dict]:
    manifest = _read_json(directory / "manifest.json")
    metrics = _read_json(directory / "metrics.json")
    version = manifest.get("artifactVersion", directory.name)
    ids = manifest.get("models") or ["original", "expanded"]
    default = manifest.get("default") if manifest.get("default") in ids else ids[0]
    published = metrics.get("features") if isinstance(metrics.get("features"), dict) else {}
    features = {**LEGACY_PRERACE_FEATURES, **published}
    registry = {}
    for model_id in ids:
        name, description = PRERACE_DESCRIPTIONS.get(model_id, (model_id, ""))
        inputs = features.get(model_id)
        if model_id == "ensemble":
            inputs = sorted(set(features.get("condlogit", [])) | set(features.get("lightgbm", [])))
        registry[model_id] = {
            "id": model_id, "name": name, "version": version, "description": description,
            "features": inputs or [], "default": model_id == default,
            "retrain": manifest.get("retrain", "once, frozen"),
        }  # fmt: skip
    return registry


PRERACE_MODELS = prerace_registry(PRERACE_DIR)
DEFAULT_PRERACE_MODEL = next((k for k, v in PRERACE_MODELS.items() if v["default"]), "original")
PRERACE_VERSION = next(iter(PRERACE_MODELS.values()))["version"]

# === App and middleware ===
app = FastAPI(title="F1 WhyLap historical predictions API", version="0.2")
# Monitoring: JSON log line per request / error / prediction / artifact load, counters at GET /api/metrics
monitoring.install(app)


# Route the Kubernetes liveness and readiness probes call (deploy/k8s/deployment.yaml)
PROBE_PATH = "/healthz"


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
    # The Kubernetes probes cannot send credentials, so the probe route alone skips the password.
    # It returns nothing about the data, only that the process is serving.
    if request.url.path == PROBE_PATH:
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
            *(f"{m}_{c}" for m in PRERACE_MODELS for c in ("Position", "WinProbability", "PodiumProbability")),
        },
        "pre-race",
    )
    if df.duplicated(["Season", "Round", "DriverId"]).any():
        raise HTTPException(503, "pre-race artifact contains duplicate race-driver keys")
    monitoring.log_artifact(
        "preRace",
        df,
        ["GridPosition", f"{DEFAULT_PRERACE_MODEL}_WinProbability", "FinishPosition"],
        str(path),
    )
    return df


@lru_cache(maxsize=1)
def load_prerace_shap() -> pd.DataFrame | None:
    """Exact SHAP values of every pre-race win probability (written by train_prerace), or None."""
    path = PRERACE_DIR / "shap.parquet"
    return pd.read_parquet(path) if path.exists() else None


def prerace_shap(selected_race_id: str, model_id: str) -> dict[str, dict]:
    """Driver id -> {referenceProbability, factors, plain}, for one race under one pre-race model."""
    table = load_prerace_shap()
    if table is None:
        return {}
    season, rnd = parse_race_id(selected_race_id)
    rows = table[(table["Season"] == season) & (table["Round"] == rnd) & (table["model"] == model_id)]
    shap_view = _shap_view()
    out = {}
    for row in rows.to_dict("records"):
        factors = sorted(
            (
                {"feature": c.removeprefix("shap_"), "label": shap_view.PRERACE_LABELS.get(c.removeprefix("shap_"), c),
                 "points": float(v)}
                for c, v in row.items() if c.startswith("shap_") and pd.notna(v)
            ),
            key=lambda f: -abs(f["points"]),
        )  # fmt: skip
        driver = str(row["DriverId"])
        out[driver] = {
            "referenceProbability": float(row["referenceProbability"]),
            "factors": factors,
            "plain": shap_view.prerace_plain(
                shap_view.display_name(driver),
                float(row["winProbability"]),
                float(row["referenceProbability"]),
                factors,
            ),
        }
    return out


def _inrace_by_family() -> dict[str, str]:
    """Family name -> full model id, for the short names the live path speaks.

    `live_runner.py` names its models by family alone - `condlogit`, `ebm`, `lightgbm` - because
    the bundle it refits before each session is not any one published artifact, and the live
    snapshot carries those names into the page. The page then hands them to the agent, which has
    no fuller id to send, so this registry has to accept them or every in-race tool 422s during
    the session the whole thing exists for.

    A family resolves to its F0+F1 artifact: `FEATURE_SETS = ["F1"]` in the runner, so that is the
    published model the live one is a refit of. That is also what settles `logreg`, which is two
    models here - the MS2 v0.2 one and the F0+F1 one - and resolves to the F0+F1 one because that
    is the one the live `logreg` is. A family the rule cannot narrow to exactly one id is left out
    rather than guessed at, so it is refused by name instead of quietly answered about the wrong
    artifact. Derived from the registry above rather than typed out again, so a model added there
    does not need a second edit here to stay reachable.
    """
    families: dict[str, list[str]] = {}
    for model_id in INRACE_MODELS:
        match = re.match(r"inrace-([a-z]+)-", model_id)
        if match:
            families.setdefault(match.group(1), []).append(model_id)
    resolved = {}
    for family, ids in families.items():
        preferred = [i for i in ids if "-f0f1-" in i] or ids
        if len(preferred) == 1:
            resolved[family] = preferred[0]
    return resolved


INRACE_BY_FAMILY = _inrace_by_family()


def inrace_model(model_id: str) -> dict:
    model = INRACE_MODELS.get(model_id) or INRACE_MODELS.get(INRACE_BY_FAMILY.get(model_id, ""))
    if model is None:
        raise HTTPException(422, f"unknown in-race model: {model_id}")
    return model


# In-race predictions: one row per driver per lap. Ours caches one entry per model rather than
# one in total, because the page switches between the three.
@lru_cache(maxsize=len(INRACE_MODELS))
def load_inrace(model_id: str = DEFAULT_INRACE_MODEL) -> pd.DataFrame:
    path = inrace_model(model_id)["dir"] / "predictions.parquet"
    if not path.exists():
        raise HTTPException(503, f"in-race predictions for {model_id} are not installed")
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


def track_dir(selected_race_id: str) -> Path:
    season, round_number = parse_race_id(selected_race_id)
    return TRACK_ROOT / f"{season}_{round_number:02d}"


# Rows of one race, or 404
def race_rows(df: pd.DataFrame, selected_race_id: str) -> pd.DataFrame:
    season, round_number = parse_race_id(selected_race_id)
    rows = df[(df["Season"] == season) & (df["Round"] == round_number)]
    if rows.empty:
        raise HTTPException(404, f"race {selected_race_id} not found")
    return rows


# How a pack is stored, in one place. Gzip first because that is what is published now: a pack is
# roughly 9.8 MB of JSON and 1.5 MB compressed, and the demo image copies the whole artifact tree
# into itself - so uncompressed, covering 2024-2026 would have put about 1.8 GB of explanations
# in the image. Plain `.json` is still read, because packs generated before this change are valid
# and a half-converted directory must not look like a half-empty one.
EXPLANATION_SUFFIXES = (".json.gz", ".json")


def installed_explanations() -> list[Path]:
    """Every pack in the directory, whichever way it is stored."""
    if not EXPLANATION_ROOT.exists():
        return []
    return [path for suffix in EXPLANATION_SUFFIXES for path in EXPLANATION_ROOT.glob(f"*{suffix}")]


def read_explanation(path: Path) -> dict:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def explained_races() -> set[str]:
    """Race ids that have an explanation pack installed, from the files that are actually there.

    Scored and explained are not the same coverage and never have been: a model scores every race
    in its backtest, while a pack is generated per race and only one is published so far. The page
    had no way to tell them apart, so it offered all 24 replayable races and then showed an empty
    reasons panel on 23 of them - under a sentence blaming the lap.

    Read fresh rather than cached: a pack arriving mid-session should show up on the next request,
    not after a restart, and this is one `iterdir` over a directory of tens of files.
    """
    if not EXPLANATION_ROOT.exists():
        return set()
    found = set()
    for path in installed_explanations():
        # `2024-20-condlogit.json.gz`; the per-driver packs beside them carry a fourth segment
        # and are matched by this too, which is right - they explain the same race.
        match = re.match(r"(\d{4})-(\d{2})-", path.name)
        if match:
            found.add(race_id(int(match.group(1)), int(match.group(2))))
    return found


def explained_models() -> dict[str, list[str]]:
    """Which models have a pack for each race: {"2024_08": ["lightgbm"], ...}.

    Not every race is explained by all three: six 2024 races have LightGBM packs only, because the
    other two refits do not reproduce the published numbers there. The page asks only for these,
    instead of asking all three and getting a 503 for each missing one on every lap.
    """
    if not EXPLANATION_ROOT.exists():
        return {}
    found: dict[str, set[str]] = {}
    for path in installed_explanations():
        match = re.match(r"(\d{4})-(\d{2})-([a-z]+)\.json(\.gz)?$", path.name)
        if match:
            found.setdefault(race_id(int(match.group(1)), int(match.group(2))), set()).add(match.group(3))
    return {key: sorted(models) for key, models in found.items()}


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


# === Data and model checks (checks.py): every served artifact against its manifest and its outcomes ===
checks.configure(
    {
        "preRace": {
            "task": "preRace",
            "dir": PRERACE_DIR,
            "file": "features_and_predictions.parquet",
            "load": load_prerace,
            "model_id": PRERACE_VERSION,
        },
        **{
            model_id: {
                "task": "inRace",
                "dir": model["dir"],
                "file": "predictions.parquet",
                "load": (lambda m=model_id: load_inrace(m)),
                "model_id": model_id,
            }
            for model_id, model in INRACE_MODELS.items()
        },
    }
)
monitoring.metrics.extras["checks"] = checks.summary


@app.on_event("startup")
def run_startup_checks() -> None:
    """Run the data and model checks once the server is up (WHYLAP_STARTUP_CHECKS=0 turns this off)."""
    if os.getenv("WHYLAP_STARTUP_CHECKS", "1") != "0":
        checks.run_in_background()


@app.get("/api/checks")
def api_checks(refresh: bool = False):
    """Results of the data and model checks; ?refresh=1 runs them again now."""
    if refresh or checks.last_results().get("ranAt") is None:
        return checks.run_all()
    return checks.last_results()


# === Endpoints ===
# Probe route for Kubernetes: no password, no logging (it is outside /api/), no data in the answer.
# 503 until the prediction files are in place, so a pod with a broken image never receives traffic.
@app.get(PROBE_PATH, include_in_schema=False)
def healthz():
    pre_race = (PRERACE_DIR / "features_and_predictions.parquet").exists()
    in_race = (INRACE_DIR / "predictions.parquet").exists()
    if pre_race and in_race:
        return JSONResponse({"status": "ok"})
    return JSONResponse({"status": "artifacts missing"}, status_code=503)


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
def races(
    task: Literal["preRace", "inRace"] | None = None,
    season: int | None = None,
    model_id: str | None = None,
):
    catalog = {}
    loaders = [(load_prerace, "preRace")]
    # Each in-race model scores a different set of races, so the catalog is their union: a race is
    # replayable if any installed model covers it. That union is the wrong answer when a caller
    # has already chosen a model - it offers races that model cannot score, and the page only
    # discovers it by asking and getting a 404 - so `model_id` narrows it to one model's races.
    chosen = [inrace_model(model_id)["id"]] if model_id else list(INRACE_MODELS)
    loaders += [(lambda m=mid: load_inrace(m), "replay") for mid in chosen]
    for loader, capability in loaders:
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
    # Capabilities that come from files rather than from a scored artifact. `explanations` is
    # separate from `replay` on purpose: a race can be replayed with no pack to read, which is
    # true of 23 of the 24 offered here, and the page needs to be able to say so.
    explained = explained_races()
    by_model = explained_models()
    dynamic = dynamics_races()
    for key, value in catalog.items():
        value["capabilities"]["dynamics"] = key in dynamic
        value["capabilities"]["track"] = track_dir(key).exists()
        value["capabilities"]["explanations"] = key in explained
        value["capabilities"]["explainedModels"] = by_model.get(key, [])
    rows = list(catalog.values())
    if season is not None:
        rows = [row for row in rows if row["season"] == season]
    if task:
        capability = "preRace" if task == "preRace" else "replay"
        rows = [row for row in rows if row["capabilities"][capability]]
    return sorted(rows, key=lambda row: (row["season"], row["round"]), reverse=True)


@app.get("/api/release")
def release():
    """What is published right now: configuration, file hashes and the reproduction checks.

    Served so that the page, and anyone auditing it, reads the same list the artifacts were
    generated against rather than a second copy of it.
    """
    manifest = release_manifest()
    if not manifest:
        raise HTTPException(503, "no release manifest has been built")
    return manifest


# Models available for a task
@app.get("/api/models")
def models(task: Literal["preRace", "inRace"]):
    if task == "preRace":
        return list(PRERACE_MODELS.values())
    detail = release_manifest().get("detail") or {}
    rows = []
    for model in INRACE_MODELS.values():
        manifest_path = model["dir"] / "manifest.json"
        manifest = {}
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
        rows.append(
            {
                "id": model["id"],
                "name": model["name"],
                "version": model["version"],
                "description": model.get("description"),
                "default": bool(model.get("default")),
                "available": (model["dir"] / "predictions.parquet").exists(),
                # Whether this is one of the published candidates, taken from the release manifest
                # when there is one. The static flag is only the fallback for a checkout that has
                # not built it yet: two sources of truth are how the page came to offer a model
                # whose artifact did not exist.
                "release": bool(detail.get(model.get("explains", ""))) or (bool(model.get("release")) and not detail),
                # The reproduction check behind this model's explanations, or None when it has not
                # been run. The page is expected to say which of those two it is.
                "verification": (detail.get(model.get("explains", "")) or {}).get("verification"),
                # Artifact-owned training configuration. The Developer Center reads this rather than
                # maintaining a second, hand-written copy that drifts when tuning changes.
                "builtAt": manifest.get("builtAt"),
                "dataVersion": manifest.get("dataVersion"),
                "period": manifest.get("period"),
                "config": manifest.get("config"),
                "features": manifest.get("features"),
                "rows": manifest.get("rows"),
                "races": manifest.get("races"),
            }
        )
    return rows


# Pre-race forecast for one race, sorted by win probability
@app.get("/api/races/{selected_race_id}/prerace")
def prerace(selected_race_id: str, model_id: str = DEFAULT_PRERACE_MODEL):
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
    # Why each win probability is what it is: SHAP values against an average entry, when installed
    explained = prerace_shap(selected_race_id, model_id)
    for driver in drivers:
        if driver["driverId"] in explained:
            driver["shap"] = explained[driver["driverId"]]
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


@lru_cache(maxsize=1)
def load_prerace_scores() -> pd.DataFrame | None:
    """One row per race and model: how each forecast scored once the race was run (train_prerace_expanding)."""
    path = PRERACE_DIR / "race_metrics.parquet"
    return pd.read_parquet(path) if path.exists() else None


SCORE_FIELDS = [
    "drivers", "win_brier", "podium_brier", "winner_log_loss", "winner_probability", "winner_rank",
    "top_pick_won", "podium_hits", "position_mae", "spearman",
]  # fmt: skip


def _score_row(row: dict) -> dict:
    return {field: clean(row.get(field)) for field in SCORE_FIELDS}


def _score_averages(rows: pd.DataFrame) -> dict:
    out = {}
    for model, group in rows.groupby("model"):
        weights = group["drivers"]
        out[str(model)] = {
            "races": int(len(group)),
            "win_brier": float((group["win_brier"] * weights).sum() / weights.sum()),
            "podium_brier": float((group["podium_brier"] * weights).sum() / weights.sum()),
            "winner_log_loss": float(group["winner_log_loss"].mean()),
            "top_pick_won": float(group["top_pick_won"].mean()),
            "podium_hits": float(group["podium_hits"].mean()),
            "position_mae": float((group["position_mae"] * weights).sum() / weights.sum()),
        }
    return out


# How each pre-race forecast scored against the result. Outcome-revealing like /results, so it
# needs the same explicit context; the averages put one race's Brier next to its season and period.
@app.get("/api/races/{selected_race_id}/prerace/scores")
def prerace_scores(selected_race_id: str, context: str = Query(..., pattern="^historical-analysis$")):
    del context
    table = load_prerace_scores()
    if table is None:
        raise HTTPException(503, "per-race pre-race scores are not installed for this model version")
    season, rnd = parse_race_id(selected_race_id)
    race = table[(table["Season"] == season) & (table["Round"] == rnd)]
    if race.empty:
        raise HTTPException(404, f"no pre-race scores for {selected_race_id}")
    split = str(race["Split"].iloc[0])
    rows = {str(r["model"]): r for r in race.to_dict("records")}
    return {
        "raceId": selected_race_id,
        "split": split,
        "trainRaces": clean(race["trainRaces"].iloc[0]) if "trainRaces" in race else None,
        "models": {m: _score_row(rows[m]) for m in PRERACE_MODELS if m in rows},
        "baselines": {b: _score_row(rows[b]) for b in ("grid", "historical_grid") if b in rows},
        "seasonAverage": _score_averages(table[table["Season"] == season]),
        "periodAverage": _score_averages(table[table["Split"] == split]),
    }


# Which laps have in-race predictions (drives the replay slider)
@app.get("/api/races/{selected_race_id}/laps")
def laps(selected_race_id: str, model_id: str = DEFAULT_INRACE_MODEL):
    rows = race_rows(load_inrace(inrace_model(model_id)["id"]), selected_race_id)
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
def lap_snapshot(selected_race_id: str, lap: int, model_id: str = DEFAULT_INRACE_MODEL):
    snapshot = race_rows(load_inrace(inrace_model(model_id)["id"]), selected_race_id)
    snapshot = snapshot[snapshot["LapNumber"] == lap].sort_values(["Position", "DriverId"])
    if snapshot.empty:
        raise HTTPException(404, f"lap {lap} is unavailable for {selected_race_id}")
    fields = (
        ("gapToLeader", "GapToLeader"),
        ("compound", "Compound"),
        ("tyreLife", "TyreLife"),
        ("stops", "Stops"),
        ("raceProgress", "RaceProgress"),
        # Where the car started. Known before lights out, so it says nothing about the future and
        # sits inside ADR-002's allowlist like the rest of these. Artifacts built before this was
        # carried through simply have no column, and the DTO reports null.
        ("grid", "GridPosition"),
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


# === Race dynamics: next-lap forecasts (Track B, research/inrace-advanced) ===
# Stored predictions only, like every other model here. Each season is forecast by a model
# trained on earlier seasons. Forecasts issued at lap L describe lap L+1; the realised value of a
# forecast is only returned once the requested lap has reached the lap it was about.
DYNAMICS_DIR = ARTIFACT_ROOT / os.getenv("DYNAMICS_MODEL_VERSION", "dynamics-lgbm-v0.1")
DYNAMICS_TARGETS = ("lapTime", "gapToLeader", "gapToCarAhead")


@lru_cache(maxsize=1)
def load_dynamics() -> tuple[pd.DataFrame, dict]:
    path = DYNAMICS_DIR / "predictions.parquet"
    if not path.exists():
        raise HTTPException(503, "race-dynamics forecasts are not installed")
    required = {"Season", "Round", "LapNumber", "DriverId", "Driver", "aheadDriverId", "neutralNow",
                "pitNextLap", "gapToCarAheadTrend"} | {f"{t}{s}" for t in DYNAMICS_TARGETS
                                                      for s in ("Now", "Pred", "Low", "High", "Actual")}  # fmt: skip
    df = require_columns(pd.read_parquet(path), required, "race-dynamics")
    if df.duplicated(["Season", "Round", "LapNumber", "DriverId"]).any():
        raise HTTPException(503, "race-dynamics artifact contains duplicate race-lap-driver keys")
    manifest_path = DYNAMICS_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    return df, manifest


def dynamics_races() -> set[str]:
    try:
        df, _ = load_dynamics()
    except HTTPException:
        return set()
    return {race_id(s, r) for s, r in df[["Season", "Round"]].drop_duplicates().itertuples(index=False)}


def _forecast(row, target: str, show_interval: bool, with_actual: bool) -> dict:
    item = {"now": clean(getattr(row, f"{target}Now")), "value": clean(getattr(row, f"{target}Pred"))}
    if show_interval:
        item["low"] = clean(getattr(row, f"{target}Low"))
        item["high"] = clean(getattr(row, f"{target}High"))
    if with_actual:
        item["actual"] = clean(getattr(row, f"{target}Actual"))
    return item


# Next-lap forecasts issued at the end of one lap, plus how the previous lap's forecasts turned out
@app.get("/api/races/{selected_race_id}/laps/{lap}/dynamics")
def lap_dynamics(selected_race_id: str, lap: int):
    df, manifest = load_dynamics()
    rows = race_rows(df, selected_race_id)
    season = int(rows["Season"].iloc[0])
    validated = manifest.get("intervals", {}).get(str(season), {})
    shown = {t: bool(validated.get(t, {}).get("shown")) for t in DYNAMICS_TARGETS}

    def drivers_at(source_lap: int, with_actual: bool) -> list[dict]:
        out = []
        for row in rows[rows["LapNumber"] == source_lap].itertuples(index=False):
            item = {
                "driverId": str(row.DriverId),
                "code": str(row.Driver),
                "fromLap": source_lap,
                "forLap": source_lap + 1,
                # Safety car, VSC or red flag at the forecast lap: the model has almost no skill there
                "neutral": bool(row.neutralNow),
                "aheadDriverId": clean(row.aheadDriverId),
                "gapToCarAheadTrend": clean(row.gapToCarAheadTrend),
                "pitNextLap": clean(row.pitNextLap),
            }
            item.update({t: _forecast(row, t, shown[t], with_actual) for t in DYNAMICS_TARGETS})
            if with_actual:
                item["pitActual"] = clean(row.pitActual) if hasattr(row, "pitActual") else None
            out.append(item)
        return out

    current = drivers_at(lap, with_actual=False)  # about lap+1: nothing realised is returned
    if not current:
        raise HTTPException(404, f"lap {lap} has no dynamics forecast for {selected_race_id}")
    return {
        "raceId": selected_race_id,
        "lap": lap,
        "modelId": manifest.get("modelId", DYNAMICS_DIR.name),
        "status": manifest.get("status", "retrospective-lap-aligned"),
        "trainedThrough": season - 1,
        "units": manifest.get("targets", {}),
        "intervals": {t: ("80%" if shown[t] else None) for t in DYNAMICS_TARGETS},
        "drivers": current,
        # forecasts issued at lap-1 about this lap, with what actually happened (both <= lap)
        "checked": drivers_at(lap - 1, with_actual=True) if lap > 1 else [],
    }


def race_key(race_id: str) -> tuple[int, int]:
    """`2024_20` -> (2024, 20). The id the app uses, split into the keys the files are named by."""
    match = re.fullmatch(r"(\d{4})_(\d{1,2})", str(race_id or "").strip())
    if not match:
        raise HTTPException(422, f"{race_id!r} is not a race id like 2024_20")
    return int(match.group(1)), int(match.group(2))


@app.get("/api/races/{selected_race_id}/explanation")
def race_explanation(
    selected_race_id: str,
    lap: int = Query(..., ge=1),
    driver_id: str = Query(...),
    model_id: str = DEFAULT_INRACE_MODEL,
    with_pack: bool = Query(False, description="include the full evidence pack, tens of kilobytes"),
):
    """Why this model has this driver where it has him, at this lap of this race.

    The sentences are rendered on the way out from the stored evidence pack rather than stored
    alongside it, so the wording can never drift from the arithmetic it describes.

    What this is and is not: the pack was produced by refitting the model on the same
    configuration and the same training cut as the published backtest, **not** by reloading the
    fitted object that produced the published probability - the backtest does not keep per-race
    models. The generator checks every probability it computes against the published artifact and
    refuses to write a file that disagrees, so the claim available here is "reproduces the
    published numbers", which is checkable, rather than "same object", which today is not. The
    `provenance` block below says exactly that, and the page is expected to repeat it rather than
    imply more.
    """
    model = inrace_model(model_id)
    short = model.get("explains")
    if not short:
        raise HTTPException(422, f"{model_id} is a reference model and has no explanations")
    season, rnd = race_key(selected_race_id)
    body = load_explanations(season, rnd, short)
    packs = body.get("drivers", {}).get(driver_id)
    if not packs:
        raise HTTPException(404, f"no explanation for {driver_id} in {selected_race_id} under {model_id}")
    pack = next((p for p in packs if int(p.get("lap", -1)) == lap), None)
    if pack is None:
        raise HTTPException(404, f"no explanation for {driver_id} at lap {lap}")

    render = _renderer()
    language = body.get("language", "en")
    # The first snapshot of a race has no previous lap, so it carries the standing picture and no
    # decomposition. That is a different shape, not a missing explanation.
    changed = "blocks" in pack
    lines = (render.render(pack, language) if changed else []) + render.render_level(pack, language)
    shap_view = _shap_view()
    shap = shap_view.summary(pack)
    # The biggest rival's pack at the same lap, so the comparison can quote both cars' numbers
    # (P1 vs P3, 9 vs 14 laps on the tyres). Same file, same lap: nothing later than the viewer's lap.
    rival_id = (shap.get("versus") or {}).get("rival")
    rival_pack = next((p for p in body.get("drivers", {}).get(rival_id) or [] if int(p.get("lap", -1)) == lap), None)
    return {
        "raceId": selected_race_id,
        "lap": lap,
        "driverId": driver_id,
        "modelId": model_id,
        "modelVersion": body.get("modelVersion"),
        "explanationVersion": body.get("explanationVersion"),
        "language": language,
        "describesChange": changed,
        "lines": lines,
        # The same explanation for a viewer: SHAP values summed into a few named factors and said
        # in plain words. `lines` stays the technical account; both read the same pack.
        "plain": shap_view.plain(pack, language, rival_pack=rival_pack),
        "factors": shap_view.factor_rows(shap, language),
        # What the panel draws: the driver's factors plus the other cars, adding up to the change
        "bars": shap_view.bar_rows(shap, language),
        "shap": shap,
        # Off by default. The replay refetches this every time the lap changes, and a pack is tens
        # of kilobytes against a few hundred bytes of sentences; the pack is for someone reading
        # the arithmetic, not for drawing the panel.
        "pack": pack if with_pack else None,
        "provenance": {
            "sameFittedObject": False,
            "refitFrom": "the same configuration and training cut as the published backtest",
            # From the explanation file, falling back to the release manifest. "Not checked" and
            # "checked and matched" are two different states, not one default: a reader has to be
            # able to tell a file nobody verified from one that was verified and agreed. The page
            # keys its weaker sentence on `checked == 0`, not on this being absent.
            "verification": body.get("verification")
            or (release_manifest().get("detail", {}).get(short) or {}).get("verification"),
        },
    }


# One driver's win/podium probability lap by lap, up to through_lap (never future laps)
@app.get("/api/races/{selected_race_id}/drivers/{driver_id}/probs")
def driver_probabilities(
    selected_race_id: str,
    driver_id: str,
    through_lap: int = Query(..., ge=0),
    model_id: str = DEFAULT_INRACE_MODEL,
):
    rows = race_rows(load_inrace(inrace_model(model_id)["id"]), selected_race_id)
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


RELEASE_PATH = ARTIFACT_ROOT / "release.json"


def release_manifest() -> dict:
    """The one list of what is actually published, or {} when it has not been built.

    Which models are "the three" used to be written down in four places - the trainer's
    `MODEL_IDS`, this registry, the frontend, and whichever artifact directories happened to
    exist - and within a day they disagreed: EBM was registered and had no replay artifact, so
    the page offered a model it could not draw. This file is generated from the artifacts
    themselves, so availability is a field rather than something somebody has to remember.

    Read fresh rather than cached: it is four kilobytes, and it is rewritten whenever a model is
    exported, which is exactly when a stale copy would be most misleading.
    """
    try:
        return json.loads(RELEASE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


PROCESSED_ROOT = Path(os.getenv("WHYLAP_PROCESSED_ROOT", REPO_ROOT.parent / "whylap-data" / "processed" / "v0.4"))


@lru_cache(maxsize=1)
def _driver_profile_module():
    import importlib.util

    path = REPO_ROOT / "src" / "model-trainer" / "driver_profile.py"
    spec = importlib.util.spec_from_file_location("whylap_driver_profile", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _history_frame():
    """Every scored lap of every race, for driver background. Loaded once."""
    return pd.read_parquet(PROCESSED_ROOT / "inrace.parquet")


@app.get("/api/drivers/{driver_id}/profile")
def driver_profile(driver_id: str, season: int = Query(...), round: int = Query(..., alias="round")):
    """A driver's record *before* the given race, for background rather than prediction.

    The cut is races strictly earlier than this one, not "up to the current lap". That sounds
    less careful and is more: a career record does not change mid-race, while reading the current
    race to compute one would be reading its result. So these numbers are safe to say at any lap,
    and need no gate of their own.

    None of this is a model input. The deployed configuration is F0+F1; the driver-history family
    was measured and deliberately left out (ADR-014). It is context for a viewer, never a reason
    for a probability.
    """
    try:
        frame = _history_frame()
    except (OSError, ValueError) as exc:
        raise HTTPException(503, f"driver history is not installed: {exc}") from exc
    body = _driver_profile_module().profile(frame, season=season, rnd=round, driver_id=driver_id)
    return {**body, "isModelInput": False}


@lru_cache(maxsize=4)
def _trainer_module(name: str):
    """A pure standard-library module from `src/model-trainer/explain`, loaded by file (see `_renderer`)."""
    import importlib.util

    path = REPO_ROOT / "src" / "model-trainer" / "explain" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"whylap_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _shap_view():
    """SHAP values grouped into viewer factors, and the plain sentences built from them."""
    return _trainer_module("shap_view")


@lru_cache(maxsize=1)
def _renderer():
    """The trainer's sentence renderer, loaded as a standalone module.

    Imported by file rather than as `explain.render`, because importing the package runs its
    `__init__`, which pulls in `decompose` and therefore scipy - a dependency this service does
    not have and does not need. `render.py` is pure standard library: it turns an evidence pack
    into sentences and reads no race data at all.

    Rendering here rather than storing the sentences keeps one copy of the wording. A stored
    sentence is a snapshot of whatever the templates said on the day it was written, and would
    drift from the pack it claims to describe the first time a template changed.
    """
    return _trainer_module("render")


# One race and one model is about ten megabytes of packs, so a handful are held rather than the
# file being re-read and re-parsed for every lap the viewer steps through.
@lru_cache(maxsize=6)
def load_explanations(season: int, rnd: int, model: str) -> dict:
    for suffix in EXPLANATION_SUFFIXES:
        path = EXPLANATION_ROOT / f"{season}-{rnd:02d}-{model}{suffix}"
        if path.exists():
            return read_explanation(path)
    raise HTTPException(503, f"no explanations are installed for {season} round {rnd} under {model}")


@lru_cache(maxsize=1)
def _openf1():
    """The collector's OpenF1 client, shared by every calendar lookup.

    This used to be a bare `httpx.get`, which worked right up until it mattered. From thirty
    minutes before a session starts until it ends, OpenF1 restricts *all* access - past sessions
    included - to authenticated callers, so the unauthenticated calendar came back empty during
    exactly the window the live page exists for, and the page said "no session" through a session.
    Found at 18:13 UTC with FP1 due at 18:30.

    Borrowing the collector's client rather than re-implementing the token exchange keeps one
    place that knows how to authenticate, rate limit and refresh - and it loads the credentials
    from `.env` on import. It only needs httpx and the standard library, so it imports cleanly
    into this service's environment. The API still reads no race data from OpenF1 (ADR-004);
    this is the schedule, which is public information about when sessions happen.
    """
    import sys

    collector = REPO_ROOT / "src" / "data-collector"
    if str(collector) not in sys.path:
        sys.path.insert(0, str(collector))
    from openf1_client import OpenF1Client

    return OpenF1Client()


@lru_cache(maxsize=1)
def _session_calendar(bucket: int) -> list[dict]:
    """OpenF1's session list for the current season, cached per `bucket` (a coarse clock).

    The live page asks on a timer, and the answer only changes when a session starts or ends, so
    this is fetched at most once a minute rather than on every poll.
    """
    del bucket
    year = datetime.now(timezone.utc).year
    try:
        rows = _openf1().get("sessions", year=year)
    except Exception as exc:  # noqa: BLE001 - any failure here just means "we don't know yet"
        # Said out loud, because the page cannot tell these apart: an empty list renders as "No
        # upcoming sessions on the calendar", which is a statement about Formula 1 and not about
        # us. It was wrong for the whole of race day - the client module was missing from the
        # image - and nothing anywhere said so. Returning [] is still right; being silent was not.
        monitoring.log_event(
            "calendar_unavailable",
            f"[live] OpenF1 calendar lookup failed, the page will show an empty calendar: {exc!r}",
            severity="ERROR",
            year=year,
            error=repr(exc)[:300],
        )
        return []
    if not rows:
        monitoring.log_event(
            "calendar_empty",
            f"[live] OpenF1 returned no sessions for {year}",
            severity="WARNING",
            year=year,
        )
    return rows if isinstance(rows, list) else []


def latest_collecting() -> dict | None:
    """The most recent "I am collecting this session" note, if one was written in the last while.

    The runner writes it on every tick, including the ticks that produce nothing. It is how the
    page tells a collector that is running and waiting from no collector at all - which, before
    this existed, looked exactly the same from here.
    """
    if not LIVE_ROOT.exists():
        return None
    newest, newest_at = None, None
    for path in LIVE_ROOT.glob("*/collecting.json"):
        try:
            stamp = path.stat().st_mtime
        except OSError:
            continue
        if newest_at is None or stamp > newest_at:
            newest, newest_at = path, stamp
    if newest is None:
        return None
    if datetime.now(timezone.utc).timestamp() - newest_at > LIVE_STALE_AFTER.total_seconds():
        return None  # the runner stopped; this note is history, not a live state
    try:
        return json.loads(newest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def latest_snapshot() -> tuple[dict | None, bool]:
    """The most recently written live snapshot, and whether it is fresh.

    The API never talks to OpenF1 for race data; the collector on the laptop writes a file and
    this reads it (ADR-004). That also means "a snapshot exists" is the only honest signal the
    API has about whether anything is being recorded.
    """
    if not LIVE_ROOT.exists():
        return None, False
    newest, newest_at = None, None
    for path in LIVE_ROOT.glob("*/snapshot.json"):
        try:
            stamp = path.stat().st_mtime
        except OSError:
            continue
        if newest_at is None or stamp > newest_at:
            newest, newest_at = path, stamp
    if newest is None:
        return None, False
    try:
        payload = json.loads(newest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, False
    age = datetime.now(timezone.utc).timestamp() - newest_at
    return payload, age <= LIVE_STALE_AFTER.total_seconds()


@app.get("/api/live/snapshot")
def live_snapshot():
    """The current state of the race being followed, or 404 when nothing is being collected."""
    payload, fresh = latest_snapshot()
    if payload is None:
        raise HTTPException(404, "no live snapshot has been published")
    payload["fresh"] = fresh
    shap_view = _shap_view()
    for body in (payload.get("explanations") or {}).values():
        pack = (body or {}).get("pack")
        if pack and "plain" not in body:
            body["plain"] = shap_view.plain(pack)
            summary = shap_view.summary(pack)
            body["factors"] = shap_view.factor_rows(summary)
            body["bars"] = shap_view.bar_rows(summary)
    return payload


def read_live_json(path: Path, what: str) -> dict:
    """Read a JSON file the live runner writes, or answer 503 so the page simply asks again.

    On Cloud Run and GKE these files sit on a Cloud Storage mount, and the runner replaces them
    every tick. A read that lands in the middle of a replace can fail (a vanished file, a stale
    handle, half a file). That is a passing moment, not a server fault: 503 tells the page to try
    again on its next poll, the way `latest_snapshot()` and `/api/live/qualifying` already do,
    instead of a 500 that looks like a crash in the logs.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(503, f"the {what} could not be read just now: {exc}") from exc


@app.get("/api/live/history")
def live_history():
    """Every car's probability at every lap the field has finished, for the live chart.

    Separate from the snapshot because it is read on a different rhythm: the snapshot is polled
    often so the tower stays current, while the curve only grows when a lap settles. It is also
    twenty times the size, and there is no reason to resend it every ten seconds.
    """
    payload, fresh = latest_snapshot()
    if payload is None:
        raise HTTPException(404, "no live session is being collected")
    path = LIVE_ROOT / str(payload["sessionKey"]) / "history.json"
    if not path.exists():
        # A session collected before this file existed, or one whose first lap has not settled.
        raise HTTPException(404, "no probability history has been published for this session")
    body = read_live_json(path, "probability history")
    body["fresh"] = fresh
    return body


def slice_progress(directory: Path, from_s: float, to_s: float) -> Response:
    """A byte range of a sample-major progress file, for a time window.

    Shared by the replay and the live view: both store positions the same way, so both can be
    served only up to the moment the viewer has reached (ADR-002).
    """
    manifest_path, blob_path = directory / "manifest.json", directory / "progress.bin"
    if not manifest_path.exists() or not blob_path.exists():
        raise HTTPException(404, "no track positions are available")
    manifest = read_live_json(manifest_path, "track manifest")
    try:
        rate, stride, samples = manifest["sampleHz"], manifest["strideBytes"], manifest["samples"]
    except (KeyError, TypeError) as exc:
        raise HTTPException(503, f"the track manifest is incomplete: {exc}") from exc
    first = max(0, min(samples, int(from_s * rate)))
    last = max(first, min(samples, int(to_s * rate) + 1))
    try:
        with blob_path.open("rb") as handle:
            handle.seek(first * stride)
            payload = handle.read((last - first) * stride)
    except OSError as exc:
        raise HTTPException(503, f"the track positions could not be read just now: {exc}") from exc
    return Response(
        content=payload,
        media_type="application/octet-stream",
        headers={
            "X-First-Sample": str(first),
            "X-Sample-Count": str(last - first),
            # A live file grows, so its slices must not be cached.
            "Cache-Control": "no-store" if manifest.get("live") else "public, max-age=3600",
        },
    )


@app.get("/api/live/qualifying")
def live_qualifying(session_key: int | None = None):
    """How the field qualified for a race session - the classification, not the starting grid.

    Written by `live_runner.py qualifying` on the laptop and read from disk here, like every other
    live artifact (ADR-004). It has to be readable *before* the race begins, which is why it does
    not hang off `latest_snapshot()` the way the others do: at that point no snapshot exists yet.

    `session_key` is the race's, not qualifying's - the file is named for the race it is the grid
    for. Without one, the newest file wins, which is right while a weekend is being followed and
    wrong once it is over, so the caller gets `raceSessionKey` back and can check it is the race
    it meant.
    """
    if not LIVE_ROOT.exists():
        raise HTTPException(404, "no qualifying classification has been published")
    if session_key is not None:
        path = LIVE_ROOT / str(session_key) / "qualifying.json"
        if not path.exists():
            raise HTTPException(404, f"no qualifying classification for session {session_key}")
    else:
        found = sorted(LIVE_ROOT.glob("*/qualifying.json"), key=lambda p: p.stat().st_mtime)
        if not found:
            raise HTTPException(404, "no qualifying classification has been published")
        path = found[-1]
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(503, f"the qualifying classification could not be read: {exc}") from exc


@app.get("/api/live/track")
def live_track():
    """Track geometry and driver list for the session being collected."""
    payload, _fresh = latest_snapshot()
    if payload is None:
        raise HTTPException(404, "no live session is being collected")
    path = LIVE_ROOT / str(payload["sessionKey"]) / "manifest.json"
    if not path.exists():
        raise HTTPException(404, "the live session has no track positions")
    return read_live_json(path, "track manifest")


@app.get("/api/live/track/head")
def live_track_head():
    """How much of the session has been written, for a page that already holds the geometry.

    The manifest carries the fitted centre line - about a thousand points, 19 KB - and not one of
    them changes while a session runs. Re-reading the whole thing every few seconds to learn a
    single growing integer meant the page rebuilt its track layer and restarted its animation
    loop on a timer, which a viewer sees as the cars hitching every eight seconds.
    """
    payload, _fresh = latest_snapshot()
    if payload is None:
        raise HTTPException(404, "no live session is being collected")
    path = LIVE_ROOT / str(payload["sessionKey"]) / "manifest.json"
    if not path.exists():
        raise HTTPException(404, "the live session has no track positions")
    manifest = read_live_json(path, "track manifest")
    head = {k: manifest.get(k) for k in ("sessionKey", "samples", "durationS", "sampleHz")}
    # A growing file; its length must not be cached.
    return Response(json.dumps(head), media_type="application/json", headers={"Cache-Control": "no-store"})


@app.get("/api/live/track/progress")
def live_track_progress(from_s: float = Query(0, ge=0), to_s: float = Query(..., gt=0)):
    payload, _fresh = latest_snapshot()
    if payload is None:
        raise HTTPException(404, "no live session is being collected")
    return slice_progress(LIVE_ROOT / str(payload["sessionKey"]), from_s, to_s)


@app.get("/api/live/status")
def live_status():
    """Whether a session is running now, and what is next.

    OpenF1 serves a session as live from 30 minutes before it starts until 30 minutes after it
    ends, which is the window this reports. It says nothing about whether our own collector is
    running - that is reported separately once the live pipeline exists - so the page can tell
    "there is a session on" apart from "we are following it".
    """
    now = datetime.now(timezone.utc)
    bucket = int(now.timestamp() // 60)
    sessions = _session_calendar(bucket)

    def parsed(row: dict, key: str):
        try:
            return datetime.fromisoformat(str(row.get(key)))
        except (TypeError, ValueError):
            return None

    def describe(row: dict) -> dict:
        start, end = parsed(row, "date_start"), parsed(row, "date_end")
        return {
            "sessionKey": row.get("session_key"),
            "name": row.get("session_name"),
            "type": row.get("session_type"),
            "circuit": row.get("circuit_short_name"),
            "country": row.get("country_name"),
            "meeting": row.get("meeting_name"),
            "startsAt": start.isoformat() if start else None,
            "endsAt": end.isoformat() if end else None,
            "secondsUntilStart": int((start - now).total_seconds()) if start else None,
        }

    snapshot, fresh = latest_snapshot()
    collecting = latest_collecting()
    collector = {
        "connected": bool(snapshot) and fresh,
        # A collector that is running but has nothing to score. Separate from `connected`, which
        # means "a snapshot was published recently": the two come apart whenever a session has
        # started and no car has completed a timed lap, and the page must not call that "not
        # recording". At Mexico FP3 it was the state for the whole hour.
        "collecting": collecting,
        "sessionKey": (snapshot or {}).get("sessionKey"),
        "lap": (snapshot or {}).get("lap"),
        "totalLaps": (snapshot or {}).get("totalLaps"),
        "updatedAt": (snapshot or {}).get("updatedAt"),
        "note": (
            "collecting"
            if snapshot and fresh
            else "a snapshot exists but has not been updated recently"
            if snapshot
            else "no live collector has published anything"
        ),
    }

    live, upcoming = None, []
    for row in sessions:
        start, end = parsed(row, "date_start"), parsed(row, "date_end")
        if not start or not end:
            continue
        if start - LIVE_MARGIN <= now <= end + LIVE_MARGIN:
            live = describe(row)
        elif start > now:
            upcoming.append((start, row))
    upcoming.sort(key=lambda pair: pair[0])

    return {
        "checkedAt": now.isoformat(),
        "live": live,
        "next": [describe(row) for _, row in upcoming[:4]],
        # The collector is a separate process on a laptop (ADR-004). A session being on the
        # calendar and a session being recorded are different claims, so they are reported
        # separately and the page is expected to say which it means.
        "collector": collector,
    }


@app.get("/api/races/{selected_race_id}/track")
def track(selected_race_id: str):
    """Track shape, driver list and timing for the animated replay. Carries no car positions."""
    path = track_dir(selected_race_id) / "manifest.json"
    if not path.exists():
        raise HTTPException(404, f"no replay track is installed for {selected_race_id}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    # `lapStarts` says when each car began each lap, so it states how far every car got - which is
    # the finishing order. It is dropped here for the same reason ADR-002 drops FinishPosition,
    # and the replay reads lap boundaries from the probability history it has already revealed.
    manifest.pop("lapStarts", None)
    # The full list of pit stops is a whole race's strategy. It is served by /track/events, up to
    # the point the replay has reached, never all at once.
    manifest.pop("events", None)
    return manifest


@app.get("/api/races/{selected_race_id}/track/events")
def track_events(selected_race_id: str, to_s: float = Query(..., ge=0)):
    """Pit stops and other marked moments that have happened by race time `to_s`."""
    path = track_dir(selected_race_id) / "manifest.json"
    if not path.exists():
        raise HTTPException(404, f"no replay track is installed for {selected_race_id}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    events = [event for event in manifest.get("events", []) if event.get("atS", 0) <= to_s]
    return {"raceId": selected_race_id, "toS": to_s, "events": events}


@app.get("/api/races/{selected_race_id}/track/progress")
def track_progress(
    selected_race_id: str,
    from_s: float = Query(0, ge=0),
    to_s: float = Query(..., gt=0),
):
    """The slice of car positions between two race times, as raw int16 deltas.

    Sliced rather than served whole on purpose. The file holds every car's path to the chequered
    flag, so handing it over in one piece would tell the browser who wins before the replay
    starts - the same leak ADR-002 keeps out of the lap DTOs. The caller asks for the part of the
    race that has already been revealed, and gets nothing beyond it.
    """
    directory = track_dir(selected_race_id)
    if not (directory / "manifest.json").exists():
        raise HTTPException(404, f"no replay track is installed for {selected_race_id}")
    return slice_progress(directory, from_s, to_s)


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
            "modelVersion": PRERACE_VERSION,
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
    model = inrace_model(model_id)
    path = model["dir"] / "metrics.json"
    if not path.exists():
        raise HTTPException(503, "in-race metrics are not installed")
    data = json.loads(path.read_text(encoding="utf-8"))
    # v0.2 stored splits at the root. The expanding-window candidates store them under
    # `metrics`, then under the model id, because one export can carry several configurations.
    split_root = data.get("metrics", data)
    if split not in split_root:
        raise HTTPException(404, f"split {split} is unavailable for {model_id}")
    metrics = split_root[split]
    if model_id in metrics:
        metrics = metrics[model_id]
    overall = metrics.get("all", metrics)
    manifest = {}
    manifest_path = model["dir"] / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
    return {
        "task": task,
        "modelId": model_id,
        "modelVersion": model["version"],
        "split": split,
        "sampleUnit": "driver-lap snapshot",
        "counts": {
            k: v for k, v in {"rows": overall.get("rows"), "races": overall.get("races")}.items() if v is not None
        },
        "metrics": metrics,
        "config": manifest.get("config"),
        "features": manifest.get("features"),
        "dataVersion": manifest.get("dataVersion"),
        "builtAt": manifest.get("builtAt"),
        "trainRaces": data.get("train_races"),
        "testRaces": data.get("test_races"),
        "protocol": (
            "Expanding-window validation: each race is scored by a model retrained only on "
            "strictly earlier races. All laps from one race stay in the same fold."
            if split == "validation"
            else "Chronological race split; all laps from one race stay on the same side of the split."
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
    # Which in-race model the page is drawing. Without it the agent answered about a model the
    # viewer was not looking at, and nothing on screen would have shown the disagreement.
    inRaceModelId: str | None = Field(default=None, max_length=64)
    # What the viewer is doing, which is what decides whether the agent may see the end of the
    # race. Only "analysis" is open; the rest are gated in `agent.py` at the tool layer, because
    # a rule that lives only in the prompt is a request, not a limit.
    mode: Literal["analysis", "replay", "live", "simulatedLive"] | None = None
    # The viewer's answer to "how familiar are you with machine learning" in Settings. "new" gets
    # plain words and complexity labels instead of model family names.
    mlFamiliarity: Literal["new", "familiar"] | None = None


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
        # The race in progress. Without it the agent can read every finished race and nothing
        # about the one on screen.
        "live_snapshot": live_snapshot,
        "driver_profile": driver_profile,
        # Why a probability is what it is: the SHAP explanation the Why panel shows
        "race_explanation": race_explanation,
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
        # The reason, not a guess at it: "missing DEEPSEEK_API_KEY" was wrong whenever the key was
        # present but unusable, and sent whoever was reading it to look for a variable that was
        # already there. `key_problem` names the shape and never the value.
        raise HTTPException(503, f"The Race Agent is not configured on this server: {exc}.") from exc
    except AgentUpstreamError as exc:
        raise HTTPException(502, f"The language model service failed: {exc}") from exc


# === Frontend (production image only) ===
# Catch-all: serve built React files; unknown paths get index.html so React Router can route them
@app.get("/{frontend_path:path}", include_in_schema=False)
def frontend(frontend_path: str):
    """Serve the production React bundle and fall back to the SPA entrypoint."""
    # An unknown /api path must 404, not fall through to index.html. Answering a missing
    # endpoint with 200 and HTML makes a client look like it has broken JSON, and a browser
    # will happily cache that success - which is exactly how a newly added endpoint appeared
    # to be returning a web page long after it existed.
    if frontend_path == "api" or frontend_path.startswith("api/"):
        raise HTTPException(404, f"no such API endpoint: /{frontend_path}")
    if not FRONTEND_DIST.exists():
        raise HTTPException(404, "frontend bundle is not installed; run the Vite dev server locally")
    root = FRONTEND_DIST.resolve()
    candidate = (root / frontend_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise HTTPException(404, "frontend asset not found")
    if candidate.is_file():
        return FileResponse(candidate)
    return FileResponse(root / "index.html")
