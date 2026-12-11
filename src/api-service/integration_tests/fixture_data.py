"""A small, synthetic copy of every artifact the API serves, built on disk in a temporary folder.

Why this exists: the main suite in `tests/` reads the real DVC-restored artifacts, so it needs the
GCP_SA_KEY secret to run in CI and is skipped without it. The MS5 brief asks for integration tests
of the exposed API on *every* pull request, so this suite brings its own data instead. It needs no
credentials, no network and no `dvc pull`.

The files have the same names, columns and JSON layout as the real ones (see `main.py` for what is
read from where), but only two races, four drivers and six laps, with numbers chosen by hand so the
tests can assert exact answers.

    build(root)  ->  dict of environment variables that point `main.py` at the tree under `root`
"""

from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path

import pandas as pd

# Two races: one in the training period, one held out. Both are replayable and have a forecast.
RACES = [(2024, 1, "train", "Bahrain Grand Prix"), (2025, 1, "test", "Australian Grand Prix")]
DRIVERS = [
    # driver id,        code,  team,        grid, finish
    ("max_verstappen", "VER", "Red Bull", 1, 1),
    ("norris", "NOR", "McLaren", 2, 2),
    ("leclerc", "LEC", "Ferrari", 3, 4),
    ("hamilton", "HAM", "Mercedes", 4, 3),
]
LAPS = 6
WIN = [0.55, 0.25, 0.12, 0.08]  # in-race win probability by position; sums to 1 on every lap
PODIUM = [0.95, 0.80, 0.70, 0.55]
PRERACE_MODELS = ["condlogit", "lightgbm", "ensemble"]
PRERACE_FEATURES = {"condlogit": ["GridPosition", "QualiPosition"], "lightgbm": ["GridPosition", "DriverForm3"]}
LIVE_SESSION = 9999
EXPLAINED_RACE = (2025, 1)
EXPLAINED_MODEL = "condlogit"  # the `explains` name of inrace-condlogit-f0f1-v0.4 in main.py


def _write_json(path: Path, body) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=1), encoding="utf-8")


def prerace_frame() -> pd.DataFrame:
    rows = []
    for season, rnd, split, _ in RACES:
        for i, (driver_id, code, team, grid, finish) in enumerate(DRIVERS):
            row = {
                "Season": season, "Round": rnd, "DriverId": driver_id, "Driver": code, "Team": team,
                "GridPosition": grid, "QualiPosition": grid, "DriverForm3": 2.0 + i,
                "FinishPosition": finish, "Split": split.capitalize(),
            }  # fmt: skip
            for model in PRERACE_MODELS:
                row[f"{model}_Position"] = i + 1
                row[f"{model}_WinProbability"] = WIN[i]
                row[f"{model}_PodiumProbability"] = PODIUM[i]
            row["grid_WinProbability"] = 1.0 if grid == 1 else 0.0
            row["grid_PodiumProbability"] = 1.0 if grid <= 3 else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def prerace_shap_frame() -> pd.DataFrame:
    rows = []
    for season, rnd, _, _ in RACES:
        for model in PRERACE_MODELS:
            for i, (driver_id, *_rest) in enumerate(DRIVERS):
                rows.append({
                    "Season": season, "Round": rnd, "model": model, "DriverId": driver_id,
                    "referenceProbability": 0.25, "winProbability": WIN[i],
                    "shap_GridPosition": WIN[i] - 0.25 - 0.01, "shap_QualiPosition": 0.01,
                })  # fmt: skip
    return pd.DataFrame(rows)


def prerace_scores_frame() -> pd.DataFrame:
    rows = []
    for season, rnd, split, _ in RACES:
        for model in [*PRERACE_MODELS, "grid", "historical_grid"]:
            rows.append({
                "Season": season, "Round": rnd, "model": model, "Split": split, "trainRaces": 10,
                "drivers": len(DRIVERS), "win_brier": 0.05, "podium_brier": 0.10, "winner_log_loss": 0.6,
                "winner_probability": WIN[0], "winner_rank": 1, "top_pick_won": 1, "podium_hits": 2,
                "position_mae": 0.5, "spearman": 0.8,
            })  # fmt: skip
    return pd.DataFrame(rows)


def inrace_frame() -> pd.DataFrame:
    rows = []
    for season, rnd, split, _ in RACES:
        for lap in range(1, LAPS + 1):
            for i, (driver_id, code, team, grid, finish) in enumerate(DRIVERS):
                rows.append({
                    "Season": season, "Round": rnd, "LapNumber": lap, "DriverId": driver_id,
                    "Driver": code, "TeamName": team, "Position": i + 1,
                    "win_prob": WIN[i], "podium_prob": PODIUM[i], "split": split,
                    "GapToLeader": 1.5 * i, "Compound": "MEDIUM", "TyreLife": lap, "Stops": 0,
                    "RaceProgress": lap / LAPS, "GridPosition": grid, "won": int(finish == 1),
                })  # fmt: skip
    return pd.DataFrame(rows)


def dynamics_frame() -> pd.DataFrame:
    rows = []
    for season, rnd, _, _ in RACES:
        for lap in range(1, LAPS + 1):
            for i, (driver_id, code, *_rest) in enumerate(DRIVERS):
                row = {
                    "Season": season, "Round": rnd, "LapNumber": lap, "DriverId": driver_id, "Driver": code,
                    "aheadDriverId": DRIVERS[i - 1][0] if i else None, "neutralNow": False,
                    "pitNextLap": 0.05, "gapToCarAheadTrend": 0.0, "pitActual": 0,
                }  # fmt: skip
                for target, base in (("lapTime", 90.0), ("gapToLeader", 1.5 * i), ("gapToCarAhead", 1.5)):
                    row.update({f"{target}Now": base, f"{target}Pred": base + 0.1, f"{target}Low": base - 1,
                                f"{target}High": base + 1, f"{target}Actual": base + 0.2})  # fmt: skip
                rows.append(row)
    return pd.DataFrame(rows)


def history_frame() -> pd.DataFrame:
    """The processed in-race table `/api/drivers/{id}/profile` reads: one row per driver-lap."""
    frame = inrace_frame()
    finish = {d[0]: d[4] for d in DRIVERS}
    frame["FinishPosition"] = frame["DriverId"].map(finish)
    frame["EventName"] = frame["Round"].map({1: "Opening Grand Prix"})
    return frame


def explanation_pack(lap: int, driver: str, rival: str) -> dict:
    """One evidence pack, the shape `explain/render.py` and `explain/shap_view.py` read."""
    return {
        "season": EXPLAINED_RACE[0], "round": EXPLAINED_RACE[1], "lap": lap,
        "as_of": "2025-03-16T05:00:00Z", "model_version": "condlogit+F0+F1@v0.4", "driver": driver,
        "probability": {"before": 0.50, "after": 0.55, "change": 0.05},
        "blocks": {"driver": 0.03, "field": 0.02},
        "field_move": {"departures": 0.0, "movement": 0.2, "arrivals": 0.0,
                       "per_rival": {rival: 0.02}, "residual": 0.0},
        "eligibility": {"left": [], "joined": []},
        "driver_features": {
            "allocation": "proportional-within-block", "cancelled": False,
            "top": [["Position", 0.4, 0.02], ["GapToLeader", 0.3, 0.01]],
            "other": {"terms": 3, "in_z": 0.0, "in_points": 0.0}, "offsetting": 0.1,
        },
        "rival_features": {},
        "observed": [
            {"feature": "Position", "before": 2, "after": 1, "missing": False, "delta": -1},
            {"feature": "GapToLeader", "before": 1.0, "after": 0.0, "missing": False, "delta": -1.0},
            {"feature": "TyreLife", "before": lap - 1, "after": lap, "missing": False, "delta": 1},
        ],
        "level": {"driver": driver, "probability": 0.55, "threats": [
            {"driver": rival, "probability": 0.25, "share": 0.55, "features": [["Position", 0.3]]},
        ]},
    }  # fmt: skip


def live_snapshot() -> dict:
    pack = explanation_pack(3, "max_verstappen", "norris")
    return {
        "sessionKey": LIVE_SESSION, "lap": 3, "totalLaps": LAPS, "updatedAt": "2025-03-16T05:00:00Z",
        "drivers": [{"driverId": d[0], "code": d[1], "position": i + 1, "winProbability": WIN[i]}
                    for i, d in enumerate(DRIVERS)],
        "explanations": {"max_verstappen": {"pack": pack}},
    }  # fmt: skip


def _track(directory: Path, live: bool) -> None:
    """A replay/live track: manifest plus a sample-major int16 blob (4 cars x 2 coords = 16 bytes)."""
    samples, stride = 120, 16
    manifest = {
        "sessionKey": LIVE_SESSION if live else None, "sampleHz": 2, "strideBytes": stride,
        "samples": samples, "durationS": samples / 2, "live": live,
        "drivers": [d[1] for d in DRIVERS], "centreLine": [[0, 0], [100, 0], [100, 100], [0, 100]],
        "lapStarts": {d[1]: [0, 30] for d in DRIVERS},
        "events": [{"type": "pit", "driver": "NOR", "atS": 10.0}, {"type": "pit", "driver": "LEC", "atS": 50.0}],
    }  # fmt: skip
    _write_json(directory / "manifest.json", manifest)
    (directory / "progress.bin").write_bytes(bytes(range(256)) * (samples * stride // 256 + 1))


def build(root: Path) -> dict[str, str]:
    """Write the whole tree under `root` and return the environment that points the API at it."""
    artifacts = root / "artifacts"

    # Pre-race: predictions, SHAP, per-race scores, and the manifest/metrics the registry is built from
    prerace = artifacts / "prerace-v0.5"
    prerace.mkdir(parents=True)
    prerace_frame().to_parquet(prerace / "features_and_predictions.parquet", index=False)
    prerace_shap_frame().to_parquet(prerace / "shap.parquet", index=False)
    prerace_scores_frame().to_parquet(prerace / "race_metrics.parquet", index=False)
    _write_json(prerace / "manifest.json", {
        "artifactVersion": "prerace-v0.5-fixture", "models": PRERACE_MODELS, "default": "ensemble",
        "retrain": "before every race", "rows": len(RACES) * len(DRIVERS), "races": len(RACES),
    })  # fmt: skip
    split_metrics = {m: {"win_brier": 0.05, "podium_brier": 0.1} for m in [*PRERACE_MODELS, "grid", "historical_grid"]}
    _write_json(prerace / "metrics.json", {
        "features": PRERACE_FEATURES,
        "metrics": {"train": split_metrics, "test": split_metrics},
        "split_counts": {"train": len(DRIVERS), "test": len(DRIVERS)},
        "protocol": "fixture: one race trained on, one held out",
    })  # fmt: skip

    # In-race: the deployed v0.2 model (metrics at the root) and one v0.4 candidate (metrics nested)
    inrace = inrace_frame()
    v02 = artifacts / "inrace-logreg-v0.2"
    v02.mkdir(parents=True)
    inrace.to_parquet(v02 / "predictions.parquet", index=False)
    _write_json(v02 / "metrics.json", {"test": {"all": {"rows": 24, "races": 1, "win_brier": {
        "model": 0.04, "leader_baseline": 0.06}}}, "train_races": 1, "test_races": 1})  # fmt: skip
    v04 = artifacts / "inrace-condlogit-f0f1-v0.4"
    v04.mkdir(parents=True)
    inrace.to_parquet(v04 / "predictions.parquet", index=False)
    _write_json(v04 / "metrics.json", {"metrics": {"validation": {"inrace-condlogit-f0f1-v0.4": {"all": {
        "rows": 48, "races": 2, "win_brier": {"model": 0.04, "baseline": 0.06}}}}}})  # fmt: skip
    _write_json(v04 / "manifest.json", {
        "builtAt": "2025-12-01T00:00:00Z", "dataVersion": "v0.4", "period": "2024-2025",
        "config": {"C": 1.0}, "features": ["Position", "GapToLeader"], "rows": len(inrace), "races": len(RACES),
    })  # fmt: skip

    # Race-dynamics forecasts
    dynamics = artifacts / "dynamics-lgbm-v0.1"
    dynamics.mkdir(parents=True)
    dynamics_frame().to_parquet(dynamics / "predictions.parquet", index=False)
    _write_json(dynamics / "manifest.json", {
        "modelId": "dynamics-lgbm-v0.1", "status": "retrospective-lap-aligned",
        "targets": {"lapTime": "s", "gapToLeader": "s", "gapToCarAhead": "s"},
        "intervals": {"2025": {"lapTime": {"shown": True}}},
    })  # fmt: skip

    # Catalog names, the release manifest, and one replay track
    _write_json(artifacts / "race_catalog.json", {f"{s}_{r:02d}": name for s, r, _, name in RACES})
    _write_json(artifacts / "release.json", {
        "builtAt": "2025-12-01T00:00:00Z",
        "detail": {EXPLAINED_MODEL: {"verification": {"checked": 24, "maxAbsDiff": 0.0}}},
    })  # fmt: skip
    _track(artifacts / "replay-tracks" / "2025_01", live=False)

    # One explanation pack (gzip, as published): every lap for two drivers, so the rival lookup works
    explanations = root / "explanations"
    explanations.mkdir(parents=True)
    body = {
        "modelVersion": "condlogit+F0+F1@v0.4", "explanationVersion": "fixture", "language": "en",
        "drivers": {
            "max_verstappen": [explanation_pack(lap, "max_verstappen", "norris") for lap in range(2, LAPS + 1)],
            "norris": [explanation_pack(lap, "norris", "max_verstappen") for lap in range(2, LAPS + 1)],
        },
    }  # fmt: skip
    season, rnd = EXPLAINED_RACE
    with gzip.open(explanations / f"{season}-{rnd:02d}-{EXPLAINED_MODEL}.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(body, handle)

    # A live session in progress: fresh snapshot, history, qualifying, collecting note, track
    live = root / "live" / str(LIVE_SESSION)
    live.mkdir(parents=True)
    _write_json(live / "snapshot.json", live_snapshot())
    _write_json(live / "history.json", {"sessionKey": LIVE_SESSION, "laps": [
        {"lap": lap, "drivers": {d[0]: WIN[i] for i, d in enumerate(DRIVERS)}} for lap in (1, 2)]})  # fmt: skip
    _write_json(live / "qualifying.json", {"raceSessionKey": LIVE_SESSION, "classification": [
        {"position": i + 1, "driverId": d[0]} for i, d in enumerate(DRIVERS)]})  # fmt: skip
    _write_json(live / "collecting.json", {"sessionKey": LIVE_SESSION, "state": "running"})
    _track(live, live=True)
    now = time.time()
    for path in live.iterdir():
        os.utime(path, (now, now))

    # Processed table for driver profiles
    processed = root / "processed"
    processed.mkdir(parents=True)
    history_frame().to_parquet(processed / "inrace.parquet", index=False)

    return {
        "WHYLAP_ARTIFACT_ROOT": str(artifacts),
        "WHYLAP_EXPLANATION_ROOT": str(explanations),
        "WHYLAP_LIVE_ROOT": str(root / "live"),
        "WHYLAP_PROCESSED_ROOT": str(processed),
        "WHYLAP_FRONTEND_DIST": str(root / "no-frontend"),
        "WHYLAP_STARTUP_CHECKS": "0",
    }
