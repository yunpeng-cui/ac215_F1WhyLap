"""Retrospective one-lap persistence and ARX baselines on processed driver laps.

Usage: python research/f1-sequence-model/race_dynamics_baseline.py --data PATH/inrace.parquet
This is lap-aligned, not a wall-clock live-safe evaluation.

Protocol deviation record (2026-12-09): the first run of this script read the whole table with
`pd.read_parquet(args.data)` and so materialised the sealed 2025-2026 rows in memory (they were
not used for fitting or scoring). The loader below now applies a Season predicate at read time and
refuses a test season inside the sealed range. The formal study lives in research/inrace-advanced.
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FIRST_SEALED_SEASON = 2025
KEYS = ["Season", "Round", "DriverId"]
TARGETS = ["Position", "GapToLeader", "PaceRel3", "LapTimeRel"]
FEATURES = ["Position", "GapToLeader", "PaceRel3", "LapTimeRel", "TyreLife", "Stops", "RaceProgress"]


def build_pairs(frame):
    """Join each completed lap to the immediately following lap of the same driver."""
    required = set(KEYS + ["LapNumber"] + TARGETS)
    missing = required - set(frame)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.duplicated(KEYS + ["LapNumber"]).any():
        raise ValueError("Duplicate driver-lap keys")
    current = frame.copy()
    next_lap = frame[KEYS + ["LapNumber"] + TARGETS].copy()
    next_lap["LapNumber"] -= 1
    next_lap = next_lap.rename(columns={name: f"next_{name}" for name in TARGETS})
    return current.merge(next_lap, on=KEYS + ["LapNumber"], how="inner", validate="one_to_one")


def evaluate(frame, test_season):
    pairs = build_pairs(frame)
    train = pairs[pairs.Season < test_season]
    test = pairs[pairs.Season == test_season]
    if train.empty or test.empty:
        raise ValueError("Need prior-season training rows and test-season rows")
    available = [name for name in FEATURES if name in pairs]
    results = {"test_season": test_season, "train_rows": len(train), "test_rows": len(test), "targets": {}}
    for name in TARGETS:
        tr = train.dropna(subset=[name, f"next_{name}"])
        te = test.dropna(subset=[name, f"next_{name}"])
        if tr.empty or te.empty:
            continue
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
        xcols = [col for col in available if train[col].notna().any()]
        model.fit(tr[xcols], tr[f"next_{name}"] - tr[name])
        truth = te[f"next_{name}"].to_numpy()
        baseline = te[name].to_numpy()
        forecast = baseline + model.predict(te[xcols])
        results["targets"][name] = {
            "rows": len(te),
            "persistence_mae": float(np.mean(np.abs(truth - baseline))),
            "arx_mae": float(np.mean(np.abs(truth - forecast))),
            "persistence_rmse": float(np.sqrt(np.mean((truth - baseline) ** 2))),
            "arx_rmse": float(np.sqrt(np.mean((truth - forecast) ** 2))),
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Processed inrace.parquet")
    parser.add_argument("--test-season", type=int, default=2024)
    args = parser.parse_args()
    if args.test_season >= FIRST_SEALED_SEASON:
        raise SystemExit(f"test season {args.test_season} is sealed (>= {FIRST_SEALED_SEASON})")
    frame = pd.read_parquet(args.data, filters=[("Season", "<=", args.test_season)])
    if int(frame["Season"].max()) >= FIRST_SEALED_SEASON:
        raise SystemExit("sealed rows reached the frame")
    print(json.dumps(evaluate(frame, args.test_season), indent=2))
