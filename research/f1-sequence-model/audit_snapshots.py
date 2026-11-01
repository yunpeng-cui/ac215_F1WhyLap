"""Quantify how far lap-aligned snapshots differ from wall-clock as-of snapshots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True, help="raw data version directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted((args.raw / "laps").glob("*.parquet")):
        laps = pd.read_parquet(path, columns=["Season", "Round", "LapNumber", "Driver", "Time"])
        laps = laps.dropna(subset=["LapNumber", "Time"])
        grouped = laps.groupby(["Season", "Round", "LapNumber"], observed=True).Time
        spread = grouped.max() - grouped.min()
        counts = grouped.size()
        for key, value in spread.items():
            rows.append((*key, float(value), int(counts.loc[key])))
    frame = pd.DataFrame(rows, columns=["Season", "Round", "LapNumber", "finish_time_spread_s", "drivers"])
    values = frame.finish_time_spread_s.to_numpy()
    report = {
        "raw": str(args.raw),
        "snapshots": int(len(frame)),
        "finish_time_spread_seconds": {
            "median": float(np.quantile(values, 0.5)),
            "p90": float(np.quantile(values, 0.9)),
            "p95": float(np.quantile(values, 0.95)),
            "p99": float(np.quantile(values, 0.99)),
            "max": float(values.max()),
        },
        "interpretation": (
            "Rows sharing LapNumber are completed at different wall-clock times. A model using all of them is "
            "valid for retrospective lap-aligned comparison but is not prefix-safe for the first finisher of that lap."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
