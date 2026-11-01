"""Step 5: turn a backtest run into an in-race artifact the API can serve.

    Output: {ARTIFACT_ROOT}/{model_id}/{predictions.parquet, metrics.json, manifest.json}

`backtest.py` writes per-lap probabilities plus the config and metrics that produced them, but
only the columns a metric needs: there is no driver code, team, tyre or gap in it, and the replay
shows all four. Those come back from the processed table the backtest read, joined on
`(Season, Round, LapNumber, DriverId)`.

The join is an inner one on purpose. A row the backtest scored but the processed table does not
contain would mean the two disagree about what the race was, and silently carrying it into the
artifact would put a probability next to a driver the model never saw.

What this does *not* do is decide what the API is allowed to show. `won`, `podium` and
`FinishPosition` are written here because the evaluation endpoint and the historical-results
endpoint need them; ADR-002's allowlist in `src/api-service/main.py` is what keeps them out of
every replay response.
"""

import argparse
import json
import os
from datetime import datetime, timezone

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ARTIFACT_ROOT = os.getenv("WHYLAP_ARTIFACT_ROOT", os.path.join(REPO_ROOT, "data", "artifacts"))

KEYS = ["Season", "Round", "LapNumber", "DriverId"]
# What the replay DTO can draw on, beyond the probabilities themselves.
DISPLAY = [
    "Driver",
    "TeamName",
    "EventName",
    "GapToLeader",
    "Compound",
    "TyreLife",
    "Stops",
    "RaceProgress",
    "GridPosition",
]
LABELS = ["won", "podium", "FinishPosition"]


def build(backtest_dir: str, processed: str, model_id: str, out_root: str) -> str:
    run = json.load(open(os.path.join(backtest_dir, "run.json"), encoding="utf-8"))
    predictions = pd.read_parquet(os.path.join(backtest_dir, "predictions.parquet"))
    print(f"  backtest: {len(predictions)} rows, {predictions.groupby(['Season', 'Round']).ngroups} races")

    wanted = KEYS + [c for c in DISPLAY + LABELS + ["Position"] if c not in KEYS]
    table = pd.read_parquet(os.path.join(processed, "inrace.parquet"))
    missing = [c for c in wanted if c not in table.columns]
    if missing:
        raise SystemExit(f"processed table is missing {missing}")

    seasons = sorted(predictions["Season"].unique())
    table = table[table["Season"].isin(seasons)][wanted]
    merged = predictions.drop(columns=[c for c in DISPLAY + LABELS + ["Position"] if c in predictions.columns])
    merged = merged.merge(table, on=KEYS, how="inner", validate="one_to_one")
    dropped = len(predictions) - len(merged)
    if dropped:
        print(f"  WARNING: {dropped} scored rows had no match in the processed table and were dropped")
    print(f"  joined: {len(merged)} rows, {merged['DriverId'].nunique()} drivers")

    # The API's evaluation endpoint reads `split`; a backtest is one period by construction.
    merged["split"] = run.get("period", "validation")

    out_dir = os.path.join(out_root, model_id)
    os.makedirs(out_dir, exist_ok=True)
    merged.to_parquet(os.path.join(out_dir, "predictions.parquet"), index=False)

    period = run.get("period", "validation")
    json.dump(
        {"modelId": model_id, "task": "inRace", "metrics": {period: {model_id: run["metrics"]}}},
        open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8"),
    )
    json.dump(
        {
            "modelId": model_id,
            "builtAt": datetime.now(timezone.utc).isoformat(),
            "source": os.path.basename(os.path.abspath(backtest_dir)),
            "dataVersion": run.get("data_version"),
            "period": period,
            "config": run.get("config"),
            "features": run.get("features"),
            "rows": int(len(merged)),
            "races": int(merged.groupby(["Season", "Round"]).ngroups),
        },
        open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8"),
        indent=2,
    )
    size = os.path.getsize(os.path.join(out_dir, "predictions.parquet")) / 1e6
    print(f"  -> {out_dir} ({size:.1f} MB)")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a backtest run as an in-race API artifact.")
    parser.add_argument("--backtest", required=True, help="a directory holding run.json and predictions.parquet")
    parser.add_argument("--processed", required=True, help="processed data directory holding inrace.parquet")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out", default=ARTIFACT_ROOT)
    args = parser.parse_args()
    build(args.backtest, args.processed, args.model_id, args.out)


if __name__ == "__main__":
    main()
