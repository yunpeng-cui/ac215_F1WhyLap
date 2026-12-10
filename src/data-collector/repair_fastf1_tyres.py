"""Fill the tyre columns FastF1 lost for one race from OpenF1's stints, and nothing else.

2025 round 6 (Miami) was excluded from the in-race table: 35% of its FastF1 lap rows have no
Stint, Compound or TyreLife, and the processor's quality gate refuses a race that blind to tyres.
Neither source is complete on its own. OpenF1's laps for that race stop after lap 1 and resume at
lap 25 for every car, so collecting it from OpenF1 instead (`collect_openf1.py`) trades a tyre gap
for a timing gap the models cannot use at all. OpenF1's *stints*, though, cover the whole race.

So this keeps every FastF1 timing column as it is and takes Stint, Compound and TyreLife from
OpenF1's stints, locating each lap inside its stint with the collector's own `stint_columns` (which
already handles OpenF1's one-lap stint overlap) - for every lap OpenF1 covers, not only the empty
ones. FastF1's own tyre ages are wrong after the gap: it restarts the count where its data resumes,
so on Miami 2025 its first-stint TyreLife is 23-24 laps short for every car that lost laps 1-24
(Verstappen: 7 on lap 31 of a set fitted on lap 1). Where both sources have a compound they are
compared first, and the repair refuses unless they agree on nearly every lap: that agreement is the
evidence that the two describe the same stints. FastF1's values stay only where OpenF1 has none.

The output is a separate raw version, `raw/v0.2-repairs/laps/<season>_<round>.parquet`, with the
original's columns. raw/v0.2 itself is never written: it cannot be downloaded again (ADR-004).

    python repair_fastf1_tyres.py --season 2025 --round 6 --session-key <OpenF1 race session>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from collect_openf1 import stint_columns
from openf1_client import OpenF1Client

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
MIN_AGREEMENT = 0.95


def repair(laps: pd.DataFrame, stints: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(repaired laps, report). Every lap OpenF1 places in a stint takes its tyre columns from OpenF1."""
    located = stint_columns(laps[["DriverNumber", "LapNumber"]].astype({"DriverNumber": "string"}), stints)
    missing = laps["Stint"].isna()
    both = ~missing & located["Stint"].notna()
    compound = laps["Compound"].astype("string").str.upper()
    agree = float((compound[both] == located.loc[both, "Compound"].astype("string").str.upper()).mean())
    tyre_life = (pd.to_numeric(laps.loc[both, "TyreLife"]) - pd.to_numeric(located.loc[both, "TyreLife"])).abs()
    report = {
        "rows": int(len(laps)),
        "missing_before": int(missing.sum()),
        "checked_against_fastf1": int(both.sum()),
        "compound_agreement": agree,
        "tyre_life_within_one_lap": float((tyre_life <= 1).mean()),
    }
    if both.sum() and agree < MIN_AGREEMENT:
        raise ValueError(f"OpenF1 stints agree with FastF1 on only {agree:.1%} of laps both describe: {report}")
    out = laps.copy()
    fill = located["Stint"].notna()
    out.loc[fill, "Stint"] = pd.to_numeric(located.loc[fill, "Stint"]).to_numpy()
    out["Compound"] = out["Compound"].astype("object").where(~fill, located["Compound"].astype("object"))
    out.loc[fill, "TyreLife"] = pd.to_numeric(located.loc[fill, "TyreLife"]).to_numpy()
    report["filled_where_missing"] = int((fill & missing).sum())
    report["replaced"] = int((fill & ~missing).sum())
    report["missing_after"] = int(out["Stint"].isna().sum())
    return out, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--session-key", type=int, required=True)
    parser.add_argument("--source", default=f"{DATA_ROOT}/raw/v0.2")
    parser.add_argument("--out", default=f"{DATA_ROOT}/raw/v0.2-repairs")
    args = parser.parse_args()

    name = f"{args.season}_{args.round:02d}.parquet"
    laps = pd.read_parquet(Path(args.source) / "laps" / name)
    with OpenF1Client() as client:
        stints = pd.DataFrame(client.get("stints", session_key=args.session_key))
    repaired, report = repair(laps, stints)
    report.update({
        "season": args.season, "round": args.round, "sessionKey": args.session_key,
        "source": "FastF1 laps (raw/v0.2); Stint, Compound and TyreLife from OpenF1 stints",
    })  # fmt: skip
    out = Path(args.out) / "laps"
    out.mkdir(parents=True, exist_ok=True)
    repaired.to_parquet(out / name, index=False)
    (Path(args.out) / f"{name.removesuffix('.parquet')}_repair.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
