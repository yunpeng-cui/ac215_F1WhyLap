"""Step 1c: race results and qualifying from Ergast/Jolpica only, for the pre-race table.

Pre-race needs two tables per race (results, quali), and Ergast/Jolpica has both for every season.
This fills the two places where the lap-level sources cannot:

  * **2017**, a warm-up season. The pre-race model is refitted before every race on every
    earlier race (expanding window). Without an earlier season, the first 2018 races would be
    predicted by a model fitted on one or two races. 2017 rows are only ever training rows; no
    2017 prediction is served.
  * **2018 round 14 (Italy)**, missing from raw/v0.2 because FastF1 can no longer download it.

Writes {DATA_ROOT}/raw/ergast/{results,quali}/<season>_<round>.parquet with the same columns
collect_openf1.py writes, so process_prerace.py reads it like any other raw version. Existing
files are skipped, so a rerun only fetches what is missing.

    python collect_ergast_prerace.py --race 2017 --race 2018-14
"""

import argparse
import os
import time
from pathlib import Path

import pandas as pd
from collect_openf1 import build_quali, build_results, ergast_round

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
EMPTY_DRIVERS = pd.DataFrame(columns=["name_acronym", "driver_number"])


def rounds_of(season: int) -> list[int]:
    from fastf1.ergast import Ergast

    schedule = Ergast(result_type="pandas", auto_cast=True).get_race_schedule(season)
    return sorted(int(r) for r in schedule["round"])


def parse(spec: str) -> list[tuple[int, int]]:
    """'2017' -> every round of 2017; '2018-14' -> one race."""
    if "-" in spec:
        season, rnd = spec.split("-")
        return [(int(season), int(rnd))]
    return [(int(spec), r) for r in rounds_of(int(spec))]


def collect(season: int, rnd: int, out: Path) -> str:
    name = f"{season}_{rnd:02d}.parquet"
    if (out / "results" / name).exists() and (out / "quali" / name).exists():
        return "exists"
    results, quali, race_name, _ = ergast_round(season, rnd)
    if results.empty:
        return "no results"
    # Ergast's driverNumber is the driver's number today (Verstappen is 3 in 2017, colliding with
    # Ricciardo); `number` is the car number raced that weekend, which is what joins the two tables
    for table in (results, quali):
        if "number" in table:
            table["driverNumber"] = table["number"]
    built = build_results(results, EMPTY_DRIVERS, season, rnd)
    qualifying = build_quali(quali, EMPTY_DRIVERS, season, rnd) if not quali.empty else None
    for table, frame in (("results", built), ("quali", qualifying)):
        if frame is None:
            continue
        (out / table).mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out / table / name, index=False)
    return f"{race_name}: {len(built)} results, {0 if qualifying is None else len(qualifying)} quali"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--race", action="append", required=True, help="'2017' or '2018-14'; repeatable")
    parser.add_argument("--out", default=f"{DATA_ROOT}/raw/ergast")
    args = parser.parse_args()
    out = Path(args.out)
    for spec in args.race:
        for season, rnd in parse(spec):
            for attempt in range(6):
                try:
                    print(f"{season} R{rnd:02d}: {collect(season, rnd, out)}", flush=True)
                    break
                except Exception as exc:  # Jolpica answers 429 in bursts; back off and retry
                    if "Too Many Requests" not in str(exc) or attempt == 5:
                        raise
                    time.sleep(20 * (attempt + 1))
            time.sleep(2)  # Jolpica's sustained limit is far below its burst limit; each race is two calls


if __name__ == "__main__":
    main()
