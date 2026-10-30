"""Cross-check the OpenF1 collector against the FastF1 tables already in the bucket.

Both sources describe the same race, so disagreement means the OpenF1 mapping is wrong.
Run this before trusting the collector on seasons FastF1 can no longer reach.

    # the FastF1 side, downloaded with gcloud (fsspec would need separate ADC credentials)
    gcloud storage cp "gs://ac215-f1whylap-data/raw/v0.2/*/2025_01.parquet" <dir>/
    uv run --project src/data-collector python scripts/compare_sources.py 2025 1 <dir>

Exit code is 0 only when every check passes.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data-collector"))

from collect_openf1 import car_number, collect_race, ergast_rounds  # noqa: E402
from openf1_client import OpenF1Client  # noqa: E402

# A mapping is accepted only if it clears these. They are deliberately strict: the two sources
# describe the same physical race, so anything less means a column is being built wrongly.
THRESHOLDS = {
    "position_agreement": 0.99,
    "laptime_p99_delta_s": 0.10,
    "compound_coverage": 0.99,
    "compound_agreement": 0.99,
    "finish_exact": 1.00,
    "grid_exact": 1.00,
}


def report(name: str, value: float, floor: float, unit: str = "") -> bool:
    ok = value >= floor if "delta" not in name else value <= floor
    print(
        f"  {'PASS' if ok else 'FAIL'}  {name:24s} {value:8.4f}{unit}   "
        f"({'>=' if 'delta' not in name else '<='} {floor})"
    )
    return ok


def main() -> int:
    season, rnd, ff1_dir = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    ff1 = {p.stem: pd.read_parquet(p) for p in ff1_dir.glob("*.parquet")}
    print(f"FastF1 side: {ff1_dir}  tables={sorted(ff1)}")

    with OpenF1Client(verbose=True) as client:
        # Find the session by its date, exactly as the collector does. Indexing into the sorted
        # list would reintroduce the bug this tool exists to catch (see ADR-010).
        by_date = ergast_rounds(season)
        wanted = next((date for date, number in by_date.items() if number == rnd), None)
        races = {str(r["date_start"])[:10]: r for r in client.sessions(year=season, session_name="Race")}
        session = races.get(wanted) if wanted else None
        if session is None:
            print(f"no OpenF1 race session for {season} round {rnd} (Ergast date {wanted})")
            return 2
        print(
            f"OpenF1 side: session_key={session['session_key']} {session['circuit_short_name']} "
            f"{session['date_start'][:10]}"
        )
        new = collect_race(client, season, rnd, session)

    checks: list[bool] = []

    # ---- laps: position and lap time, joined on car number and lap ----
    old_laps = ff1["laps"].copy()
    old_laps["DriverNumber"] = car_number(old_laps["DriverNumber"])
    old_laps["LapNumber"] = pd.to_numeric(old_laps["LapNumber"], errors="coerce")
    old_laps = old_laps.dropna(subset=["DriverNumber", "LapNumber"])
    old_laps["LapNumber"] = old_laps["LapNumber"].astype(int)

    new_laps = new["laps"]
    joined = old_laps.merge(new_laps, on=["DriverNumber", "LapNumber"], suffixes=("_ff1", "_of1"))
    print(f"\nlaps: FastF1 {len(old_laps)} rows, OpenF1 {len(new_laps)} rows, joined {len(joined)}")
    if joined.empty:
        print("  FAIL  no rows joined - the key or the round number is wrong")
        return 1
    print(f"  coverage of FastF1 rows: {len(joined) / len(old_laps):.3f}")

    both = joined.dropna(subset=["Position_ff1", "Position_of1"])
    agreement = float((both["Position_ff1"].astype(float) == both["Position_of1"].astype(float)).mean())
    checks.append(report("position_agreement", agreement, THRESHOLDS["position_agreement"]))

    # Lap 1 is timed from a different reference by the two feeds (the standing start), so it is
    # reported but not gated. Every other lap must agree to within a rounding error.
    times = joined.dropna(subset=["LapTime_ff1", "LapTime_of1"])
    delta = (times["LapTime_ff1"].astype(float) - times["LapTime_of1"].astype(float)).abs()
    racing = delta[times["LapNumber"] > 1]
    opening = delta[times["LapNumber"] == 1]
    checks.append(report("laptime_p99_delta_s", float(racing.quantile(0.99)), THRESHOLDS["laptime_p99_delta_s"], "s"))
    if len(opening):
        print(f"        lap 1 only (not gated): median {opening.median():.3f}s, max {opening.max():.3f}s")

    # Agreement alone is gameable: emitting fewer values raises it, because unmatched rows are
    # dropped. Coverage is reported next to it so a gap cannot hide as a good score.
    labelled = joined["Compound_of1"].notna() & joined["Compound_ff1"].notna()
    checks.append(report("compound_coverage", float(labelled.mean()), THRESHOLDS["compound_coverage"]))
    comp = joined[labelled]
    same = comp["Compound_ff1"].astype(str).str.upper() == comp["Compound_of1"].astype(str).str.upper()
    checks.append(report("compound_agreement", float(same.mean()), THRESHOLDS["compound_agreement"]))
    if not same.all():
        pairs = (
            comp.loc[~same]
            .groupby([comp.loc[~same, "Compound_ff1"].astype(str), comp.loc[~same, "Compound_of1"].astype(str)])
            .size()
        )
        print(f"        disagreeing pairs (FastF1 -> OpenF1): {dict(pairs)}")

    # ---- pit stops: the set of laps a driver pitted on ----
    old_pits = set(map(tuple, old_laps.loc[old_laps["PitInTime"].notna(), ["DriverNumber", "LapNumber"]].values))
    new_pits = set(map(tuple, new_laps.loc[new_laps["PitInTime"].notna(), ["DriverNumber", "LapNumber"]].values))
    overlap = len(old_pits & new_pits) / max(len(old_pits | new_pits), 1)
    print(f"\npit laps: FastF1 {len(old_pits)}, OpenF1 {len(new_pits)}, jaccard {overlap:.3f}")
    if old_pits ^ new_pits:
        print(f"  differing: {sorted(old_pits ^ new_pits)[:10]}")

    # ---- results: finishing order and starting grid ----
    old_res = ff1["results"].copy()
    old_res["DriverNumber"] = car_number(old_res["DriverNumber"])
    res = old_res.merge(new["results"], on="DriverNumber", suffixes=("_ff1", "_of1"))
    print(f"\nresults: joined {len(res)} of {len(old_res)} drivers")
    fin = res.dropna(subset=["Position_ff1", "Position_of1"])
    checks.append(
        report(
            "finish_exact",
            float((fin["Position_ff1"].astype(float) == fin["Position_of1"].astype(float)).mean()),
            THRESHOLDS["finish_exact"],
        )
    )
    grid = res.dropna(subset=["GridPosition_ff1", "GridPosition_of1"])
    grid_same = grid["GridPosition_ff1"].astype(float) == grid["GridPosition_of1"].astype(float)
    checks.append(report("grid_exact", float(grid_same.mean()), THRESHOLDS["grid_exact"]))
    if not grid_same.all():
        cols = ["DriverNumber", "Abbreviation_ff1", "GridPosition_ff1", "GridPosition_of1"]
        print(grid.loc[~grid_same, [c for c in cols if c in grid.columns]].to_string(index=False))

    # ---- track status: which laps the processor will see as SC / VSC / red ----
    print("\ntrack status (informational, the processor reads codes not rows):")
    for label, table in (("FastF1", ff1.get("track_status")), ("OpenF1", new["track_status"])):
        if table is None or table.empty:
            print(f"  {label:7s} no rows")
            continue
        codes = table["Status"].astype(str)
        print(
            f"  {label:7s} {len(table):3d} events   "
            f"SC={codes.str.contains('4').sum()} VSC={codes.str.contains('6|7').sum()} "
            f"red={codes.str.contains('5').sum()} yellow={codes.str.contains('2').sum()}"
        )

    print(f"\n{'ALL CHECKS PASSED' if all(checks) else 'SOME CHECKS FAILED'}")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
