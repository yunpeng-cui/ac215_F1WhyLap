"""Step 2a: build the pre-race modeling table, one row per driver per race.

Input:  {DATA_ROOT}/raw/{DATA_VERSION}/results/*.parquet and quali/*.parquet
Output: {DATA_ROOT}/processed/{DATA_VERSION}/prerace.parquet        the model table
        {DATA_ROOT}/processed/{DATA_VERSION}/prerace_excluded.json  entries dropped (no finish or no grid)
        {DATA_ROOT}/processed/{DATA_VERSION}/_meta_prerace.json     counts and cleaning decisions

Only facts known before the start are kept as predictors (grid, qualifying). The finishing position is the
target and is never imputed. Same logic as the v0.2 handoff cleaner (git tag ms2-evidence), now reading from
DATA_ROOT so it runs inside the pipeline.
"""

import json
import os

import fsspec
import numpy as np
import pandas as pd
from pipeline_log import log_event, monitored_step, null_share

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
DATA_VERSION = os.getenv("DATA_VERSION", "v0.2")

KEYS = ["Season", "Round", "DriverNumber"]
# 2021 Belgium: 3 laps behind the safety car, half points. Kept, but flagged so it can be filtered.
UNUSUAL_RACES = [(2021, 12)]
OUTPUT_COLUMNS = KEYS + [
    "DriverId", "Driver", "TeamId", "Team",
    "GridPositionRaw", "GridPosition", "PitLaneStart",
    "QualiPosition", "QualiPositionMissing", "Q1", "Q2", "Q3", "Q1Missing", "QualiGapPct", "QualiDataUnavailable",
    "FinishPosition", "Status", "Laps", "Points", "UnusualRace",
]  # fmt: skip


def read_table(raw: str, name: str) -> pd.DataFrame:
    """Every parquet file of one table (local or gs://) stacked into one frame."""
    fs, folder = fsspec.core.url_to_fs(f"{raw}/{name}")
    files = sorted(fs.glob(f"{folder}/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {raw}/{name}")
    return pd.concat([pd.read_parquet(fs.open(f)) for f in files], ignore_index=True)


def clean(results: pd.DataFrame, quali: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Join race results with qualifying by car number. Returns (table, excluded entries, report)."""
    r, q = results.copy(), quali.copy()
    for d in (r, q):
        d["DriverNumber"] = d["DriverNumber"].astype("string").str.strip()
        assert not d.duplicated(KEYS).any(), "non-unique race/car keys"

    # OpenF1-era quali tables carry no DriverId; the join below checks the abbreviation instead
    if "DriverId" not in q:
        q["DriverId"] = pd.NA
    if "Points" not in r:
        r["Points"] = np.nan
    q = q[KEYS + ["Abbreviation", "DriverId", "Position", "Q1", "Q2", "Q3"]].rename(
        columns={"Position": "QualiPosition", "Abbreviation": "QualiDriver", "DriverId": "QualiDriverId"}
    )
    # Qualifying times are already seconds (the collector converts them); keep only valid positive times
    for c in ["Q1", "Q2", "Q3"]:
        q[c] = pd.to_numeric(q[c], errors="coerce").where(lambda s: np.isfinite(s) & (s > 0))
    r = r.rename(columns={"Position": "FinishPosition", "Abbreviation": "Driver", "TeamName": "Team"})
    df = r.drop(columns=["Q1", "Q2", "Q3"], errors="ignore").merge(q, on=KEYS, how="left", validate="one_to_one")

    # Same car number must be the same driver in both sessions
    named = df["QualiDriver"].notna() & df["QualiDriver"].ne("")
    assert not (named & df["Driver"].ne(df["QualiDriver"])).any(), "race/car join matched different drivers"

    # No target or no grid: excluded, never imputed
    missing = df["FinishPosition"].isna() | df["GridPosition"].isna()
    excluded = df[missing].copy()
    excluded["ExclusionReason"] = "Missing finish or starting grid; no target imputation"
    df = df[~missing].copy()

    # Pit lane start is grid 0: put the car at the back of the field, keep a flag
    df["GridPositionRaw"] = df["GridPosition"]
    df["PitLaneStart"] = df["GridPosition"].eq(0).astype(int)
    field_size = df.groupby(["Season", "Round"])["Driver"].transform("size")
    df.loc[df["PitLaneStart"].eq(1), "GridPosition"] = field_size[df["PitLaneStart"].eq(1)]

    # Qualifying rank falls back to the grid (flagged). Q1 gap in % to the fastest Q1 lap of that race
    df["QualiPositionMissing"] = df["QualiPosition"].isna().astype(int)
    df["QualiPosition"] = df["QualiPosition"].fillna(df["GridPosition"])
    df["Q1Missing"] = df["Q1"].isna().astype(int)
    fastest = df.groupby(["Season", "Round"])["Q1"].transform("min")
    df["QualiGapPct"] = 100 * (df["Q1"] / fastest - 1)
    df["QualiDataUnavailable"] = df.groupby(["Season", "Round"])["Q1"].transform(lambda s: s.isna().all()).astype(int)
    df["UnusualRace"] = df[["Season", "Round"]].apply(tuple, axis=1).isin(UNUSUAL_RACES).astype(int)

    df = df[OUTPUT_COLUMNS].sort_values(KEYS).reset_index(drop=True)
    assert not df.duplicated(KEYS).any()
    assert df["FinishPosition"].between(1, 30).all()
    assert df["GridPosition"].between(1, 30).all()

    report = {
        "source_results_rows": len(r),
        "source_quali_rows": len(q),
        "clean_rows": len(df),
        "races": int(df[["Season", "Round"]].drop_duplicates().shape[0]),
        "excluded_entries": len(excluded),
        "pit_lane_starts": int(df["PitLaneStart"].sum()),
        "qualifying_position_fallbacks": int(df["QualiPositionMissing"].sum()),
        "missing_q1": int(df["Q1Missing"].sum()),
        "races_without_q1": df.loc[df["QualiDataUnavailable"].eq(1), ["Season", "Round"]]
        .drop_duplicates()
        .to_dict("records"),
        "unusual_races": [{"Season": s, "Round": r} for s, r in UNUSUAL_RACES],
        "imputation_policy": "Qualifying rank falls back to grid with a flag; missing times stay NaN for "
        "training-only imputation in the trainer. Q2/Q3 are not imputed. The target is never imputed.",
    }
    excluded = excluded[KEYS + ["DriverId", "Driver", "Status", "ExclusionReason"]]
    return df, excluded, report


def read_sources(sources: list[str], name: str) -> pd.DataFrame:
    """One table from several raw versions. A race present in more than one comes from the first listed."""
    frames, seen = [], set()
    for raw in sources:
        table = read_table(raw, name)
        races = set(map(tuple, table[["Season", "Round"]].drop_duplicates().to_numpy()))
        keep = table[[(s, r) not in seen for s, r in zip(table["Season"], table["Round"], strict=True)]]
        frames.append(keep)
        seen |= races
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    # PRERACE_RAW_SOURCES merges raw versions, e.g. "raw/v0.2,raw/v0.3,raw/ergast" for 2017-2026
    sources = [f"{DATA_ROOT}/{s.strip()}" for s in os.getenv("PRERACE_RAW_SOURCES", f"raw/{DATA_VERSION}").split(",")]
    raw = ",".join(sources)
    out = f"{DATA_ROOT}/processed/{DATA_VERSION}"
    with monitored_step("process-prerace", data_version=DATA_VERSION, input=raw, output=out) as summary:
        results, quali = read_sources(sources, "results"), read_sources(sources, "quali")
        # Data quality: what was loaded, before any cleaning
        log_event("raw_loaded", f"[process-prerace] raw results {len(results)} rows, quali {len(quali)} rows",
                  step="process-prerace", results_rows=len(results), quali_rows=len(quali),
                  races=int(results[["Season", "Round"]].drop_duplicates().shape[0]))  # fmt: skip
        df, excluded, report = clean(results, quali)
        summary.update(report)
        summary["null_share"] = null_share(df, ["GridPosition", "QualiPosition", "Q1", "QualiGapPct", "FinishPosition"])
        write_outputs(df, excluded, report, raw, out)


def write_outputs(df: pd.DataFrame, excluded: pd.DataFrame, report: dict, raw: str, out: str) -> None:

    if not out.startswith("gs://"):
        os.makedirs(out, exist_ok=True)
    df.to_parquet(f"{out}/prerace.parquet", index=False)
    with fsspec.open(f"{out}/prerace_excluded.json", "w") as f:
        json.dump(excluded.to_dict(orient="records"), f, indent=2, default=str)
    with fsspec.open(f"{out}/_meta_prerace.json", "w") as f:
        json.dump(
            {"version": DATA_VERSION, "input": raw, "created_at": pd.Timestamp.now(tz="UTC").isoformat(), **report},
            f,
            indent=2,
            default=int,
        )
    print(f"done: {len(df)} rows from {report['races']} races -> {out}/prerace.parquet")


if __name__ == "__main__":
    main()
