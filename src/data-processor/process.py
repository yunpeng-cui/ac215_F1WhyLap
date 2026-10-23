"""Step 2: turn raw FastF1 files into one clean modeling table.

Input:  {DATA_ROOT}/raw/{DATA_VERSION}/results/*.parquet and quali/*.parquet
Output: {DATA_ROOT}/processed/{DATA_VERSION}/prerace.parquet (one row per driver per race)
"""

import json
import os

import fsspec
import pandas as pd

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
DATA_VERSION = os.getenv("DATA_VERSION", "v0.1")


def read_folder(path: str) -> pd.DataFrame:
    """Read every parquet file in a folder (local or gs://) into one table."""
    # Works for /data/... and gs://...; sorted() keeps race order stable
    fs, folder = fsspec.core.url_to_fs(path)
    return pd.concat([pd.read_parquet(fs.open(f)) for f in sorted(fs.glob(f"{folder}/*.parquet"))])


def main() -> None:
    raw = f"{DATA_ROOT}/raw/{DATA_VERSION}"
    # results: grid + finish per driver; quali: qualifying position per driver
    results = read_folder(f"{raw}/results")
    quali = read_folder(f"{raw}/quali")

    # Keep only the columns we model with, and give them clear names
    df = results[["Season", "Round", "Abbreviation", "TeamName", "GridPosition", "Position"]]
    df = df.rename(columns={"Abbreviation": "Driver", "TeamName": "Team", "Position": "FinishPosition"})
    q = quali[["Season", "Round", "Abbreviation", "Position"]]
    q = q.rename(columns={"Abbreviation": "Driver", "Position": "QualiPosition"})
    # Left join: keep every race entry, even without a qualifying row
    df = df.merge(q, on=["Season", "Round", "Driver"], how="left")

    # Cleaning: grid 0 means a pit lane start, so put the driver at the back
    df.loc[df["GridPosition"] == 0, "GridPosition"] = 20
    df["QualiPosition"] = df["QualiPosition"].fillna(df["GridPosition"])

    # Example feature: average finish over the driver's previous 3 races.
    # shift(1) means a race never sees its own result (no data leakage).
    # Time order first: rolling() must only look backwards
    df = df.sort_values(["Season", "Round"])
    df["DriverForm3"] = df.groupby("Driver")["FinishPosition"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    # A driver's first race has no history: fall back to his grid slot.
    # Note: history is not reset per season here (the v0.2 pre-race features do reset).
    df["DriverForm3"] = df["DriverForm3"].fillna(df["GridPosition"])

    # Save the table + a small _meta.json (input path, row count, time) for lineage
    out = f"{DATA_ROOT}/processed/{DATA_VERSION}"
    if not out.startswith("gs://"):
        os.makedirs(out, exist_ok=True)
    df.to_parquet(f"{out}/prerace.parquet", index=False)
    with fsspec.open(f"{out}/_meta.json", "w") as f:
        json.dump(
            {
                "version": DATA_VERSION,
                "input": raw,
                "rows": len(df),
                "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
            },
            f,
            indent=2,
        )
    print(f"done: {len(df)} rows written to {out}/prerace.parquet")


if __name__ == "__main__":
    main()
