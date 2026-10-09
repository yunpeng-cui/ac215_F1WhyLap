"""Step 1: download race data from FastF1 and save it as raw parquet files.

Output: {DATA_ROOT}/raw/{DATA_VERSION}/{table}/{season}_{round}.parquet
DATA_ROOT is a local folder (/data) or a bucket (gs://my-bucket). pandas handles both.
"""

import json
import os

import fastf1
import fsspec
import pandas as pd

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
DATA_VERSION = os.getenv("DATA_VERSION", "v0.1")
SEASONS = [int(s) for s in os.getenv("SEASONS", "2024").split(",")]
FIRST, LAST = os.getenv("ROUNDS", "1-6").split("-")
ROUNDS = range(int(FIRST), int(LAST) + 1)


def save(df: pd.DataFrame, path: str) -> None:
    if not path.startswith("gs://"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    # FastF1 uses Timedelta and mixed type columns: convert them so parquet is happy
    for col in df.columns:
        if pd.api.types.is_timedelta64_dtype(df[col]):
            df[col] = df[col].dt.total_seconds()
        elif df[col].dtype == object:
            df[col] = df[col].astype("string")
    df.to_parquet(path, index=False)


def main() -> None:
    cache = os.getenv("FASTF1_CACHE", "/tmp/fastf1_cache")
    os.makedirs(cache, exist_ok=True)
    fastf1.Cache.enable_cache(cache)
    out = f"{DATA_ROOT}/raw/{DATA_VERSION}"

    # A data version is written once. If it already exists (for example in the bucket), reuse it.
    # To download again, bump DATA_VERSION in .env (v0.1 -> v0.2).
    fs, meta_path = fsspec.core.url_to_fs(f"{out}/_meta.json")
    if fs.exists(meta_path):
        print(f"raw {DATA_VERSION} already exists at {out}, skipping download")
        return

    races = []

    for season in SEASONS:
        for rnd in ROUNDS:
            race = fastf1.get_session(season, rnd, "R")
            race.load(telemetry=False, messages=False)
            quali = fastf1.get_session(season, rnd, "Q")
            quali.load(laps=False, telemetry=False, weather=False, messages=False)

            tables = {
                "results": race.results,
                "quali": quali.results,
                "laps": race.laps,
                "weather": race.weather_data,
            }
            for name, df in tables.items():
                df = pd.DataFrame(df).reset_index(drop=True)
                df["Season"], df["Round"] = season, rnd
                save(df, f"{out}/{name}/{season}_{rnd:02d}.parquet")
            races.append(f"{season}_{rnd:02d}")
            print(f"saved {season} round {rnd}: {race.event['EventName']}")

    # Small record of what this data version contains (our data versioning)
    meta = {
        "version": DATA_VERSION,
        "races": races,
        "fastf1": fastf1.__version__,
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    with fsspec.open(f"{out}/_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {len(races)} races written to {out}")


if __name__ == "__main__":
    main()
