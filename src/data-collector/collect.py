"""Step 1: download race data from FastF1 and save it as raw parquet files.

Output: {DATA_ROOT}/raw/{DATA_VERSION}/{table}/{season}_{round}.parquet
DATA_ROOT is a local folder (/data) or a bucket (gs://my-bucket). pandas handles both.

SEASONS: one year "2024", a list "2023,2024" or a range "2018-2025"
ROUNDS:  a range "1-6", or "all" for every race of the season that already happened

A long download can be stopped and started again: races already saved are skipped.
"""

import json
import os
import socket
import time

import fastf1
import fsspec
import pandas as pd
import urllib3.util.connection
from fastf1.exceptions import RateLimitExceededError

# Some networks (e.g. Harvard Wi-Fi) advertise IPv6 but cannot reach the APIs over it:
# every request then hangs until the timeout. Use IPv4 only.
urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
DATA_VERSION = os.getenv("DATA_VERSION", "v0.2")
SEASONS = os.getenv("SEASONS", "2018-2025")
ROUNDS = os.getenv("ROUNDS", "all")
# The last table written for a race; if it exists, the race is complete
TABLES = ["results", "quali", "laps", "weather", "track_status", "race_control", "event"]
# FastF1 allows 500 API calls per hour and then raises an error: wait and try again
RATE_LIMIT_WAIT = 5 * 60
# FastF1 requests have no timeout, so a dropped connection (e.g. laptop asleep) would wait forever
socket.setdefaulttimeout(60)
ERROR_RETRIES = 3  # other errors (network, timeout): try a race this many times before marking it failed
ERROR_WAIT = 30


def parse_seasons(text: str) -> list[int]:
    """SEASONS text to years: 2018-2025 -> 2018..2025, 2023,2024 -> [2023, 2024]."""
    if "-" in text:
        first, last = text.split("-")
        return list(range(int(first), int(last) + 1))
    return [int(s) for s in text.split(",")]


def with_retry(fn, what: str):
    """Run fn(). Wait out FastF1's hourly request limit; retry other errors a few times, then raise."""
    # fn takes no arguments (callers pass a lambda), so any call can be wrapped
    errors = 0  # failures other than the rate limit
    while True:
        try:
            return fn()
        except RateLimitExceededError:
            print(f"{time.strftime('%H:%M')} request limit reached at {what}, waiting {RATE_LIMIT_WAIT // 60} min",
                  flush=True)  # fmt: skip
            time.sleep(RATE_LIMIT_WAIT)
        except Exception as e:
            errors += 1
            if errors >= ERROR_RETRIES:
                raise
            print(
                f"{time.strftime('%H:%M')} error at {what} ({e!r:.100}), retry {errors} in {ERROR_WAIT} s", flush=True
            )
            time.sleep(ERROR_WAIT)


def rounds_for(season: int) -> list[int]:
    """Race rounds to download for one season, only races that already happened."""
    schedule = with_retry(lambda: fastf1.get_event_schedule(season, include_testing=False), f"{season} schedule")
    # EventDate is race day: keep races at least 1 day old, so results are published
    done = schedule[schedule["EventDate"] < pd.Timestamp.now() - pd.Timedelta(days=1)]
    rounds = done["RoundNumber"].astype(int).tolist()
    # Optional filter, e.g. ROUNDS=1-6 keeps rounds 1 to 6
    if ROUNDS != "all":
        first, last = ROUNDS.split("-")
        rounds = [r for r in rounds if int(first) <= r <= int(last)]
    return rounds


def save(df: pd.DataFrame, path: str) -> None:
    # GCS has no real folders, so only local paths need makedirs
    if not path.startswith("gs://"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    # FastF1 uses Timedelta and mixed type columns: convert them so parquet is happy
    for col in df.columns:
        if pd.api.types.is_timedelta64_dtype(df[col]):
            df[col] = df[col].dt.total_seconds()
        elif df[col].dtype == object:
            df[col] = df[col].astype("string")
    # Same call writes a local path or gs:// (pandas uses gcsfs for gs://)
    df.to_parquet(path, index=False)


def download_race(season: int, rnd: int, out: str) -> str:
    """Download one race weekend, save 7 tables as parquet, return the event name for the log."""
    # "R" = race session, "Q" = qualifying
    race = fastf1.get_session(season, rnd, "R")
    race.load(telemetry=False)  # laps, weather, track status and race control messages
    quali = fastf1.get_session(season, rnd, "Q")
    # Qualifying: only the results table is needed (qualifying positions)
    quali.load(laps=False, telemetry=False, weather=False, messages=False)

    # One row of race facts. TotalLaps is the scheduled distance, known before the start.
    event = {col: race.event[col] for col in ["EventName", "Country", "Location", "EventFormat", "EventDate"]}
    event["TotalLaps"] = race.total_laps

    tables = {
        "results": race.results,
        "quali": quali.results,
        "laps": race.laps,
        "weather": race.weather_data,
        "track_status": race.track_status,
        "race_control": race.race_control_messages,  # Time here is a real date and time, not session time
        "event": pd.DataFrame([event]),
    }
    # event is saved last, so a race interrupted halfway is downloaded again on the next run
    for name in TABLES:
        df = pd.DataFrame(tables[name]).reset_index(drop=True)
        # Tag every row, so tables from different races can be stacked and joined later
        df["Season"], df["Round"] = season, rnd
        save(df, f"{out}/{name}/{season}_{rnd:02d}.parquet")
    return race.event["EventName"]


def main() -> None:
    # FastF1 cache: a rerun reuses saved API responses (compose keeps it in the /data volume)
    cache = os.getenv("FASTF1_CACHE", "/tmp/fastf1_cache")
    os.makedirs(cache, exist_ok=True)
    fastf1.Cache.enable_cache(cache)
    out = f"{DATA_ROOT}/raw/{DATA_VERSION}"

    # A data version is written once. If it already exists (for example in the bucket), reuse it.
    # To download again, bump DATA_VERSION in .env (v0.1 -> v0.2).
    # fsspec picks the filesystem from the path: local disk, or GCS for gs://
    fs, meta_path = fsspec.core.url_to_fs(f"{out}/_meta.json")
    if fs.exists(meta_path):
        print(f"raw {DATA_VERSION} already exists at {out}, skipping download")
        return

    # Loop over every finished race; each race is resumable and a failure is isolated
    races, failed = [], []
    for season in parse_seasons(SEASONS):
        for rnd in rounds_for(season):
            key = f"{season}_{rnd:02d}"
            if fs.exists(fsspec.core.url_to_fs(f"{out}/{TABLES[-1]}/{key}.parquet")[1]):
                races.append(key)  # saved by an earlier run
                continue
            try:
                # Default args bind this loop's season and round into the lambda
                name = with_retry(lambda s=season, r=rnd: download_race(s, r, out), key)
                races.append(key)
                print(f"{time.strftime('%H:%M')} saved {season} round {rnd}: {name}", flush=True)
            except Exception as e:  # missing data for one race should not stop the whole download
                failed.append({"race": key, "error": repr(e)[:300]})
                print(f"{time.strftime('%H:%M')} FAILED {key}: {e!r}", flush=True)

    # Small record of what this data version contains (our data versioning)
    meta = {
        "version": DATA_VERSION,
        "races": races,
        "failed": failed,
        "tables": TABLES,
        "fastf1": fastf1.__version__,
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    # Written last: its presence marks the version as complete (see the skip check above)
    with fsspec.open(f"{out}/_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {len(races)} races written to {out}, {len(failed)} failed")


if __name__ == "__main__":
    main()
