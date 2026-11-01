"""Step 1c: collect every session of a race weekend, not just the race.

    Output: {DATA_ROOT}/raw/{SESSIONS_VERSION}/lap_state/{season}_{round:02d}_{session}.parquet

Why this exists. The race-only tables carry 3,677 driver-race sequences, and the label - who won -
is constant inside each one, so sliding windows over them add examples without adding label
information. A model that learns how a car's *state evolves* (tyre degradation, fuel effect,
the cost of a pit stop, how a lap responds to a safety car) does not need the label at all, and
practice, qualifying and sprint sessions are full of exactly that.

Two kinds of session come out of this, and they are not interchangeable:

  * **Sprints** are real races with a winner. 24 of them in 2023-2026, about 13% more labelled
    races on top of the 187 we have. They are a third of race distance with far less strategy,
    so they belong in a model as their own kind, not silently mixed in.
  * **Practice and qualifying have no winner.** They are useful only for learning dynamics, as
    pre-training. Their lap times are also wildly unlike a race: on one 2026 weekend the race lap
    time had a standard deviation of 3.0s against 80s in first practice, because practice is full
    of in-laps, out-laps and aborted runs. A `SessionType` column is written on every row so a
    model can condition on it rather than average over it.

Only the tables that mean the same thing in every session are collected. Positions, gaps and
intervals describe a racing order that does not exist in practice, so they are left to the race
collector.
"""

import json
import os

import fsspec
import numpy as np
import pandas as pd
from collect_openf1 import (
    as_number,
    build_weather,
    car_number,
    frame,
    seconds_since,
    stint_columns,
    text,
)
from openf1_client import OpenF1Client, OpenF1Error

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
SESSIONS_VERSION = os.getenv("SESSIONS_VERSION", "sessions-v0.1")
SEASONS = os.getenv("SESSIONS_SEASONS", "2023,2024,2025,2026")
# Race is collected by collect_openf1.py with its full feature pipeline; it is listed here so the
# same lap-state view exists for it, which is what makes the sessions comparable.
WANTED = ["Race", "Sprint", "Qualifying", "Sprint Qualifying", "Practice 1", "Practice 2", "Practice 3"]
# Sessions where a finishing order exists and a winner is defined.
COMPETITIVE = {"Race", "Sprint"}

TABLE = "lap_state"
ENDPOINTS = ["laps", "stints", "pit", "race_control", "weather", "drivers"]


def slug(session_name: str) -> str:
    return session_name.lower().replace(" ", "")


def track_flags(control: pd.DataFrame, laps: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Per-lap safety car / red flag / yellow flags, from the race control feed.

    Deliberately simpler than the race collector's version: it answers "was this state active
    while the leader ran this lap", which is all a dynamics model needs.
    """
    out = pd.DataFrame(index=laps.index)
    for column in ("is_sc", "is_vsc", "is_red", "is_yellow"):
        out[column] = 0
    if control.empty or "date" not in control.columns or laps.empty:
        return out

    src = frame(control.to_dict("records"), ["date", "category", "message", "flag", "scope"])
    events = (
        pd.DataFrame(
            {
                "Time": seconds_since(start, src["date"]),
                "category": src["category"].map(text),
                "message": src["message"].map(text),
                "flag": src["flag"].map(text),
            }
        )
        .dropna(subset=["Time"])
        .sort_values("Time")
    )
    if events.empty:
        return out

    virtual = events["message"].str.contains("VIRTUAL") | events["message"].str.startswith("VSC")
    ending = events["message"].str.contains("IN THIS LAP|ENDING")
    safety = events["category"] == "SAFETYCAR"
    state = {
        "is_sc": safety & ~virtual & ~ending,
        "is_vsc": safety & virtual & ~ending,
        "is_red": events["flag"] == "RED",
        "is_yellow": events["flag"].isin(["YELLOW", "DOUBLE YELLOW"]),
    }

    # Each lap row is tested against its own time window. Binning by lap number would be wrong
    # outside a race: in practice the cars run to their own schedules, so one driver's lap 5 can
    # happen an hour after another's lap 12 and lap number carries no common clock.
    begins = pd.to_numeric(laps["LapStartTime"], errors="coerce").to_numpy(dtype=float)
    ends = pd.to_numeric(laps["Time"], errors="coerce").to_numpy(dtype=float)
    usable = np.isfinite(begins) & np.isfinite(ends) & (ends >= begins)
    for column, mask in state.items():
        times = np.sort(events.loc[mask, "Time"].to_numpy(dtype=float))
        if not len(times):
            continue
        inside = np.zeros(len(laps), dtype=int)
        lo = np.searchsorted(times, begins[usable], side="left")
        hi = np.searchsorted(times, ends[usable], side="right")
        inside[usable] = (hi > lo).astype(int)
        out[column] = inside
    return out


def build_lap_state(session: dict, tables: dict[str, pd.DataFrame], season: int, rnd: int) -> pd.DataFrame:
    """One row per driver per lap, with the columns that mean the same thing in every session."""
    start = pd.to_datetime(session["date_start"], utc=True, format="mixed")
    src = frame(
        tables["laps"].to_dict("records"),
        [
            "driver_number",
            "lap_number",
            "lap_duration",
            "date_start",
            "is_pit_out_lap",
            "duration_sector_1",
            "duration_sector_2",
            "duration_sector_3",
            "i1_speed",
            "i2_speed",
            "st_speed",
        ],
    )
    lap_start = seconds_since(start, src["date_start"])
    duration = as_number(src["lap_duration"])
    out = pd.DataFrame(
        {
            "DriverNumber": car_number(src["driver_number"]),
            "LapNumber": as_number(src["lap_number"]),
            "LapTime": duration,
            "Time": lap_start + duration,
            "LapStartTime": lap_start,
            "Sector1Time": as_number(src["duration_sector_1"]),
            "Sector2Time": as_number(src["duration_sector_2"]),
            "Sector3Time": as_number(src["duration_sector_3"]),
            "SpeedI1": as_number(src["i1_speed"]),
            "SpeedI2": as_number(src["i2_speed"]),
            "SpeedST": as_number(src["st_speed"]),
            "OutLap": src["is_pit_out_lap"].fillna(False).astype(bool).astype(int),
        }
    ).dropna(subset=["DriverNumber", "LapNumber"])
    if out.empty:
        return out
    out["LapNumber"] = out["LapNumber"].astype(int)

    pits = tables["pit"]
    out["PitInTime"], out["PitLaneTime"] = pd.NA, pd.NA
    if not pits.empty:
        stops = pd.DataFrame(
            {
                "DriverNumber": car_number(pits["driver_number"]),
                "LapNumber": as_number(pits["lap_number"]),
                "_pit": seconds_since(start, pits["date"]),
                "_lane": as_number(pits["pit_duration"]) if "pit_duration" in pits.columns else pd.NA,
            }
        ).dropna(subset=["DriverNumber", "LapNumber"])
        stops["LapNumber"] = stops["LapNumber"].astype(int)
        out = out.merge(
            stops.drop_duplicates(["DriverNumber", "LapNumber"]), on=["DriverNumber", "LapNumber"], how="left"
        )
        out["PitInTime"], out["PitLaneTime"] = out.pop("_pit"), out.pop("_lane")
    out["PitThisLap"] = out["PitInTime"].notna().astype(int)

    out = stint_columns(out, tables["stints"])

    drivers = tables["drivers"]
    if not drivers.empty:
        codes = pd.DataFrame(
            {
                "DriverNumber": car_number(drivers["driver_number"]),
                "Driver": drivers["name_acronym"].astype("string"),
                "TeamName": drivers.get("team_name", pd.Series(dtype="string")).astype("string"),
            }
        ).drop_duplicates("DriverNumber")
        out = out.merge(codes, on="DriverNumber", how="left")

    out = out.sort_values(["DriverNumber", "LapNumber"]).reset_index(drop=True)
    out = pd.concat([out, track_flags(tables["race_control"], out, start)], axis=1)

    weather = build_weather(tables["weather"], start, season, rnd).drop(columns=["Season", "Round"])
    if not weather.empty:
        # Practice is full of laps with no recorded time: aborted runs, and the lap still in
        # progress when the flag falls. merge_asof refuses a null key, so those rows are set
        # aside and come back with no weather rather than borrowing a neighbour's reading.
        out["_row"] = range(len(out))
        timed = out[out["Time"].notna()].sort_values("Time")
        untimed = out[out["Time"].isna()]
        joined = pd.merge_asof(timed, weather.sort_values("Time"), on="Time", direction="backward", tolerance=300)
        out = pd.concat([joined, untimed], ignore_index=True).sort_values("_row")
        out = out.drop(columns="_row").reset_index(drop=True)

    out["Season"], out["Round"] = season, rnd
    out["SessionName"] = session["session_name"]
    out["SessionType"] = "competitive" if session["session_name"] in COMPETITIVE else "practice"
    out["SessionKey"] = int(session["session_key"])
    out["Circuit"] = session.get("circuit_short_name")
    return out.sort_values(["DriverNumber", "LapNumber"]).reset_index(drop=True)


def save(df: pd.DataFrame, path: str) -> None:
    if not path.startswith("gs://"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    out = df.copy()
    for column in out.columns:
        if out[column].dtype == object:
            out[column] = out[column].astype("string")
    out.to_parquet(path, index=False)


def main() -> None:
    out_root = f"{DATA_ROOT}/raw/{SESSIONS_VERSION}"
    fs, _ = fsspec.core.url_to_fs(out_root)
    seasons = [int(s) for s in SEASONS.split(",")]
    saved, failed, skipped = [], [], 0

    with OpenF1Client(verbose=True) as client:
        print(f"session collector: authenticated={client.authenticated} -> {out_root}", flush=True)
        now = pd.Timestamp.now(tz="UTC")
        for season in seasons:
            rows = client.sessions(year=season)
            done = [
                r
                for r in rows
                if r.get("session_name") in WANTED and pd.to_datetime(r["date_end"], utc=True, format="mixed") < now
            ]
            done.sort(key=lambda r: r["date_start"])
            # Round number = position of that weekend in the season, so every session of a
            # weekend shares it and can be joined back to the race tables.
            weekends = sorted({str(r["date_start"])[:10] for r in done})
            meetings = {}
            for r in done:
                meetings.setdefault(r.get("meeting_key"), []).append(r)
            order = {
                k: i + 1
                for i, k in enumerate(sorted(meetings, key=lambda k: min(s["date_start"] for s in meetings[k])))
            }
            print(f"{season}: {len(done)} sessions across {len(meetings)} weekends", flush=True)
            del weekends

            for session in done:
                rnd = order[session.get("meeting_key")]
                key = f"{season}_{rnd:02d}_{slug(session['session_name'])}"
                path = f"{out_root}/{TABLE}/{key}.parquet"
                if fs.exists(fsspec.core.url_to_fs(path)[1]):
                    saved.append(key)
                    skipped += 1
                    continue
                try:
                    tables = {
                        name: pd.DataFrame(
                            client.get(name, allow_missing=True, session_key=int(session["session_key"]))
                        )
                        for name in ENDPOINTS
                    }
                    if tables["laps"].empty:
                        raise OpenF1Error("no lap data")
                    state = build_lap_state(session, tables, season, rnd)
                    if state.empty:
                        raise OpenF1Error("lap state came out empty")
                    save(state, path)
                    saved.append(key)
                    print(f"  {key:<28} {len(state):>5} laps, {state.DriverNumber.nunique():>2} drivers", flush=True)
                except Exception as exc:
                    failed.append({"session": key, "error": repr(exc)[:300]})
                    print(f"  {key:<28} FAILED: {exc!r}", flush=True)

    meta = {
        "version": SESSIONS_VERSION,
        "source": "openf1",
        "sessions": saved,
        "failed": failed,
        "wanted": WANTED,
        "competitive": sorted(COMPETITIVE),
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    with fsspec.open(f"{out_root}/_meta.json", "w") as handle:
        json.dump(meta, handle, indent=2)
    print(f"done: {len(saved)} sessions ({skipped} already present), {len(failed)} failed -> {out_root}")


if __name__ == "__main__":
    main()
