"""Step 1b: build the same raw tables as collect.py, from OpenF1 plus Ergast/Jolpica.

Output: {DATA_ROOT}/raw/{DATA_VERSION}/{table}/{season}_{round:02d}.parquet   (same layout as collect.py)

Why two sources:
  * Ergast/Jolpica has the official classification: driverId, constructorId, the real starting grid
    (penalties already applied) and the finishing status. OpenF1 has none of those ids and no grid.
  * OpenF1 has the lap level detail Ergast does not: stints and tyre compounds, pit stop timing,
    track status, weather and per lap positions.
They are joined on the car number, which both sources carry.

Known differences from the FastF1 path, recorded in docs/design/DECISIONS.md:
  * Position comes from a change log and is held forward onto lap boundaries, not read per lap.
  * Time is derived from wall clock timestamps relative to the session start, not session clock.
  * event.TotalLaps is left empty: neither source publishes the scheduled distance, so the
    processor falls back to the winner's lap count and records that in race_quality.

A long run can be stopped and started again: races already saved are skipped.
"""

import datetime
import json
import os

import fsspec
import numpy as np
import pandas as pd
from openf1_client import OpenF1Client, OpenF1Error

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
DATA_VERSION = os.getenv("DATA_VERSION", "v0.3")
SEASONS = os.getenv("OPENF1_SEASONS", "2026")
ROUNDS = os.getenv("OPENF1_ROUNDS", "all")

# The seven raw tables collect.py writes, in the layout process_inrace.py reads. `event` is
# written last and is the marker that a race finished, so a restart resumes cleanly.
TABLES = ["results", "quali", "laps", "weather", "track_status", "race_control", "event"]
# Written alongside them, read by nobody in the pipeline: it records how good each collection was.
QUALITY_TABLE = "collection_quality"

# FastF1 track status codes, so process_inrace.py reads these exactly like the FastF1 tables:
# 1 green, 2 yellow, 4 safety car, 5 red flag, 6 VSC deployed, 7 VSC ending.
GREEN, YELLOW, SAFETY_CAR, RED, VSC, VSC_ENDING = "1", "2", "4", "5", "6", "7"
# Flags that describe one car or the session, not the state of the track.
IGNORED_FLAGS = {"BLUE", "CHEQUERED", "BLACK AND WHITE", "BLACK", "BLACK AND ORANGE"}


# ---------- small helpers ----------


def seconds_since(start: pd.Timestamp, when: pd.Series) -> pd.Series:
    """Wall clock timestamps as seconds from the session start, matching FastF1's session clock."""
    return (pd.to_datetime(when, utc=True, format="mixed") - start).dt.total_seconds()


def as_number(value: pd.Series) -> pd.Series:
    return pd.to_numeric(value, errors="coerce")


def as_seconds(value: pd.Series) -> pd.Series:
    """Lap times as float seconds, whatever Ergast sent for them.

    A driver eliminated in Q1 has no Q2 or Q3 time, and when no driver set one the whole column
    arrives as all-NaT, which pandas types as datetime rather than timedelta. Converting that with
    to_timedelta raises, so each shape is handled explicitly instead.
    """
    missing = pd.Series(float("nan"), index=value.index, dtype="float64")
    if value.isna().all():
        return missing
    if pd.api.types.is_timedelta64_dtype(value):
        return value.dt.total_seconds()
    if pd.api.types.is_numeric_dtype(value):
        return value.astype("float64")
    try:
        return pd.to_timedelta(value, errors="coerce").dt.total_seconds()
    except (TypeError, ValueError):
        return missing


def car_number(value: pd.Series) -> pd.Series:
    """Car numbers are the join key between the two sources; both sides must be the same string."""
    return as_number(value).astype("Int64").astype("string").str.strip()


def text(value) -> str:
    """Upper case text for comparing API fields.

    `str(value or "")` is wrong here: pandas uses NaN for a missing field and NaN is truthy,
    so a missing scope would become the literal "NAN" and silently fail every comparison.
    """
    return "" if value is None or pd.isna(value) else str(value).strip().upper()


def frame(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    """A DataFrame that always has `columns`, even when the API returned nothing."""
    df = pd.DataFrame(rows)
    for column in columns:
        if column not in df.columns:
            df[column] = pd.NA
    return df


# ---------- table builders (pure: DataFrames in, DataFrame out, no network) ----------


def numbers_by_code(drivers: pd.DataFrame) -> dict[str, str]:
    """Three letter code -> the car number actually used in this session, taken from OpenF1.

    Ergast reports a driver's *current* number, not the one they raced under: pulling 2025
    results today labels Norris 1 and Verstappen 3 because that is the 2026 grid. The code is
    stable within a race, so it is the safe join key and OpenF1 supplies the real number.
    """
    if drivers.empty:
        return {}
    pairs = (
        pd.DataFrame(
            {
                "code": drivers["name_acronym"].map(text),
                "number": car_number(drivers["driver_number"]),
            }
        )
        .dropna()
        .drop_duplicates("code")
    )
    return {code: number for code, number in zip(pairs["code"], pairs["number"], strict=True) if code}


def build_results(ergast_results: pd.DataFrame, drivers: pd.DataFrame, season: int, rnd: int) -> pd.DataFrame:
    """Official classification. GridPosition is the real starting grid, penalties already applied."""
    src = frame(
        ergast_results.to_dict("records"),
        [
            "driverId",
            "driverNumber",
            "driverCode",
            "constructorId",
            "constructorName",
            "position",
            "grid",
            "status",
            "laps",
        ],
    )
    by_code = numbers_by_code(drivers)
    # Fall back to Ergast's own number only when the code is unknown to OpenF1.
    numbers = src["driverCode"].map(text).map(by_code)
    out = pd.DataFrame(
        {
            "DriverNumber": numbers.fillna(car_number(src["driverNumber"])).astype("string"),
            "Abbreviation": src["driverCode"].astype("string"),
            "DriverId": src["driverId"].astype("string"),
            "TeamId": src["constructorId"].astype("string"),
            "TeamName": src["constructorName"].astype("string"),
            "Position": as_number(src["position"]),
            "GridPosition": as_number(src["grid"]),
            "Status": src["status"].astype("string"),
            "Laps": as_number(src["laps"]),
        }
    )
    out["Season"], out["Round"] = season, rnd
    return out.dropna(subset=["DriverNumber"]).reset_index(drop=True)


def build_quali(ergast_quali: pd.DataFrame, drivers: pd.DataFrame, season: int, rnd: int) -> pd.DataFrame:
    """Qualifying times in seconds. process_inrace uses Q1 only, because every driver runs it."""
    src = frame(ergast_quali.to_dict("records"), ["driverNumber", "driverCode", "position", "Q1", "Q2", "Q3"])
    numbers = src["driverCode"].map(text).map(numbers_by_code(drivers))
    out = pd.DataFrame(
        {
            "DriverNumber": numbers.fillna(car_number(src["driverNumber"])).astype("string"),
            "Abbreviation": src["driverCode"].astype("string"),
            "Position": as_number(src["position"]),
        }
    )
    for session in ("Q1", "Q2", "Q3"):
        out[session] = as_seconds(src[session])
    out["Season"], out["Round"] = season, rnd
    return out.dropna(subset=["DriverNumber"]).reset_index(drop=True)


def stint_columns(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Attach Stint, Compound and TyreLife by locating each lap inside its stint.

    OpenF1 stints overlap by one lap: a stop on lap 34 is published as stint 4 = laps 4..34 and
    stint 5 = laps 34..46. FastF1 puts that in-lap on the old set, because the car ran the lap on
    the old tyres and only left the pits on lap 35. So every stint after the first one really
    begins at lap_start + 1, and following the raw ranges would move each pit lap onto the new
    compound with a tyre age of 1.
    """
    laps = laps.copy()
    laps["Stint"], laps["Compound"], laps["TyreLife"] = pd.NA, pd.NA, pd.NA
    if stints.empty or laps.empty:
        return laps

    plan = (
        pd.DataFrame(
            {
                "DriverNumber": car_number(stints["driver_number"]),
                "Stint": as_number(stints.get("stint_number")),
                "lap_start": as_number(stints.get("lap_start")),
                "lap_end": as_number(stints.get("lap_end")),
                "Compound": stints.get("compound"),
                "age": as_number(stints.get("tyre_age_at_start")).fillna(0),
            }
        )
        .dropna(subset=["DriverNumber", "lap_start", "lap_end"])
        .sort_values(["DriverNumber", "lap_start"])
    )

    # Ranges are sometimes overlapping (a stop on lap 34 ends one stint and starts the next at 34)
    # and sometimes already adjacent (1..1 then 2..12). Starting no earlier than the lap after the
    # previous stint ended handles both: it pushes a shared in-lap back onto the old set, and
    # leaves ranges that were already adjacent exactly where they are.
    previous_end = plan.groupby("DriverNumber")["lap_end"].shift()
    earliest = (previous_end + 1).fillna(plan["lap_start"])
    # numpy keeps this float throughout; pandas' where/clip silently downcasts and the resulting
    # object column makes the lap range test below fail for some drivers.
    plan["first_lap"] = np.maximum(plan["lap_start"].to_numpy(dtype=float), earliest.to_numpy(dtype=float))

    for row in plan.itertuples(index=False):
        inside = (laps["DriverNumber"] == row.DriverNumber) & laps["LapNumber"].between(row.first_lap, row.lap_end)
        if not inside.any():
            continue
        laps.loc[inside, "Stint"] = row.Stint
        laps.loc[inside, "Compound"] = row.Compound
        # TyreLife counts laps run on this set: its age when fitted plus the laps since.
        laps.loc[inside, "TyreLife"] = row.age + (laps.loc[inside, "LapNumber"] - row.first_lap) + 1
    return laps


def position_at(laps: pd.DataFrame, positions: pd.DataFrame, start: pd.Timestamp) -> pd.Series:
    """Each driver's running order at the end of each lap.

    OpenF1 publishes position *changes* with a timestamp, not one row per lap, so the last change
    at or before the end of the lap is carried forward. Only past records are ever used.
    """
    if positions.empty or laps.empty:
        return pd.Series(pd.NA, index=laps.index, dtype="Float64")
    changes = (
        pd.DataFrame(
            {
                "DriverNumber": car_number(positions["driver_number"]).astype("string"),
                "Time": seconds_since(start, positions["date"]),
                "Position": as_number(positions["position"]),
            }
        )
        .dropna(subset=["DriverNumber", "Time"])
        .sort_values("Time")
    )

    target = laps[["DriverNumber", "Time"]].copy()
    # merge_asof refuses to join on columns of different dtype, and the two sources disagree.
    target["DriverNumber"] = target["DriverNumber"].astype("string")
    target["_order"] = range(len(target))
    target = target.dropna(subset=["Time"]).sort_values("Time")
    if target.empty or changes.empty:
        return pd.Series(pd.NA, index=laps.index, dtype="Float64")

    merged = pd.merge_asof(target, changes, on="Time", by="DriverNumber", direction="backward")
    # Laps dropped above (no timestamp) stay missing rather than silently taking a neighbour's place.
    found = pd.Series(merged["Position"].to_numpy(), index=merged["_order"].to_numpy())
    return found.reindex(range(len(laps))).set_axis(laps.index)


def build_laps(
    openf1_laps: pd.DataFrame,
    stints: pd.DataFrame,
    pits: pd.DataFrame,
    positions: pd.DataFrame,
    drivers: pd.DataFrame,
    start: pd.Timestamp,
    season: int,
    rnd: int,
) -> pd.DataFrame:
    """One row per driver per completed lap, in the column layout FastF1's Laps table uses."""
    src = frame(
        openf1_laps.to_dict("records"),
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
            # FastF1's Time is the session clock when the car crossed the line at the end of the lap.
            "Time": lap_start + duration,
            "LapStartTime": lap_start,
            "Sector1Time": as_number(src["duration_sector_1"]),
            "Sector2Time": as_number(src["duration_sector_2"]),
            "Sector3Time": as_number(src["duration_sector_3"]),
            "SpeedI1": as_number(src["i1_speed"]),
            "SpeedI2": as_number(src["i2_speed"]),
            "SpeedST": as_number(src["st_speed"]),
            "PitOutTime": lap_start.where(src["is_pit_out_lap"].fillna(False).astype(bool)),
        }
    )
    out = out.dropna(subset=["DriverNumber", "LapNumber"])
    out["LapNumber"] = out["LapNumber"].astype(int)

    # A pit entry is recorded against the lap the car came in on, like FastF1's PitInTime.
    #
    # PitLaneTime comes from OpenF1's published `pit_duration`, not from subtracting the two
    # timestamps, because here they do not form a pair: `PitOutTime` below is the moment the
    # out-lap started (the car crosses the line while still in the pit lane) while the pit row's
    # `date` is when it rejoined, which lands later again. Subtracting them gives a negative
    # number. On 2025 round 1 the published figure and the FastF1-derived lane time agree to a
    # median of 0.07s at a correlation of 0.9994, so it is the one to trust.
    out["PitInTime"], out["PitLaneTime"] = pd.NA, pd.NA
    if not pits.empty:
        stops = pd.DataFrame(
            {
                "DriverNumber": car_number(pits["driver_number"]),
                "LapNumber": as_number(pits["lap_number"]),
                "_pit": seconds_since(start, pits["date"]),
                "_lane": as_number(pits["pit_duration"]) if "pit_duration" in pits.columns else np.nan,
            }
        ).dropna(subset=["DriverNumber", "LapNumber"])
        stops["LapNumber"] = stops["LapNumber"].astype(int)
        out = out.merge(
            stops.drop_duplicates(["DriverNumber", "LapNumber"]), on=["DriverNumber", "LapNumber"], how="left"
        )
        out["PitInTime"], out["PitLaneTime"] = out.pop("_pit"), out.pop("_lane")

    out = stint_columns(out, stints)
    out["Position"] = position_at(out, positions, start)

    if not drivers.empty:
        codes = pd.DataFrame(
            {
                "DriverNumber": car_number(drivers["driver_number"]),
                "Driver": drivers["name_acronym"].astype("string"),
            }
        ).drop_duplicates("DriverNumber")
        out = out.merge(codes, on="DriverNumber", how="left")
    else:
        out["Driver"] = pd.NA

    # FastF1 marks laps it invented for a retirement and laps it could not time accurately.
    # OpenF1 publishes neither, so these stay empty and the processor treats the lap as usable.
    out["FastF1Generated"], out["IsAccurate"], out["TrackStatus"] = False, pd.NA, pd.NA
    out["Season"], out["Round"] = season, rnd
    return out.sort_values(["DriverNumber", "LapNumber"]).reset_index(drop=True)


def build_track_status(race_control: pd.DataFrame, start: pd.Timestamp, season: int, rnd: int) -> pd.DataFrame:
    """Turn race control messages into the FastF1 track status code series.

    Only messages describing the whole track become a status. Blue flags (one car being lapped),
    the chequered flag and per driver penalties are deliberately dropped.
    """
    src = frame(race_control.to_dict("records"), ["date", "category", "message", "flag", "scope"])
    rows = []
    for row in src.itertuples(index=False):
        category, message, flag, scope = text(row.category), text(row.message), text(row.flag), text(row.scope)
        code = None
        if category == "SAFETYCAR":
            virtual = "VIRTUAL" in message or message.startswith("VSC")
            if "IN THIS LAP" in message or "ENDING" in message:
                # The car comes in at the end of this lap. FastF1 marks the track clear again;
                # a full safety car returns to green, a virtual one has its own ending code.
                code = VSC_ENDING if virtual else GREEN
            elif "DEPLOYED" in message:
                code = VSC if virtual else SAFETY_CAR
            # "SAFETY CAR THROUGH THE PIT LANE" does not change the state of the track.
        elif flag in IGNORED_FLAGS:
            code = None
        elif flag == "RED":
            code = RED
        elif flag in {"YELLOW", "DOUBLE YELLOW"}:
            # FastF1's status 2 is a track wide yellow; a yellow for one sector is not one.
            code = None if scope == "SECTOR" else YELLOW
        elif flag in {"GREEN", "CLEAR"}:
            code = None if scope == "SECTOR" else GREEN
        if code:
            rows.append({"Time": row.date, "Status": code, "Message": text(row.message)})

    out = pd.DataFrame(rows, columns=["Time", "Status", "Message"])
    if not out.empty:
        out["Time"] = seconds_since(start, out["Time"])
        out = out.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)
    out["Season"], out["Round"] = season, rnd
    return out


def build_weather(weather: pd.DataFrame, start: pd.Timestamp, season: int, rnd: int) -> pd.DataFrame:
    src = frame(
        weather.to_dict("records"),
        [
            "date",
            "air_temperature",
            "humidity",
            "pressure",
            "rainfall",
            "track_temperature",
            "wind_direction",
            "wind_speed",
        ],
    )
    out = pd.DataFrame(
        {
            "Time": seconds_since(start, src["date"]),
            "AirTemp": as_number(src["air_temperature"]),
            "Humidity": as_number(src["humidity"]),
            "Pressure": as_number(src["pressure"]),
            "Rainfall": as_number(src["rainfall"]),
            "TrackTemp": as_number(src["track_temperature"]),
            "WindDirection": as_number(src["wind_direction"]),
            "WindSpeed": as_number(src["wind_speed"]),
        }
    )
    out["Season"], out["Round"] = season, rnd
    return out.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)


def build_race_control(race_control: pd.DataFrame, start: pd.Timestamp, season: int, rnd: int) -> pd.DataFrame:
    """Kept for parity with collect.py; the processor does not read it yet."""
    src = frame(
        race_control.to_dict("records"),
        ["date", "category", "message", "flag", "scope", "sector", "driver_number", "lap_number"],
    )
    out = pd.DataFrame(
        {
            "Time": seconds_since(start, src["date"]),
            "Category": src["category"].astype("string"),
            "Message": src["message"].astype("string"),
            "Flag": src["flag"].astype("string"),
            "Scope": src["scope"].astype("string"),
            "Sector": as_number(src["sector"]),
            "RacingNumber": car_number(src["driver_number"]),
            "Lap": as_number(src["lap_number"]),
        }
    )
    out["Season"], out["Round"] = season, rnd
    return out.sort_values("Time").reset_index(drop=True)


def build_quality(tables: dict[str, pd.DataFrame], stints: pd.DataFrame, season: int, rnd: int) -> pd.DataFrame:
    """One row per race recording how trustworthy this collection is.

    `wet_tyres` matters: OpenF1's stint table contradicts its own pit data on wet races, so the
    compound of a race flagged here agrees with FastF1 only about 2/3 of the time, against ~98%
    on a dry race. Everything else (position, lap time, pit laps, classification) is unaffected.
    """
    laps = tables["laps"]
    compounds = set(stints["compound"].dropna().astype(str).str.upper()) if len(stints) else set()
    row = {
        "Season": season,
        "Round": rnd,
        "lap_rows": len(laps),
        "drivers": int(laps["DriverNumber"].nunique()) if len(laps) else 0,
        "max_lap": int(laps["LapNumber"].max()) if len(laps) else 0,
        "compound_coverage": round(float(laps["Compound"].notna().mean()), 4) if len(laps) else 0.0,
        "position_coverage": round(float(laps["Position"].notna().mean()), 4) if len(laps) else 0.0,
        "tyre_life_coverage": round(float(laps["TyreLife"].notna().mean()), 4) if len(laps) else 0.0,
        "wet_tyres": bool(compounds & {"INTERMEDIATE", "WET"}),
        "stint_rows": len(stints),
        "classified": len(tables["results"]),
        "quali_available": bool(len(tables["quali"])),
        "weather_rows": len(tables["weather"]),
        "track_status_events": len(tables["track_status"]),
        "empty_tables": ",".join(sorted(name for name, table in tables.items() if table.empty)),
    }
    return pd.DataFrame([row])


def build_event(session: dict, race_name: str, season: int, rnd: int) -> pd.DataFrame:
    """One row of race facts. TotalLaps stays empty: see the module docstring."""
    out = pd.DataFrame(
        [
            {
                "EventName": race_name or session.get("meeting_name") or session.get("circuit_short_name") or "",
                "Country": session.get("country_name"),
                "Location": session.get("circuit_short_name"),
                "EventFormat": "conventional",
                "EventDate": pd.to_datetime(session.get("date_start"), utc=True, format="mixed"),
                "TotalLaps": pd.NA,
                "SessionStart": pd.to_datetime(session.get("date_start"), utc=True, format="mixed"),
            }
        ]
    )
    out["Season"], out["Round"] = season, rnd
    return out


# ---------- fetching one race ----------


def ergast_rounds(season: int) -> dict[str, int]:
    """Race date (YYYY-MM-DD) -> official championship round number.

    The position of a race in OpenF1's session list is NOT its round number. OpenF1 carries
    sessions for events that were dropped from the championship (2026 still lists Sakhir and
    Jeddah, which Ergast's calendar does not have at all), so counting sessions puts every later
    race two rounds out and silently pairs its laps with another race's classification.
    The race date is unambiguous in both sources, so it is the key.
    """
    from fastf1.ergast import Ergast

    schedule = Ergast(result_type="pandas", auto_cast=True).get_race_schedule(season)
    rows = schedule.content[0] if hasattr(schedule, "content") and schedule.content else schedule
    dates = {}
    for row in rows.itertuples(index=False):
        date = pd.to_datetime(getattr(row, "raceDate", None), errors="coerce")
        if pd.notna(date):
            dates[date.strftime("%Y-%m-%d")] = int(row.round)
    return dates


def round_for_start(by_date: dict[str, int], started: str) -> int | None:
    """Official round for a race OpenF1 says started on `started` (YYYY-MM-DD), or None.

    Deliberately not a plain `by_date.get(started)`. A race scheduled late in the local evening
    starts on the *next* UTC day, and the two sources disagree about which day to call it: Ergast
    keeps the local calendar date, OpenF1's `date_start` is UTC. 2024 Las Vegas is the case -
    Ergast says 2024-11-23 (with a time of 06:00:00Z that contradicts its own date), OpenF1 says
    2024-11-24 - and an exact lookup silently dropped round 22 from the 2024 replay backfill. No
    error, just 23 races where there should be 24, which is precisely the failure that keying on
    the date rather than list position was meant to prevent.

    Only the preceding day is tried, and nothing else: a race never starts before its official
    date, and no two championship rounds are a day apart, so the fallback cannot be ambiguous.
    """
    if started in by_date:
        return by_date[started]
    try:
        year, month, day = (int(part) for part in started.split("-"))
        previous = (datetime.date(year, month, day) - datetime.timedelta(days=1)).isoformat()
    except (ValueError, TypeError):
        return None
    return by_date.get(previous)


def ergast_round(season: int, rnd: int) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Official race results, qualifying results and the race name from Ergast/Jolpica."""
    from fastf1.ergast import Ergast

    api = Ergast(result_type="pandas", auto_cast=True)
    race = api.get_race_results(season, rnd)
    quali = api.get_qualifying_results(season, rnd)
    results = race.content[0] if race.content else pd.DataFrame()
    qualifying = quali.content[0] if quali.content else pd.DataFrame()
    name, date = "", ""
    if len(race.description):
        described = race.description.iloc[0]
        name = str(described.get("raceName", ""))
        stamp = pd.to_datetime(described.get("raceDate"), errors="coerce")
        date = stamp.strftime("%Y-%m-%d") if pd.notna(stamp) else ""
    return results, qualifying, name, date


MIN_LAP_COVERAGE = 0.5  # lap rows as a share of drivers x race distance


def check_lap_coverage(laps: pd.DataFrame, season: int, rnd: int) -> None:
    """Refuse a race whose lap table is too sparse to be real.

    OpenF1 sometimes serves a degraded subset for a session: Melbourne 2026 returned 1,002 lap
    rows one day and 45 the next, consistently, for the same 22 drivers over the same 58 laps.
    Without this the collector writes the fragment, reports success, and the shortfall only
    surfaces much later as a race that mysteriously shrank. Retirements mean the real figure is
    always under the theoretical maximum, so the bar is deliberately low.
    """
    if laps.empty:
        raise OpenF1Error(f"{season} round {rnd}: the laps table is empty")
    drivers = laps["driver_number"].nunique()
    distance = pd.to_numeric(laps["lap_number"], errors="coerce").max()
    expected = drivers * distance
    if not expected or len(laps) >= MIN_LAP_COVERAGE * expected:
        return
    raise OpenF1Error(
        f"{season} round {rnd}: only {len(laps)} lap rows for {drivers} drivers over "
        f"{int(distance)} laps ({len(laps) / expected:.1%} of expected). The upstream data is "
        f"incomplete; refusing to save a fragment."
    )


def collect_race(client: OpenF1Client, season: int, rnd: int, session: dict) -> dict[str, pd.DataFrame]:
    """Every raw table for one race, keyed by table name."""
    key = int(session["session_key"])
    start = pd.to_datetime(session["date_start"], utc=True, format="mixed")

    # Laps are the one table a race cannot be built without; the rest degrade to empty, exactly
    # as process_inrace.py already expects for data versions that lack them.
    laps = pd.DataFrame(client.get("laps", session_key=key))
    check_lap_coverage(laps, season, rnd)
    stints = pd.DataFrame(client.get("stints", allow_missing=True, session_key=key))
    pits = pd.DataFrame(client.get("pit", allow_missing=True, session_key=key))
    positions = pd.DataFrame(client.get("position", allow_missing=True, session_key=key))
    drivers = pd.DataFrame(client.get("drivers", allow_missing=True, session_key=key))
    weather = pd.DataFrame(client.get("weather", allow_missing=True, session_key=key))
    control = pd.DataFrame(client.get("race_control", allow_missing=True, session_key=key))

    results, qualifying, race_name, ergast_date = ergast_round(season, rnd)
    if results.empty:
        raise OpenF1Error(f"Ergast has no classification for {season} round {rnd}")
    # Last line of defence: the two sources must be describing the same race. Without this a
    # wrong round number pairs one race's laps with another's classification and nothing complains.
    session_date = str(session.get("date_start", ""))[:10]
    if ergast_date and session_date and ergast_date != session_date:
        raise OpenF1Error(
            f"round {rnd} mismatch: OpenF1 session is {session_date} "
            f"({session.get('circuit_short_name')}) but Ergast round {rnd} is {ergast_date} ({race_name})"
        )

    tables = {
        "results": build_results(results, drivers, season, rnd),
        "quali": build_quali(qualifying, drivers, season, rnd),
        "laps": build_laps(laps, stints, pits, positions, drivers, start, season, rnd),
        "weather": build_weather(weather, start, season, rnd),
        "track_status": build_track_status(control, start, season, rnd),
        "race_control": build_race_control(control, start, season, rnd),
        "event": build_event(session, race_name, season, rnd),
    }
    tables["collection_quality"] = build_quality(tables, stints, season, rnd)
    return tables


# ---------- writing ----------


def save(df: pd.DataFrame, path: str) -> None:
    if not path.startswith("gs://"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    out = df.copy()
    for column in out.columns:
        if out[column].dtype == object:
            out[column] = out[column].astype("string")
    out.to_parquet(path, index=False)


def parse_seasons(text: str) -> list[int]:
    if "-" in text:
        first, last = text.split("-")
        return list(range(int(first), int(last) + 1))
    return [int(value) for value in text.split(",")]


def wanted_rounds(text: str) -> set[int] | None:
    """None means every finished round of the season."""
    if text.strip().lower() == "all":
        return None
    if "-" in text:
        first, last = text.split("-")
        return set(range(int(first), int(last) + 1))
    return {int(value) for value in text.split(",")}


def finished_races(client: OpenF1Client, season: int) -> list[dict]:
    """Race sessions of one season that have already ended, oldest first."""
    now = pd.Timestamp.now(tz="UTC")
    rows = client.sessions(year=season, session_name="Race")
    done = [r for r in rows if pd.to_datetime(r["date_end"], utc=True, format="mixed") < now]
    return sorted(done, key=lambda r: r["date_start"])


def main() -> None:
    out_root = f"{DATA_ROOT}/raw/{DATA_VERSION}"
    rounds_filter = wanted_rounds(ROUNDS)
    fs, _ = fsspec.core.url_to_fs(out_root)
    saved, failed = [], []

    with OpenF1Client(verbose=True) as client:
        print(f"openf1 collector: authenticated={client.authenticated} -> {out_root}", flush=True)
        for season in parse_seasons(SEASONS):
            races = finished_races(client, season)
            by_date = ergast_rounds(season)
            print(
                f"{season}: {len(races)} finished race sessions in OpenF1, "
                f"{len(by_date)} championship rounds in Ergast",
                flush=True,
            )
            for session in races:
                date = str(session.get("date_start", ""))[:10]
                rnd = round_for_start(by_date, date)
                if rnd is None:
                    # An event OpenF1 carries that is not a championship round (2026: Sakhir,
                    # Jeddah). Skipping it keeps the round numbers aligned with the official ones.
                    print(
                        f"  {date} {session.get('circuit_short_name')} is not a championship round in Ergast, skipping",
                        flush=True,
                    )
                    continue
                if rounds_filter is not None and rnd not in rounds_filter:
                    continue
                key = f"{season}_{rnd:02d}"
                marker = fsspec.core.url_to_fs(f"{out_root}/{TABLES[-1]}/{key}.parquet")[1]
                if fs.exists(marker):
                    saved.append(key)
                    print(f"  {key} already saved, skipping", flush=True)
                    continue
                try:
                    tables = collect_race(client, season, rnd, session)
                    # event is written last, so an interrupted race is collected again next run.
                    for name in [t for t in TABLES if t != "event"] + [QUALITY_TABLE, "event"]:
                        save(tables[name], f"{out_root}/{name}/{key}.parquet")
                    saved.append(key)
                    quality = tables[QUALITY_TABLE].iloc[0]
                    wet = "  WET: compound less reliable" if quality["wet_tyres"] else ""
                    print(
                        f"  {key} saved: {len(tables['laps'])} lap rows, "
                        f"{len(tables['results'])} classified, "
                        f"{len(tables['track_status'])} track status events, "
                        f"compound {quality['compound_coverage']:.3f} "
                        f"({session.get('circuit_short_name')}){wet}",
                        flush=True,
                    )
                except Exception as exc:  # one broken race must not stop the run
                    failed.append({"race": key, "error": repr(exc)[:300]})
                    print(f"  {key} FAILED: {exc!r}", flush=True)

    meta = {
        "version": DATA_VERSION,
        "source": "openf1 + ergast/jolpica",
        "races": saved,
        "failed": failed,
        "tables": TABLES,
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    with fsspec.open(f"{out_root}/_meta.json", "w") as handle:
        json.dump(meta, handle, indent=2)
    print(f"done: {len(saved)} races written to {out_root}, {len(failed)} failed")


if __name__ == "__main__":
    main()
