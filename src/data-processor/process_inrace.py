"""Step 2b: build the in-race modeling table, one row per driver per completed lap.

Input:  {DATA_ROOT}/raw/{DATA_VERSION}/{laps,results,quali,weather}/*.parquet
        plus track_status/ and event/ when the data version has them (optional, v0.1 does not)
Output: {DATA_ROOT}/processed/{DATA_VERSION}/inrace.parquet        the model table
        {DATA_ROOT}/processed/{DATA_VERSION}/race_quality.parquet  one row per race: what was fixed, why excluded
        {DATA_ROOT}/processed/{DATA_VERSION}/_meta_inrace.json

Snapshot "lap N" = the race once every running car has completed lap N.
Every feature only uses information known at that moment; labels come from the official result.
Each race is cleaned and checked on its own: a broken race is excluded and logged, it never stops the run.
"""

import json
import os

import fsspec
import numpy as np
import pandas as pd
from pipeline_log import log_event, monitored_step, null_share
from race_control import COLUMNS as RACE_CONTROL_COLUMNS
from race_control import add_race_control

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
DATA_VERSION = os.getenv("DATA_VERSION", "v0.2")

# A race is excluded (reason logged in race_quality) when it fails one of these
MIN_DISTANCE_SHARE = 0.25  # leader finished < 25% of the scheduled laps (Belgium 2021)
MIN_GREEN_LAPS = 5  # almost the whole race behind safety car or red flag
MAX_UNMATCHED_SHARE = 0.10  # lap rows whose car number is missing from the results
MAX_TYRE_MISSING_SHARE = 0.25  # lap rows without stint / tyre data (Miami 2025: first 24 laps missing)
# Other cleaning settings
MIN_CLEAN_LAPS_FOR_MEDIAN = 5  # field median lap time needs at least this many clean laps
PACE_WINDOW = 3  # pace = mean of the last 3 clean laps
WEATHER_TOLERANCE_S = 300  # ignore weather readings older than 5 minutes
GAP_CAP_S = 180  # gaps above this mean "out of contention"; also hides red flag and garage stop artifacts
QUALI_GAP_CAP_PCT = 7  # 107% rule: slower than this in Q1 is simply "far off the pace"
MAX_PIT_LANE_S = 120  # above this the in-lap and out-lap were not a real pair (red flag stoppage, retirement)

# Collected by both data versions and previously unused. Raw values are not comparable across
# circuits, so each is stored relative to the field (see add_sectors_and_speeds).
SECTOR_COLUMNS = [("Sector1Time", "Sector1Rel"), ("Sector2Time", "Sector2Rel"), ("Sector3Time", "Sector3Rel")]
SPEED_COLUMNS = [("SpeedI1", "SpeedI1Rel"), ("SpeedI2", "SpeedI2Rel"), ("SpeedST", "SpeedSTRel")]
WEATHER_COLUMNS = ["TrackTemp", "Rainfall", "AirTemp", "Humidity", "Pressure", "WindSpeed", "WindDirection"]

DRY = ["SOFT", "MEDIUM", "HARD"]
WET = ["INTERMEDIATE", "WET"]
# Pirelli names before 2019, softest first. Mapped per race onto SOFT/MEDIUM/HARD.
SOFTNESS = ["HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT", "MEDIUM", "HARD", "SUPERHARD"]

# Columns a race must have, otherwise it is excluded (optional ones are added as empty)
LAPS_REQUIRED = ["DriverNumber", "LapNumber", "Time", "LapTime", "Position", "Stint", "Compound", "TyreLife"]
LAPS_OPTIONAL = [
    "Driver",
    "LapStartTime",
    "PitInTime",
    "PitOutTime",
    "TrackStatus",
    "IsAccurate",
    "FastF1Generated",
    "PitLaneTime",
]
RESULTS_REQUIRED = ["DriverNumber", "Abbreviation", "DriverId", "TeamId", "Position", "GridPosition"]

# Output table: KEYS identify a row, INFO is for display, FEATURES go to the model, LABELS are the targets
KEYS = ["Season", "Round", "DriverId", "LapNumber"]
FEATURES = [
    # where the car is
    "Position", "GapToLeader", "GapToAhead", "GapToBehind",
    # pace
    "PaceRel3",
    # tyres and pit stops
    "Compound", "TyreLife", "Stops", "OwesStop", "PitThisLap", "OutLap",
    # race progress
    "LapsRemaining", "RaceProgress",
    # track status
    "is_sc", "is_vsc", "is_red", "is_yellow",
    # conditions
    "TrackTemp", "Rainfall",
    # strength before the race
    "GridPosition", "PitLaneStart", "QualiGapPct", "TeamForm3",
]  # fmt: skip
CATEGORICAL = ["Compound"]
LABELS = ["won", "podium"]
INFO = [
    "EventName",
    "Driver",
    "TeamId",
    "TeamName",
    "FinishPosition",
    "Status",
    "is_clean",
    "LapTimeRel",
    "PitLaneTime",
]
# Processed and carried, but deliberately NOT in FEATURES: the 23 above define the model that is
# already deployed, and the selection of which of these to add is a modelling decision.
EXTRA = (
    RACE_CONTROL_COLUMNS
    + [name for _, name in SECTOR_COLUMNS + SPEED_COLUMNS]
    + ["AirTemp", "Humidity", "Pressure", "WindSpeed", "WindDirection"]
    + ["QualiPosition", "ReachedQ2", "ReachedQ3", "QualiGapPctBest"]
)


# ---------- reading ----------


def read_table(raw: str, name: str) -> pd.DataFrame | None:
    """Every parquet file of one table (local or gs://), or None when the table is not in this data version."""
    fs, folder = fsspec.core.url_to_fs(f"{raw}/{name}")
    files = sorted(fs.glob(f"{folder}/*.parquet"))
    if not files:
        return None
    return pd.concat([pd.read_parquet(fs.open(f)) for f in files], ignore_index=True)


# Rows of one race from a table that holds every race (None if absent)
def one_race(df: pd.DataFrame | None, season: int, rnd: int) -> pd.DataFrame | None:
    if df is None:
        return None
    part = df[(df["Season"] == season) & (df["Round"] == rnd)]
    return part.reset_index(drop=True) if len(part) else None


# ---------- cleaning steps (each works on one race) ----------


# Basic cleanup: add missing optional columns, drop fake/empty/duplicate rows, fill stint numbers, cast to numbers.
# Every step writes a count into `report`, which becomes race_quality.parquet
def clean_laps(laps: pd.DataFrame, report: dict) -> pd.DataFrame:
    laps = laps.copy()
    for col in LAPS_OPTIONAL:
        if col not in laps.columns:
            laps[col] = pd.NA
    laps["DriverNumber"] = laps["DriverNumber"].astype("string").str.strip()

    # FastF1 adds a fake row for the lap a car retired on: it was never completed
    generated = laps["FastF1Generated"].fillna(False).astype(bool)
    report["generated_rows_dropped"] = int(generated.sum())
    laps = laps[~generated]

    bad = laps["LapNumber"].isna() | laps["Time"].isna()
    report["rows_without_lap_or_time"] = int(bad.sum())
    laps = laps[~bad]

    before = len(laps)
    laps = laps.drop_duplicates(["DriverNumber", "LapNumber"], keep="last")
    report["duplicate_rows_dropped"] = before - len(laps)

    laps["LapNumber"] = laps["LapNumber"].astype(int)
    laps = laps.sort_values(["DriverNumber", "LapNumber"]).reset_index(drop=True)
    report["tyre_missing_share"] = round(float(laps["Stint"].isna().mean()), 3)
    laps["Stint"] = laps.groupby("DriverNumber")["Stint"].ffill().fillna(1).astype(int)
    for col in ["PitInTime", "PitOutTime", "LapStartTime", "LapTime", "TyreLife", "Position"]:
        laps[col] = pd.to_numeric(laps[col], errors="coerce")
    return laps


def fix_positions(laps: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Keep FastF1's Position, but on laps where it is missing or duplicated use the order cars crossed the line."""
    run_pos = laps.groupby("LapNumber")["Time"].rank(method="first")
    broken = laps.groupby("LapNumber")["Position"].transform(lambda p: p.isna().any() or p.duplicated().any())
    laps["Position"] = np.where(broken, run_pos, laps["Position"]).astype(int)
    report["laps_position_rebuilt"] = int(laps.loc[broken, "LapNumber"].nunique())
    return laps


def add_gaps(laps: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Gaps in seconds, from the time each car crossed the line at the end of the same lap number.

    Capped at GAP_CAP_S: a car stopped in the garage, or the red flag stoppage between two cars crossing
    the line, would otherwise give gaps of an hour or more.
    """
    laps = laps.sort_values(["LapNumber", "Position"]).reset_index(drop=True)
    crossed = laps.groupby("LapNumber")["Time"]
    laps["GapToLeader"] = laps["Time"] - crossed.transform("min")
    laps["GapToAhead"] = crossed.diff()  # NaN for the leader
    laps["GapToBehind"] = -crossed.diff(-1)  # NaN for the last car
    report["negative_gaps"] = int((laps["GapToAhead"] < 0).sum())
    gaps = ["GapToLeader", "GapToAhead", "GapToBehind"]
    report["gaps_capped"] = int((laps[gaps] > GAP_CAP_S).sum().sum())
    laps[gaps] = laps[gaps].clip(upper=GAP_CAP_S)
    return laps


def status_flags(codes: pd.Series) -> pd.DataFrame:
    """Track status codes: 1 green, 2 yellow, 4 safety car, 5 red flag, 6 VSC, 7 VSC ending."""
    codes = codes.fillna("").astype(str)
    return pd.DataFrame(
        {
            "is_sc": codes.str.contains("4"),
            "is_vsc": codes.str.contains("6|7"),
            "is_red": codes.str.contains("5"),
            "is_yellow": codes.str.contains("2"),
        },
        index=codes.index,
    )


def lap_status(laps: pd.DataFrame, track_status: pd.DataFrame | None, report: dict) -> pd.DataFrame:
    """One row per lap number: did SC / VSC / red / yellow happen during the leader's lap."""
    if track_status is not None and {"Time", "Status"} <= set(track_status.columns):
        # Exact: every status that was active between the start and the end of the leader's lap
        report["track_status_source"] = "track_status table"
        ts = track_status.dropna(subset=["Time"]).sort_values("Time")
        times, status = ts["Time"].to_numpy(dtype=float), ts["Status"].astype(str).to_numpy()
        leader = laps.loc[laps.groupby("LapNumber")["Time"].idxmin()].set_index("LapNumber").sort_index()
        end = leader["Time"]
        start = end.shift(1)
        first_start = leader["LapStartTime"].iloc[0]
        start.iloc[0] = first_start if pd.notna(first_start) else end.iloc[0] - 120
        codes = {}
        for lap, s, e in zip(end.index, start, end, strict=True):
            lo = max(np.searchsorted(times, s, side="right") - 1, 0)
            hi = np.searchsorted(times, e, side="right")
            codes[lap] = "".join(status[lo:hi])
        codes = pd.Series(codes)
    else:
        # Fallback: FastF1's per lap TrackStatus, any car that saw the status flags the whole lap
        report["track_status_source"] = "laps.TrackStatus"
        codes = laps.groupby("LapNumber")["TrackStatus"].agg(lambda x: "".join(x.dropna().astype(str)))
    return status_flags(codes).rename_axis("LapNumber")


# Tyre names to SOFT / MEDIUM / HARD / INTERMEDIATE / WET (2018 races used older Pirelli names)
def normalize_compounds(laps: pd.DataFrame, report: dict) -> pd.DataFrame:
    c = laps["Compound"].astype("string").str.upper().str.strip()
    c = c.where(c.isin(SOFTNESS + WET))  # UNKNOWN, TEST_UNKNOWN, empty -> missing
    # a stint is one set of tyres: fill gaps from the same stint
    c = c.groupby([laps["DriverNumber"], laps["Stint"]]).transform(lambda s: s.ffill().bfill())
    report["compound_unknown_rows"] = int(c.isna().sum())

    used = [x for x in SOFTNESS if x in set(c.dropna())]
    report["compound_mapping"] = "none"
    if set(used) - set(DRY):
        # Old names (2018): rank the dry tyres used in this race from softest to hardest
        targets = {3: DRY, 2: ["SOFT", "HARD"], 1: ["MEDIUM"]}.get(len(used), DRY[: len(used)])
        c = c.replace(dict(zip(used, targets, strict=False)))
        report["compound_mapping"] = "exact" if len(used) == 3 else "approximate"
    laps["Compound"] = c.fillna("UNKNOWN")
    return laps


# Tyre and strategy features: TyreLife, PitThisLap, OutLap, Stops (tyre changes), OwesStop (mandatory stop still due)
def add_tyres_and_stops(laps: pd.DataFrame, status: pd.DataFrame, report: dict) -> pd.DataFrame:
    laps = laps.sort_values(["DriverNumber", "LapNumber"]).reset_index(drop=True)
    by_stint = [laps["DriverNumber"], laps["Stint"]]

    # TyreLife: fill gaps by counting laps within the stint. Counting back from a value that only starts
    # later in the stint can go below 1 when the first laps are missing, so never go below 1.
    k = laps.groupby(by_stint).cumcount()
    base = (laps["TyreLife"] - k).groupby(by_stint).transform(lambda s: s.ffill().bfill())
    report["tyre_life_filled"] = int(laps["TyreLife"].isna().sum())
    laps["TyreLife"] = laps["TyreLife"].fillna(base + k).fillna(k + 1).clip(lower=1)

    laps["PitThisLap"] = laps["PitInTime"].notna().astype(int)  # includes drive-through penalties
    laps["OutLap"] = laps["PitOutTime"].notna().astype(int)

    # How long the car was in the pit lane: it enters on this lap and comes out on the next one,
    # so the pair has to be stitched across the lap boundary. This is the real cost of the stop,
    # and a slow one decides the position battle that follows. Both data versions agree on it:
    # on 2025 round 1 the FastF1 and OpenF1 figures correlate at 0.9994 (median gap 0.07s).
    # The value is NOT known at the end of the in-lap, so a model may only use it from the
    # out-lap onwards; the feature layer is what shifts it.
    # Some data versions publish the figure directly (OpenF1 does); for the rest it is derived.
    published = pd.to_numeric(laps.get("PitLaneTime"), errors="coerce")
    next_out = laps.groupby("DriverNumber")["PitOutTime"].shift(-1)
    derived = next_out - laps["PitInTime"]
    lane_time = published.where(published.notna(), derived)
    # A negative or absurd figure means the in and out laps were not really a pair (a red flag
    # stoppage, or a car that pitted and retired), not a fast stop.
    laps["PitLaneTime"] = lane_time.where((lane_time > 0) & (lane_time < MAX_PIT_LANE_S))
    report["pit_lane_time_source"] = "published" if published.notna().any() else "derived"
    report["pit_stops"] = int(laps["PitThisLap"].sum())
    report["pit_lane_time_missing"] = int((laps["PitThisLap"] == 1).sum() - laps["PitLaneTime"].notna().sum())

    # A tyre stop = the stint number goes up. A tyre change under red flag is free, so it is not a stop.
    red = status["is_red"]
    red_now = laps["LapNumber"].map(red).fillna(False).astype(bool)
    red_prev = (laps["LapNumber"] - 1).map(red).fillna(False).astype(bool)
    new_stint = laps["Stint"] > laps.groupby("DriverNumber")["Stint"].shift()
    laps["Stops"] = (new_stint & ~(red_now | red_prev)).groupby(laps["DriverNumber"]).cumsum()
    report["red_flag_tyre_changes"] = int((new_stint & (red_now | red_prev)).sum())

    # Dry races require two different dry compounds; using wet tyres removes that rule
    def owes(compounds: pd.Series) -> pd.Series:
        seen, wet, out = set(), False, []
        for c in compounds:
            wet = wet or c in WET
            if c in DRY:
                seen.add(c)
            out.append(int(not wet and len(seen) < 2))
        return pd.Series(out, index=compounds.index)

    laps["OwesStop"] = laps.groupby("DriverNumber")["Compound"].transform(owes)
    return laps


def add_pace(laps: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """PaceRel3: mean of the last 3 clean laps, each relative to the field median of that lap."""
    lap_neutral = laps["LapNumber"].map(status[["is_sc", "is_vsc", "is_red"]].any(axis=1)).fillna(False)
    laps["is_clean"] = (
        (laps["LapNumber"] > 1)
        & (laps["PitThisLap"] == 0)
        & (laps["OutLap"] == 0)
        & ~lap_neutral.astype(bool)
        & laps["IsAccurate"].fillna(True).astype(bool)
        & laps["LapTime"].notna()
    )
    clean_time = laps["LapTime"].where(laps["is_clean"])
    per_lap = clean_time.groupby(laps["LapNumber"])
    median = per_lap.transform("median").where(per_lap.transform("count") >= MIN_CLEAN_LAPS_FOR_MEDIAN)
    laps["LapTimeRel"] = clean_time / median

    laps = laps.sort_values(["DriverNumber", "LapNumber"]).reset_index(drop=True)
    rel = laps["LapTimeRel"].dropna()
    rolled = rel.groupby(laps.loc[rel.index, "DriverNumber"]).transform(
        lambda s: s.rolling(PACE_WINDOW, min_periods=1).mean()
    )
    # laps that are not clean keep the last known pace (only past laps, so no look ahead)
    laps["PaceRel3"] = rolled.reindex(laps.index).groupby(laps["DriverNumber"]).ffill()
    return laps


def add_sectors_and_speeds(laps: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Sector times and speed-trap readings, each relative to the field on the same lap.

    These columns are collected by both data versions and were never read. The raw values are
    not comparable between circuits or laps, so each is expressed against the median of the cars
    that set a clean lap at the same moment: 1.00 is the field, 1.02 is two percent slower.
    A car can then be fast in one sector and slow in another, which a single lap time hides.
    """
    laps = laps.copy()
    produced = []
    for source, name in SECTOR_COLUMNS + SPEED_COLUMNS:
        if source not in laps.columns:
            laps[name] = np.nan
            continue
        value = pd.to_numeric(laps[source], errors="coerce").where(laps["is_clean"])
        per_lap = value.groupby(laps["LapNumber"])
        median = per_lap.transform("median").where(per_lap.transform("count") >= MIN_CLEAN_LAPS_FOR_MEDIAN)
        laps[name] = value / median
        produced.append(name)
    # Carry the last known value forward, exactly as PaceRel3 does, so a pit lap does not blank it.
    laps = laps.sort_values(["DriverNumber", "LapNumber"])
    for name in produced:
        laps[name] = laps.groupby("DriverNumber")[name].ffill()
    report["sector_columns"] = len(produced)
    return laps


# TrackTemp and Rainfall at the end of each lap (latest reading within 5 minutes, never a future one)
def add_weather(laps: pd.DataFrame, weather: pd.DataFrame | None, report: dict) -> pd.DataFrame:
    if weather is None or "Time" not in weather.columns:
        for column in WEATHER_COLUMNS:
            laps[column] = np.nan
        report["weather_missing_share"] = 1.0
        return laps
    w = weather.dropna(subset=["Time"]).sort_values("Time")
    w = w.reindex(columns=["Time", *WEATHER_COLUMNS])
    for column in WEATHER_COLUMNS:
        series = w[column]
        # FastF1 stores Rainfall as Python bools in an object column, and to_numeric leaves
        # those untouched, which later turns the feature into the strings "True"/"False".
        if series.dtype == object:
            series = series.replace({True: 1.0, False: 0.0})
        w[column] = pd.to_numeric(series, errors="coerce")
    # latest reading before the end of the lap, never a later one
    laps = pd.merge_asof(laps.sort_values("Time"), w, on="Time", direction="backward", tolerance=WEATHER_TOLERANCE_S)
    report["weather_missing_share"] = round(float(laps["TrackTemp"].isna().mean()), 3)
    return laps


# Join the official result by car number: driver/team ids, grid, finish, and the labels won / podium
def add_results(laps: pd.DataFrame, results: pd.DataFrame, report: dict) -> pd.DataFrame:
    res = results.copy()
    res["DriverNumber"] = res["DriverNumber"].astype("string").str.strip()
    res = res.drop_duplicates("DriverNumber")
    for col in ["TeamName", "Status"]:
        if col not in res.columns:
            res[col] = pd.NA

    # Pit lane start is stored as grid 0: put the car at the back of the grid
    starters = int(res["GridPosition"].notna().sum())
    res["PitLaneStart"] = (res["GridPosition"] == 0).astype(int)
    res.loc[res["GridPosition"] == 0, "GridPosition"] = starters

    res = res.rename(columns={"Abbreviation": "ResultAbbreviation", "Position": "FinishPosition"})
    cols = ["DriverNumber", "ResultAbbreviation", "DriverId", "TeamId", "TeamName", "GridPosition",
            "PitLaneStart", "FinishPosition", "Status"]  # fmt: skip
    laps = laps.merge(res[cols], on="DriverNumber", how="left")

    unmatched = laps["DriverId"].isna()
    report["unmatched_share"] = round(float(unmatched.mean()), 3)
    laps = laps[~unmatched].copy()
    # same car number but a different driver name means the join went wrong
    named = laps["Driver"].notna()
    report["abbreviation_mismatch_rows"] = int(
        (laps.loc[named, "Driver"] != laps.loc[named, "ResultAbbreviation"]).sum()
    )
    laps["Driver"] = laps["ResultAbbreviation"]

    laps["won"] = (laps["FinishPosition"] == 1).astype(int)
    laps["podium"] = (laps["FinishPosition"] <= 3).astype(int)
    return laps.drop(columns="ResultAbbreviation")


def add_entry(laps: pd.DataFrame, entry: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Attach identity and the pre-race features from a frozen entry list, for a live race.

    The live counterpart of `add_results`. It supplies the same join keys and the same pre-race
    columns, and deliberately produces no `won`, `podium` or `FinishPosition`: those are the
    answer the model is being asked for. Anything downstream that expects a label will fail
    loudly here rather than quietly scoring against a placeholder.

    The join is on the car number, which is what the lap rows carry and what the entry list was
    built against for this one session. (ADR-007 warns against joining *across sources* on the
    car number, because Ergast reports a driver's current number rather than the one they raced
    under. That does not apply here: both sides come from the same session's driver list.)
    """
    frozen = entry.copy()
    frozen["DriverNumber"] = frozen["DriverNumber"].astype("string").str.strip()
    frozen = frozen.drop_duplicates("DriverNumber")

    laps = laps.merge(
        frozen.rename(columns={"Driver": "EntryAbbreviation"}),
        on="DriverNumber",
        how="left",
        suffixes=("", "_entry"),
    )
    unmatched = laps["DriverId"].isna()
    report["unmatched_share"] = round(float(unmatched.mean()), 3)
    laps = laps[~unmatched].copy()

    named = laps["Driver"].notna() & laps["EntryAbbreviation"].notna()
    report["abbreviation_mismatch_rows"] = int(
        (laps.loc[named, "Driver"] != laps.loc[named, "EntryAbbreviation"]).sum()
    )
    laps["Driver"] = laps["EntryAbbreviation"].fillna(laps["Driver"])
    # Present but never set, so the column layout matches the training table exactly.
    laps["FinishPosition"], laps["Status"] = pd.NA, pd.NA
    return laps.drop(columns="EntryAbbreviation")


def add_quali(laps: pd.DataFrame, quali: pd.DataFrame | None, report: dict) -> pd.DataFrame:
    """QualiGapPct: % slower than the fastest Q1 lap, capped at QUALI_GAP_CAP_PCT.

    Only Q1: every driver runs it, in the same conditions. Mixing sessions breaks when Q1 is wet and Q3 dry.
    """
    carried = ["QualiGapPct", "QualiPosition", "ReachedQ2", "ReachedQ3", "QualiGapPctBest"]
    if quali is None or "Q1" not in quali.columns:
        for column in carried:
            laps[column] = np.nan
        report["quali_available"] = False
        return laps
    q = quali.copy()
    q["DriverNumber"] = q["DriverNumber"].astype("string").str.strip()
    q1 = pd.to_numeric(q["Q1"], errors="coerce")
    q["QualiGapPct"] = ((q1 / q1.min() - 1) * 100).clip(upper=QUALI_GAP_CAP_PCT)

    # How far a driver got is a cheap, robust measure of car and driver strength, and unlike the
    # Q1 gap it is unaffected by a session run in changing conditions.
    q2 = pd.to_numeric(q.get("Q2"), errors="coerce") if "Q2" in q.columns else pd.Series(np.nan, index=q.index)
    q3 = pd.to_numeric(q.get("Q3"), errors="coerce") if "Q3" in q.columns else pd.Series(np.nan, index=q.index)
    q["ReachedQ2"] = q2.notna().astype(int)
    q["ReachedQ3"] = q3.notna().astype(int)
    # Best lap of the weekend's qualifying, whichever session it came from.
    best = pd.concat([q1, q2, q3], axis=1).min(axis=1)
    q["QualiGapPctBest"] = ((best / best.min() - 1) * 100).clip(upper=QUALI_GAP_CAP_PCT)
    # The order qualifying produced, before any grid penalty is applied.
    q["QualiPosition"] = pd.to_numeric(q.get("Position"), errors="coerce") if "Position" in q.columns else np.nan

    report["quali_available"] = True
    report["quali_reached_q3"] = int(q["ReachedQ3"].sum())
    return laps.merge(q[["DriverNumber", *carried]].drop_duplicates("DriverNumber"), on="DriverNumber", how="left")


def scheduled_laps(event: pd.DataFrame | None, results: pd.DataFrame, laps: pd.DataFrame, report: dict) -> int:
    """Scheduled race distance. Fallbacks leak a little for shortened races, so the source is logged."""
    if event is not None and "TotalLaps" in event.columns and pd.notna(event["TotalLaps"].iloc[0]):
        report["total_laps_source"] = "event.TotalLaps"
        return int(event["TotalLaps"].iloc[0])
    if "Laps" in results.columns and results["Laps"].notna().any():
        report["total_laps_source"] = "winner laps (fallback)"
        return int(results["Laps"].max())
    report["total_laps_source"] = "max lap (fallback)"
    return int(laps["LapNumber"].max())


# ---------- one race ----------


def process_race(
    season: int,
    rnd: int,
    laps: pd.DataFrame | None,
    results: pd.DataFrame | None,
    quali: pd.DataFrame | None = None,
    weather: pd.DataFrame | None = None,
    track_status: pd.DataFrame | None = None,
    event: pd.DataFrame | None = None,
    race_control: pd.DataFrame | None = None,
    live: bool = False,
    entry: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame | None, dict]:
    """Clean one race. Returns (rows or None if excluded, quality report).

    `live=True` processes a race that is still running (ADR-012). Every per-lap feature is
    computed by the same code as in a finished race - the prefix is recomputed each lap rather
    than updated incrementally - and only three things change:

      * The gates that ask whether the race is *complete enough to train on*
        (`MIN_DISTANCE_SHARE`, `MIN_GREEN_LAPS`, "the result has a winner and a full podium") are
        skipped. A race in progress has by definition not finished. The gates that catch corrupt
        data - missing columns, no usable laps, no tyre data - still run.
      * Identity, grid and the pre-race features come from `entry` instead of the official
        classification, which does not exist yet.
      * No labels are produced. `won` and `podium` are the answer, and live is the question.
    """
    report = {"Season": season, "Round": rnd, "excluded": False, "reason": "", "live": live}
    if live and entry is None:
        raise ValueError("live processing needs an entry list; see entry_list.py")

    def exclude(reason: str):
        report.update(excluded=True, reason=reason)
        return None, report

    if laps is None or (results is None and not live):
        return exclude("laps or results table missing")
    missing = [c for c in LAPS_REQUIRED if c not in laps.columns]
    if not live:
        missing += [c for c in RESULTS_REQUIRED if c not in results.columns]
    if missing:
        return exclude(f"missing columns: {missing}")
    report["rows_raw"] = len(laps)

    # Labels must be a valid official result. There is no result mid-race, and asking for one
    # is what excludes every live lap.
    if not live:
        finish = pd.to_numeric(results["Position"], errors="coerce")
        if (finish == 1).sum() != 1 or not {1, 2, 3} <= set(finish.dropna().astype(int)):
            return exclude("official result has no single winner and full podium")

    # Cleaning and quality gates; any failed gate excludes the race with a logged reason
    laps = clean_laps(laps, report)
    if laps.empty:
        return exclude("no completed laps")
    if report["tyre_missing_share"] > MAX_TYRE_MISSING_SHARE:
        return exclude(f"{report['tyre_missing_share']:.0%} of lap rows have no tyre data")
    total = scheduled_laps(event, results, laps, report)
    if not live and laps["LapNumber"].max() < MIN_DISTANCE_SHARE * total:
        return exclude(f"only {laps['LapNumber'].max()} of {total} laps run")

    laps = fix_positions(laps, report)
    status = lap_status(laps, track_status, report)
    green = int((~status[["is_sc", "is_vsc", "is_red"]].any(axis=1)).sum())
    report["green_laps"] = green
    if not live and green < MIN_GREEN_LAPS:
        return exclude(f"only {green} green flag laps")

    # Feature steps, in order (each one may rely on columns from the previous)
    laps = add_gaps(laps, report)
    laps = normalize_compounds(laps, report)
    laps = add_tyres_and_stops(laps, status, report)
    laps = add_pace(laps, status)
    laps = add_sectors_and_speeds(laps, report)
    laps = add_race_control(laps, race_control, report)
    laps = laps.join(status, on="LapNumber")
    laps = add_weather(laps, weather, report)
    laps = add_entry(laps, entry, report) if live else add_results(laps, results, report)
    if report["unmatched_share"] > MAX_UNMATCHED_SHARE:
        return exclude(f"{report['unmatched_share']:.0%} of lap rows have no matching driver in results")
    # The entry list already carries QualiGapPct, frozen from Saturday.
    if not live:
        laps = add_quali(laps, quali, report)

    # Race-level columns: ids, name, and how far through the scheduled distance this lap is
    laps["Season"], laps["Round"] = season, rnd
    laps["EventName"] = event["EventName"].iloc[0] if event is not None and "EventName" in event.columns else ""
    laps["LapsRemaining"] = (total - laps["LapNumber"]).clip(lower=0)
    laps["RaceProgress"] = laps["LapNumber"] / total
    for col in ["is_sc", "is_vsc", "is_red", "is_yellow"]:
        laps[col] = laps[col].fillna(False).astype(int)

    report["rows_out"] = len(laps)
    report["drivers"] = int(laps["DriverId"].nunique())
    return laps, report


# ---------- across races ----------


def team_form(results: pd.DataFrame) -> pd.DataFrame:
    """TeamForm3: team's average finish over its previous 3 races in the same season (NaN in round 1)."""
    r = results.assign(Position=pd.to_numeric(results["Position"], errors="coerce"))
    per_race = r.groupby(["Season", "Round", "TeamId"], as_index=False)["Position"].mean().sort_values("Round")
    per_race["TeamForm3"] = per_race.groupby(["Season", "TeamId"])["Position"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    return per_race[["Season", "Round", "TeamId", "TeamForm3"]]


def check_output(df: pd.DataFrame) -> None:
    """Hard checks on the final table. A failure here is a bug in this script, so stop."""
    assert not df.duplicated(KEYS).any(), "duplicate (race, driver, lap) rows"
    assert not df.duplicated(["Season", "Round", "LapNumber", "Position"]).any(), "two cars share a position"
    winners = df[df["won"] == 1].groupby(["Season", "Round"])["DriverId"].nunique()
    races = df[["Season", "Round"]].drop_duplicates()
    assert len(winners) == len(races) and (winners == 1).all(), "a race does not have exactly one winner"
    for col in ["GapToLeader", "LapsRemaining", "RaceProgress", "Stops", "OwesStop", "TyreLife"]:
        assert df[col].notna().all(), f"{col} has missing values"


# Whole dataset: read every table once, process race by race, add TeamForm3, keep the output columns, check
def build(raw: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = {
        name: read_table(raw, name)
        for name in ["laps", "results", "quali", "weather", "track_status", "event", "race_control"]
    }
    races = tables["results"][["Season", "Round"]].drop_duplicates().sort_values(["Season", "Round"])
    # Data quality: which raw tables exist and how big they are (missing optional tables are logged, not fatal)
    log_event("raw_loaded", f"[process-inrace] raw tables loaded for {len(races)} races", step="process-inrace",
              races=len(races), rows={k: (len(v) if v is not None else None) for k, v in tables.items()},
              missing_tables=[k for k, v in tables.items() if v is None])  # fmt: skip

    rows, reports = [], []
    for season, rnd in races.itertuples(index=False):
        part = {name: one_race(df, season, rnd) for name, df in tables.items()}
        try:
            df, report = process_race(season, rnd, **part)
        except Exception as e:  # an unexpected data problem in one race must not stop the others
            df, report = None, {"Season": season, "Round": rnd, "excluded": True, "reason": f"error: {e!r}"[:300]}
        reports.append(report)
        if df is not None:
            rows.append(df)
        status = f"EXCLUDED ({report['reason']})" if report["excluded"] else f"{report['rows_out']} rows"
        print(f"{season} round {rnd:2d}: {status}", flush=True)

    df = pd.concat(rows, ignore_index=True)
    df = df.merge(team_form(tables["results"]), on=["Season", "Round", "TeamId"], how="left")
    present = [c for c in EXTRA if c in df.columns]
    df = df[KEYS + INFO + FEATURES + LABELS + present]
    df = df.sort_values(["Season", "Round", "LapNumber", "Position"]).reset_index(drop=True)
    check_output(df)
    return df, pd.DataFrame(reports)


# Write inrace.parquet, race_quality.parquet and _meta_inrace.json (feature list used by train_inrace.py)
def main() -> None:
    raw = f"{DATA_ROOT}/raw/{DATA_VERSION}"
    out = f"{DATA_ROOT}/processed/{DATA_VERSION}"
    with monitored_step("process-inrace", data_version=DATA_VERSION, input=raw, output=out) as summary:
        df, quality = build(raw)
        excluded = quality[quality["excluded"]]
        summary.update(
            rows=len(df), races_used=int((~quality["excluded"]).sum()), races_excluded=len(excluded),
            excluded=excluded[["Season", "Round", "reason"]].to_dict(orient="records"),
            null_share=null_share(df, FEATURES),
        )  # fmt: skip
        write_outputs(df, quality, raw, out)


def write_outputs(df: pd.DataFrame, quality: pd.DataFrame, raw: str, out: str) -> None:
    if not out.startswith("gs://"):
        os.makedirs(out, exist_ok=True)
    df.to_parquet(f"{out}/inrace.parquet", index=False)
    quality.to_parquet(f"{out}/race_quality.parquet", index=False)
    excluded = quality[quality["excluded"]]
    with fsspec.open(f"{out}/_meta_inrace.json", "w") as f:
        json.dump(
            {
                "version": DATA_VERSION,
                "input": raw,
                "rows": len(df),
                "races_used": int((~quality["excluded"]).sum()),
                "races_excluded": excluded[["Season", "Round", "reason"]].to_dict(orient="records"),
                "features": FEATURES,
                "extra": [c for c in EXTRA if c in df.columns],
                "categorical": CATEGORICAL,
                "labels": LABELS,
                "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
            },
            f,
            indent=2,
            default=int,
        )
    print(f"done: {len(df)} rows from {len(quality) - len(excluded)} races, {len(excluded)} excluded -> {out}")


if __name__ == "__main__":
    main()
