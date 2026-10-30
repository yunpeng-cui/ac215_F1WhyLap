"""Derived in-race features, built on top of the 23 the processor already writes.

Every function here obeys one rule: **a row may only use information that existed at the end of
that lap**. Within a race that means past laps only (`shift`, `cummax`, expanding windows); across
races it means earlier races only. A single window pointed the wrong way produces a feature that
looks excellent in backtest and is unavailable in production, so each family has a test that
explicitly plants future information and checks it does not reach the output.

Feature sets are additive and measured one at a time:

    F1  the three things the measured failure points at: safety car as a state rather than a
        flag, how much a pit stop actually cost, and what the cars around are doing on strategy
    F2  context the model has no access to at all: circuit identity, the teammate, being lapped
    F3  gap dynamics: the existing gaps are snapshots with no derivative, yet 18.9% of rows have
        the driver closing more than a second on the car ahead over three laps
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Bumped whenever a feature's definition changes, so a run can be traced to the definition that
# produced it. "F0+F4" named two different things once F4 stopped using an expanding mean, and a
# run recording only the set name cannot say which one it measured.
#   1  first version; driver and team history as expanding means over all earlier races
#   2  F4 history limited to a RECENT_RACES window, so a past era stops counting
FEATURES_VERSION = 2

# Which F4 history definition is in force. Any run whose feature set includes F4 is tagged
# "f4-<variant>" automatically, so the two definitions can never be compared by accident.
#   expanding  mean over every earlier race, which never forgets
#   rolling    mean over the last RECENT_RACES races, so it tracks the current car
F4_VARIANT = "rolling"

# Races in the history window. Roughly half a season: long enough that one retirement does not
# dominate a rate, short enough to follow an upgrade cycle rather than a past era.
RECENT_RACES = 10

RACE = ["Season", "Round"]
DRIVER = ["Season", "Round", "DriverId"]
LAP = ["Season", "Round", "LapNumber"]

# A gap of exactly this is the processor's "out of contention" cap, not a measurement.
GAP_CAP_S = 180.0
MAX_LAPS_TO_CATCH = 50.0


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(DRIVER + ["LapNumber"]).reset_index(drop=True)


def clean_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """A car cannot be a negative distance behind the one in front.

    35 rows across 11 races carry a negative GapToAhead, all from the OpenF1 collector, where the
    running order is reconstructed from a change log and can disagree with the order the cars
    crossed the line by a fraction of a second. Left alone they poison every ratio and rate built
    from the gap below.
    """
    df = df.copy()
    for column in ("GapToAhead", "GapToBehind"):
        if column in df.columns:
            df[column] = df[column].clip(lower=0.0)
    return df


# ---------- F1: safety car state, pit cost, strategy around you ----------


def neutral_state(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the per-lap safety car flags into the state of the current neutralisation.

    `is_sc` only says "a safety car is out this lap". What decides the race is how long it has
    been out, whether it is about to end, and above all the gap each driver held *before* the
    field compressed, which is exactly the signal the compression destroys.
    """
    df = _sorted(df)
    neutral = df[["is_sc", "is_vsc", "is_red"]].fillna(0).astype(int).sum(axis=1) > 0
    df["is_neutral"] = neutral.astype(int)

    by_driver = df.groupby(DRIVER, sort=False)
    previous = by_driver["is_neutral"].shift(1).fillna(0)
    starts = ((df["is_neutral"] == 1) & (previous == 0)).astype(int)
    # Which neutralisation this lap belongs to; 0 means none has happened yet in this race.
    period = starts.groupby([df[c] for c in DRIVER], sort=False).cumsum()
    df["neutral_period"] = period.where(df["is_neutral"] == 1, 0)

    within = df.groupby(DRIVER + ["neutral_period"], sort=False).cumcount() + 1
    df["laps_since_neutral_start"] = within.where(df["is_neutral"] == 1, 0)
    df["neutral_just_ended"] = ((df["is_neutral"] == 0) & (previous == 1)).astype(int)
    df["neutral_laps_so_far"] = by_driver["is_neutral"].cumsum() - df["is_neutral"]

    # The gap held on the lap before this neutralisation began, carried through it.
    before = by_driver["GapToLeader"].shift(1)
    anchor = before.where(starts == 1)
    df["gap_to_leader_before_neutral"] = anchor.groupby(
        [df[c] for c in DRIVER + ["neutral_period"]], sort=False
    ).transform("first")
    df.loc[df["is_neutral"] == 0, "gap_to_leader_before_neutral"] = np.nan
    df["gap_compression"] = df["gap_to_leader_before_neutral"] - df["GapToLeader"]
    return df


def pit_cost(df: pd.DataFrame) -> pd.DataFrame:
    """How long the last pit stop took, and how long ago it was.

    Uses the processor's `PitLaneTime`: the measured seconds from pit entry to pit exit, which
    both data versions agree on to within 0.07s. An earlier version of this tried to use
    `LapTimeRel` on the in-lap as a proxy and produced a column that was empty for every row,
    because `LapTimeRel` is only defined for *clean* laps and an in-lap is by definition not one.
    The imputer's "no observed values" warning is what caught it.

    A pit lane is a different length at every circuit (18s at Zandvoort against 24s at Austin),
    so the raw seconds are also expressed against that circuit's history, using earlier races
    only, to separate "a slow stop" from "a long pit lane".
    """
    df = _sorted(df)
    measured = (
        pd.to_numeric(df["PitLaneTime"], errors="coerce")
        if "PitLaneTime" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    if measured.isna().all():
        df["last_pit_cost"], df["last_pit_cost_vs_circuit"] = np.nan, np.nan
    else:
        by_driver = measured.groupby([df[c] for c in DRIVER], sort=False)
        # shift(1) first: a stop made ON this lap has not finished by the end of it.
        df["last_pit_cost"] = by_driver.shift(1).groupby([df[c] for c in DRIVER], sort=False).ffill()

        circuit = df["EventName"].astype("string").fillna("unknown")
        per_race = (
            pd.DataFrame({"circuit": circuit, "stop": measured, **{c: df[c] for c in RACE}})
            .groupby(RACE + ["circuit"], as_index=False)["stop"]
            .median()
            .sort_values(RACE)
        )
        per_race["typical"] = per_race.groupby("circuit")["stop"].transform(lambda s: s.shift(1).expanding().mean())
        df = df.merge(per_race[RACE + ["typical"]], on=RACE, how="left")
        df["last_pit_cost_vs_circuit"] = df["last_pit_cost"] - df["typical"]
        df = df.drop(columns="typical")

    laps_since = df.groupby(DRIVER, sort=False).cumcount()
    last_stop_lap = laps_since.where(df["PitThisLap"] == 1).groupby([df[c] for c in DRIVER], sort=False).ffill()
    df["laps_since_pit"] = (laps_since - last_stop_lap).fillna(laps_since)
    return df


def field_strategy(df: pd.DataFrame) -> pd.DataFrame:
    """What the cars around you are doing, which is the whole meaning of undercut and overcut.

    `OwesStop` already says whether *you* still have a mandatory stop to make. It says nothing
    about the cars you are racing, so the model cannot see the single most important strategic
    fact on track: how many of the cars ahead still have to stop.
    """
    out = []
    for _, lap in df.groupby(LAP, sort=False):
        lap = lap.sort_values("Position")
        owes = lap["OwesStop"].fillna(0).to_numpy()
        age = lap["TyreLife"].to_numpy(dtype=float)
        ahead_owing = np.concatenate([[0], np.cumsum(owes)[:-1]])
        total_owing = owes.sum()
        lap = lap.assign(
            cars_ahead_owing_stop=ahead_owing,
            cars_behind_owing_stop=total_owing - ahead_owing - owes,
            # Tyre age of the car directly in front: older tyres ahead mean a chance.
            tyre_age_delta_vs_ahead=age - np.concatenate([[np.nan], age[:-1]]),
            median_tyre_age_ahead=[np.nan if i == 0 else float(np.nanmedian(age[:i])) for i in range(len(lap))],
            cars_within_2s=[
                int(np.nansum(np.abs(lap["GapToLeader"].to_numpy() - lap["GapToLeader"].to_numpy()[i]) <= 2.0) - 1)
                for i in range(len(lap))
            ],
        )
        out.append(lap)
    return pd.concat(out, ignore_index=True)


# ---------- F2: context the model has no access to ----------


def circuit_context(df: pd.DataFrame) -> pd.DataFrame:
    """Circuit identity, plus how tight that circuit historically runs.

    The model has no track feature at all, so Monaco P3 and Monza P3 look identical to it, while
    the median gap to the car ahead ranges from 1.77s to 4.12s across circuits. The historical
    figure is an expanding mean over *earlier races only* at the same circuit, so a race never
    contributes to its own feature.
    """
    df = df.copy()
    df["circuit"] = df["EventName"].astype("string").fillna("unknown")

    per_race = df.groupby(RACE + ["circuit"], as_index=False).agg(median_gap=("GapToAhead", "median")).sort_values(RACE)
    history = per_race.groupby("circuit")["median_gap"]
    per_race["circuit_median_gap_history"] = history.transform(lambda s: s.shift(1).expanding().mean())

    df = df.merge(per_race[RACE + ["circuit_median_gap_history"]], on=RACE, how="left")
    reference = df["circuit_median_gap_history"]
    df["gap_ahead_vs_circuit"] = df["GapToAhead"] / reference.replace(0, np.nan)
    return df


def teammate_reference(df: pd.DataFrame) -> pd.DataFrame:
    """Position and gap relative to the one driver in the same machinery."""
    df = df.copy()
    team = df.groupby(LAP + ["TeamId"], sort=False)
    df["teammate_count"] = team["DriverId"].transform("size") - 1
    df["team_best_position"] = team["Position"].transform("min")
    df["ahead_of_teammate"] = (df["Position"] == df["team_best_position"]).astype(int)
    df["gap_to_teammate"] = df["GapToLeader"] - team["GapToLeader"].transform(lambda s: s.sum() - s) / df[
        "teammate_count"
    ].replace(0, np.nan)
    df.loc[df["teammate_count"] == 0, ["ahead_of_teammate", "gap_to_teammate"]] = np.nan
    return df


def lapped_state(df: pd.DataFrame) -> pd.DataFrame:
    """Being lapped is currently indistinguishable from being 180 seconds behind.

    The processor caps every gap at 180s, so a car three laps down and a car that just had a slow
    stop land on the same number.
    """
    df = df.copy()
    # The cap is a sentinel, not a measurement, so flag it rather than letting the model read
    # 180.0 as a distance. `cars_running` counts how many cars are classified on this lap, so a
    # position beyond the field is a car that has been lapped out of the running order.
    df["at_gap_cap"] = (df["GapToLeader"] >= GAP_CAP_S).astype(int)
    running = df.groupby(LAP)["DriverId"].transform("size")
    df["cars_running"] = running
    df["position_share"] = df["Position"] / running.replace(0, np.nan)
    df["is_lapped"] = ((df["GapToLeader"] >= GAP_CAP_S) | (df["position_share"] > 1.0)).astype(int)
    return df


# ---------- F3: the derivatives the snapshots are missing ----------


def gap_dynamics(df: pd.DataFrame) -> pd.DataFrame:
    """How the gaps are *moving*, which the model currently cannot see at all."""
    df = _sorted(df)
    by_driver = df.groupby(DRIVER, sort=False)
    for column, short in (("GapToAhead", "ahead"), ("GapToLeader", "leader"), ("GapToBehind", "behind")):
        for window in (1, 3):
            df[f"{short}_delta_{window}"] = by_driver[column].diff(window)
    # Negative delta means closing. Rate per lap over three laps, and laps to contact at it.
    rate = -df["ahead_delta_3"] / 3.0
    df["closing_rate_ahead"] = rate
    df["laps_to_catch_ahead"] = np.where(
        rate > 0.01, np.clip(df["GapToAhead"] / rate, 0, MAX_LAPS_TO_CATCH), MAX_LAPS_TO_CATCH
    )
    df["position_delta_3"] = by_driver["Position"].diff(3)
    df["pace_delta_3"] = by_driver["PaceRel3"].diff(3)
    return df


# ---------- F4: who is driving, and what they have done before ----------


def identity_and_history(df: pd.DataFrame) -> pd.DataFrame:
    """Driver and constructor identity, plus their record in *earlier* races only.

    The 23 contracted features contain no identity at all: the model sees "P3, eight seconds back,
    twelve laps on mediums" without knowing whether that is a four-time champion or a rookie. The
    only cross-race memory is TeamForm3, a three-race rolling mean of the team's finishing
    position. A multilevel study of 2014-2021 results attributes roughly 88% of the variance in
    race results to the constructor, so this is a large thing to be missing.

    Every rate below is a mean over the RECENT_RACES races strictly before the current one, so a
    race never contributes to its own features, and a debutant correctly has no record rather
    than a borrowed one.

    The window is what makes this usable. An expanding mean over all earlier races never forgets,
    and in a sport where the car is rebuilt every winter that is a bug, not a conservative
    choice: entering 2024 it scored Hamilton at a 0.333 win rate against an actual 0.083, and
    Norris and Piastri at 0.000 against an actual 0.167 and 0.083. Fed to a linear model those
    stale estimates pushed every lap of every race the wrong way, and F0+F4 finished 25% worse
    late than F0 alone. Shortening the window cannot fix the deeper limit, which is that the
    first races of a season are still judged on last season's car, but it bounds how long a
    result keeps counting.
    """
    df = df.copy()
    df["driver_id"] = df["DriverId"].astype("string").fillna("unknown")
    df["team_id"] = df["TeamId"].astype("string").fillna("unknown")

    # One row per driver-race carries that race's outcome; rates are built from those, not from
    # the lap rows, so a long race does not count more than a short one.
    per_entry = (
        df.groupby(RACE + ["driver_id", "team_id"], as_index=False)
        .agg(won=("won", "max"), podium=("podium", "max"), finish=("FinishPosition", "first"))
        .sort_values(RACE)
    )

    def recent(series: pd.Series) -> pd.Series:
        """Mean over the last RECENT_RACES races before this one, so the estimate can decay."""
        return series.shift(1).rolling(RECENT_RACES, min_periods=1).mean()

    for key, prefix in (("driver_id", "driver"), ("team_id", "team")):
        grouped = per_entry.groupby(key, sort=False)
        # Experience stays cumulative: it is a count of races, not an estimate of current pace,
        # and it is correctly monotone in a way a win rate is not.
        per_entry[f"{prefix}_races_so_far"] = grouped.cumcount()
        for label in ("won", "podium"):
            per_entry[f"{prefix}_{label}_rate"] = grouped[label].transform(recent)
        per_entry[f"{prefix}_mean_finish"] = grouped["finish"].transform(recent)

    carried = [c for c in per_entry.columns if c.startswith(("driver_", "team_")) and c not in ("driver_id", "team_id")]
    return df.merge(
        per_entry[RACE + ["driver_id", "team_id", *carried]], on=RACE + ["driver_id", "team_id"], how="left"
    )


# ---------- assembly ----------

SETS = {
    "F1": (neutral_state, pit_cost, field_strategy),
    "F2": (circuit_context, teammate_reference, lapped_state),
    "F3": (gap_dynamics,),
    "F4": (identity_and_history,),
    # The two halves of F4, so the damage it does can be attributed. They are built by the same
    # function and differ only in which of its columns reach the model: a tree takes driver_id
    # natively while a linear model one-hots it into 44, so "is it the one-hot?" cannot be
    # answered without separating the identity columns from the history ones.
    "F4H": (identity_and_history,),
    "F4I": (identity_and_history,),
}

ADDED = {
    "F1": [
        "is_neutral",
        "laps_since_neutral_start",
        "neutral_just_ended",
        "neutral_laps_so_far",
        "gap_to_leader_before_neutral",
        "gap_compression",
        "last_pit_cost",
        "last_pit_cost_vs_circuit",
        "laps_since_pit",
        "cars_ahead_owing_stop",
        "cars_behind_owing_stop",
        "tyre_age_delta_vs_ahead",
        "median_tyre_age_ahead",
        "cars_within_2s",
    ],
    "F2": [
        "circuit_median_gap_history",
        "gap_ahead_vs_circuit",
        "teammate_count",
        "ahead_of_teammate",
        "gap_to_teammate",
        "at_gap_cap",
        "is_lapped",
        "cars_running",
        "position_share",
    ],
    "F3": [
        "ahead_delta_1",
        "ahead_delta_3",
        "leader_delta_1",
        "leader_delta_3",
        "behind_delta_1",
        "behind_delta_3",
        "closing_rate_ahead",
        "laps_to_catch_ahead",
        "position_delta_3",
        "pace_delta_3",
    ],
    "F4": [
        "driver_id",
        "team_id",
        "driver_races_so_far",
        "driver_won_rate",
        "driver_podium_rate",
        "driver_mean_finish",
        "team_races_so_far",
        "team_won_rate",
        "team_podium_rate",
        "team_mean_finish",
    ],
}
CATEGORICAL = {"F2": ["circuit"], "F4": ["driver_id", "team_id"], "F4I": ["driver_id", "team_id"], "F4H": []}

# Derived rather than retyped: a column added to F4 later must land in exactly one half, and
# deriving them makes that automatic instead of leaving three lists to keep in step by hand.
ADDED["F4I"] = list(CATEGORICAL["F4"])
ADDED["F4H"] = [c for c in ADDED["F4"] if c not in CATEGORICAL["F4"]]


def build(df: pd.DataFrame, sets: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Apply the named feature sets. Returns the frame, the new numeric and categorical names."""
    unknown = [s for s in sets if s not in SETS]
    if unknown:
        raise ValueError(f"unknown feature set(s) {unknown}; available: {sorted(SETS)}")
    out = clean_gaps(df)
    for name in sets:
        for step in SETS[name]:
            out = step(out)
    numeric, categorical = [], []
    for name in sets:
        categorical += CATEGORICAL.get(name, [])
        numeric += [c for c in ADDED[name] if c not in CATEGORICAL.get(name, [])]
    return out, numeric, categorical
