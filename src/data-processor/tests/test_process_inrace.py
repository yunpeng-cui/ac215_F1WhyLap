"""Edge cases for process_inrace.py on small hand made races (no download needed).

Run: cd src/data-processor && uv run pytest
"""

import pandas as pd
import pytest
from process_inrace import process_race

DRIVERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def make_race(n_laps=10, pit_lap=5, compounds=("SOFT", "HARD")):
    """6 cars, AAA fastest. Everyone pits at the end of pit_lap and switches compounds[0] -> compounds[1]."""
    rows = []
    for i, code in enumerate(DRIVERS):
        lap_time = 90 + 0.2 * i
        t = 1000.0
        for lap in range(1, n_laps + 1):
            this_lap = lap_time + (20 if lap == pit_lap + 1 else 0)  # out lap is slower
            start, t = t, t + this_lap
            stint = 1 if lap <= pit_lap else 2
            rows.append(
                {
                    "DriverNumber": str(i + 1),
                    "Driver": code,
                    "LapNumber": float(lap),
                    "LapStartTime": start,
                    "Time": t,
                    "LapTime": this_lap,
                    "Stint": float(stint),
                    "Compound": compounds[stint - 1],
                    "TyreLife": float(lap if stint == 1 else lap - pit_lap),
                    "PitInTime": t - 5 if lap == pit_lap else None,
                    "PitOutTime": start + 5 if lap == pit_lap + 1 else None,
                    "TrackStatus": "1",
                    "IsAccurate": True,
                    "FastF1Generated": False,
                }
            )
    laps = pd.DataFrame(rows)
    laps["Position"] = laps.groupby("LapNumber")["Time"].rank().astype(float)
    results = pd.DataFrame(
        {
            "DriverNumber": [str(i + 1) for i in range(6)],
            "Abbreviation": DRIVERS,
            "DriverId": [c.lower() for c in DRIVERS],
            "TeamId": ["t1", "t1", "t2", "t2", "t3", "t3"],
            "Position": [1.0, 2, 3, 4, 5, 6],
            "GridPosition": [1.0, 2, 3, 4, 5, 6],
            "Laps": [float(n_laps)] * 6,
            "Status": ["Finished"] * 6,
        }
    )
    return laps, results


# Shortcuts: process the fake race as 2024 round 1; one driver's rows indexed by lap
def run(laps, results, **tables):
    df, report = process_race(2024, 1, laps, results, **tables)
    return df, report


def driver(df, code):
    return df[df["Driver"] == code].sort_values("LapNumber").set_index("LapNumber")


# Happy path: features, labels and stops come out right
def test_basic_race():
    laps, results = make_race()
    df, report = run(laps, results)
    assert not report["excluded"]
    assert len(df) == 60
    assert df.loc[df["won"] == 1, "Driver"].unique().tolist() == ["AAA"]
    assert df.loc[df["podium"] == 1, "Driver"].nunique() == 3
    a = driver(df, "AAA")
    assert a.loc[5, "PitThisLap"] == 1 and a.loc[6, "OutLap"] == 1
    assert a.loc[5, "Stops"] == 0 and a.loc[6, "Stops"] == 1
    assert a.loc[5, "OwesStop"] == 1 and a.loc[6, "OwesStop"] == 0
    assert (df["GapToLeader"] >= 0).all()
    assert a["GapToAhead"].isna().all()  # always leading
    assert df["LapsRemaining"].min() == 0 and df["RaceProgress"].max() == 1


# FastF1's fake 'retired on this lap' rows are removed
def test_generated_retirement_lap_is_dropped():
    laps, results = make_race()
    # CCC retires on lap 4: FastF1 keeps a fake, never completed lap 4 and nothing after
    laps = laps[~((laps["Driver"] == "CCC") & (laps["LapNumber"] >= 4))]
    fake = laps[(laps["Driver"] == "CCC") & (laps["LapNumber"] == 3)].assign(
        LapNumber=4.0, Position=None, LapTime=None, FastF1Generated=True
    )
    laps = pd.concat([laps, fake])
    df, report = run(laps, results)
    assert report["generated_rows_dropped"] == 1
    assert driver(df, "CCC").index.max() == 3


# Grid 0 (pit lane start) -> back of the grid + flag
def test_pit_lane_start_goes_to_back_of_grid():
    laps, results = make_race()
    results.loc[results["Abbreviation"] == "EEE", "GridPosition"] = 0
    df, _ = run(laps, results)
    e = driver(df, "EEE")
    assert e["GridPosition"].iloc[0] == 6 and e["PitLaneStart"].iloc[0] == 1


# Free tyre change under red flag is not counted as a stop
def test_red_flag_tyre_change_is_not_a_stop():
    laps, results = make_race()
    laps.loc[laps["LapNumber"] == 5, "TrackStatus"] = "15"
    laps["PitInTime"], laps["PitOutTime"] = None, None  # cars change tyres in the pit lane queue, no pit stop
    df, report = run(laps, results)
    a = driver(df, "AAA")
    assert a["Stops"].max() == 0
    assert a.loc[6, "OwesStop"] == 0  # the free tyre change still counts for the two compound rule
    assert report["red_flag_tyre_changes"] == 6
    assert a.loc[5, "is_red"] == 1 and a.loc[4, "is_red"] == 0


# Drive-through: PitThisLap = 1 but no new stint
def test_drive_through_is_pit_but_not_tyre_stop():
    laps, results = make_race()
    drive_through = (laps["Driver"] == "BBB") & (laps["LapNumber"] == 3)
    laps.loc[drive_through, "PitInTime"] = laps.loc[drive_through, "Time"] - 5
    df, _ = run(laps, results)
    b = driver(df, "BBB")
    assert b.loc[3, "PitThisLap"] == 1 and b.loc[3, "Stops"] == 0


# 2018 names (ULTRASOFT ...) map to SOFT / MEDIUM / HARD
def test_old_compound_names_are_mapped():
    laps, results = make_race(compounds=("ULTRASOFT", "SOFT"))
    laps.loc[(laps["Driver"] == "BBB") & (laps["Stint"] == 1), "Compound"] = "SUPERSOFT"
    df, report = run(laps, results)
    assert report["compound_mapping"] == "exact"
    assert driver(df, "AAA").loc[1, "Compound"] == "SOFT"
    assert driver(df, "BBB").loc[1, "Compound"] == "MEDIUM"
    assert driver(df, "AAA").loc[6, "Compound"] == "HARD"


# Unknown compound filled from the same tyre stint
def test_missing_compound_filled_from_same_stint():
    laps, results = make_race()
    laps.loc[(laps["Driver"] == "AAA") & (laps["LapNumber"] == 2), "Compound"] = None
    df, _ = run(laps, results)
    assert driver(df, "AAA").loc[2, "Compound"] == "SOFT"


# After wet tyres, OwesStop is 0
def test_wet_tyres_remove_two_compound_rule():
    laps, results = make_race(compounds=("INTERMEDIATE", "INTERMEDIATE"))
    df, _ = run(laps, results)
    assert (df["OwesStop"] == 0).all()


# Missing TyreLife counted from the stint start
def test_missing_tyre_life_counted_within_stint():
    laps, results = make_race()
    laps.loc[(laps["Driver"] == "AAA") & (laps["LapNumber"].isin([2, 3])), "TyreLife"] = None
    df, report = run(laps, results)
    assert driver(df, "AAA").loc[[2, 3], "TyreLife"].tolist() == [2, 3]
    assert report["tyre_life_filled"] == 2


# Leakage check: changing a later lap does not change earlier pace
def test_pace_never_uses_future_laps():
    laps, results = make_race()
    before, _ = run(laps, results)
    laps.loc[(laps["Driver"] == "AAA") & (laps["LapNumber"] >= 8), "LapTime"] += 5
    after, _ = run(laps, results)
    early = lambda d: driver(d, "AAA").loc[:7, "PaceRel3"]  # noqa: E731
    pd.testing.assert_series_equal(early(before), early(after))


# Safety car laps are not clean laps for pace
def test_pace_ignores_safety_car_laps():
    laps, results = make_race()
    laps.loc[laps["LapNumber"] == 3, "TrackStatus"] = "14"
    laps.loc[laps["LapNumber"] == 3, "LapTime"] += 30
    laps.loc[(laps["Driver"] == "AAA") & (laps["LapNumber"] == 4), "LapTime"] -= 1  # pace changes after the SC
    df, _ = run(laps, results)
    a = driver(df, "AAA")
    assert not a.loc[3, "is_clean"]
    assert a.loc[3, "PaceRel3"] == a.loc[2, "PaceRel3"]  # carried over from the past, SC lap not used
    assert a.loc[4, "PaceRel3"] < a.loc[3, "PaceRel3"]


# Track status table wins over the per-lap TrackStatus fallback
def test_track_status_table_is_preferred():
    laps, results = make_race()
    leader_lap4_end = laps[(laps["Driver"] == "AAA") & (laps["LapNumber"] == 4)]["Time"].iloc[0]
    track_status = pd.DataFrame({"Time": [0.0, leader_lap4_end - 10, leader_lap4_end + 5], "Status": ["1", "4", "1"]})
    df, report = run(laps, results, track_status=track_status)
    assert report["track_status_source"] == "track_status table"
    a = driver(df, "AAA")
    assert a.loc[4, "is_sc"] == 1 and a.loc[5, "is_sc"] == 1 and a.loc[3, "is_sc"] == 0 and a.loc[6, "is_sc"] == 0


# Scheduled distance comes from event.TotalLaps
def test_scheduled_laps_from_event_table():
    laps, results = make_race()
    df, report = run(laps, results, event=pd.DataFrame({"TotalLaps": [12], "EventName": ["Test GP"]}))
    assert report["total_laps_source"] == "event.TotalLaps"
    assert driver(df, "AAA").loc[10, "LapsRemaining"] == 2
    assert df["EventName"].iloc[0] == "Test GP"


# Exclusion gates: too short, behind SC, bad result, missing column
def test_race_too_short_is_excluded():
    laps, results = make_race()
    df, report = run(laps, results, event=pd.DataFrame({"TotalLaps": [44]}))
    assert df is None and report["excluded"] and "laps run" in report["reason"]


def test_race_behind_safety_car_is_excluded():
    laps, results = make_race()
    laps["TrackStatus"] = "4"
    df, report = run(laps, results)
    assert df is None and "green flag" in report["reason"]


def test_result_without_winner_is_excluded():
    laps, results = make_race()
    results["Position"] = None
    df, report = run(laps, results)
    assert df is None and "winner" in report["reason"]


def test_missing_required_column_is_excluded():
    laps, results = make_race()
    df, report = run(laps.drop(columns="Stint"), results)
    assert df is None and "Stint" in report["reason"]


# Duplicates removed; broken positions rebuilt from crossing order
def test_duplicate_rows_dropped_and_broken_positions_rebuilt():
    laps, results = make_race()
    laps = pd.concat([laps, laps.iloc[[0]]])
    laps.loc[laps["LapNumber"] == 7, "Position"] = 1  # every car "P1" on lap 7
    df, report = run(laps, results)
    assert report["duplicate_rows_dropped"] == 1
    assert report["laps_position_rebuilt"] == 1
    lap7 = df[df["LapNumber"] == 7].sort_values("Position")
    assert lap7["Driver"].tolist() == DRIVERS


# Weather join uses past readings only, max 5 minutes old
def test_weather_only_from_the_past_and_not_too_old():
    laps, results = make_race()
    # AAA finishes lap 1 at 1090 s: the 1095 s reading is in the future for that lap
    weather = pd.DataFrame({"Time": [900.0, 1095.0], "TrackTemp": [30.0, 40.0], "Rainfall": [False, True]})
    df, report = run(laps, results, weather=weather)
    a = driver(df, "AAA")
    assert a.loc[1, "TrackTemp"] == 30 and a.loc[1, "Rainfall"] == 0
    assert a.loc[2, "TrackTemp"] == 40
    assert pd.isna(a.loc[10, "TrackTemp"])  # last reading 805 s old: too old


# Gaps capped at GAP_CAP_S (red flag / garage artifacts)
def test_huge_gaps_are_capped():
    laps, results = make_race()
    # FFF spends 30 minutes in the garage after lap 4 (a red flag between cars looks the same)
    stuck = (laps["Driver"] == "FFF") & (laps["LapNumber"] >= 5)
    laps.loc[stuck, "Time"] += 1800
    laps.loc[stuck, "LapStartTime"] += 1800
    laps["Position"] = laps.groupby("LapNumber")["Time"].rank().astype(float)
    df, report = run(laps, results)
    f = driver(df, "FFF")
    assert f.loc[4, "GapToLeader"] < 10
    assert f.loc[5, "GapToLeader"] == 180 and f.loc[5, "GapToAhead"] == 180
    assert driver(df, "EEE").loc[5, "GapToBehind"] == 180
    assert report["gaps_capped"] > 0


# TyreLife never below 1 when early laps are missing
def test_tyre_life_never_below_one_when_first_laps_missing():
    laps, results = make_race()
    # tyre data only starts on lap 3, counting from 1 again (2018 Hungary, Miami 2025)
    a = laps["Driver"] == "AAA"
    laps.loc[a & (laps["LapNumber"] <= 2), ["Stint", "Compound", "TyreLife"]] = None
    laps.loc[a & laps["LapNumber"].between(3, 5), "TyreLife"] = [1.0, 2.0, 3.0]
    df, report = run(laps, results)
    assert (df["TyreLife"] >= 1).all()
    assert not report["excluded"]  # 2 laps of 60 rows missing is fine


# Too much missing tyre data -> race excluded
def test_race_with_too_much_missing_tyre_data_is_excluded():
    laps, results = make_race()
    laps.loc[laps["LapNumber"] <= 3, ["Stint", "Compound", "TyreLife"]] = None  # 30% of rows
    df, report = run(laps, results)
    assert df is None and "tyre data" in report["reason"]


# QualiGapPct uses Q1 only and is capped at 7%
def test_quali_gap_uses_q1_only_and_is_capped():
    laps, results = make_race()
    quali = pd.DataFrame(
        {
            "DriverNumber": [str(i + 1) for i in range(6)],
            "Q1": [80.0, 80.4, 80.8, 81.0, 81.2, 100.0],  # FFF only set a very slow lap
            "Q2": [79.0, 79.5, 80.0, None, None, None],
            "Q3": [95.0, 96.0, None, None, None, None],  # Q3 was wet: must not matter
        }
    )
    df, report = run(laps, results, quali=quali)
    gap = df.drop_duplicates("Driver").set_index("Driver")["QualiGapPct"]
    assert gap["AAA"] == 0
    assert round(gap["BBB"], 3) == 0.5
    assert gap["FFF"] == 7


def test_pit_lane_time_is_stitched_across_the_lap_boundary():
    """The car enters the pit lane on the in-lap and leaves on the next one, so the duration
    only exists as a pair. In the fixture the stop starts 5s before the end of lap 5 and the
    car rejoins 5s into lap 6, so the lane time is those two pieces of the two laps."""
    laps, results = make_race(n_laps=10, pit_lap=5)
    df, report = run(laps, results)
    one = driver(df, "AAA")
    assert one.loc[5, "PitThisLap"] == 1
    assert one.loc[5, "PitLaneTime"] == pytest.approx(10.0)
    assert report["pit_stops"] == 6
    assert report["pit_lane_time_missing"] == 0


def test_pit_lane_time_is_absent_on_laps_without_a_stop():
    laps, results = make_race(n_laps=10, pit_lap=5)
    df, _ = run(laps, results)
    one = driver(df, "AAA")
    assert pd.isna(one.loc[4, "PitLaneTime"]) and pd.isna(one.loc[6, "PitLaneTime"])


def test_a_car_that_pits_and_never_rejoins_has_no_lane_time():
    """Retiring in the pits leaves an in-lap with no matching out-lap. It must come back empty
    rather than as a number stitched to some later, unrelated lap."""
    laps, results = make_race(n_laps=10, pit_lap=5)
    laps = laps[~((laps.Driver == "AAA") & (laps.LapNumber > 5))]
    df, report = run(laps, results)
    one = driver(df, "AAA")
    assert pd.isna(one.loc[5, "PitLaneTime"])
    assert report["pit_lane_time_missing"] == 1


def test_a_red_flag_stoppage_does_not_become_a_two_hour_pit_stop():
    """Cars sit in the pit lane for the length of a red flag. Treating that as the stop would
    put an hour-long outlier into the feature."""
    laps, results = make_race(n_laps=10, pit_lap=5)
    out_lap = (laps.Driver == "AAA") & (laps.LapNumber == 6)
    laps.loc[out_lap, "PitOutTime"] = laps.loc[out_lap, "PitOutTime"] + 3600
    df, _ = run(laps, results)
    assert pd.isna(driver(df, "AAA").loc[5, "PitLaneTime"])


def test_a_slow_stop_is_distinguishable_from_a_clean_one():
    laps, results = make_race(n_laps=10, pit_lap=5)
    slow = (laps.Driver == "BBB") & (laps.LapNumber == 6)
    laps.loc[slow, "PitOutTime"] = laps.loc[slow, "PitOutTime"] + 4.0
    df, _ = run(laps, results)
    assert driver(df, "BBB").loc[5, "PitLaneTime"] - driver(df, "AAA").loc[5, "PitLaneTime"] == pytest.approx(4.0)
