"""Mapping tests for the OpenF1 collector. No network: every builder takes DataFrames."""

import pandas as pd
import pytest
from collect_openf1 import (
    build_event,
    build_laps,
    build_quali,
    build_results,
    build_track_status,
    build_weather,
    car_number,
    position_at,
    round_for_start,
    stint_columns,
)

START = pd.Timestamp("2026-10-25T19:00:00Z")

# OpenF1's per-session driver list: the only trustworthy source of the car number used in a race.
DRIVERS_2025 = pd.DataFrame(
    [
        {"driver_number": 4, "name_acronym": "NOR"},
        {"driver_number": 1, "name_acronym": "VER"},
        {"driver_number": 16, "name_acronym": "LEC"},
    ]
)


def at(seconds: float) -> str:
    return (START + pd.to_timedelta(seconds, unit="s")).isoformat()


# ---------- join key ----------


def test_car_numbers_from_both_sources_match():
    """Ergast sends numbers as ints, OpenF1 sometimes as strings; the join key must agree."""
    openf1 = car_number(pd.Series([1, 16, 81]))
    ergast = car_number(pd.Series(["1", "16", " 81 "]))
    assert list(openf1) == list(ergast) == ["1", "16", "81"]


def test_car_number_keeps_missing_as_missing():
    assert car_number(pd.Series([None, "abc"])).isna().all()


# ---------- results and qualifying ----------


def test_results_use_official_grid_not_first_lap_position():
    ergast = pd.DataFrame(
        [
            {
                "driverId": "max_verstappen",
                "driverNumber": 1,
                "driverCode": "VER",
                "constructorId": "red_bull",
                "constructorName": "Red Bull",
                "position": 1,
                "grid": 5,
                "status": "Finished",
                "laps": 56,
            },
        ]
    )
    out = build_results(ergast, DRIVERS_2025, 2025, 1)
    assert out.loc[0, "GridPosition"] == 5  # a grid penalty is already applied by Ergast
    assert out.loc[0, "DriverId"] == "max_verstappen"
    assert out.loc[0, "TeamId"] == "red_bull"
    assert out.loc[0, "DriverNumber"] == "1"


def test_car_number_comes_from_the_race_not_from_ergasts_current_number():
    """Ergast reports a driver's number TODAY. Pulling 2025 results in 2026 labels Verstappen 3
    and Norris 1, so joining on Ergast's number silently attaches results to the wrong car."""
    ergast = pd.DataFrame(
        [
            {
                "driverId": "max_verstappen",
                "driverNumber": 3,
                "driverCode": "VER",
                "constructorId": "red_bull",
                "constructorName": "Red Bull",
                "position": 2,
                "grid": 3,
                "status": "Finished",
                "laps": 57,
            },
            {
                "driverId": "norris",
                "driverNumber": 1,
                "driverCode": "NOR",
                "constructorId": "mclaren",
                "constructorName": "McLaren",
                "position": 1,
                "grid": 1,
                "status": "Finished",
                "laps": 57,
            },
        ]
    )
    out = build_results(ergast, DRIVERS_2025, 2025, 1).set_index("DriverId")
    assert out.loc["max_verstappen", "DriverNumber"] == "1"  # VER raced as 1 in 2025, not 3
    assert out.loc["norris", "DriverNumber"] == "4"  # NOR raced as 4 in 2025, not 1


def test_unknown_code_keeps_the_ergast_number_instead_of_dropping_the_driver():
    ergast = pd.DataFrame(
        [
            {
                "driverId": "newcomer",
                "driverNumber": 99,
                "driverCode": "NEW",
                "constructorId": "t",
                "constructorName": "T",
                "position": 15,
                "grid": 15,
                "status": "Finished",
                "laps": 56,
            }
        ]
    )
    assert build_results(ergast, DRIVERS_2025, 2025, 1).loc[0, "DriverNumber"] == "99"


def test_pit_lane_start_is_preserved_as_grid_zero():
    """The processor reads grid 0 as a pit lane start; it must survive the mapping."""
    ergast = pd.DataFrame(
        [
            {
                "driverId": "x",
                "driverNumber": 16,
                "driverCode": "LEC",
                "constructorId": "t",
                "constructorName": "T",
                "position": 12,
                "grid": 0,
                "status": "Finished",
                "laps": 56,
            }
        ]
    )
    assert build_results(ergast, DRIVERS_2025, 2025, 1).loc[0, "GridPosition"] == 0


def test_quali_times_become_seconds():
    ergast = pd.DataFrame(
        [
            {
                "driverNumber": 4,
                "driverCode": "NOR",
                "position": 1,
                "Q1": pd.to_timedelta(82.824, unit="s"),
                "Q2": pd.to_timedelta(81.5, unit="s"),
                "Q3": pd.NaT,
            }
        ]
    )
    out = build_quali(ergast, DRIVERS_2025, 2025, 1)
    assert out.loc[0, "Q1"] == pytest.approx(82.824)
    assert out.loc[0, "Q2"] == pytest.approx(81.5)
    assert pd.isna(out.loc[0, "Q3"])


def test_a_session_nobody_set_a_time_in_does_not_crash():
    """Every driver eliminated in Q1 leaves Q2/Q3 all-NaT, which pandas types as datetime, not
    timedelta. Converting that naively raises and would lose the whole race."""
    ergast = pd.DataFrame(
        [
            {
                "driverNumber": 4,
                "driverCode": "NOR",
                "position": 1,
                "Q1": pd.to_timedelta(82.8, unit="s"),
                "Q2": pd.NaT,
                "Q3": pd.NaT,
            }
        ]
    )
    out = build_quali(ergast, DRIVERS_2025, 2025, 1)
    assert out.loc[0, "Q1"] == pytest.approx(82.8)
    assert out["Q2"].isna().all() and out["Q3"].isna().all()


def test_quali_missing_entirely_still_returns_the_q1_column():
    """process_inrace checks for a Q1 column and falls back cleanly when it is empty."""
    out = build_quali(pd.DataFrame(), DRIVERS_2025, 2025, 1)
    assert "Q1" in out.columns and out.empty


# ---------- stints and tyres ----------


def test_overlapping_stint_ranges_keep_the_pit_lap_on_the_old_tyres():
    """OpenF1 publishes a stop on lap 3 as stint 1 = laps 1..3 AND stint 2 = laps 3..5. The car
    ran lap 3 on the old set and only left the pits on lap 4, which is what FastF1 records.
    Following the raw ranges moves the in-lap onto the new compound with a tyre age of 1."""
    laps = pd.DataFrame({"DriverNumber": ["1"] * 5, "LapNumber": [1, 2, 3, 4, 5]})
    stints = pd.DataFrame(
        [
            {
                "driver_number": 1,
                "stint_number": 1,
                "lap_start": 1,
                "lap_end": 3,
                "compound": "SOFT",
                "tyre_age_at_start": 0,
            },
            {
                "driver_number": 1,
                "stint_number": 2,
                "lap_start": 3,
                "lap_end": 5,
                "compound": "HARD",
                "tyre_age_at_start": 0,
            },
        ]
    )
    out = stint_columns(laps, stints)
    assert list(out["Compound"]) == ["SOFT", "SOFT", "SOFT", "HARD", "HARD"]
    assert list(out["Stint"]) == [1, 1, 1, 2, 2]
    assert list(out["TyreLife"]) == [1, 2, 3, 1, 2]


def test_tyre_life_carries_a_scrubbed_sets_age():
    laps = pd.DataFrame({"DriverNumber": ["1"] * 4, "LapNumber": [1, 2, 3, 4]})
    stints = pd.DataFrame(
        [
            {
                "driver_number": 1,
                "stint_number": 1,
                "lap_start": 1,
                "lap_end": 2,
                "compound": "SOFT",
                "tyre_age_at_start": 0,
            },
            {
                "driver_number": 1,
                "stint_number": 2,
                "lap_start": 2,
                "lap_end": 4,
                "compound": "HARD",
                "tyre_age_at_start": 5,
            },
        ]
    )
    out = stint_columns(laps, stints)
    assert list(out["TyreLife"]) == [1, 2, 6, 7]  # fresh set starts at 1, scrubbed set carries its age
    assert list(out["Compound"]) == ["SOFT", "SOFT", "HARD", "HARD"]


def test_already_adjacent_ranges_are_left_alone():
    """OpenF1 is not consistent: some stints overlap on the pit lap, others are already adjacent
    (1..1 then 2..12). Shifting every later stint by one would punch a hole at lap 2."""
    laps = pd.DataFrame({"DriverNumber": ["43"] * 4, "LapNumber": [1, 2, 3, 4]})
    stints = pd.DataFrame(
        [
            {
                "driver_number": 43,
                "stint_number": 1,
                "lap_start": 1,
                "lap_end": 1,
                "compound": "INTERMEDIATE",
                "tyre_age_at_start": 0,
            },
            {
                "driver_number": 43,
                "stint_number": 2,
                "lap_start": 2,
                "lap_end": 4,
                "compound": "MEDIUM",
                "tyre_age_at_start": 0,
            },
        ]
    )
    out = stint_columns(laps, stints)
    assert not out["Compound"].isna().any()
    assert list(out["Compound"]) == ["INTERMEDIATE", "MEDIUM", "MEDIUM", "MEDIUM"]
    assert list(out["TyreLife"]) == [1, 1, 2, 3]


def test_each_driver_gets_their_own_opening_stint():
    laps = pd.DataFrame({"DriverNumber": ["1", "1", "16", "16"], "LapNumber": [1, 2, 1, 2]})
    stints = pd.DataFrame(
        [
            {
                "driver_number": 1,
                "stint_number": 1,
                "lap_start": 1,
                "lap_end": 2,
                "compound": "SOFT",
                "tyre_age_at_start": 0,
            },
            {
                "driver_number": 16,
                "stint_number": 1,
                "lap_start": 1,
                "lap_end": 2,
                "compound": "HARD",
                "tyre_age_at_start": 0,
            },
        ]
    )
    out = stint_columns(laps, stints)
    assert list(out["Compound"]) == ["SOFT", "SOFT", "HARD", "HARD"]
    assert list(out["TyreLife"]) == [1, 2, 1, 2]


def test_missing_tyre_age_is_treated_as_fresh():
    laps = pd.DataFrame({"DriverNumber": ["1"], "LapNumber": [1]})
    stints = pd.DataFrame(
        [
            {
                "driver_number": 1,
                "stint_number": 1,
                "lap_start": 1,
                "lap_end": 1,
                "compound": "MEDIUM",
                "tyre_age_at_start": None,
            }
        ]
    )
    assert stint_columns(laps, stints).loc[0, "TyreLife"] == 1


def test_no_stint_data_leaves_columns_empty_instead_of_guessing():
    laps = pd.DataFrame({"DriverNumber": ["1"], "LapNumber": [1]})
    out = stint_columns(laps, pd.DataFrame())
    assert out["Compound"].isna().all() and out["TyreLife"].isna().all()


# ---------- position: the change log must never look ahead ----------


def test_position_is_carried_forward_from_the_last_change():
    laps = pd.DataFrame({"DriverNumber": ["1", "1", "1"], "Time": [100.0, 200.0, 300.0]})
    positions = pd.DataFrame(
        [{"driver_number": 1, "date": at(0), "position": 5}, {"driver_number": 1, "date": at(150), "position": 3}]
    )
    assert list(position_at(laps, positions, START)) == [5, 3, 3]


def test_position_never_uses_a_change_that_happens_later():
    """A pass on lap 3 must not change the position recorded for laps 1 and 2."""
    laps = pd.DataFrame({"DriverNumber": ["1", "1"], "Time": [100.0, 200.0]})
    positions = pd.DataFrame(
        [{"driver_number": 1, "date": at(50), "position": 8}, {"driver_number": 1, "date": at(250), "position": 2}]
    )
    assert list(position_at(laps, positions, START)) == [8, 8]


def test_position_keeps_drivers_apart():
    laps = pd.DataFrame({"DriverNumber": ["1", "16"], "Time": [100.0, 100.0]})
    positions = pd.DataFrame(
        [{"driver_number": 1, "date": at(0), "position": 1}, {"driver_number": 16, "date": at(0), "position": 2}]
    )
    assert list(position_at(laps, positions, START)) == [1, 2]


def test_position_before_any_record_is_missing_not_zero():
    laps = pd.DataFrame({"DriverNumber": ["1"], "Time": [10.0]})
    positions = pd.DataFrame([{"driver_number": 1, "date": at(500), "position": 4}])
    assert position_at(laps, positions, START).isna().all()


# ---------- track status ----------


def test_virtual_and_full_safety_car_get_different_codes():
    control = pd.DataFrame(
        [
            {"date": at(10), "category": "SafetyCar", "message": "VSC DEPLOYED", "flag": None, "scope": None},
            {"date": at(20), "category": "SafetyCar", "message": "VSC ENDING", "flag": None, "scope": None},
            {"date": at(30), "category": "SafetyCar", "message": "SAFETY CAR DEPLOYED", "flag": None, "scope": None},
        ]
    )
    assert list(build_track_status(control, START, 2026, 18)["Status"]) == ["6", "7", "4"]


def test_a_safety_car_coming_in_turns_the_track_green_again():
    """'SAFETY CAR IN THIS LAP' ends the period. Treating it as another deployment doubles the
    number of safety car laps the processor sees."""
    control = pd.DataFrame(
        [
            {"date": at(10), "category": "SafetyCar", "message": "SAFETY CAR DEPLOYED", "flag": None, "scope": None},
            {"date": at(20), "category": "SafetyCar", "message": "SAFETY CAR IN THIS LAP", "flag": None, "scope": None},
        ]
    )
    assert list(build_track_status(control, START, 2026, 18)["Status"]) == ["4", "1"]


def test_safety_car_through_the_pit_lane_is_not_a_state_change():
    control = pd.DataFrame(
        [
            {
                "date": at(10),
                "category": "SafetyCar",
                "message": "SAFETY CAR THROUGH THE PIT LANE",
                "flag": None,
                "scope": None,
            }
        ]
    )
    assert build_track_status(control, START, 2026, 18).empty


def test_a_missing_scope_is_treated_as_track_wide():
    """pandas sends a missing scope as NaN, and NaN is truthy: `str(scope or "")` yields "nan",
    which matches no branch and silently drops every yellow flag in the race."""
    control = pd.DataFrame(
        [
            {"date": at(10), "category": "Flag", "message": "YELLOW", "flag": "YELLOW", "scope": float("nan")},
            {"date": at(20), "category": "Flag", "message": "CLEAR", "flag": "CLEAR", "scope": None},
        ]
    )
    assert list(build_track_status(control, START, 2026, 18)["Status"]) == ["2", "1"]


def test_blue_and_chequered_flags_are_not_track_status():
    """49 of 104 flag messages in a real race are blue flags for lapped cars."""
    control = pd.DataFrame(
        [
            {"date": at(10), "category": "Flag", "message": "BLUE FLAG FOR CAR 5", "flag": "BLUE", "scope": "Driver"},
            {"date": at(20), "category": "Flag", "message": "CHEQUERED FLAG", "flag": "CHEQUERED", "scope": "Track"},
            {"date": at(30), "category": "Flag", "message": "RED FLAG", "flag": "RED", "scope": "Track"},
        ]
    )
    assert list(build_track_status(control, START, 2026, 18)["Status"]) == ["5"]


def test_sector_yellow_is_not_a_track_wide_yellow():
    control = pd.DataFrame(
        [
            {
                "date": at(10),
                "category": "Flag",
                "message": "YELLOW IN TRACK SECTOR 3",
                "flag": "YELLOW",
                "scope": "Sector",
            },
            {"date": at(20), "category": "Flag", "message": "YELLOW", "flag": "YELLOW", "scope": "Track"},
        ]
    )
    assert list(build_track_status(control, START, 2026, 18)["Status"]) == ["2"]


def test_track_status_times_share_the_session_clock_with_laps():
    control = pd.DataFrame([{"date": at(125), "category": "Flag", "message": "RED", "flag": "RED", "scope": "Track"}])
    assert build_track_status(control, START, 2026, 18).loc[0, "Time"] == pytest.approx(125.0)


def test_empty_race_control_gives_an_empty_but_typed_table():
    out = build_track_status(pd.DataFrame(), START, 2026, 18)
    assert out.empty and {"Time", "Status", "Season", "Round"} <= set(out.columns)


# ---------- laps ----------


def _laps_fixture():
    return pd.DataFrame(
        [
            {"driver_number": 1, "lap_number": 1, "lap_duration": 95.0, "date_start": at(0), "is_pit_out_lap": False},
            {"driver_number": 1, "lap_number": 2, "lap_duration": 90.0, "date_start": at(95), "is_pit_out_lap": False},
            {"driver_number": 1, "lap_number": 3, "lap_duration": 120.0, "date_start": at(185), "is_pit_out_lap": True},
        ]
    )


def test_lap_time_is_the_moment_the_car_crossed_the_line():
    """FastF1's Time is the end of the lap; gaps are differences of this column."""
    out = build_laps(_laps_fixture(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), START, 2026, 18)
    assert list(out["Time"]) == [95.0, 185.0, 305.0]
    assert list(out["LapStartTime"]) == [0.0, 95.0, 185.0]


def test_pit_in_is_attached_to_the_lap_the_car_came_in_on():
    pits = pd.DataFrame([{"driver_number": 1, "lap_number": 2, "date": at(180), "pit_duration": 22.0}])
    out = build_laps(_laps_fixture(), pd.DataFrame(), pits, pd.DataFrame(), pd.DataFrame(), START, 2026, 18)
    assert pd.isna(out.loc[0, "PitInTime"])
    assert out.loc[1, "PitInTime"] == pytest.approx(180.0)
    assert pd.isna(out.loc[2, "PitInTime"])


def test_out_lap_is_flagged_from_is_pit_out_lap():
    out = build_laps(_laps_fixture(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), START, 2026, 18)
    assert pd.isna(out.loc[1, "PitOutTime"]) and out.loc[2, "PitOutTime"] == pytest.approx(185.0)


def test_laps_expose_every_column_the_processor_requires():
    required = {"DriverNumber", "LapNumber", "Time", "LapTime", "Position", "Stint", "Compound", "TyreLife"}
    out = build_laps(_laps_fixture(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), START, 2026, 18)
    assert required <= set(out.columns)


def test_rows_without_a_lap_number_are_dropped():
    bad = pd.DataFrame(
        [{"driver_number": 1, "lap_number": None, "lap_duration": 90.0, "date_start": at(0), "is_pit_out_lap": False}]
    )
    assert build_laps(bad, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), START, 2026, 18).empty


# ---------- weather and event ----------


def test_weather_keeps_the_two_columns_the_model_uses():
    weather = pd.DataFrame(
        [
            {
                "date": at(60),
                "track_temperature": 41.2,
                "rainfall": 0,
                "air_temperature": 24.0,
                "humidity": 30,
                "pressure": 1010,
                "wind_direction": 180,
                "wind_speed": 2.1,
            }
        ]
    )
    out = build_weather(weather, START, 2026, 18)
    assert out.loc[0, "TrackTemp"] == pytest.approx(41.2)
    assert out.loc[0, "Rainfall"] == 0
    assert out.loc[0, "Time"] == pytest.approx(60.0)


def test_event_leaves_total_laps_empty_so_the_processor_records_its_fallback():
    session = {
        "meeting_name": "United States Grand Prix",
        "country_name": "United States",
        "circuit_short_name": "Austin",
        "date_start": START.isoformat(),
    }
    out = build_event(session, "United States Grand Prix", 2026, 18)
    assert pd.isna(out.loc[0, "TotalLaps"])
    assert out.loc[0, "EventName"] == "United States Grand Prix"


# ---- refusing degraded upstream data ----


def _laps(drivers: int, laps_each: int, distance: int) -> pd.DataFrame:
    return pd.DataFrame(
        [{"driver_number": d, "lap_number": lap} for d in range(1, drivers + 1) for lap in range(1, laps_each + 1)]
        + [{"driver_number": 1, "lap_number": distance}]
    )


def test_a_complete_race_passes_the_coverage_check():
    from collect_openf1 import check_lap_coverage

    check_lap_coverage(_laps(20, 55, 56), 2026, 1)  # does not raise


def test_a_race_that_came_back_as_a_fragment_is_refused():
    """Melbourne 2026 returned 45 lap rows for 22 drivers over 58 laps, repeatedly. Saving that
    silently is how a race quietly shrinks from 960 rows to 20 without anything reporting an error."""
    from collect_openf1 import OpenF1Error, check_lap_coverage

    with pytest.raises(OpenF1Error, match="incomplete"):
        check_lap_coverage(_laps(22, 2, 58), 2026, 1)


def test_an_empty_laps_table_is_refused():
    from collect_openf1 import OpenF1Error, check_lap_coverage

    with pytest.raises(OpenF1Error, match="empty"):
        check_lap_coverage(pd.DataFrame(), 2026, 1)


def test_retirements_do_not_trip_the_check():
    """Half the field retiring still leaves a legitimate race."""
    from collect_openf1 import check_lap_coverage

    rows = pd.concat([_laps(11, 56, 56), _laps(11, 30, 56)], ignore_index=True)
    check_lap_coverage(rows, 2026, 1)


# The 2024 calendar as Ergast gives it, around the one race whose date the two sources disagree
# about. Real values: Las Vegas is round 22 and Ergast dates it 2024-11-23, while OpenF1's
# `date_start` for the same session (key 9644) is 2024-11-24, because a 22:00 local start in
# UTC-8 lands after midnight UTC.
LATE_2024 = {
    "2024-11-03": 21,  # Sao Paulo
    "2024-11-23": 22,  # Las Vegas - the local date, not the UTC one
    "2024-12-01": 23,  # Qatar
    "2024-12-08": 24,  # Abu Dhabi
}


def test_round_for_start_matches_an_ordinary_race_on_its_own_date():
    assert round_for_start(LATE_2024, "2024-12-01") == 23


def test_round_for_start_finds_las_vegas_across_the_utc_midnight_roll():
    # The regression this function exists for: an exact lookup returns None here, and the 2024
    # backfill then produced 23 races without reporting that it had skipped one.
    assert LATE_2024.get("2024-11-24") is None
    assert round_for_start(LATE_2024, "2024-11-24") == 22


def test_round_for_start_does_not_invent_a_round_for_a_non_championship_event():
    # OpenF1 carries sessions Ergast's calendar does not (2026 Sakhir, Jeddah). Those must stay
    # unmatched, or their laps get paired with another race's classification.
    assert round_for_start(LATE_2024, "2024-07-14") is None


def test_round_for_start_never_reaches_back_more_than_one_day():
    # Two days back from Qatar is empty, and must not fall through to Las Vegas.
    assert round_for_start(LATE_2024, "2024-11-25") is None


def test_round_for_start_tolerates_a_session_with_no_usable_date():
    # `date_start` missing or malformed arrives here as "" or a truncated string.
    assert round_for_start(LATE_2024, "") is None
    assert round_for_start(LATE_2024, "not-a-date") is None
