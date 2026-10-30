"""Tests for turning race control messages into per-lap counts."""

import pandas as pd
import pytest
from race_control import COLUMNS, add_race_control


def laps_frame(drivers=("1", "2"), n_laps=5) -> pd.DataFrame:
    return pd.DataFrame(
        [{"DriverNumber": d, "LapNumber": lap, "Time": 90.0 * lap} for d in drivers for lap in range(1, n_laps + 1)]
    )


def control_frame(rows: list[dict]) -> pd.DataFrame:
    base = {
        "Time": 0.0,
        "Category": "Other",
        "Message": "",
        "Flag": None,
        "Scope": None,
        "Sector": None,
        "RacingNumber": None,
        "Lap": None,
    }
    return pd.DataFrame([{**base, **r} for r in rows])


def counts(df: pd.DataFrame, driver: str, column: str) -> list[int]:
    rows = df[df.DriverNumber == driver].sort_values("LapNumber")
    return list(rows[column])


# ---------- the leakage guarantee ----------


def test_a_penalty_is_counted_from_the_lap_it_was_announced_and_not_before():
    control = control_frame(
        [{"Lap": 3, "RacingNumber": "1", "Message": "CAR 1 (VER) 5 SECOND TIME PENALTY - TRACK LIMITS"}]
    )
    out = add_race_control(laps_frame(), control, {})
    assert counts(out, "1", "rc_penalty_so_far") == [0, 0, 1, 1, 1]


def test_a_later_penalty_cannot_reach_an_earlier_lap():
    early = add_race_control(laps_frame(), control_frame([]), {})
    late = add_race_control(
        laps_frame(),
        control_frame([{"Lap": 5, "RacingNumber": "1", "Message": "CAR 1 PENALTY"}]),
        {},
    )
    assert counts(early, "1", "rc_penalty_so_far")[:4] == counts(late, "1", "rc_penalty_so_far")[:4]


def test_counts_only_accumulate_forwards():
    control = control_frame(
        [
            {"Lap": 2, "RacingNumber": "1", "Message": "CAR 1 UNDER INVESTIGATION"},
            {"Lap": 4, "RacingNumber": "1", "Message": "CAR 1 UNDER INVESTIGATION - INCIDENT"},
        ]
    )
    out = add_race_control(laps_frame(), control, {})
    assert counts(out, "1", "rc_investigation_so_far") == [0, 1, 1, 2, 2]


# ---------- attribution ----------


def test_a_message_about_one_car_does_not_touch_another():
    control = control_frame([{"Lap": 2, "RacingNumber": "1", "Message": "CAR 1 PENALTY"}])
    out = add_race_control(laps_frame(), control, {})
    assert counts(out, "1", "rc_penalty_so_far") == [0, 1, 1, 1, 1]
    assert counts(out, "2", "rc_penalty_so_far") == [0, 0, 0, 0, 0]


def test_the_field_wide_count_sees_every_car_s_penalties():
    control = control_frame(
        [
            {"Lap": 2, "RacingNumber": "1", "Message": "CAR 1 PENALTY"},
            {"Lap": 3, "RacingNumber": "2", "Message": "CAR 2 PENALTY"},
        ]
    )
    out = add_race_control(laps_frame(), control, {})
    assert counts(out, "1", "rc_field_penalties_so_far") == [0, 1, 2, 2, 2]


# ---------- message matching ----------


@pytest.mark.parametrize(
    "message,column",
    [
        ("CAR 1 (VER) 5 SECOND TIME PENALTY", "rc_penalty_so_far"),
        ("PENALTY SERVED BY CAR 1", "rc_penalty_so_far"),
        ("CAR 1 (VER) TRACK LIMITS AT TURN 4 LAP 12", "rc_track_limits_so_far"),
        ("CAR 1 UNDER INVESTIGATION - FORCING ANOTHER DRIVER OFF", "rc_investigation_so_far"),
        ("CAR 1 LAP TIME DELETED - TRACK LIMITS", "rc_deleted_lap_so_far"),
    ],
)
def test_the_stewards_varied_wording_still_matches(message, column):
    control = control_frame([{"Lap": 2, "RacingNumber": "1", "Message": message}])
    out = add_race_control(laps_frame(), control, {})
    assert counts(out, "1", column)[-1] >= 1


def test_an_unrelated_message_counts_as_nothing():
    control = control_frame([{"Lap": 2, "RacingNumber": "1", "Message": "DRS ENABLED"}])
    report = {}
    out = add_race_control(laps_frame(), control, report)
    assert all(counts(out, "1", c) == [0] * 5 for c in COLUMNS)
    assert report["message_match_rate"] == 0.0


def test_the_match_rate_is_reported_so_a_wording_change_is_visible():
    control = control_frame(
        [
            {"Lap": 1, "RacingNumber": "1", "Message": "CAR 1 PENALTY"},
            {"Lap": 1, "RacingNumber": "1", "Message": "GREEN LIGHT - PIT EXIT OPEN"},
        ]
    )
    report = {}
    add_race_control(laps_frame(), control, report)
    assert report["message_match_rate"] == pytest.approx(0.5)


# ---------- degraded input ----------


def test_a_race_without_a_control_feed_gets_zeros_not_missing_values():
    report = {}
    out = add_race_control(laps_frame(), None, report)
    assert report["race_control_available"] is False
    for column in COLUMNS:
        assert (out[column] == 0).all()


def test_messages_without_a_lap_number_fall_back_to_the_race_clock():
    """The FastF1 feed leaves Lap empty for most messages; the leader's lap boundaries place them."""
    control = control_frame([{"Time": 200.0, "RacingNumber": "1", "Message": "CAR 1 PENALTY"}])
    out = add_race_control(laps_frame(), control, {})
    counted = counts(out, "1", "rc_penalty_so_far")
    assert counted[0] == 0, "a message at t=200s cannot belong to the lap that ended at t=90s"
    assert counted[-1] == 1


def test_a_message_for_an_unknown_car_does_not_crash_the_race():
    control = control_frame([{"Lap": 2, "RacingNumber": "99", "Message": "CAR 99 PENALTY"}])
    out = add_race_control(laps_frame(), control, {})
    assert len(out) == len(laps_frame())
    assert counts(out, "1", "rc_penalty_so_far") == [0, 0, 0, 0, 0]
