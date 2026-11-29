"""The two batch collectors' own logic, with no network anywhere near it.

`collect.py` and `collect_sessions.py` are mostly download loops, but each carries a handful of
decisions that are wrong silently: which seasons a string means, whether an error is worth
retrying, and whether a lap was run under a safety car. Those are what is here.
"""

import time

import collect
import collect_sessions
import numpy as np
import pandas as pd
import pytest
from fastf1.req import RateLimitExceededError

# ---------- collect.parse_seasons ----------


def test_a_range_expands_inclusively():
    # The upper year is part of the range; an exclusive reading silently drops the newest season,
    # which is the one anybody running this actually wants.
    assert collect.parse_seasons("2018-2021") == [2018, 2019, 2020, 2021]


def test_a_list_is_taken_as_written():
    assert collect.parse_seasons("2023,2024") == [2023, 2024]


def test_one_year_is_a_list_of_one():
    assert collect.parse_seasons("2024") == [2024]


def test_a_range_of_one_year_is_not_empty():
    assert collect.parse_seasons("2024-2024") == [2024]


# ---------- collect.with_retry ----------


@pytest.fixture
def no_waiting(monkeypatch):
    """The waits are real minutes. Record them instead of serving them."""
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)
    return slept


def test_a_call_that_works_is_not_retried(no_waiting):
    calls = []
    assert collect.with_retry(lambda: calls.append(1) or "done", "a race") == "done"
    assert len(calls) == 1
    assert no_waiting == []


def test_an_error_is_retried_and_then_raised(no_waiting):
    """Three attempts, then the failure reaches the caller. Retrying for ever would turn one
    broken race into a job that never ends and never says why."""
    attempts = []

    def always_fails():
        attempts.append(1)
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        collect.with_retry(always_fails, "a race")
    assert len(attempts) == collect.ERROR_RETRIES
    assert no_waiting == [collect.ERROR_WAIT] * (collect.ERROR_RETRIES - 1)


def test_an_error_that_clears_on_a_retry_returns_normally(no_waiting):
    attempts = []

    def fails_once():
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("transient")
        return "second time"

    assert collect.with_retry(fails_once, "a race") == "second time"
    assert len(attempts) == 2


def test_the_hourly_limit_is_waited_out_rather_than_counted_as_an_error(no_waiting):
    """FastF1's rate limit is not a failure, it is a clock. Counting it against the retry budget
    would abandon a collection that was going to succeed."""
    attempts = []

    def limited_then_fine():
        attempts.append(1)
        if len(attempts) <= 2:
            raise RateLimitExceededError("slow down")
        return "collected"

    assert collect.with_retry(limited_then_fine, "a race") == "collected"
    assert no_waiting == [collect.RATE_LIMIT_WAIT, collect.RATE_LIMIT_WAIT]


# ---------- collect_sessions.slug ----------


@pytest.mark.parametrize(
    ("name", "expected"),
    [("Race", "race"), ("Sprint Qualifying", "sprintqualifying"), ("Practice 1", "practice1")],
)
def test_a_session_name_becomes_a_filename_safe_slug(name, expected):
    assert collect_sessions.slug(name) == expected


# ---------- collect_sessions.track_flags ----------

START = pd.Timestamp("2026-11-01T20:00:00Z")


def at(seconds: float) -> pd.Timestamp:
    """A wall-clock stamp `seconds` into the session.

    Spelled with an explicit unit: `START + pd.Timedelta(seconds=n)` warns under this
    numpy/pandas pair about implicit integer conversion, and a suite that prints six
    deprecation warnings is a suite nobody reads the warnings of.
    """
    return START + pd.to_timedelta(seconds, unit="s")


def control_rows(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"scope": "Track", **row} for row in rows])


def lap_rows(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_no_race_control_feed_means_every_flag_is_off_not_missing():
    """Columns always present: a model reading `is_sc` must get 0, not a KeyError, for a session
    whose control messages were never collected."""
    out = collect_sessions.track_flags(pd.DataFrame(), lap_rows([{"LapStartTime": 0.0, "Time": 90.0}]), START)
    assert list(out.columns) == ["is_sc", "is_vsc", "is_red", "is_yellow"]
    assert out["is_sc"].tolist() == [0]


def test_a_safety_car_marks_only_the_lap_it_happened_on():
    control = control_rows(
        [
            {"date": at(100), "category": "SAFETYCAR", "message": "SAFETY CAR DEPLOYED", "flag": ""},
        ]
    )
    laps = lap_rows(
        [
            {"LapStartTime": 0.0, "Time": 90.0},  # before
            {"LapStartTime": 90.0, "Time": 180.0},  # contains t=100
            {"LapStartTime": 180.0, "Time": 270.0},  # after
        ]
    )
    assert collect_sessions.track_flags(control, laps, START)["is_sc"].tolist() == [0, 1, 0]


def test_a_virtual_safety_car_is_not_counted_as_a_real_one():
    """They are different states with different effects on pace, and the feed distinguishes them
    only by the wording of the message."""
    control = control_rows(
        [
            {"date": at(100), "category": "SAFETYCAR", "message": "VIRTUAL SAFETY CAR DEPLOYED", "flag": ""},
        ]
    )
    laps = lap_rows([{"LapStartTime": 90.0, "Time": 180.0}])
    out = collect_sessions.track_flags(control, laps, START)
    assert out["is_vsc"].tolist() == [1]
    assert out["is_sc"].tolist() == [0]


def test_the_message_that_ends_a_safety_car_does_not_start_one():
    control = control_rows(
        [
            {"date": at(100), "category": "SAFETYCAR", "message": "SAFETY CAR IN THIS LAP", "flag": ""},
        ]
    )
    laps = lap_rows([{"LapStartTime": 90.0, "Time": 180.0}])
    out = collect_sessions.track_flags(control, laps, START)
    assert out["is_sc"].tolist() == [0]


def test_each_lap_is_judged_on_its_own_clock_not_its_lap_number():
    """The reason this function windows by time. Outside a race the cars run to their own
    schedules, so one driver's lap 5 can happen an hour after another's lap 12 - binning by lap
    number would put the flag on whichever rows happen to share an integer."""
    control = control_rows(
        [
            {"date": at(4000), "category": "SAFETYCAR", "message": "SAFETY CAR DEPLOYED", "flag": ""},
        ]
    )
    laps = lap_rows(
        [
            {"LapStartTime": 3950.0, "Time": 4050.0},  # driver A, lap 5, during the SC
            {"LapStartTime": 100.0, "Time": 200.0},  # driver B, lap 12, an hour earlier
        ]
    )
    assert collect_sessions.track_flags(control, laps, START)["is_sc"].tolist() == [1, 0]


def test_a_lap_with_no_usable_times_is_left_at_zero_rather_than_guessed():
    control = control_rows(
        [
            {"date": at(100), "category": "SAFETYCAR", "message": "SAFETY CAR DEPLOYED", "flag": ""},
        ]
    )
    laps = lap_rows([{"LapStartTime": np.nan, "Time": np.nan}])
    assert collect_sessions.track_flags(control, laps, START)["is_sc"].tolist() == [0]


def test_yellow_and_double_yellow_both_raise_the_yellow_flag():
    control = control_rows(
        [
            {"date": at(100), "category": "Flag", "message": "", "flag": "DOUBLE YELLOW"},
        ]
    )
    laps = lap_rows([{"LapStartTime": 90.0, "Time": 180.0}])
    assert collect_sessions.track_flags(control, laps, START)["is_yellow"].tolist() == [1]
