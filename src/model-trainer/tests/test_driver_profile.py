"""Tests for the background facts the agent is allowed to speak from.

The whole value of this module is the cut it makes, so that is what these check. A profile that
is merely *usually* about earlier races is worse than none: it reads exactly like a correct one
and would let an agent tell a viewer how a race ends while the race is running.
"""

import pandas as pd
import pytest
from driver_profile import RECENT_RACES, earlier, field_profiles, profile


def season(seasons=(2025, 2026), rounds=12, drivers=("alpha", "beta", "gamma"), laps=2) -> pd.DataFrame:
    """A table shaped like the processed one: several laps per driver per race, a finish each."""
    rows = []
    for year in seasons:
        for rnd in range(1, rounds + 1):
            for position, who in enumerate(drivers, start=1):
                # alpha wins the odd rounds, beta the even ones, so both have a record.
                finish = position
                if rnd % 2 == 1 and who == "alpha":
                    finish = 1
                elif rnd % 2 == 0 and who == "beta":
                    finish = 1
                elif who in ("alpha", "beta"):
                    finish = 2
                for lap in range(1, laps + 1):
                    rows.append(
                        {
                            "Season": year,
                            "Round": rnd,
                            "LapNumber": lap,
                            "DriverId": who,
                            "Driver": who[:3].upper(),
                            "TeamName": f"Team {who}",
                            "EventName": f"Race {rnd} Grand Prix",
                            "FinishPosition": float(finish),
                        }
                    )
    return pd.DataFrame(rows)


# ---------- the cut ----------


def test_the_current_race_is_not_in_its_own_profile():
    """Reading the current race at all means reading its result."""
    frame = season()
    before = earlier(frame, 2026, 5)
    assert before[(before.Season == 2026) & (before.Round >= 5)].empty
    assert not before[(before.Season == 2026) & (before.Round == 4)].empty


def test_later_races_cannot_change_what_is_said_now():
    """Prefix invariance, the same property the explanation layer is held to: given the same
    past, the profile is identical whether or not the future exists in the table."""
    full = season()
    truncated = full[(full.Season < 2026) | ((full.Season == 2026) & (full.Round < 5))]
    assert profile(full, 2026, 5, "alpha") == profile(truncated, 2026, 5, "alpha")


def test_a_future_only_driver_never_appears():
    frame = season()
    late = frame[(frame.Season == 2026) & (frame.Round >= 8)].copy()
    late["DriverId"] = "canary"
    with_canary = pd.concat([frame, late], ignore_index=True)
    assert profile(with_canary, 2026, 5, "canary")["starts"] == 0


def test_the_cut_spans_seasons_not_just_rounds():
    """Round 1 of a season must still see the whole previous season."""
    frame = season()
    assert profile(frame, 2026, 1, "alpha")["starts"] == 12


# ---------- what it reports ----------


def test_a_driver_with_no_earlier_races_says_so_rather_than_inventing():
    frame = season()
    out = profile(frame, 2025, 1, "alpha")
    assert out["starts"] == 0
    assert "note" in out
    assert "career" not in out, "no record is not the same as a record of zero"


def test_the_career_record_counts_each_race_once_not_each_lap():
    """The table has several rows per driver per race. Counting rows would multiply every
    statistic by the lap count and nobody would notice, because the ratios stay right."""
    frame = season(laps=5)
    assert profile(frame, 2026, 1, "alpha")["starts"] == 12


def test_recent_form_is_bounded_to_the_window():
    frame = season()
    out = profile(frame, 2026, 12, "alpha")
    assert out["recent"]["races"] == RECENT_RACES
    assert out["starts"] > RECENT_RACES


def test_this_season_counts_only_this_season():
    frame = season()
    out = profile(frame, 2026, 7, "alpha")
    assert out["thisSeason"]["races"] == 6
    assert out["starts"] == 18, "twelve from 2025 plus six from 2026"


def test_the_record_at_one_event_counts_only_that_event():
    frame = season()
    out = profile(frame, 2026, 12, "alpha", event="Race 3 Grand Prix")
    assert out["atThisEvent"]["races"] == 2, "round 3 of 2025 and of 2026"
    assert out["atThisEvent"]["wins"] == 2, "alpha wins the odd rounds"


def test_asking_for_an_event_the_table_cannot_identify_is_simply_absent():
    """Better to omit the block than to return zeros that read as 'never finished here'."""
    out = profile(season().drop(columns=["EventName"]), 2026, 5, "alpha", event="Race 3 Grand Prix")
    assert "atThisEvent" not in out


def test_the_profile_says_what_it_is_as_of():
    """A number without its cut is not checkable, and this one will be quoted by an agent."""
    out = profile(season(), 2026, 5, "alpha")
    assert out["asOf"] == {"beforeSeason": 2026, "beforeRound": 5, "basis": "races strictly earlier"}


# ---------- the whole field ----------


def test_the_field_can_be_loaded_in_one_call():
    frame = season()
    out = field_profiles(frame, 2026, 5, ["alpha", "beta", "gamma"])
    assert set(out) == {"alpha", "beta", "gamma"}
    assert out["alpha"] == profile(frame, 2026, 5, "alpha")


@pytest.mark.parametrize("driver", ["alpha", "beta"])
def test_wins_and_podiums_are_consistent_with_each_other(driver):
    out = profile(season(), 2026, 12, driver)
    assert out["career"]["wins"] <= out["career"]["podiums"] <= out["career"]["classified"]
