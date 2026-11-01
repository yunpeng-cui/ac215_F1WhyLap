"""Tests for the one decision the weekly loop makes on its own: which race it is about.

Everything else `weekly_job` does is running two jobs that have their own tests and their own
checks. This is the part with no downstream guard: pick the wrong round and `collect_job` will
faithfully collect it, `race_ready` will faithfully agree it has settled, and the loop will
quietly keep retraining on a fortnight-old race.

The calendar is injected rather than fetched. A test that called Ergast would be testing the
network, would be wrong next season, and could not express the case that matters - a season part
way through, which is only true for a few months of real time a year.
"""

import sys
import types
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import weekly_job  # noqa: E402

# Four rounds, a fortnight apart. Keyed date -> round, which is `ergast_rounds`' own shape.
CALENDAR = {"2026-10-05": 17, "2026-10-19": 18, "2026-11-01": 19, "2026-11-15": 20}


@pytest.fixture
def calendar(monkeypatch):
    """Stand in for `collect_openf1`, which `latest_finished_round` imports inside the call.

    A module object rather than a monkeypatched attribute, because the import is deliberately
    late - the collector pulls in fastf1 and does not belong at import time in a job that may
    only be printing its own `--help`.
    """

    def install(dates: dict[str, int]):
        module = types.ModuleType("collect_openf1")
        module.ergast_rounds = lambda season: dict(dates)
        monkeypatch.setitem(sys.modules, "collect_openf1", module)

    return install


def test_the_newest_race_that_has_happened_is_the_one(calendar):
    calendar(CALENDAR)
    assert weekly_job.latest_finished_round(2026, date(2026, 11, 3)) == (19, "2026-11-01")


def test_a_race_today_is_picked_rather_than_the_one_before_it(calendar):
    """The schedule fires hours after a race, sometimes on the same UTC day. Reaching back to the
    previous round there would retrain on a race already in the table and report success;
    `race_ready` refusing today's race with "4.1h of 6 required" is the useful answer instead."""
    calendar(CALENDAR)
    assert weekly_job.latest_finished_round(2026, date(2026, 11, 1)) == (19, "2026-11-01")


def test_a_race_that_has_not_happened_is_not_picked(calendar):
    calendar(CALENDAR)
    assert weekly_job.latest_finished_round(2026, date(2026, 11, 14)) == (19, "2026-11-01")


def test_before_the_first_race_there_is_nothing_to_do(calendar):
    """A schedule left running over the winter must decide nothing, not round zero."""
    calendar(CALENDAR)
    assert weekly_job.latest_finished_round(2026, date(2026, 9, 1)) is None


def test_an_empty_calendar_is_nothing_to_do(calendar):
    calendar({})
    assert weekly_job.latest_finished_round(2026, date(2026, 11, 3)) is None


def test_the_round_number_is_not_the_position_in_the_calendar(calendar):
    """The championship's own numbering is what the processed table uses, and it is not a count.
    A season whose listing starts at round 17 must answer 18, never 2."""
    calendar({"2026-10-05": 17, "2026-10-19": 18})
    assert weekly_job.latest_finished_round(2026, date(2026, 10, 20)) == (18, "2026-10-19")


def test_the_newest_round_wins_even_when_the_calendar_is_out_of_order(calendar):
    """`ergast_rounds` returns a dict and nothing promises its order. Taking the last entry that
    happened to pass the date filter would work on every tidy calendar and fail on one rebuilt."""
    calendar({"2026-11-01": 19, "2026-10-05": 17, "2026-10-19": 18})
    assert weekly_job.latest_finished_round(2026, date(2026, 11, 3)) == (19, "2026-11-01")
