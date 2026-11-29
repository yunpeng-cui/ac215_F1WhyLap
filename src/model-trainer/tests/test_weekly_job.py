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
    """Stand in for `collect_openf1`, which `finished_rounds` imports inside the call.

    A module object rather than a monkeypatched attribute, because the import is deliberately
    late - the collector pulls in fastf1 and does not belong at import time in a job that may
    only be printing its own `--help`.
    """

    def install(dates: dict[str, int]):
        module = types.ModuleType("collect_openf1")
        module.ergast_rounds = lambda season: dict(dates)
        monkeypatch.setitem(sys.modules, "collect_openf1", module)

    return install


def test_every_race_that_has_happened_is_offered_oldest_first(calendar):
    """Oldest first, because the table must grow in race order: a newer race collected ahead of
    an older one leaves the hole the collector is supposed to be closing."""
    calendar(CALENDAR)
    assert weekly_job.finished_rounds(2026, date(2026, 11, 3)) == [
        (17, "2026-10-05"),
        (18, "2026-10-19"),
        (19, "2026-11-01"),
    ]


def test_a_race_declined_last_week_is_still_offered_this_week(calendar):
    """The regression. 2026 round 19 was refused twice on the Monday after it - once inside the
    six-hour settling window, once while OpenF1 and the official classification disagreed about
    P7 to P9. Both refusals were right. Asking only for the newest race the following week got
    round 20 and lost round 19 for good, with both runs ending `step_done`."""
    calendar(CALENDAR)
    offered = [rnd for rnd, _ in weekly_job.finished_rounds(2026, date(2026, 11, 16))]
    assert 20 in offered, "the new race"
    assert 19 in offered, "the one that was deferred, which used to be dropped here"


def test_a_race_today_is_offered_rather_than_only_the_one_before_it(calendar):
    """The schedule fires hours after a race, sometimes on the same UTC day. Today's race must be
    in the list; `race_ready` refusing it with "4.1h of 6 required" is the useful answer, and the
    next run offers it again."""
    calendar(CALENDAR)
    assert weekly_job.finished_rounds(2026, date(2026, 11, 1))[-1] == (19, "2026-11-01")


def test_a_race_that_has_not_happened_is_not_offered(calendar):
    calendar(CALENDAR)
    assert weekly_job.finished_rounds(2026, date(2026, 11, 14))[-1] == (19, "2026-11-01")


def test_before_the_first_race_there_is_nothing_to_do(calendar):
    """A schedule left running over the winter must decide nothing, not round zero."""
    calendar(CALENDAR)
    assert weekly_job.finished_rounds(2026, date(2026, 9, 1)) == []


def test_an_empty_calendar_is_nothing_to_do(calendar):
    calendar({})
    assert weekly_job.finished_rounds(2026, date(2026, 11, 3)) == []


def test_the_round_number_is_not_the_position_in_the_calendar(calendar):
    """The championship's own numbering is what the processed table uses, and it is not a count.
    A season whose listing starts at round 17 must answer 18, never 2."""
    calendar({"2026-10-05": 17, "2026-10-19": 18})
    assert weekly_job.finished_rounds(2026, date(2026, 10, 20))[-1] == (18, "2026-10-19")


def test_the_order_is_by_round_even_when_the_calendar_is_out_of_order(calendar):
    """`ergast_rounds` returns a dict and nothing promises its order. Trusting insertion order
    would work on every tidy calendar and fail on one rebuilt."""
    calendar({"2026-11-01": 19, "2026-10-05": 17, "2026-10-19": 18})
    assert weekly_job.finished_rounds(2026, date(2026, 11, 3)) == [
        (17, "2026-10-05"),
        (18, "2026-10-19"),
        (19, "2026-11-01"),
    ]
