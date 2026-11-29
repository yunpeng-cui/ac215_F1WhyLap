"""The join between the live accumulator and the batch collector's table layout.

`live_tables.build_tables` is the only place where a race in progress is turned into the shape
`process_inrace` reads. Two of the things it does have documented failure modes that are silent -
a wrong lap count pins `RaceProgress` at 1.0 for a whole race, and a lap row without a duration
looks finished to every window downstream - so those are what these tests hold still.

A real `SessionStore` on a temp file rather than a stand-in: it is SQLite and costs nothing, and
the thing under test is how the accumulator's contents turn into tables, which a fake store would
let drift.
"""

from datetime import datetime, timedelta, timezone

import live_tables
import pandas as pd
import pytest
from live_session import BY_NAME, SessionStore

RACE_START = datetime(2026, 11, 1, 20, 0, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path) -> SessionStore:
    opened = SessionStore(str(tmp_path / "live.db"), session_key=11404)
    yield opened
    opened.close()


def lap(driver: int, number: int, duration: float | None, offset_s: float) -> dict:
    return {
        "driver_number": driver,
        "lap_number": number,
        "lap_duration": duration,
        "date_start": (RACE_START + timedelta(seconds=offset_s)).isoformat(),
    }


def put(store: SessionStore, endpoint: str, rows: list[dict]) -> None:
    store.upsert(BY_NAME[endpoint], rows)


# ---------- session_start: what the whole session's seconds are measured from ----------


def test_the_published_session_start_wins_when_there_is_one(store):
    put(store, "laps", [lap(1, 1, 90.0, offset_s=300)])
    published = {"date_start": RACE_START.isoformat()}
    assert live_tables.session_start(store, published) == pd.Timestamp(RACE_START)


def test_without_a_session_row_the_earliest_lap_anchors_the_clock(store):
    """Live, the session row may never have been fetched. The earliest lap start is the fallback,
    and it is the same anchor the replay builder picks."""
    put(store, "laps", [lap(1, 2, 90.0, offset_s=200), lap(44, 1, 91.0, offset_s=80)])
    assert live_tables.session_start(store, None) == pd.Timestamp(RACE_START + timedelta(seconds=80))


def test_with_neither_it_refuses_rather_than_guessing(store):
    # An anchor picked arbitrarily would put every derived second in the session off by an unknown
    # amount, and nothing downstream would be able to tell.
    with pytest.raises(ValueError, match="cannot anchor"):
        live_tables.session_start(store, None)


# ---------- build_tables ----------


def test_an_empty_accumulator_yields_no_tables_rather_than_empty_ones(store):
    """Before the first lap there is nothing to build. `None` says that; an empty DataFrame would
    be read downstream as a race in which nothing happened."""
    tables = live_tables.build_tables(store, 2026, 19, session={"date_start": RACE_START.isoformat()})
    assert set(tables) == set(live_tables.LIVE_TABLES)
    assert all(value is None for value in tables.values())


def test_the_scheduled_distance_overrides_what_the_laps_imply(store):
    """The regression this argument exists for. Without it `scheduled_laps()` falls back to the
    highest lap seen, which mid-race is the lap in progress - so `RaceProgress` reads 1.0 and
    `LapsRemaining` 0 for the entire race, from numbers that look perfectly plausible."""
    put(store, "laps", [lap(1, n, 90.0, offset_s=90 * n) for n in range(1, 6)])
    put(store, "drivers", [{"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull"}])

    tables = live_tables.build_tables(store, 2026, 19, session={"date_start": RACE_START.isoformat()}, total_laps=71)
    assert int(tables["event"]["TotalLaps"].iloc[0]) == 71


def test_without_a_scheduled_distance_the_event_carries_whatever_the_builder_derived(store):
    # Deliberately not asserting a value: the point is only that `total_laps=None` does not write
    # one, so the fallback stays visible to `scheduled_laps()` instead of being silently fixed here.
    put(store, "laps", [lap(1, n, 90.0, offset_s=90 * n) for n in range(1, 6)])
    put(store, "drivers", [{"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull"}])

    tables = live_tables.build_tables(store, 2026, 19, session={"date_start": RACE_START.isoformat()})
    assert "TotalLaps" in tables["event"].columns


def test_a_lap_still_being_driven_is_not_handed_on_as_finished(store):
    """Sector times arrive while the car is still on the lap, so a row exists before its duration
    does. Keeping it would give every downstream window a lap that never ended."""
    put(
        store,
        "laps",
        [
            lap(1, 1, 90.0, offset_s=0),
            lap(1, 2, 91.0, offset_s=90),
            lap(1, 3, None, offset_s=181),  # in progress
        ],
    )
    put(store, "drivers", [{"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull"}])

    tables = live_tables.build_tables(store, 2026, 19, session={"date_start": RACE_START.isoformat()})
    assert sorted(tables["laps"]["LapNumber"].tolist()) == [1, 2]


# ---------- coverage / completed_laps: what the status line reads ----------


def test_coverage_reports_every_endpoint_even_the_empty_ones(store):
    """A missing key and a zero are different things to whoever is watching a live session: one
    means nothing has arrived, the other means the endpoint is not being polled at all."""
    put(store, "laps", [lap(1, 1, 90.0, offset_s=0)])
    seen = live_tables.coverage(store)
    assert seen["laps"] == 1
    assert "weather" in seen and seen["weather"] == 0


def test_completed_laps_is_per_car_and_counts_only_finished_ones(store):
    put(
        store,
        "laps",
        [
            lap(1, 1, 90.0, offset_s=0),
            lap(1, 2, 90.0, offset_s=90),
            lap(44, 1, 91.0, offset_s=0),
            lap(44, 2, None, offset_s=91),
        ],
    )
    done = live_tables.completed_laps(store)
    assert done[1] == 2
    assert done[44] == 1
