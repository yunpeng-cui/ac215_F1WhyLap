"""Integration: the live accumulator's output is something the processor can actually consume.

Two packages meet here. `data-collector` turns OpenF1 rows into the batch collector's table
layout (`live_tables.build_tables`); `data-processor` turns those tables into the 23 features the
model reads (`process_inrace.process_race`). Both sides are unit-tested on their own - and both
suites build their own inputs, so neither has ever executed the join between them.

That join is the whole of ADR-012: a race in progress must arrive at the model through the same
code that produced every row it was trained on. A column renamed on one side of this seam breaks
only during a race, and only in the half-hour when nobody can afford to debug it.

The accumulator is real and on a temp file. What is synthetic is the OpenF1 rows fed into it -
there is no network in this test - and the entry list, which is frozen before lights out and
would otherwise need a finished classification.

Marked `integration`: `pytest -m integration`.
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import live_tables
import pandas as pd
import pytest
from live_session import BY_NAME, SessionStore

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data-processor"))
from process_inrace import FEATURES, process_race  # noqa: E402

pytestmark = pytest.mark.integration

RACE_START = datetime(2026, 11, 1, 20, 0, tzinfo=timezone.utc)
SEASON, ROUND, TOTAL_LAPS = 2026, 19, 71
CARS = [
    (1, "VER", "Red Bull"),
    (4, "NOR", "McLaren"),
    (16, "LEC", "Ferrari"),
    (81, "PIA", "McLaren"),
    (44, "HAM", "Ferrari"),
    (63, "RUS", "Mercedes"),
]
LAPS_RUN = 12
LAP_S = 90.0


def at(seconds: float) -> str:
    return (RACE_START + timedelta(seconds=seconds)).isoformat()


@pytest.fixture
def running_race(tmp_path) -> SessionStore:
    """Twelve green laps of a six-car race, as OpenF1 would have delivered them."""
    store = SessionStore(str(tmp_path / "live.db"), session_key=11404)

    store.upsert(
        BY_NAME["drivers"],
        [{"driver_number": number, "name_acronym": code, "team_name": team} for number, code, team in CARS],
    )
    store.upsert(
        BY_NAME["laps"],
        [
            {
                "driver_number": number,
                "lap_number": lap,
                "lap_duration": LAP_S + position,
                "date_start": at((lap - 1) * LAP_S + position),
            }
            for lap in range(1, LAPS_RUN + 1)
            for position, (number, _code, _team) in enumerate(CARS)
        ],
    )
    store.upsert(
        BY_NAME["stints"],
        [
            {
                "driver_number": number,
                "stint_number": 1,
                "compound": "MEDIUM",
                "lap_start": 1,
                "lap_end": LAPS_RUN,
                "tyre_age_at_start": 0,
            }
            for number, _code, _team in CARS
        ],
    )
    store.upsert(
        BY_NAME["position"],
        [
            {"driver_number": number, "position": position + 1, "date": at(0)}
            for position, (number, _code, _team) in enumerate(CARS)
        ],
    )
    # Weather too, because two of the 23 features come from it and a race always has some. A
    # fixture without it leaves `TrackTemp` and `Rainfall` null - which is a gap in the fixture,
    # not in the join, and a test that accepted it would be asserting 21 features while claiming
    # 23.
    store.upsert(
        BY_NAME["weather"],
        [
            {
                "date": at(minute * 60),
                "air_temperature": 24.0,
                "track_temperature": 41.5,
                "humidity": 38.0,
                "pressure": 1013.0,
                "rainfall": 0,
                "wind_direction": 180,
                "wind_speed": 2.4,
            }
            for minute in range(0, 20)
        ],
    )
    yield store
    store.close()


def entry_list_frame() -> pd.DataFrame:
    """What `entry_list.py` freezes on Saturday night: the four features a race never produces."""
    return pd.DataFrame(
        {
            "DriverNumber": [str(number) for number, _c, _t in CARS],
            "Driver": [code for _n, code, _t in CARS],
            "DriverId": [code.lower() for _n, code, _t in CARS],
            "TeamId": [team.lower().replace(" ", "") for _n, _c, team in CARS],
            "TeamName": [team for _n, _c, team in CARS],
            "GridPosition": [float(i + 1) for i in range(len(CARS))],
            "PitLaneStart": [0] * len(CARS),
            "QualiGapPct": [0.0, 0.1, 0.3, 0.4, 0.8, 1.2],
            "TeamForm3": [3.0, 4.0, 6.0, 4.0, 6.0, 8.0],
        }
    )


def processed(store: SessionStore) -> pd.DataFrame:
    tables = live_tables.build_tables(
        store,
        SEASON,
        ROUND,
        session={"date_start": RACE_START.isoformat()},
        event_name="Mexico City Grand Prix",
        total_laps=TOTAL_LAPS,
    )
    frame, _report = process_race(
        SEASON,
        ROUND,
        laps=tables["laps"],
        weather=tables["weather"],
        track_status=tables["track_status"],
        race_control=tables["race_control"],
        event=tables["event"],
        # `live=True` is not a detail: without it the batch gates run, and a race twelve laps in
        # is correctly excluded as too incomplete to train on. The entry list supplies what the
        # missing classification would have.
        results=None,
        quali=None,
        live=True,
        entry=entry_list_frame(),
    )
    return frame


# ---------- the seam itself ----------


def test_the_accumulators_tables_are_accepted_by_the_processor(running_race):
    """The claim under test: no translation layer is needed between the two packages."""
    frame = processed(running_race)
    assert frame is not None, "the processor excluded a perfectly ordinary race in progress"
    assert len(frame) > 0


def test_every_feature_the_model_reads_survives_the_journey(running_race):
    """All 23. A feature that arrives null during a race is not an error anywhere - it is a
    quietly worse prediction, for the whole race."""
    frame = processed(running_race)
    missing = [name for name in FEATURES if name not in frame.columns]
    assert not missing, missing
    all_null = [name for name in FEATURES if frame[name].isna().all()]
    assert not all_null, f"present but entirely null after the join: {all_null}"


def test_the_identity_keys_come_through_from_the_entry_list(running_race):
    """`DriverId` and `TeamId` are what the model is built on and OpenF1 has neither. If the
    entry list stops reaching the processor they go null and every join downstream empties."""
    frame = processed(running_race)
    assert set(frame["DriverId"]) == {code.lower() for _n, code, _t in CARS}
    assert frame["TeamId"].notna().all()


def test_race_progress_reflects_the_scheduled_distance_not_the_laps_so_far(running_race):
    """Twelve laps of a seventy-one lap race is about a sixth of the way in. The failure this
    catches reads 1.0 - it happens when the lap count does not survive the join, and the numbers
    it produces look entirely reasonable."""
    frame = processed(running_race)
    assert frame["RaceProgress"].max() < 0.25, frame["RaceProgress"].describe()
    assert frame["LapsRemaining"].min() > TOTAL_LAPS - LAPS_RUN - 2


def test_no_outcome_column_leaks_into_a_race_that_has_not_finished(running_race):
    """A live row cannot know who won. If `won` or `FinishPosition` ever arrives populated here,
    something is reading a classification that does not exist yet."""
    frame = processed(running_race)
    for leaked in ("won", "podium", "FinishPosition"):
        assert leaked not in frame.columns or frame[leaked].isna().all(), leaked


def test_a_lap_still_in_progress_does_not_reach_the_features(running_race):
    """End to end this time: the drop happens in the collector, and what matters is that the
    processor never sees the row. Lap 13 has no duration, so the features stop at 12."""
    running_race.upsert(
        BY_NAME["laps"],
        [
            {
                "driver_number": number,
                "lap_number": LAPS_RUN + 1,
                "lap_duration": None,
                "date_start": at(LAPS_RUN * LAP_S + position),
            }
            for position, (number, _code, _team) in enumerate(CARS)
        ],
    )
    frame = processed(running_race)
    assert int(frame["LapNumber"].max()) == LAPS_RUN
