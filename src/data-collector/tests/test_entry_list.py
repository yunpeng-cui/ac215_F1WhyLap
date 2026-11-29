"""The four features a race does not produce, frozen before lights out.

`entry_list.py` supplies `DriverId`, `TeamId`, `GridPosition`, `PitLaneStart`, `QualiGapPct` and
`TeamForm3` to the live path, because the batch pipeline reads them out of a finished
classification that a race in progress does not have. Two of those are hand-entered or capped,
which is where this file concentrates: a typed grid string, and a ceiling that has to agree with
the one the model was trained under.
"""

import sys
from pathlib import Path

import entry_list
import pandas as pd
import pytest

# The processor is a sibling package. Imported for one constant, deliberately: the whole point of
# the cap test below is that the two numbers cannot be compared unless something compares them.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data-processor"))
import process_inrace  # noqa: E402

# ---------- parse_grid: typed by hand on a Saturday night ----------


def test_a_typed_grid_becomes_positions_by_code():
    assert entry_list.parse_grid("VER=1,NOR=2,PIA=3") == {"VER": 1, "NOR": 2, "PIA": 3}


def test_whitespace_and_case_are_forgiven():
    # It is typed into a terminal under time pressure; the shape that arrives is not tidy.
    assert entry_list.parse_grid(" ver = 1 , Nor=2 ,") == {"VER": 1, "NOR": 2}


def test_a_pit_lane_start_is_position_zero_and_survives_parsing():
    """Zero is meaningful here rather than missing - it is how the raw data spells a pit lane
    start, and `PitLaneStart` is derived from it."""
    assert entry_list.parse_grid("VER=1,HUL=0")["HUL"] == 0


def test_an_empty_string_is_an_empty_grid_not_an_error():
    assert entry_list.parse_grid("") == {}


def test_a_position_that_is_not_a_number_is_refused_loudly():
    # Silently dropping it would start that car from wherever the default puts it, for a whole
    # race, with nothing said.
    with pytest.raises(ValueError):
        entry_list.parse_grid("VER=1,NOR=two")


# ---------- the cap that has to match the training data ----------


def test_the_quali_gap_cap_matches_the_one_the_model_was_trained_under():
    """`QualiGapPct` is computed identically in both places:

        process_inrace.add_quali   ((q1 / q1.min() - 1) * 100).clip(upper=QUALI_GAP_CAP_PCT)
        entry_list.quali_gaps      ((q1 / q1.min() - 1) * 100).clip(upper=QUALI_GAP_CAP_PCT)

    so the two ceilings decide the range of one feature - the batch one for every row the model
    learned from, the live one for every row it is asked about during a race. If the live cap is
    the higher of the two, a car that qualifies between them is handed to the model with a value
    it has never seen, and nothing anywhere reports it: the number is in range, plausible, and
    wrong by construction.

    The comment on the collector's constant has claimed they match since it was written. This is
    the first thing that checks.
    """
    assert entry_list.QUALI_GAP_CAP_PCT == process_inrace.QUALI_GAP_CAP_PCT


def test_a_gap_beyond_the_cap_is_clipped_to_it(monkeypatch):
    """Through the real function, so the cap cannot be satisfied by the constant alone."""
    drivers_raw = pd.DataFrame(
        [
            {"driver_number": 1, "name_acronym": "VER"},
            {"driver_number": 10, "name_acronym": "GAS"},
        ]
    )
    quali = pd.DataFrame(
        [
            {"number": 1, "Q1": 80.0},
            {"number": 10, "Q1": 160.0},  # 100% off the pace, far beyond any cap
        ]
    )

    monkeypatch.setattr(entry_list, "ergast_round", lambda s, r: (None, quali, "", ""))
    monkeypatch.setattr(
        entry_list,
        "build_quali",
        lambda q, d, s, r: pd.DataFrame(
            {
                "Abbreviation": ["VER", "GAS"],
                "Q1": [80.0, 160.0],
            }
        ),
    )

    gaps = entry_list.quali_gaps(2026, 19, drivers_raw)
    assert gaps.loc[gaps["Driver"] == "VER", "QualiGapPct"].iloc[0] == pytest.approx(0.0)
    assert gaps.loc[gaps["Driver"] == "GAS", "QualiGapPct"].iloc[0] == entry_list.QUALI_GAP_CAP_PCT


def test_no_qualifying_data_yields_an_empty_frame_with_the_right_columns(monkeypatch):
    """A race whose qualifying Ergast does not have yet must produce a frame the caller can merge
    on, not one that raises halfway through building the entry list."""
    monkeypatch.setattr(entry_list, "ergast_round", lambda s, r: (None, None, "", ""))
    gaps = entry_list.quali_gaps(2026, 19, pd.DataFrame())
    assert list(gaps.columns) == ["Driver", "QualiGapPct"]
    assert gaps.empty
