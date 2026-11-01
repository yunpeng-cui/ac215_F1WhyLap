"""Live processing: the same per-lap features, without a finished race to lean on (ADR-012).

Run: cd src/data-processor && uv run pytest
"""

import pandas as pd
import pytest
from process_inrace import FEATURES, process_race
from test_process_inrace import DRIVERS, make_race


def entry_frame(total_laps=50):
    """What entry_list.py freezes before lights out."""
    del total_laps
    return pd.DataFrame(
        {
            "DriverNumber": [str(i + 1) for i in range(6)],
            "Driver": DRIVERS,
            "DriverId": [c.lower() for c in DRIVERS],
            "TeamId": ["t1", "t1", "t2", "t2", "t3", "t3"],
            "TeamName": ["T1", "T1", "T2", "T2", "T3", "T3"],
            "GridPosition": [1.0, 2, 3, 4, 5, 6],
            "PitLaneStart": [0, 0, 0, 0, 0, 0],
            "QualiGapPct": [0.0, 0.3, 0.6, 0.9, 1.2, 1.5],
            "TeamForm3": [3.0, 3.0, 7.0, 7.0, 11.0, 11.0],
        }
    )


def live_race(n_laps=10, total_laps=50, **kwargs):
    """Process a part-run race the way the live runner does."""
    tables = make_race(n_laps=n_laps, **kwargs)
    laps = tables[0] if isinstance(tables, tuple) else tables
    event = pd.DataFrame({"EventName": ["Test GP"], "TotalLaps": [total_laps]})
    return process_race(
        2026,
        1,
        laps=laps,
        results=None,
        quali=None,
        weather=None,
        track_status=None,
        event=event,
        race_control=None,
        live=True,
        entry=entry_frame(),
    )


# ---------- the gates that must not fire mid-race ----------


def test_a_race_ten_laps_into_fifty_is_processed_not_excluded():
    """The distance gate asks whether a race is complete enough to train on. Live, it never is."""
    df, report = live_race(n_laps=10, total_laps=50)
    assert not report["excluded"], report["reason"]
    assert df is not None and len(df) > 0


def test_the_same_prefix_is_excluded_in_batch_mode():
    """The gate still protects the training table; only the live path steps around it."""
    laps = make_race(n_laps=10)
    laps = laps[0] if isinstance(laps, tuple) else laps
    results = pd.DataFrame(
        {
            "DriverNumber": [str(i + 1) for i in range(6)],
            "Abbreviation": DRIVERS,
            "DriverId": [c.lower() for c in DRIVERS],
            "TeamId": ["t1", "t1", "t2", "t2", "t3", "t3"],
            "Position": [1.0, 2, 3, 4, 5, 6],
            "GridPosition": [1.0, 2, 3, 4, 5, 6],
        }
    )
    event = pd.DataFrame({"EventName": ["Test GP"], "TotalLaps": [50]})
    _df, report = process_race(2026, 1, laps=laps, results=results, event=event)
    assert report["excluded"]
    assert "laps run" in report["reason"]


def test_a_few_green_laps_do_not_exclude_a_live_race():
    df, report = live_race(n_laps=4, total_laps=50)
    assert not report["excluded"], report["reason"]
    assert df is not None


# ---------- labels ----------


def test_live_rows_carry_no_outcome():
    """`won` and `podium` are the answer; a live row must not pretend to have one."""
    df, _report = live_race()
    for column in ("won", "podium"):
        assert column not in df.columns
    assert df["FinishPosition"].isna().all()


# ---------- identity and the pre-race features ----------


def test_identity_and_grid_come_from_the_entry_list():
    df, report = live_race()
    assert set(df["DriverId"]) == {c.lower() for c in DRIVERS}
    assert report["unmatched_share"] == 0.0
    first = df[df["Driver"] == "AAA"].iloc[0]
    assert first["GridPosition"] == 1.0
    assert first["TeamId"] == "t1"


def test_quali_gap_and_team_form_come_from_the_entry_list():
    """Both are pre-race facts the live path cannot recompute from the race itself."""
    df, _report = live_race()
    assert df["QualiGapPct"].notna().all()
    assert df["TeamForm3"].notna().all()


def test_every_model_feature_is_present_live():
    """The live frame must line up with the columns the model was fitted on."""
    df, _report = live_race()
    missing = [c for c in FEATURES if c not in df.columns]
    assert missing == []


# ---------- the dangerous one ----------


def test_race_progress_uses_the_scheduled_distance_not_the_laps_run():
    """Without TotalLaps the fallback is the highest lap seen, which mid-race pins this to 1.0.

    It fails silently and produces plausible numbers, which is why the entry list carries the
    scheduled distance (ADR-012).
    """
    df, _report = live_race(n_laps=10, total_laps=50)
    assert df["RaceProgress"].max() == pytest.approx(10 / 50)
    assert df["LapsRemaining"].min() == pytest.approx(40)


def test_live_without_an_entry_list_is_refused():
    laps = make_race(n_laps=10)
    laps = laps[0] if isinstance(laps, tuple) else laps
    with pytest.raises(ValueError, match="entry list"):
        process_race(2026, 1, laps=laps, results=None, live=True, entry=None)
