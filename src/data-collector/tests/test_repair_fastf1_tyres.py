"""repair_fastf1_tyres: OpenF1 stints fill and correct FastF1's tyre columns (no network)."""

import pandas as pd
import pytest
from repair_fastf1_tyres import repair


def fastf1_laps():
    # Car 1: laps 1-10, stops after lap 5. FastF1 lost laps 1-3 and restarted the tyre count at 4.
    laps = pd.DataFrame({"DriverNumber": ["1"] * 10, "LapNumber": [float(n) for n in range(1, 11)]})
    laps["Stint"] = [None, None, None, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    laps["Compound"] = [None, None, None, "MEDIUM", "MEDIUM", "HARD", "HARD", "HARD", "HARD", "HARD"]
    laps["TyreLife"] = [None, None, None, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    return laps


def stints(second_compound="HARD"):
    return pd.DataFrame({
        "driver_number": [1, 1], "stint_number": [1, 2], "lap_start": [1, 5], "lap_end": [5, 10],
        "compound": ["MEDIUM", second_compound], "tyre_age_at_start": [0, 0],
    })  # fmt: skip


def test_fills_the_gap_and_corrects_the_restarted_tyre_age():
    repaired, report = repair(fastf1_laps(), stints())
    assert report["filled_where_missing"] == 3 and report["missing_after"] == 0
    assert report["compound_agreement"] == 1.0
    assert repaired["Compound"].tolist()[:5] == ["MEDIUM"] * 5
    # the in-lap (5) stays on the old set, as FastF1 records it; the count runs from lap 1
    assert repaired["TyreLife"].tolist() == [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    assert repaired["LapNumber"].equals(fastf1_laps()["LapNumber"])  # timing columns untouched


def test_refuses_stints_that_disagree_with_fastf1():
    with pytest.raises(ValueError, match="agree"):
        repair(fastf1_laps(), stints(second_compound="SOFT"))
