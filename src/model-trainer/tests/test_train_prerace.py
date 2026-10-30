"""History features of train_prerace.py on a tiny hand made season (no data download needed).

Run: cd src/model-trainer && uv run pytest
"""

import numpy as np
import pandas as pd
from train_prerace import engineer

HISTORY_COLS = ["DriverForm3", "DriverPodiumRate3", "TeamForm3", "PriorRaceCount"]


def sample() -> pd.DataFrame:
    """Two drivers on one team, 3 races in 2022 then 1 in 2023. Grid is 1 / 2 every race."""
    rows = [
        (2022, 1, "a", 1, 2), (2022, 1, "b", 2, 4),
        (2022, 2, "a", 1, 1), (2022, 2, "b", 2, 5),
        (2022, 3, "a", 1, 3), (2022, 3, "b", 2, 6),
        (2023, 1, "a", 1, 7), (2023, 1, "b", 2, 8),
    ]  # fmt: skip
    return pd.DataFrame(
        [
            dict(
                Season=s,
                Round=r,
                DriverId=d,
                TeamId="team",
                GridPosition=g,
                FinishPosition=f,
                QualiPosition=g,
                QualiGapPct=0.0,
                PitLaneStart=0,
                QualiPositionMissing=0,
                Q1Missing=0,
            )  # fmt: skip
            for s, r, d, g, f in rows
        ]
    )


def test_history_is_mean_of_previous_races():
    out = engineer(sample())
    a = out[(out.Season == 2022) & (out.Round == 3) & (out.DriverId == "a")].iloc[0]
    assert a.DriverForm3 == 1.5  # finished 2 then 1
    assert a.DriverPodiumRate3 == 1.0
    assert a.TeamForm3 == 3.0  # team means 3.0 and 3.0
    assert a.PriorRaceCount == 2


def test_season_reset_and_row_order_independence():
    raw = sample()
    a = engineer(raw)
    b = engineer(raw.sample(frac=1, random_state=3))
    pd.testing.assert_frame_equal(a, b)
    first = a[(a.Season == 2023) & (a.DriverId == "a")].iloc[0]
    assert first.PriorRaceCount == 0
    assert first.DriverForm3 == first.GridPosition
    assert np.isnan(first.TeamForm3)


def test_current_result_never_leaks_into_features():
    raw = sample()
    original = engineer(raw)
    raw.loc[(raw.Season == 2022) & (raw.Round == 2), "FinishPosition"] = 20
    alternate = engineer(raw)
    use = (original.Season == 2022) & (original.Round <= 2)
    np.testing.assert_allclose(original.loc[use, HISTORY_COLS], alternate.loc[use, HISTORY_COLS], equal_nan=True)


def test_split_labels():
    out = engineer(sample())
    assert set(out.loc[out.Season == 2022, "Split"]) == {"train"}
    assert set(out.loc[out.Season == 2023, "Split"]) == {"validation"}
