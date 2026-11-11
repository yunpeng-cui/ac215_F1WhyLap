import numpy as np
import pandas as pd

from run_prerace_lgbm_experiment import _fit_lightgbm, _predict


def synthetic() -> pd.DataFrame:
    rows = []
    for season in range(2018, 2023):
        for race in range(1, 5):
            for driver in range(1, 7):
                rows.append(
                    {
                        "Season": season,
                        "Round": race,
                        "DriverId": f"d{driver}",
                        "TeamId": f"t{driver % 2}",
                        "GridPosition": driver,
                        "QualiPosition": driver,
                        "DriverForm3": driver + race / 10,
                        "QualiGapPct": driver / 100,
                        "DriverPodiumRate3": 1 / driver,
                        "TeamForm3": driver / 2,
                        "PitLaneStart": 0,
                        "PriorRaceCount": race - 1,
                        "QualiPositionMissing": 0,
                        "Q1Missing": 0,
                        "FinishPosition": driver,
                    }
                )
    return pd.DataFrame(rows)


def test_synthetic_lightgbm_regression_and_probability_shapes():
    df = synthetic()
    events, position = _fit_lightgbm(df, {"num_leaves": 7, "min_child_samples": 2})
    pos, win, podium = _predict(events, position, df)
    assert pos.shape == (len(df),)
    assert np.isfinite(pos).all()
    assert np.isfinite(win).all() and np.isfinite(podium).all()
    assert np.all((0 <= win) & (win <= podium) & (podium <= 1))
