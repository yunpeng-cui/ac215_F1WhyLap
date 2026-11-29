import numpy as np
import pandas as pd
from run_prerace_rf_experiment import FEATURES, _fit_pair, _predictions


def synthetic() -> pd.DataFrame:
    rows = []
    for season in range(2018, 2024):
        for race in range(1, 4):
            for driver in range(1, 7):
                rows.append(
                    {
                        "Season": season,
                        "Round": race,
                        "DriverId": f"d{driver}",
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


def test_synthetic_random_forest_outputs():
    df = synthetic()
    regressor, classifier = _fit_pair(
        df, {"n_estimators": 10, "max_depth": 4, "min_samples_leaf": 1, "max_features": "sqrt"}
    )
    position, win, podium = _predictions(regressor, classifier, df)
    assert position.shape == win.shape == podium.shape == (len(df),)
    assert np.isfinite(position).all()
    assert np.all((0 <= win) & (win <= podium) & (podium <= 1))
    assert list(classifier[-1].classes_) == [0, 1, 2]
    assert set(FEATURES).issubset(df.columns)
