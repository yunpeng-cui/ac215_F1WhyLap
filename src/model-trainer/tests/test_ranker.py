"""Tests for the listwise ranker and the mapping from its scores to probabilities.

A ranker's output is an unbounded relevance score. Everything that makes it usable here lives in
the conversion, so that is where the tests are: the order the ranker produced must survive, the
temperature must actually control sharpness, and the result must be a probability distribution
over the drivers in a lap rather than a set of unrelated numbers.
"""

import numpy as np
import pandas as pd
import pytest
from ranker import LambdaRankModel


def make_laps(laps: int = 120, drivers: int = 8, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Laps where the car in front usually wins, so there is an order to learn."""
    rng = np.random.default_rng(seed)
    rows, won, groups = [], [], []
    for lap in range(laps):
        quality = rng.normal(size=drivers)
        order = np.argsort(-quality)
        for rank, _who in enumerate(order):
            rows.append(
                {
                    "Position": float(rank + 1),
                    "GapToLeader": float(rank) * 2.0 + rng.normal() * 0.1,
                    "TyreLife": float(rng.integers(1, 30)),
                    "Compound": rng.choice(["SOFT", "MEDIUM", "HARD"]),
                }
            )
            won.append(1 if rank == 0 else 0)
            groups.append(lap)
    return pd.DataFrame(rows), np.array(won), np.array(groups)


NUMERIC = ["Position", "GapToLeader", "TyreLife"]
CATEGORICAL = ["Compound"]


def fitted(temperature: float = 1.0, seed: int = 0) -> tuple[LambdaRankModel, pd.DataFrame, np.ndarray]:
    X, y, groups = make_laps(seed=seed)
    model = LambdaRankModel(
        NUMERIC, CATEGORICAL, params={"n_estimators": 40, "temperature": temperature, "min_child_samples": 20}
    ).fit(X, y, groups=groups)
    return model, X, groups


# ---------- the distribution ----------


def test_probabilities_sum_to_one_within_every_lap():
    model, X, groups = fitted()
    win = model.predict_proba(X, groups=groups)[:, 1]
    totals = pd.Series(win).groupby(groups).sum()
    assert np.allclose(totals.to_numpy(), 1.0)


def test_probabilities_stay_inside_the_unit_interval():
    model, X, groups = fitted()
    out = model.predict_proba(X, groups=groups)
    assert np.all(out >= 0) and np.all(out <= 1)
    assert np.allclose(out.sum(axis=1), 1.0)


# ---------- the temperature ----------


def test_a_lower_temperature_concentrates_the_probability():
    """The whole point of sweeping it: the ranker fixes the order, the temperature decides how
    confidently that order is expressed."""
    sharp, X, groups = fitted(temperature=0.25)
    flat, _, _ = fitted(temperature=4.0)
    peak_sharp = pd.Series(sharp.predict_proba(X, groups=groups)[:, 1]).groupby(groups).max().mean()
    peak_flat = pd.Series(flat.predict_proba(X, groups=groups)[:, 1]).groupby(groups).max().mean()
    assert peak_sharp > peak_flat


def test_the_temperature_never_changes_the_order_the_ranker_produced():
    """A monotone transform of the scores: calibration may be wrong without the ranking being
    wrong, and the tests have to be able to tell those two failures apart."""
    sharp, X, groups = fitted(temperature=0.25)
    flat, _, _ = fitted(temperature=4.0)
    a = pd.Series(sharp.predict_proba(X, groups=groups)[:, 1]).groupby(groups).rank()
    b = pd.Series(flat.predict_proba(X, groups=groups)[:, 1]).groupby(groups).rank()
    assert np.allclose(a.to_numpy(), b.to_numpy())


def test_a_huge_temperature_approaches_an_even_split():
    model, X, groups = fitted(temperature=1e6)
    win = model.predict_proba(X, groups=groups)[:, 1]
    assert np.allclose(win, 1.0 / 8, atol=1e-3)


# ---------- what it learned ----------


def test_the_leader_is_ranked_above_the_rest():
    model, X, groups = fitted()
    win = model.predict_proba(X, groups=groups)[:, 1]
    frame = X.assign(win=win, lap=groups)
    best = frame.loc[frame.groupby("lap")["win"].idxmax()]
    assert (best["Position"] == 1.0).mean() > 0.8


# ---------- the podium comes from the same ordering ----------


def test_podium_probabilities_are_valid_and_sum_to_three_per_lap():
    model, X, groups = fitted()
    podium = model.predict_target(X, "podium", groups=groups)
    assert np.all(podium >= 0) and np.all(podium <= 1)
    totals = pd.Series(podium).groupby(groups).sum()
    assert np.allclose(totals.to_numpy(), 3.0, atol=0.05)


def test_a_lap_with_three_or_fewer_cars_puts_everyone_on_the_podium():
    model, X, groups = fitted()
    tiny = X.head(3)
    assert np.allclose(model.predict_target(tiny, "podium", groups=np.zeros(3)), 1.0)


# ---------- what it refuses ----------


def test_fitting_without_groups_is_an_error():
    X, y, _ = make_laps(laps=10)
    with pytest.raises(ValueError, match="groups"):
        LambdaRankModel(NUMERIC, CATEGORICAL).fit(X, y)


def test_predicting_without_groups_is_an_error():
    model, X, _ = fitted()
    with pytest.raises(ValueError, match="groups"):
        model.predict_proba(X)


def test_a_category_unseen_in_training_is_treated_as_missing():
    model, X, _ = fitted()
    novel = X.head(4).copy()
    novel["Compound"] = "INTERMEDIATE"
    out = model.predict_proba(novel, groups=np.zeros(4))
    assert np.isfinite(out).all()
