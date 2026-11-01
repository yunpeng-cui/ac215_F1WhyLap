"""Tests for the LightGBM model.

The constraint machinery is what needs guarding. A monotone constraint is handed to LightGBM as a
positional list, so a change to the feature set can silently move a constraint onto a different
column, and the model would still train and still look fine.
"""

import numpy as np
import pandas as pd
import pytest
from gbm import MONOTONE, LightGBMModel, constraint_vector


def make_data(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """A better Position genuinely raises the chance of winning, plus an unrelated column."""
    rng = np.random.default_rng(seed)
    position = rng.integers(1, 21, size=n)
    noise = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "Position": position.astype(float),
            "GapToLeader": position * 2.0 + rng.normal(size=n),
            "TyreLife": rng.integers(1, 40, size=n).astype(float),
            "Compound": rng.choice(["SOFT", "MEDIUM", "HARD"], size=n),
        }
    )
    y = ((21 - position) / 20 + 0.3 * noise > 0.75).astype(int)
    return X, y


# ---------- the constraint vector ----------


def test_constraints_line_up_with_the_column_order_given():
    columns = ["TyreLife", "Position", "driver_won_rate"]
    assert constraint_vector(columns) == [0, -1, +1]


def test_an_unknown_column_is_left_unconstrained():
    assert constraint_vector(["something_new"]) == [0]


def test_reordering_the_columns_reorders_the_constraints():
    a = constraint_vector(["Position", "TyreLife"])
    b = constraint_vector(["TyreLife", "Position"])
    assert a == [-1, 0] and b == [0, -1]


def test_rank_like_features_are_constrained_downwards():
    """Position, grid slot and a mean finishing position are all 'bigger is worse' scales."""
    for name in ("Position", "GridPosition", "QualiGapPct", "driver_mean_finish", "TeamForm3"):
        assert MONOTONE[name] == -1, name


def test_a_record_of_winning_is_constrained_upwards():
    for name in ("driver_won_rate", "team_won_rate", "cars_ahead_owing_stop"):
        assert MONOTONE[name] == +1, name


def test_ambiguous_features_are_deliberately_left_free():
    """Tyre age and laps remaining have no single direction, so they must not be constrained."""
    for name in ("TyreLife", "LapsRemaining", "Stops", "TrackTemp"):
        assert name not in MONOTONE, name


# ---------- the model ----------


def test_the_model_holds_its_column_order_between_fit_and_predict():
    X, y = make_data()
    model = LightGBMModel(["Position", "GapToLeader", "TyreLife"], ["Compound"], params={"n_estimators": 20}).fit(X, y)
    shuffled = X[["Compound", "TyreLife", "GapToLeader", "Position"]]
    assert np.allclose(model.predict_proba(X), model.predict_proba(shuffled))


def test_a_monotone_fit_never_rewards_a_worse_position():
    """The constraint exists so the model cannot produce the explanation that dropping back helped."""
    X, y = make_data()
    model = LightGBMModel(
        ["Position", "GapToLeader", "TyreLife"], ["Compound"], params={"n_estimators": 120}, monotone=True
    ).fit(X, y)
    probe = pd.DataFrame(
        {
            "Position": np.arange(1, 21, dtype=float),
            "GapToLeader": np.full(20, 20.0),
            "TyreLife": np.full(20, 15.0),
            "Compound": ["MEDIUM"] * 20,
        }
    )
    win = model.predict_proba(probe)[:, 1]
    assert np.all(np.diff(win) <= 1e-9), "win probability rose with a worse position"


def test_turning_the_constraint_off_is_possible_and_visible():
    X, y = make_data()
    free = LightGBMModel(
        ["Position", "GapToLeader", "TyreLife"], ["Compound"], params={"n_estimators": 60}, monotone=False
    ).fit(X, y)
    assert free.model.get_params().get("monotone_constraints") is None


def test_categoricals_go_in_without_one_hot_expansion():
    X, y = make_data()
    model = LightGBMModel(["Position"], ["Compound"], params={"n_estimators": 20}).fit(X, y)
    assert model.model.n_features_ == 2  # one numeric plus one categorical, not three dummies


def test_a_category_unseen_in_training_is_treated_as_missing_rather_than_failing():
    """A driver debuting in the race being predicted has no level in the training data."""
    X, y = make_data()
    model = LightGBMModel(["Position"], ["Compound"], params={"n_estimators": 20}).fit(X, y)
    novel = pd.DataFrame({"Position": [3.0], "Compound": ["INTERMEDIATE"]})
    out = model.predict_proba(novel)
    assert out.shape == (1, 2) and np.isfinite(out).all()


def test_probabilities_are_valid():
    X, y = make_data()
    model = LightGBMModel(["Position", "GapToLeader"], ["Compound"], params={"n_estimators": 40}).fit(X, y)
    out = model.predict_proba(X)
    assert np.all(out >= 0) and np.all(out <= 1)
    assert np.allclose(out.sum(axis=1), 1.0)


def test_sample_weights_change_the_fit():
    X, y = make_data()
    plain = LightGBMModel(["Position"], [], params={"n_estimators": 40}, seed=0).fit(X, y)
    weights = np.where(np.arange(len(X)) < len(X) // 2, 0.01, 1.0)
    weighted = LightGBMModel(["Position"], [], params={"n_estimators": 40}, seed=0).fit(X, y, sample_weight=weights)
    assert not np.allclose(plain.predict_proba(X), weighted.predict_proba(X))


def test_the_same_seed_reproduces_the_same_model():
    X, y = make_data()
    a = LightGBMModel(["Position", "GapToLeader"], [], params={"n_estimators": 40}, seed=7).fit(X, y)
    b = LightGBMModel(["Position", "GapToLeader"], [], params={"n_estimators": 40}, seed=7).fit(X, y)
    assert np.allclose(a.predict_proba(X), b.predict_proba(X))


def test_feature_importances_are_named():
    X, y = make_data()
    model = LightGBMModel(["Position", "GapToLeader"], ["Compound"], params={"n_estimators": 20}).fit(X, y)
    importances = model.feature_importances_
    assert set(importances) == {"Position", "GapToLeader", "Compound"}


def test_a_missing_numeric_value_does_not_stop_a_fit():
    X, y = make_data()
    X.loc[: len(X) // 10, "GapToLeader"] = np.nan
    model = LightGBMModel(["Position", "GapToLeader"], [], params={"n_estimators": 20}).fit(X, y)
    assert np.isfinite(model.predict_proba(X)).all()


@pytest.mark.parametrize("missing", ["Position", "Compound"])
def test_a_column_absent_at_prediction_time_is_an_error_not_a_guess(missing):
    X, y = make_data()
    model = LightGBMModel(["Position"], ["Compound"], params={"n_estimators": 20}).fit(X, y)
    with pytest.raises(KeyError):
        model.predict_proba(X.drop(columns=[missing]))


# ---------- controlling how far boosting runs ----------


def race_order(n: int, races: int = 40) -> np.ndarray:
    """A race ordinal per row, in chronological order, with equal-sized races."""
    return np.repeat(np.arange(races), int(np.ceil(n / races)))[:n]


def test_boosting_runs_to_the_full_count_when_early_stopping_is_off():
    X, y = make_data(800)
    model = LightGBMModel(["Position", "GapToLeader"], [], params={"n_estimators": 30}).fit(X, y)
    assert model.best_iteration_ is None
    assert model.model.n_estimators_ == 30


def test_early_stopping_cuts_boosting_short():
    """400 trees was measured to be far past the point where validation stops improving."""
    X, y = make_data(2000)
    model = LightGBMModel(
        ["Position", "GapToLeader", "TyreLife"],
        [],
        params={"n_estimators": 400, "early_stopping_rounds": 10},
    ).fit(X, y, order=race_order(len(X)))
    assert model.best_iteration_ is not None
    assert model.best_iteration_ < 400, "early stopping never triggered"
    assert np.isfinite(model.predict_proba(X)).all()


def test_the_holdout_splits_whole_races_never_half_of_one():
    """A race with laps on both sides would let the stopping decision score itself on a race
    it had already trained on, and boosting would be allowed to run too long."""
    model = LightGBMModel(["Position"], [])
    order = race_order(1000, races=50)
    held = model._holdout(order, rounds=10)
    assert held is not None
    train_races, held_races = set(order[~held]), set(order[held])
    assert not (train_races & held_races), "a race appears on both sides of the split"
    assert len(held_races) == 10


def test_the_holdout_is_the_most_recent_races_not_a_random_slice():
    model = LightGBMModel(["Position"], [])
    order = race_order(1000, races=50)
    held = model._holdout(order, rounds=10)
    assert min(order[held]) > max(order[~held]), "the holdout must be the later races"


def test_early_stopping_is_skipped_when_there_is_too_little_history():
    """Giving away ten of twelve races would leave almost nothing to train on."""
    model = LightGBMModel(["Position"], [])
    assert model._holdout(race_order(200, races=12), rounds=10) is None


def test_no_order_means_no_early_stopping_rather_than_a_crash():
    X, y = make_data(600)
    model = LightGBMModel(["Position"], [], params={"n_estimators": 20, "early_stopping_rounds": 5}).fit(X, y)
    assert model.best_iteration_ is None and np.isfinite(model.predict_proba(X)).all()
