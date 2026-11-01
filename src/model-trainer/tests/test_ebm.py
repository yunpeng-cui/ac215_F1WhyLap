"""Tests for the EBM wrapper.

An EBM is slow enough that every test here runs on a few hundred rows with the cheapest settings
that still exercise the behaviour. What is worth guarding is the wrapper rather than the library:
the column order it holds, how it treats a category it never saw, and the one setting that
decides whether the model is additive at all.
"""

import numpy as np
import pandas as pd
import pytest
from ebm import DEFAULTS, EBMModel

CHEAP = {"outer_bags": 1, "inner_bags": 0, "max_rounds": 40, "max_bins": 32, "learning_rate": 0.25}


def make_data(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    position = rng.integers(1, 21, size=n)
    X = pd.DataFrame(
        {
            "Position": position.astype(float),
            "GapToLeader": position * 2.0 + rng.normal(size=n),
            "TyreLife": rng.integers(1, 40, size=n).astype(float),
            "Compound": rng.choice(["SOFT", "MEDIUM", "HARD"], size=n),
        }
    )
    y = ((21 - position) / 20 + 0.3 * rng.normal(size=n) > 0.75).astype(int)
    return X, y


def fitted(**params) -> tuple[EBMModel, pd.DataFrame, np.ndarray]:
    X, y = make_data()
    model = EBMModel(["Position", "GapToLeader", "TyreLife"], ["Compound"], params={**CHEAP, **params}).fit(X, y)
    return model, X, y


# ---------- defaults that exist for a reason ----------


def test_bagging_is_turned_down_from_the_library_default():
    """The library bags 14 models per fit. A backtest refits 48 times per configuration, so the
    library's default would cost 672 model fits to measure one setting."""
    assert DEFAULTS["outer_bags"] <= 4


def test_the_model_is_additive_unless_interactions_are_asked_for():
    """`interactions` is what decides whether the shape functions are the whole model. Defaulting
    it above zero would quietly give up the property the candidate exists to test."""
    assert DEFAULTS["interactions"] == 0


# ---------- the wrapper ----------


def test_column_order_is_held_between_fit_and_predict():
    model, X, _ = fitted()
    shuffled = X[["Compound", "TyreLife", "GapToLeader", "Position"]]
    assert np.allclose(model.predict_proba(X), model.predict_proba(shuffled))


def test_feature_types_line_up_with_the_columns():
    model, _, _ = fitted()
    assert model.feature_types == ["continuous"] * 3 + ["nominal"]
    assert len(model.feature_types) == len(model.columns)


def test_probabilities_are_valid():
    model, X, _ = fitted()
    out = model.predict_proba(X)
    assert np.all(out >= 0) and np.all(out <= 1)
    assert np.allclose(out.sum(axis=1), 1.0)


def test_a_category_unseen_in_training_becomes_missing_rather_than_an_error():
    """A driver debuting in the race being predicted has no level in the training data."""
    model, _, _ = fitted()
    novel = pd.DataFrame({"Position": [3.0], "GapToLeader": [5.0], "TyreLife": [10.0], "Compound": ["INTERMEDIATE"]})
    out = model.predict_proba(novel)
    assert out.shape == (1, 2) and np.isfinite(out).all()


def test_a_missing_numeric_value_does_not_stop_a_fit():
    X, y = make_data()
    X.loc[: len(X) // 10, "GapToLeader"] = np.nan
    model = EBMModel(["Position", "GapToLeader"], [], params=CHEAP).fit(X, y)
    assert np.isfinite(model.predict_proba(X)).all()


@pytest.mark.parametrize("missing", ["Position", "Compound"])
def test_a_column_absent_at_prediction_time_is_an_error_not_a_guess(missing):
    model, X, _ = fitted()
    with pytest.raises(KeyError):
        model.predict_proba(X.drop(columns=[missing]))


# ---------- what makes it worth having ----------


def test_the_model_reports_per_term_importance():
    """The reason to run an EBM at all: the explanation is a property of the model, not an
    attribution method applied afterwards."""
    model, _, _ = fitted()
    shapes = model.shapes()
    assert set(shapes.columns) == {"term", "importance"}
    assert len(shapes) >= len(model.columns)
    assert shapes["importance"].is_monotonic_decreasing


def test_asking_for_interactions_adds_paired_terms():
    model, _, _ = fitted(interactions=2)
    terms = model.shapes()["term"].tolist()
    assert any("&" in t for t in terms), "an interaction term should name both of its features"


def test_sample_weights_change_the_fit():
    X, y = make_data()
    plain = EBMModel(["Position"], [], params=CHEAP, seed=0).fit(X, y)
    weights = np.where(np.arange(len(X)) < len(X) // 2, 0.01, 1.0)
    weighted = EBMModel(["Position"], [], params=CHEAP, seed=0).fit(X, y, sample_weight=weights)
    assert not np.allclose(plain.predict_proba(X), weighted.predict_proba(X))
