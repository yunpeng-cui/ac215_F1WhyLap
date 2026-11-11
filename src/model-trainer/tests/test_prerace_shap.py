"""Exact SHAP for the pre-race win probability: the values rebuild the number shown, input by input."""

import numpy as np
import pandas as pd
import prerace_shap
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fitted(width: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(300, width)), columns=[f"x{j}" for j in range(width)])
    X.iloc[::17, 1] = np.nan  # imputation is part of the pipeline being explained
    y = np.digitize(X["x0"].fillna(0) + rng.normal(scale=0.5, size=300), [-0.5, 0.8])
    events = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
    return events.fit(X, y), X


@pytest.mark.parametrize("width", [3, 6])
def test_values_add_up_to_the_win_probability(width):
    events, X = fitted(width)
    phi, base, p = prerace_shap.win_shap(events, X)
    np.testing.assert_allclose(p, events.predict_proba(X)[:, 0], atol=1e-12)
    np.testing.assert_allclose(base + phi.sum(axis=1), p, atol=1e-12)


def test_an_input_the_model_ignores_gets_nothing():
    events, X = fitted(3)
    events[-1].coef_[:, 2] = 0.0
    phi, _, _ = prerace_shap.win_shap(events, X)
    assert np.abs(phi[:, 2]).max() == 0.0


def test_the_strongest_input_matters_most():
    events, X = fitted(3)
    phi, _, _ = prerace_shap.win_shap(events, X)
    assert np.abs(phi).mean(axis=0).argmax() == 0


def test_every_pre_race_input_has_a_plain_label():
    from train_prerace import FEATURES

    assert set(FEATURES) <= set(prerace_shap.LABELS)
