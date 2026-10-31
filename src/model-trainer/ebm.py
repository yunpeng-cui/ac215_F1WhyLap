"""Explainable Boosting Machine: an additive model you can read off feature by feature.

Candidate 3. An EBM fits one shape function per feature by cyclic boosting over single features,
then optionally a small number of pairwise interaction terms. The prediction is the sum of those
shapes, so the model's own answer to "why" is a set of curves rather than an attribution method
layered on afterwards - which matters here, because the product has to explain a probability to
a viewer mid-race.

Two things to know before reading its numbers.

**Its capacity knob is `interactions`, not depth.** With `interactions=0` it cannot represent
"a worn tyre matters more under a safety car" at all; each feature contributes independently.
That is the restriction that buys the interpretability, and it is also the one most likely to
cost accuracy on this problem, where the gradient boosting result already showed interactions
carrying real signal.

**`outer_bags` multiplies the cost.** The default of 14 fits fourteen models and averages them.
In an expanding window that is fourteen times the work on every one of 24 retrains, so this
wrapper defaults it down and leaves raising it to a deliberate choice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Low where the library is high: an expanding-window backtest refits on every race, so a setting
# that costs 14 models per fit costs 14 x 24 x 2 models per configuration.
DEFAULTS = {
    "outer_bags": 4,
    "inner_bags": 0,
    "learning_rate": 0.02,
    "max_rounds": 2000,
    "early_stopping_rounds": 50,
    "interactions": 0,
    "max_bins": 256,
    "min_samples_leaf": 4,
}


class EBMModel:
    """An EBM behind the same small interface as the other candidates.

    Args:
        numeric: numeric column names, in the order the model is given them.
        categorical: categorical column names, declared to the library rather than inferred.
        params: overrides on DEFAULTS.
        seed: random seed.
    """

    needs_groups = False
    needs_race_order = False

    def __init__(
        self,
        numeric: list[str],
        categorical: list[str],
        params: dict | None = None,
        seed: int = 0,
    ):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.columns = self.numeric + self.categorical
        self.params = {**DEFAULTS, "random_state": seed, **(params or {})}
        self.model = None
        self.levels_: dict[str, set[str]] = {}

    def _frame(self, X: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        out = X[self.columns].copy()
        for column in self.categorical:
            values = out[column].astype(str)
            if fitting:
                self.levels_[column] = set(values.unique())
            # A level the fit never saw becomes missing rather than a new category, which is what
            # should happen to a driver debuting in the race being predicted.
            out[column] = values.where(values.isin(self.levels_[column]))
        for column in self.numeric:
            out[column] = pd.to_numeric(out[column], errors="coerce")
        return out

    @property
    def feature_types(self) -> list[str]:
        return ["continuous"] * len(self.numeric) + ["nominal"] * len(self.categorical)

    def fit(self, X, y, sample_weight=None):
        from interpret.glassbox import ExplainableBoostingClassifier

        frame = self._frame(X, fitting=True)
        self.model = ExplainableBoostingClassifier(
            feature_names=list(self.columns), feature_types=self.feature_types, **self.params
        )
        self.model.fit(frame, np.asarray(y), sample_weight=sample_weight)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(self._frame(X, fitting=False))

    # ---------- what the explanation layer needs ----------

    def decision_function(self, X) -> np.ndarray:
        """The raw score, before the logistic link: beta_0 + sum_j f_j(x_j) + interaction terms."""
        return np.asarray(self.model.decision_function(self._frame(X, fitting=False)), dtype=float)

    def contributions(self, X) -> tuple[np.ndarray, list[str]]:
        """Per-term contributions to the raw score, read straight off the shape functions.

        Nothing is attributed here and nothing is approximated: for an EBM these numbers *are*
        the model, so the row sums reproduce `decision_function` to floating-point. The other
        two candidates need an attribution method to reach the same place; this one does not,
        which is the concrete form of the argument for choosing it.
        """
        terms = np.asarray(self.model.eval_terms(self._frame(X, fitting=False)), dtype=float)
        intercept = float(np.ravel(self.model.intercept_)[0])
        baseline = np.full((terms.shape[0], 1), intercept)
        return np.hstack([terms, baseline]), [*list(self.model.term_names_), "_baseline"]

    # ---------- reading the model ----------

    def shapes(self) -> pd.DataFrame:
        """Per-term importance, which for an EBM is a property of the model rather than an
        attribution computed over it afterwards."""
        names = self.model.term_names_
        scores = self.model.term_importances()
        return pd.DataFrame({"term": names, "importance": scores}).sort_values("importance", ascending=False)
