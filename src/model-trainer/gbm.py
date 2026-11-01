"""LightGBM with monotonic constraints, as the model that can represent interactions.

The first experiment showed a linear model running out of capacity: features fixed the late-race
failure, but adding more of them bought nothing on average and measurably cost accuracy in the
closing quarter. The diagnosis was that logistic regression cannot express "the gap to the leader
decides everything under green flag and nothing at all under a safety car", because that is an
interaction. Trees learn it without being told.

Two deliberate choices:

**Categoricals go in natively, not one-hot.** `driver_id` has 44 values and `circuit` about 30.
One-hot would hand the model 70-odd sparse columns and ask it to split them one at a time;
LightGBM partitions a categorical feature directly.

**Monotonic constraints encode what we are certain of.** A car in a better position cannot have a
lower chance of winning, all else equal; a driver whose team has won more often cannot have a
lower one. Constraining those directions regularises the fit and, as importantly, makes the model
defensible: it cannot produce the embarrassing explanation that being further back helped.
Published benchmarks put the accuracy cost of well-specified constraints at a couple of percent.

Note on class balance: a lap has one winner among roughly twenty cars, so the positive rate is
about 5%. `scale_pos_weight` is exposed because it is a standard lever, but re-weighting distorts
exactly the thing we are measuring - the calibration of a probability - so the default leaves it
alone and the sweep has to earn any change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Direction of the effect on the probability of winning, for the features where it is not in
# doubt. +1 means "more of this cannot lower the probability", -1 the reverse, and anything not
# listed is left free. A position number is a rank, so a larger value is a worse place.
MONOTONE = {
    # where the car is
    "Position": -1,
    "GapToLeader": -1,
    "GridPosition": -1,
    "position_share": -1,
    "is_lapped": -1,
    "at_gap_cap": -1,
    # pace and pre-race strength: these are all "slower / worse" scales
    "QualiGapPct": -1,
    "QualiGapPctBest": -1,
    "TeamForm3": -1,
    "driver_mean_finish": -1,
    "team_mean_finish": -1,
    # a record of winning cannot make winning less likely
    "driver_won_rate": +1,
    "driver_podium_rate": +1,
    "team_won_rate": +1,
    "team_podium_rate": +1,
    # cars ahead that still owe a mandatory stop will hand their places back
    "cars_ahead_owing_stop": +1,
}

# Races held out of training to decide when boosting stops. Ten of the 123-146 races in a
# training pool is under 8%, which is affordable; the cost is real, which is why early stopping
# is opt-in rather than the default.
HOLDOUT_RACES = 10

DEFAULTS = {
    "objective": "binary",
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "verbose": -1,
}


def constraint_vector(columns: list[str]) -> list[int]:
    """One entry per column, in the order LightGBM will see them."""
    return [MONOTONE.get(name, 0) for name in columns]


class LightGBMModel:
    """Thin wrapper that keeps column order, categorical dtypes and constraints in step.

    LightGBM takes monotone constraints as a positional list, so the column order used to build
    that list has to be the exact order passed to fit and predict. Holding both in one object is
    what stops a feature set change from silently shifting a constraint onto another column.
    """

    needs_groups = False
    # Asks the backtest for each training row's race ordinal, so early stopping can hold out
    # whole races rather than slicing one in half.
    needs_race_order = True

    def __init__(
        self,
        numeric: list[str],
        categorical: list[str],
        params: dict | None = None,
        monotone: bool = True,
        seed: int = 0,
    ):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.columns = self.numeric + self.categorical
        self.monotone = monotone
        self.params = {**DEFAULTS, "random_state": seed, **(params or {})}
        self.model = None
        self.categories_: dict[str, pd.CategoricalDtype] = {}
        self.best_iteration_ = None

    def _frame(self, X: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        out = X[self.columns].copy()
        for column in self.categorical:
            if fitting:
                self.categories_[column] = pd.CategoricalDtype(sorted(out[column].astype(str).unique()))
            # A level unseen in training becomes missing rather than an error, which is what
            # should happen to a driver who debuts in the race being predicted. The unknown
            # values are blanked first: handing them to astype works today but pandas has
            # deprecated it and will raise.
            known = self.categories_[column].categories
            values = out[column].astype(str)
            out[column] = values.where(values.isin(known)).astype(self.categories_[column])
        for column in self.numeric:
            out[column] = pd.to_numeric(out[column], errors="coerce")
        return out

    def _holdout(self, order, rounds: int | None):
        """The most recent races, reserved for deciding when boosting stops helping.

        Split by race, never by row. A race with some laps in training and the rest in the
        holdout would let the stopping decision score itself on laps whose own race it has
        already seen, and boosting would be allowed to run far past the point where it helps.
        """
        if not rounds or order is None:
            return None
        order = np.asarray(order)
        races = np.unique(order)
        if len(races) < HOLDOUT_RACES * 2:
            return None  # too little history to give any of it away
        return order >= races[-HOLDOUT_RACES]

    def fit(self, X, y, sample_weight=None, order=None):
        import lightgbm as lgb

        frame = self._frame(X, fitting=True)
        y = np.asarray(y)
        params = dict(self.params)
        rounds = params.pop("early_stopping_rounds", None)
        if self.monotone:
            constraints = constraint_vector(self.columns)
            if any(constraints):
                params["monotone_constraints"] = constraints
                params.setdefault("monotone_constraints_method", "advanced")
        self.model = lgb.LGBMClassifier(**params)
        categorical = self.categorical or "auto"

        held = self._holdout(order, rounds)
        if held is None:
            self.model.fit(frame, y, sample_weight=sample_weight, categorical_feature=categorical)
            self.best_iteration_ = None
            return self

        weight = None if sample_weight is None else np.asarray(sample_weight)[~held]
        self.model.fit(
            frame[~held],
            y[~held],
            sample_weight=weight,
            eval_X=frame[held],
            eval_y=y[held],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(rounds, verbose=False)],
            categorical_feature=categorical,
        )
        self.best_iteration_ = self.model.best_iteration_
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._frame(X, fitting=False))

    # ---------- what the explanation layer needs ----------

    def decision_function(self, X) -> np.ndarray:
        """The raw margin, before the logistic link. `predict_proba` is sigma of this."""
        return np.asarray(self.model.predict(self._frame(X, fitting=False), raw_score=True), dtype=float)

    def contributions(self, X) -> tuple[np.ndarray, list[str]]:
        """TreeSHAP contributions to the raw margin, from LightGBM's own implementation.

        Returned as (n_rows, n_features + 1) where the last column is the expected value, so the
        row sums reproduce `decision_function` exactly. That exactness is the whole reason this
        is usable downstream: the explanation layer rescales these into score space, and a
        decomposition that only approximately reconstructed the margin would make the rescaled
        parts only approximately add up to the probability change on screen.
        """
        raw = np.asarray(
            self.model.predict(self._frame(X, fitting=False), pred_contrib=True), dtype=float
        )
        return raw, [*self.columns, "_baseline"]

    @property
    def feature_importances_(self):
        return dict(zip(self.columns, self.model.feature_importances_, strict=True))
