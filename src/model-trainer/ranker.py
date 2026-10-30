"""LambdaMART: learn the order of the drivers in a lap, then turn the order into probabilities.

Candidate 5. Every model so far scores each driver and is judged on how close the number is to
the outcome. A ranker is trained on a different thing: it is rewarded for putting the eventual
winner above the others within a lap, and does not care what value it assigns as long as the
order comes out right.

That difference is the reason to try it and the reason to be careful with it.

**Why it might help.** The product shows an ordering as much as a number - who is most likely to
win, then second, then third. A listwise objective optimises exactly that, and does not spend
capacity getting the absolute level right for cars that are plainly out of contention.

**Why its score is not a probability.** LambdaRank outputs an unbounded relevance score. Nothing
constrains it to any scale, so it has to be mapped onto probabilities before a Brier score means
anything, and the mapping is a modelling choice rather than a formality. This wrapper uses a
softmax over the drivers in the lap with a temperature:

    P(i wins) = exp(score_i / T) / sum_j exp(score_j / T)

A small T sharpens the distribution towards the leader, a large one flattens it. `T` is swept
like any other hyperparameter rather than fixed, because the right value depends on how
confidently the ranker separates the field, which is itself a function of the other settings.
Calibration is therefore measurable here, not assumed: if the ranker orders well but no
temperature produces well-calibrated probabilities, that is the finding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PODIUM_PLACES = 3
DEFAULTS = {
    "objective": "lambdarank",
    "n_estimators": 80,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 1120,
    "reg_lambda": 1.0,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "label_gain": [0, 1],
    "verbose": -1,
}


def _bounds(groups: np.ndarray) -> list[tuple[int, int]]:
    if len(groups) == 0:
        return []
    change = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(groups)]])
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


class LambdaRankModel:
    """A listwise ranker over the drivers in a lap, with a temperature-calibrated softmax."""

    needs_groups = True
    provides_all_targets = True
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
        params = dict(params or {})
        # Not a LightGBM parameter: it governs the mapping from score to probability, which is
        # this wrapper's job rather than the ranker's.
        self.temperature = float(params.pop("temperature", 1.0))
        self.params = {**DEFAULTS, "random_state": seed, **params}
        self.model = None
        self.categories_: dict[str, pd.CategoricalDtype] = {}

    def _frame(self, X: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        out = X[self.columns].copy()
        for column in self.categorical:
            if fitting:
                self.categories_[column] = pd.CategoricalDtype(sorted(out[column].astype(str).unique()))
            values = out[column].astype(str)
            out[column] = values.where(values.isin(self.categories_[column].categories)).astype(
                self.categories_[column]
            )
        for column in self.numeric:
            out[column] = pd.to_numeric(out[column], errors="coerce")
        return out

    def fit(self, X, y, groups=None, sample_weight=None):
        import lightgbm as lgb

        if groups is None:
            raise ValueError("LambdaRankModel needs `groups`: a ranking is only defined within a lap")
        frame = self._frame(X, fitting=True)
        groups = np.asarray(groups)
        sizes = [end - start for start, end in _bounds(groups)]
        self.model = lgb.LGBMRanker(**self.params)
        self.model.fit(
            frame,
            np.asarray(y, dtype=int),
            group=sizes,
            sample_weight=sample_weight,
            categorical_feature=self.categorical or "auto",
        )
        return self

    # ---------- scores to probabilities ----------

    def decision_function(self, X) -> np.ndarray:
        return np.asarray(self.model.predict(self._frame(X, fitting=False)), dtype=float)

    def _softmax(self, scores: np.ndarray, groups: np.ndarray) -> np.ndarray:
        out = np.zeros(len(scores))
        for start, end in _bounds(np.asarray(groups)):
            block = scores[start:end] / max(self.temperature, 1e-6)
            block = np.exp(block - block.max())
            total = block.sum()
            out[start:end] = block / total if total > 0 else 1.0 / (end - start)
        return out

    def predict_proba(self, X, groups=None) -> np.ndarray:
        if groups is None:
            raise ValueError("LambdaRankModel needs `groups` at prediction time too")
        win = self._softmax(self.decision_function(X), groups)
        return np.column_stack([1.0 - win, win])

    def predict_target(self, X, target: str, groups=None) -> np.ndarray:
        scores = self.decision_function(X)
        win = self._softmax(scores, groups)
        if target == "won":
            return win
        # The podium follows from the same ordering rather than from a second, unrelated model:
        # the chance of finishing in the top three is the chance of being drawn in the first
        # three places of a Plackett-Luce ordering built on these weights.
        out = np.zeros(len(scores))
        rng = np.random.default_rng(self.params.get("random_state", 0))
        for start, end in _bounds(np.asarray(groups)):
            size = end - start
            if size <= PODIUM_PLACES:
                out[start:end] = 1.0
                continue
            weights = win[start:end]
            keys = np.log(np.clip(weights, 1e-12, None)) + rng.gumbel(size=(400, size))
            top = np.argpartition(-keys, PODIUM_PLACES - 1, axis=1)[:, :PODIUM_PLACES]
            out[start:end] = np.bincount(top.ravel(), minlength=size) / 400
        return out
