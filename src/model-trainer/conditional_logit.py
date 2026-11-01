"""Conditional logit: one softmax over the drivers running in a lap.

The deployed model fits an independent binary classifier per driver and then divides each lap's
probabilities by their sum. That division is a patch for a constraint the likelihood should carry:
exactly one of the cars on track wins. A conditional logit carries it by construction.

    score_i  = w . x_i                      one linear score per driver
    P(i wins | this lap) = exp(score_i) / sum_j exp(score_j)   over the drivers in that lap

Trained by maximising the log-probability of the driver who actually won, summed over lap
snapshots. This is the top-one case of the Plackett-Luce / rank-ordered logit family, the standard
model for "who wins out of N" and the one a Bayesian study already applied to F1 finishing
positions.

Three properties that matter here, none of which the current pipeline has:

  * the probabilities within a lap sum to one without being rescaled afterwards;
  * a field that shrinks as cars retire is handled automatically, because the denominator is the
    drivers actually present in that snapshot;
  * only *relative* standing drives the answer, so a feature that shifts every car on a lap
    equally (track temperature, say) correctly cancels out.

Podium probability is read off the same fitted scores by sampling finishing orders from the
Plackett-Luce distribution and counting how often a driver lands in the top three, rather than
fitting a second, inconsistent model.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin

PODIUM_PLACES = 3


def _group_bounds(groups: np.ndarray) -> list[tuple[int, int]]:
    """Start and end row of each contiguous group. Rows must already be grouped together."""
    if len(groups) == 0:
        return []
    change = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(groups)]])
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max()  # subtract the max for numerical stability
    exp = np.exp(shifted)
    total = exp.sum()
    return exp / total if total > 0 else np.full_like(exp, 1.0 / len(exp))


class ConditionalLogit(ClassifierMixin, BaseEstimator):
    """A linear scorer trained with a within-group softmax likelihood.

    Args:
        l2: ridge penalty on the weights. The only real hyperparameter.
        fit_intercept: pointless here and off by default. A constant added to every driver in a
            lap cancels in the softmax, so an intercept is unidentifiable.
        max_iter: L-BFGS iterations.
        podium_samples: orderings drawn per lap when deriving podium probability.
        random_state: seed for that sampling.
    """

    def __init__(
        self,
        l2: float = 1.0,
        fit_intercept: bool = False,
        max_iter: int = 300,
        podium_samples: int = 400,
        random_state: int = 0,
    ):
        self.l2 = l2
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.podium_samples = podium_samples
        self.random_state = random_state

    # ---------- fitting ----------

    def fit(self, X, y, groups=None, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if groups is None:
            raise ValueError("ConditionalLogit needs `groups`: which rows share a lap snapshot")
        groups = np.asarray(groups)
        if len(groups) != len(X):
            raise ValueError(f"groups has {len(groups)} rows but X has {len(X)}")

        bounds = _group_bounds(groups)
        # A snapshot with no winner carries no information about who wins; keeping it would add a
        # term with no target. One with a single car is likewise vacuous: its softmax is always 1.
        usable = [(a, b) for a, b in bounds if b - a > 1 and y[a:b].sum() > 0]
        self.n_groups_ = len(usable)
        self.n_features_in_ = X.shape[1]
        if not usable:
            self.coef_ = np.zeros(X.shape[1])
            return self

        # Compact the usable rows into one contiguous block so the whole likelihood can be
        # evaluated with segment operations. Looping over the ~9,000 lap groups in Python on
        # every L-BFGS iteration cost more than the rest of the backtest put together.
        sizes = np.array([b - a for a, b in usable])
        rows = np.concatenate([np.arange(a, b) for a, b in usable])
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        features = X[rows]

        target = y[rows]
        totals = np.add.reduceat(target, starts)  # shares the credit if a lap records two winners
        target = target / np.repeat(np.where(totals > 0, totals, 1.0), sizes)

        if sample_weight is None:
            row_weight = np.ones(len(rows))
        else:
            sample_weight = np.asarray(sample_weight, dtype=float)
            per_group = np.array([float(np.mean(sample_weight[a:b])) for a, b in usable])
            row_weight = np.repeat(per_group, sizes)

        def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
            scores = features @ w
            # Subtract each group's maximum before exponentiating, for numerical stability.
            highest = np.repeat(np.maximum.reduceat(scores, starts), sizes)
            exp = np.exp(scores - highest)
            probability = exp / np.repeat(np.add.reduceat(exp, starts), sizes)
            loss = -float(np.sum(row_weight * target * np.log(np.clip(probability, 1e-12, None))))
            grad = features.T @ (row_weight * (probability - target))
            n = max(self.n_groups_, 1)
            return loss / n + self.l2 * float(w @ w) / 2, grad / n + self.l2 * w

        start = np.zeros(X.shape[1])
        result = minimize(objective, start, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.coef_ = result.x
        self.converged_ = bool(result.success)
        self.n_iter_ = int(result.nit)
        return self

    # ---------- predicting ----------

    def decision_function(self, X) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_

    def predict_proba(self, X, groups=None) -> np.ndarray:
        """P(this driver wins its lap), as a two-column array so it matches sklearn's shape."""
        scores = self.decision_function(X)
        if groups is None:
            raise ValueError("ConditionalLogit needs `groups` at prediction time too")
        groups = np.asarray(groups)
        win = np.zeros(len(scores))
        for a, b in _group_bounds(groups):
            win[a:b] = _softmax(scores[a:b])
        return np.column_stack([1.0 - win, win])

    def predict_podium_proba(self, X, groups=None) -> np.ndarray:
        """P(this driver finishes in the top three), by sampling orderings from the same model.

        Plackett-Luce generates a finishing order by repeatedly drawing the next car in
        proportion to its remaining weight, so the podium follows from the win model rather than
        from a second model that could contradict it.
        """
        scores = self.decision_function(X)
        groups = np.asarray(groups)
        rng = np.random.default_rng(self.random_state)
        out = np.zeros(len(scores))
        for a, b in _group_bounds(groups):
            size = b - a
            if size <= PODIUM_PLACES:
                out[a:b] = 1.0
                continue
            weights = _softmax(scores[a:b])
            # Gumbel top-k: adding Gumbel noise to log-weights and taking the k largest draws
            # exactly the first k of a Plackett-Luce ordering, with no sequential loop.
            gumbel = rng.gumbel(size=(self.podium_samples, size))
            keys = np.log(np.clip(weights, 1e-12, None)) + gumbel
            top = np.argpartition(-keys, PODIUM_PLACES - 1, axis=1)[:, :PODIUM_PLACES]
            counts = np.bincount(top.ravel(), minlength=size)
            out[a:b] = counts / self.podium_samples
        return np.column_stack([1.0 - out, out])
