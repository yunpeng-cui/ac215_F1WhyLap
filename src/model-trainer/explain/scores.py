"""Reading an additive score and its parts out of each of the three candidate models.

This is the only file that knows which model it is talking to. It answers one question per
model - *what is the additive score for each car in this lap, and which parts does it come
from* - and hands back the same object either way, so that `decompose` and everything above it
are written once.

The three differ in how much work the answer takes, and the difference is the practical form of
the argument in `docs/design/INTERPRETABILITY_DESIGN.md`:

    conditional logit   w_j * x_ij           read off the coefficients; exact by definition
    EBM                 f_j(x_ij)            read off the shape functions; exact by definition
    LightGBM            TreeSHAP             an attribution method, run over the model afterwards

Only the third needs a method, and therefore only the third needs the method itself to be
validated. All three reconstruct the score exactly, which `verify` checks rather than assumes:
if the parts do not add back up to the score the model actually produced, nothing downstream of
here means anything.

A note on one-hot columns. The conditional logit is fitted on a one-hot expansion, so its raw
parts are per *level* - `Compound_SOFT`, not `Compound`. They are summed back to the original
column here. The alternative is an explanation that talks about a column the other two models
do not have, which would make the three incomparable for no gain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .decompose import IDENTITY, LOG_SIGMOID, to_z

BASELINE = "_baseline"
TOLERANCE = 1e-6


@dataclass(frozen=True)
class Scored:
    """One lap, from one model: the additive score per car and the parts it is made of.

    `contrib` is in *score* space - the margin for the two tree models, the linear score for the
    conditional logit - and its rows sum to `margin`. The move into `z` space, where the
    normalisation lives, belongs to the pair of snapshots rather than to either one of them, so
    it happens in `decompose.link_scale` and not here.
    """

    drivers: tuple[str, ...]
    margin: np.ndarray
    contrib: np.ndarray
    terms: tuple[str, ...]
    link: str

    @property
    def z(self) -> np.ndarray:
        return to_z(self.margin, self.link)

    def index(self, driver: str) -> int:
        return self.drivers.index(driver)

    def verify(self, tolerance: float = TOLERANCE) -> None:
        """The parts must rebuild the score the model actually produced, and be finite.

        A tolerance check alone passes a NaN straight through: `nan > tolerance` is False, so a
        model that produced nothing at all would be certified correct and the first sign of it
        would be a blank number on screen. Finiteness is checked first and separately.
        """
        if not np.isfinite(self.margin).all():
            raise AssertionError("the model produced a non-finite score")
        if not np.isfinite(self.contrib).all():
            raise AssertionError("a contribution is not finite")
        gap = float(np.max(np.abs(self.contrib.sum(axis=1) - self.margin)))
        if gap > tolerance:
            raise AssertionError(f"contributions miss the score by {gap:.3e}")


def _collapse(names: list[str], contrib: np.ndarray, rename) -> tuple[np.ndarray, tuple[str, ...]]:
    """Sum columns that belong to the same original feature, keeping first-seen order."""
    groups: dict[str, list[int]] = {}
    for position, name in enumerate(names):
        groups.setdefault(rename(name), []).append(position)
    stacked = np.column_stack([contrib[:, cols].sum(axis=1) for cols in groups.values()])
    return stacked, tuple(groups)


def _source_column(name: str, originals: list[str]) -> str:
    """Map `num__Position` or `cat__Compound_SOFT` back to `Position` / `Compound`."""
    bare = name.split("__", 1)[-1]
    if bare in originals:
        return bare
    matches = [c for c in originals if bare.startswith(f"{c}_")]
    return max(matches, key=len) if matches else bare


# ---------- one per candidate ----------


class CondLogitScorer:
    """Candidate 1. The parts are `w_j * x_ij`, which is what the model *is*.

    Nothing is attributed and nothing is approximated. The one wrinkle is the preprocessing: the
    pipeline standardises the numeric columns and one-hots the categorical ones before the
    coefficients are applied, so the contributions have to be read in transformed space and
    folded back to the original columns afterwards.
    """

    link = IDENTITY

    def __init__(self, pipeline, columns: list[str]):
        self.pipeline = pipeline
        self.columns = list(columns)

    def score(self, frame: pd.DataFrame, drivers) -> Scored:
        matrix = self.pipeline._matrix(frame[self.columns])
        weights = np.asarray(self.pipeline.model.coef_, dtype=float)
        parts = matrix * weights[None, :]
        names = [str(n) for n in self.pipeline.prepare.get_feature_names_out()]
        collapsed, terms = _collapse(names, parts, lambda n: _source_column(n, self.columns))
        return Scored(tuple(drivers), parts.sum(axis=1), collapsed, terms, self.link)


class EBMScorer:
    """Candidate 3. The parts are the shape functions, read straight off the fitted model.

    `s_i = beta_0 + sum_j f_j(x_ij)` is the model, so there is no attribution step and nothing
    about the decomposition that could be wrong while the model is right. Interaction terms,
    where the sweep turned them on, stay as terms of their own rather than being split between
    the two features they involve - splitting them would reintroduce exactly the kind of choice
    this model exists to avoid.
    """

    link = LOG_SIGMOID

    def __init__(self, model, columns: list[str]):
        self.model = model
        self.columns = list(columns)

    def score(self, frame: pd.DataFrame, drivers) -> Scored:
        contrib, names = self.model.contributions(frame[self.columns])
        margin = self.model.decision_function(frame[self.columns])
        return Scored(tuple(drivers), margin, contrib, tuple(names), self.link)


class GBMScorer:
    """Candidate 2. The parts come from TreeSHAP, which is a method applied over the model.

    LightGBM computes these itself, so no extra dependency and no sampling: `pred_contrib` is
    exact tree SHAP, and the row sums reproduce the margin. What it still is, and what the
    sentence layer has to respect, is a decomposition of *this model's own output* under a
    choice of background. It does not know about the normalisation that happens afterwards,
    which is why it is carried into `z` space by `decompose.link_scale` before any of it is
    turned into points of probability.
    """

    link = LOG_SIGMOID

    def __init__(self, model, columns: list[str]):
        self.model = model
        self.columns = list(columns)

    def score(self, frame: pd.DataFrame, drivers) -> Scored:
        contrib, names = self.model.contributions(frame[self.columns])
        margin = self.model.decision_function(frame[self.columns])
        return Scored(tuple(drivers), margin, contrib, tuple(names), self.link)


def scorer_for(model, columns: list[str]):
    """Pick the adapter by what the fitted object can do, not by a name passed in."""
    if hasattr(model, "prepare") and hasattr(model, "model") and hasattr(model.model, "coef_"):
        return CondLogitScorer(model, columns)
    if not hasattr(model, "contributions"):
        raise TypeError(f"{type(model).__name__} cannot be explained: no contributions()")
    if type(model).__name__ == "EBMModel":
        return EBMScorer(model, columns)
    return GBMScorer(model, columns)
