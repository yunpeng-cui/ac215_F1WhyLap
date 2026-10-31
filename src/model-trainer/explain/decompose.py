"""The exact arithmetic behind "why did this number move".

Everything a viewer sees is a *normalised* probability: the model scores each car on its own,
and the lap's scores are then divided by their sum so that one car wins. Every honest
explanation has to pass through that division, and most attribution methods do not - they
explain the model's own output and stop there, which is the most common way an explanation ends
up reliably misleading.

So this module is organised around one identity. Write `q_i` for the model's unnormalised weight
on driver `i` and `z_i = log q_i`. Then

    p_i = q_i / sum_k q_k          and          logit(p_i) = z_i - log sum_{k != i} exp(z_k)
                                                           = a      -      b

`a` is this driver, `b` is the rest of the field, and `p_i = sigmoid(a - b)` exactly. The three
candidate models differ only in how `z` is reached:

    conditional logit   q_i = exp(w . x_i)       z_i = w . x_i            (link: identity)
    LightGBM            q_i = sigmoid(m_i)       z_i = log sigmoid(m_i)   (link: log-sigmoid)
    EBM                 q_i = sigmoid(s_i)       z_i = log sigmoid(s_i)   (link: log-sigmoid)

and in how the *additive* score - `w . x`, the tree margin, the sum of the shape functions -
breaks into per-feature parts. Past that point the three share this file, which is the point of
writing it this way: there is one explanation of the displayed number, not three.

What is exact here, and what is an allocation
---------------------------------------------
Exact, to floating point:

  * `p1 - p0 = C_driver + C_field`, by a two-player Shapley value over `(a, b)` - four sigmoid
    evaluations, no sampling;
  * the split of the field's move into departures, movement and arrivals;
  * the split of `delta b` across the rivals, by integrated gradients along the straight path
    between the two snapshots, which sums to `delta b` by the completeness property and is then
    rescaled so that it does so to the last bit;
  * the split of `delta a`, or of a rival's `delta z`, into per-feature parts, because each
    model's score is additive in those parts and the map from score space into `z` space is a
    single scalar per driver (see `link_scale`).

An allocation rather than a value: turning a per-feature part of `delta a` into *percentage
points* divides `C_driver` in proportion to that feature's share of `delta a`. The block totals
are exact; the division inside a block is proportional, and is labelled as such everywhere it is
published. When the parts of `delta a` largely cancel, the proportions are meaningless, and the
result says so instead of printing a large number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit, logsumexp

# Nodes for the path integral over the field term. The integrand is a softmax weight along a
# straight line, smooth and bounded in [0, 1]; 64-point Gauss-Legendre is far more than it needs
# and costs nothing, and the result is rescaled to be exact anyway.
QUADRATURE = 64
NEGLIGIBLE = 1e-9

# Below this ratio the per-feature moves are treated as cancelling: the block moved by much less
# than its parts did individually, so dividing the block in proportion to them is meaningless.
CANCELLATION = 0.05

IDENTITY = "identity"
LOG_SIGMOID = "log-sigmoid"


def softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, np.asarray(x, dtype=float))


def to_z(margin: np.ndarray, link: str) -> np.ndarray:
    """The model's additive score, mapped into the space the normalisation acts on."""
    margin = np.asarray(margin, dtype=float)
    if link == IDENTITY:
        return margin
    if link == LOG_SIGMOID:
        return -softplus(-margin)
    raise ValueError(f"unknown link {link!r}")


def link_scale(margin_before: np.ndarray, margin_after: np.ndarray, link: str) -> np.ndarray:
    """The scalar `c` with `delta z = c * delta margin`, exactly, per driver.

    This is what lets a decomposition of the margin - TreeSHAP for LightGBM, the shape functions
    for an EBM - be carried into `z` space without losing additivity. Because `z` is a function
    of the margin alone, the whole non-linearity of the link collapses into one number per
    driver, and `c * delta margin_j` still sums to `delta z`.

    For the identity link `c` is 1. For the log-sigmoid link it is the ratio of the two changes,
    which is the mean of `1 - sigmoid` along the path; when the margin barely moves, the ratio
    is replaced by its limit, the derivative at the midpoint.
    """
    before = np.asarray(margin_before, dtype=float)
    after = np.asarray(margin_after, dtype=float)
    if link == IDENTITY:
        return np.ones_like(before)
    step = after - before
    midpoint = 1.0 - expit((before + after) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (to_z(after, link) - to_z(before, link)) / step
    return np.where(np.abs(step) < NEGLIGIBLE, midpoint, ratio)


# ---------- the two blocks ----------


def field_term(z: np.ndarray, index: int) -> float:
    """`b`: the log-sum-exp over the rivals, which is not their average.

    The distinction decides whether the explanation can be trusted in the situation that matters
    most. One car two seconds behind and eighteen out of contention is a different race from a
    field packed evenly behind, and a mean cannot tell them apart; a log-sum-exp is dominated by
    the nearest threat, which is what a viewer means by "the rest of the field".
    """
    rivals = np.delete(np.asarray(z, dtype=float), index)
    if len(rivals) == 0:
        return float("-inf")
    return float(logsumexp(rivals))


def two_player_shapley(a0: float, b0: float, a1: float, b1: float) -> tuple[float, float]:
    """Split `p1 - p0` between the driver and the field, in points of probability.

    `p = sigmoid(a - b)` is not additive in `a` and `b`, so "the driver's share" is only defined
    once an order of updating is chosen - and the two orders disagree. Averaging over both is the
    Shapley value of a two-player game, and the two parts then add up to the move exactly.

    The case this exists for: a driver pits under a safety car while the leader stays out. His
    own probability collapses and naive commentary blames the stop, when much of the move is in
    `C_field` because what actually happened is that the leader got a cheap pit stop coming.
    """
    both_old = expit(a0 - b0)
    driver_new = expit(a1 - b0)
    field_new = expit(a0 - b1)
    both_new = expit(a1 - b1)
    c_driver = 0.5 * ((driver_new - both_old) + (both_new - field_new))
    c_field = 0.5 * ((field_new - both_old) + (both_new - driver_new))
    return float(c_driver), float(c_field)


def path_weights(z_before: np.ndarray, z_after: np.ndarray) -> np.ndarray:
    """Each rival's weight in `delta b`, by integrated gradients along the straight path.

    `b` is a log-sum-exp, whose gradient is the softmax. Walking from the old scores to the new
    ones and averaging that gradient gives weights that sum to one and reproduce `delta b` when
    applied to each rival's own move. A rival irrelevant at both ends gets a weight near zero
    however far he moved, which is the behaviour the sentence layer needs: a car in P14 gaining
    two tenths did not change the leader's chances.
    """
    before = np.asarray(z_before, dtype=float)
    after = np.asarray(z_after, dtype=float)
    if len(before) == 0:
        return np.zeros(0)
    nodes, weights = np.polynomial.legendre.leggauss(QUADRATURE)
    alpha = (nodes + 1.0) / 2.0
    scale = weights / 2.0
    path = before[None, :] + alpha[:, None] * (after - before)[None, :]
    softmax = np.exp(path - logsumexp(path, axis=1, keepdims=True))
    return softmax.T @ scale


def rescale_to_total(parts: np.ndarray, total: float) -> tuple[np.ndarray, float]:
    """Absorb quadrature error so the parts sum to the exact total.

    The residual is returned rather than discarded: it should be of the order of 1e-12, and a
    residual that stops being negligible means the quadrature has broken down, which is a bug
    worth seeing instead of silently smoothing away.
    """
    parts = np.asarray(parts, dtype=float)
    residual = total - float(parts.sum())
    if len(parts) == 0:
        return parts, residual
    size = float(np.abs(parts).sum())
    if size < NEGLIGIBLE:
        return parts + residual / len(parts), residual
    return parts + residual * np.abs(parts) / size, residual


# ---------- allocating a block total over features ----------


@dataclass(frozen=True)
class Allocation:
    """Per-feature parts of one block, in score space and in points of probability.

    `cancelled` is set when the parts largely cancel: the block moved by much less than the
    features moved individually, so dividing the block total in proportion to them produces
    numbers far larger than the block itself. The honest output there is the score-space parts
    and no points at all.
    """

    terms: tuple[str, ...]
    in_z: np.ndarray
    in_points: np.ndarray
    cancelled: bool

    def top(self, count: int = 5) -> list[tuple[str, float, float]]:
        order = np.argsort(-np.abs(self.in_z))[:count]
        return [(self.terms[i], float(self.in_z[i]), float(self.in_points[i])) for i in order]


def allocate(terms, delta_in_z, block_total_z: float, block_points: float) -> Allocation:
    """Divide a block's points over the features whose moves make up the block.

    The sum over features of `delta_in_z` is `block_total_z` by construction. The points are
    proportional to that, which is an allocation and not a Shapley value: `sigmoid` is not
    linear, so no division of the points is both exact per feature and additive. What is
    guaranteed is that the parts sum to the block, and that the block itself is exact.
    """
    delta_in_z = np.asarray(delta_in_z, dtype=float)
    spread = float(np.abs(delta_in_z).sum())
    cancelled = spread > NEGLIGIBLE and abs(block_total_z) < CANCELLATION * spread
    if cancelled or abs(block_total_z) < NEGLIGIBLE:
        return Allocation(tuple(terms), delta_in_z, np.zeros_like(delta_in_z), True)
    return Allocation(tuple(terms), delta_in_z, block_points * delta_in_z / block_total_z, False)


# ---------- the shape of an answer ----------


@dataclass
class FieldMove:
    """`delta b`, split into the three things that can change it.

    Movement is the only one of the three a per-rival or per-feature story applies to. Cars
    leaving and cars joining change *which sum is being taken*, and interpolating that is
    meaningless, so they are reported as what they are and never narrated as racing.
    """

    departures: float
    movement: float
    arrivals: float
    per_rival: dict[str, float] = field(default_factory=dict)
    residual: float = 0.0

    @property
    def total(self) -> float:
        return self.departures + self.movement + self.arrivals


@dataclass
class DeltaExplanation:
    """One driver, one pair of adjacent snapshots, one model."""

    driver: str
    probability_before: float
    probability_after: float
    driver_points: float
    field_points: float
    delta_a: float
    field_move: FieldMove
    driver_features: Allocation
    rival_features: dict[str, Allocation]
    left: tuple[str, ...]
    joined: tuple[str, ...]

    @property
    def change(self) -> float:
        return self.probability_after - self.probability_before

    def check(self, tolerance: float = 1e-9) -> None:
        """The identity this whole module exists to preserve."""
        gap = abs(self.driver_points + self.field_points - self.change)
        if gap > tolerance:
            raise AssertionError(f"decomposition lost {gap:.3e} of the move")
