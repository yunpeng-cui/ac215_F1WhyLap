"""Turning scores into the two objects worth publishing, and into an evidence pack.

Two questions get asked about a number on screen and they need different answers.

**Why is it what it is.** Answered against named rivals. `logit(p_i)` is a function of the
pairwise margins alone -

    logit(p_i) = -log sum_{k != i} exp(-(z_i - z_k))

- so the level is fully described by who the threats are, how much threat each carries, and what
each margin is made of. No reference point has to be invented and no "average car" has to be
imagined, which is the trap the first draft of the design fell into: a field mean cannot tell one
real threat from nineteen irrelevances.

**Why did it move.** Answered by `explain_change`, which is where the exact arithmetic in
`decompose` is used. This is the more useful of the two for a live product - a viewer watching a
number fall wants to know what just happened, not a standing account of the race.

The evidence pack is what both answers are written down as. Everything above this layer - the
templates, later the commentary and the agent - reads the pack and never the race data, so the
time boundary only has to be enforced in one place.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import expit, logsumexp

from .decompose import (
    Allocation,
    DeltaExplanation,
    FieldMove,
    allocate,
    link_scale,
    path_weights,
    rescale_to_total,
    two_player_shapley,
)
from .scores import Scored

TOP_RIVALS = 3
TOP_FEATURES = 5


def _lse(values: np.ndarray) -> float:
    return float(logsumexp(values)) if len(values) else float("-inf")


def _positions(scored: Scored, names) -> np.ndarray:
    lookup = {name: i for i, name in enumerate(scored.drivers)}
    return np.array([lookup[n] for n in names], dtype=int)


# ---------- why it is what it is ----------


@dataclass
class Threat:
    """One named rival, with both numbers that get confused for each other.

    `share` is this rival's slice of *the probability this driver does not hold* - if the driver
    is on 70% and the rival on 20%, the share is 20/30 = 67%. Published on its own it reads as
    "he has a 67% chance", which is wrong by a factor of three. `probability` is the rival's own
    normalised win probability, and the templates must name which one they are saying.
    """

    driver: str
    share: float
    probability: float
    margin: float
    features: list[tuple[str, float]]


@dataclass
class LevelExplanation:
    driver: str
    probability: float
    threats: list[Threat]

    def to_dict(self) -> dict:
        return asdict(self)


def explain_level(now: Scored, driver: str, top_rivals: int = TOP_RIVALS) -> LevelExplanation:
    """Who threatens this driver, by how much, and what each margin is made of.

    The threat shares are the softmax over the rivals' scores: they sum to one and say how much
    of the denominator each rival owns. A pairwise margin decomposes per feature exactly, for all
    three models, because `z_i - z_k` is a single scalar multiple of `m_i - m_k` and the margins
    themselves are additive in the features.
    """
    index = now.index(driver)
    z = now.z
    rivals = [d for d in now.drivers if d != driver]
    if not rivals:
        return LevelExplanation(driver, 1.0, [])
    at = _positions(now, rivals)
    shares = np.exp(z[at] - _lse(z[at]))
    # Every car's own normalised probability, over the whole field including this driver.
    whole = np.exp(z - _lse(z))
    order = np.argsort(-shares)[:top_rivals]

    threats = []
    for position in order:
        rival = at[position]
        scale = float(link_scale(now.margin[rival], now.margin[index], now.link))
        parts = scale * (now.contrib[index] - now.contrib[rival])
        ranked = np.argsort(-np.abs(parts))[:TOP_FEATURES]
        threats.append(
            Threat(
                driver=now.drivers[rival],
                share=float(shares[position]),
                probability=float(whole[rival]),
                margin=float(z[index] - z[rival]),
                features=[(now.terms[j], float(parts[j])) for j in ranked],
            )
        )
    return LevelExplanation(driver, float(expit(z[index] - _lse(z[at]))), threats)


# ---------- why it moved ----------


def explain_change(
    before: Scored,
    after: Scored,
    driver: str,
    top_rivals: int = TOP_RIVALS,
) -> DeltaExplanation:
    """Split the move in the displayed probability into the driver's part and the field's part.

    The field's part is split again into cars leaving, cars moving and cars joining, because the
    first and third are changes to *which cars are in the denominator* and cannot be narrated as
    racing. A retirement ahead is the single most common reason a probability jumps, and calling
    it "he improved" would be a lie of exactly the kind this layer exists to prevent.
    """
    if before.terms != after.terms:
        raise ValueError("the two snapshots come from different feature sets")
    here, there = before.index(driver), after.index(driver)
    z0, z1 = before.z, after.z

    old_rivals = [d for d in before.drivers if d != driver]
    new_rivals = [d for d in after.drivers if d != driver]
    common = [d for d in old_rivals if d in set(new_rivals)]
    left = tuple(d for d in old_rivals if d not in set(new_rivals))
    joined = tuple(d for d in new_rivals if d not in set(old_rivals))

    a0, a1 = float(z0[here]), float(z1[there])
    b0 = _lse(z0[_positions(before, old_rivals)])
    kept_before = _lse(z0[_positions(before, common)])
    kept_after = _lse(z1[_positions(after, common)])
    b1 = _lse(z1[_positions(after, new_rivals)])

    driver_points, field_points = two_player_shapley(a0, b0, a1, b1)
    move = FieldMove(
        departures=kept_before - b0,
        movement=kept_after - kept_before,
        arrivals=b1 - kept_after,
    )

    # Each surviving rival's share of the movement term, by integrated gradients.
    if common:
        old = z0[_positions(before, common)]
        new = z1[_positions(after, common)]
        weights = path_weights(old, new)
        parts, move.residual = rescale_to_total(weights * (new - old), move.movement)
        move.per_rival = {name: float(part) for name, part in zip(common, parts, strict=True)}

    scale = float(link_scale(before.margin[here], after.margin[there], before.link))
    driver_parts = scale * (after.contrib[there] - before.contrib[here])
    driver_features = allocate(after.terms, driver_parts, a1 - a0, driver_points)

    # The field's points follow the rivals' shares of `delta b`; within one rival, the same
    # proportional allocation over features as for the driver.
    rival_features: dict[str, Allocation] = {}
    total_move = move.total
    if common and abs(total_move) > 0:
        ranked = sorted(move.per_rival, key=lambda n: -abs(move.per_rival[n]))[:top_rivals]
        for name in ranked:
            old_at, new_at = before.index(name), after.index(name)
            rival_scale = float(link_scale(before.margin[old_at], after.margin[new_at], before.link))
            parts = rival_scale * (after.contrib[new_at] - before.contrib[old_at])
            share = field_points * move.per_rival[name] / total_move
            rival_features[name] = allocate(after.terms, parts, float(z1[new_at] - z0[old_at]), share)

    explanation = DeltaExplanation(
        driver=driver,
        probability_before=float(expit(a0 - b0)),
        probability_after=float(expit(a1 - b1)),
        driver_points=driver_points,
        field_points=field_points,
        delta_a=a1 - a0,
        field_move=move,
        driver_features=driver_features,
        rival_features=rival_features,
        left=left,
        joined=joined,
    )
    explanation.check()
    return explanation


# ---------- what gets written down ----------


def observed(before_row, after_row, columns) -> list[dict]:
    """What the raw inputs did, in their own units, before anything is attributed.

    The first version of the pack went straight from the probability to the model's internal
    contributions, which left every sentence talking about the decomposition and none of them
    about the race. A reader cannot check "position and gap were the largest negative
    contributions"; they can check "P2 to P5, gap 2.1s to 18.4s". So the raw values travel with
    the attribution, and the sentence layer leads with them.

    `missing` is carried rather than hidden: a feature that was imputed is not evidence, and the
    templates have to be able to say so instead of printing the fill value as a fact.
    """
    import pandas as pd

    out = []
    for column in columns:
        was = None if before_row is None else before_row.get(column)
        now = None if after_row is None else after_row.get(column)
        missing = bool(pd.isna(was) if was is not None else True) or bool(pd.isna(now) if now is not None else True)
        entry = {
            "feature": column,
            "before": None if was is None or pd.isna(was) else _plain(was),
            "after": None if now is None or pd.isna(now) else _plain(now),
            "missing": missing,
        }
        if not missing and isinstance(entry["before"], int | float) and isinstance(entry["after"], int | float):
            entry["delta"] = entry["after"] - entry["before"]
        out.append(entry)
    return out


def _plain(value):
    if hasattr(value, "item"):
        value = value.item()
    return value


def _signals(alloc, limit: int) -> dict:
    """The named contributions plus everything they leave out.

    A truncated list that still adds up to the block total is a lie of omission: five features
    shown out of thirty-seven, summing to the whole move, reads as though those five are the
    move. `other` carries the remainder so the arithmetic on screen is complete.
    """
    ranked = alloc.top(limit)
    named = {name for name, _z, _p in ranked}
    rest_z = float(sum(z for term, z in zip(alloc.terms, alloc.in_z, strict=True) if term not in named))
    rest_p = float(sum(p for term, p in zip(alloc.terms, alloc.in_points, strict=True) if term not in named))
    return {
        "allocation": "proportional-within-block",
        "cancelled": alloc.cancelled,
        "top": ranked,
        "other": {"terms": len(alloc.terms) - len(named), "in_z": rest_z, "in_points": rest_p},
        "offsetting": float(np.abs(alloc.in_z).sum()),
    }


def evidence(
    keys: tuple,
    model_version: str,
    as_of: str,
    change: DeltaExplanation,
    level: LevelExplanation | None = None,
    before_row=None,
    after_row=None,
    observed_columns=(),
) -> dict:
    """One snapshot's publishable facts, and nothing else.

    `as_of` and `model_version` are part of the record rather than metadata around it: an
    explanation is only true of one model at one cutoff, and a pack that does not say which is
    not re-checkable. Points are stored as fractions of probability and converted for display,
    so that the one unit mistake that reads fine - "a 15% fall" for a move from 62% to 47% -
    cannot be made downstream.
    """
    season, rnd, lap = keys
    pack = {
        "season": int(season),
        "round": int(rnd),
        "lap": int(lap),
        "as_of": as_of,
        "model_version": model_version,
        "driver": change.driver,
        "probability": {
            "before": change.probability_before,
            "after": change.probability_after,
            "change": change.change,
        },
        "blocks": {
            "driver": change.driver_points,
            "field": change.field_points,
        },
        "field_move": {
            "departures": change.field_move.departures,
            "movement": change.field_move.movement,
            "arrivals": change.field_move.arrivals,
            "per_rival": change.field_move.per_rival,
            "residual": change.field_move.residual,
        },
        # A car that stops appearing is "no longer in this lap's field". Whether it retired, was
        # disqualified, took the flag or is simply missing from the feed is not in the snapshot.
        "eligibility": {"left": list(change.left), "joined": list(change.joined)},
        "driver_features": _signals(change.driver_features, TOP_FEATURES),
        "rival_features": {name: _signals(alloc, TOP_FEATURES) for name, alloc in change.rival_features.items()},
    }
    if observed_columns is not None and len(observed_columns):
        pack["observed"] = observed(before_row, after_row, list(observed_columns))
    if level is not None:
        pack["level"] = level.to_dict()
    return pack


# ---------- SHAP, grouped for viewers ----------


def shap_summary(now: Scored, driver: str, change: DeltaExplanation | None, model_version: str) -> dict:
    """Every input's SHAP part, grouped into the factors in `shap_view`, for one driver at one lap.

    Unlike the evidence pack, which keeps the five largest inputs per block, this sums *all* of
    them, so the factors add up to the block exactly:

    * `driver.factors`: the driver's share of the change, in points of win probability. The
      driver/field split is the exact two-player Shapley value; inside the driver's block each
      input's points are proportional to its SHAP part of the score (see `allocate`).
    * `field.rivals`: the rivals that moved this driver's number most, with their own factors.
    * `versus`: against the main rival, each factor's part of the pairwise margin in log-odds -
      why the model ranks the two the way it does, before anything moved.
    """
    from . import shap_view

    level = explain_level(now, driver, top_rivals=1)
    out = {
        "version": shap_view.VERSION,
        "method": shap_view.method(model_version),
        "probability": level.probability if change is None else change.probability_after,
        "change": None if change is None else change.probability_after - change.probability_before,
        "versus": None,
    }
    if level.threats:
        rival = level.threats[0]
        i, k = now.index(driver), now.index(rival.driver)
        scale = float(link_scale(now.margin[k], now.margin[i], now.link))
        parts = scale * (now.contrib[i] - now.contrib[k])
        out["versus"] = {
            "rival": rival.driver,
            "rivalProbability": rival.probability,
            "factors": shap_view.group(now.terms, parts),
        }
    if change is None:
        return out
    alloc = change.driver_features
    out["driver"] = {
        "points": change.driver_points,
        "factors": shap_view.group(alloc.terms, alloc.in_points),
        "cancelled": bool(alloc.cancelled),
    }
    # A rival's points are its share of the field block, as in `explain_change`; its factors can
    # be empty when its own parts cancelled, but the share it moved this driver by is still exact.
    move = change.field_move
    total = move.total
    rivals = [
        {
            "driver": name,
            "points": change.field_points * move.per_rival.get(name, 0.0) / total if total else 0.0,
            "factors": shap_view.group(a.terms, a.in_points),
        }
        for name, a in change.rival_features.items()
    ]
    out["field"] = {"points": change.field_points, "rivals": rivals}
    out["left"], out["joined"] = list(change.left), list(change.joined)
    return out
