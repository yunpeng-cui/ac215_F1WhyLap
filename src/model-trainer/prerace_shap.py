"""SHAP values for the pre-race win probability, exact, in percentage points.

The pre-race models are median imputation, scaling and a 3-class logistic regression. The win
probability is the softmax's first class, which is not additive in the inputs, so the coefficients
alone are not SHAP values of it. With three or ten inputs there is no need to approximate: every
coalition of inputs (at most 2^10 = 1024) is evaluated and the Shapley values are computed exactly.

The reference is the average training entry - each input at its training mean, which after
scaling is zero - so for one driver at one race

    sum_j phi_j = P(win | this driver) - P(win | an average entry)

and each phi_j is in probability, so a viewer can read it as "grid slot: +21 points". Because each
input is imputed and scaled on its own, working in the scaled space changes nothing: replacing an
input by its reference value there is replacing it by its training mean.
"""

from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
from explain.shap_view import PRERACE_LABELS as LABELS  # noqa: E402, F401 - re-exported


def _win_probability(events, scaled: np.ndarray) -> np.ndarray:
    model = events[-1]
    scores = scaled @ model.coef_.T + model.intercept_
    scores -= scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp[:, 0] / exp.sum(axis=1)


def win_shap(events, frame) -> tuple[np.ndarray, float, np.ndarray]:
    """(phi, reference probability, probability) for every row; phi has one column per input.

    `events` is the fitted imputer -> scaler -> logistic pipeline from `train_prerace`.
    """
    imputer, scaler = events[0], events[1]
    scaled = scaler.transform(imputer.transform(frame))
    n, width = scaled.shape
    if width > 12:
        raise ValueError("exact enumeration is for small models; use a sampling explainer instead")
    reference = np.zeros(width)

    # v(S) for every coalition, as a bit mask over the inputs
    value = {}
    for mask in range(1 << width):
        keep = np.array([(mask >> j) & 1 for j in range(width)], dtype=bool)
        mixed = np.where(keep, scaled, reference)
        value[mask] = _win_probability(events, mixed)

    weight = {size: factorial(size) * factorial(width - size - 1) / factorial(width) for size in range(width)}
    phi = np.zeros((n, width))
    for j in range(width):
        others = [k for k in range(width) if k != j]
        for size in range(width):
            for subset in combinations(others, size):
                mask = sum(1 << k for k in subset)
                phi[:, j] += weight[size] * (value[mask | (1 << j)] - value[mask])
    base = float(value[0][0])
    full = value[(1 << width) - 1]
    return phi, base, full


def shap_frame(artifacts: dict, df) -> "pd.DataFrame":  # noqa: F821 - pandas only at call time
    """One row per driver, race and model: the reference probability and every input's points."""
    import pandas as pd

    frames = []
    for name, artifact in artifacts.items():
        features = artifact["features"]
        phi, base, probability = win_shap(artifact["events"], df[features])
        out = df[["Season", "Round", "DriverId"]].copy()
        out["model"] = name
        out["referenceProbability"] = base
        out["winProbability"] = probability
        for j, feature in enumerate(features):
            out[f"shap_{feature}"] = phi[:, j]
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def importance(shap: "pd.DataFrame") -> dict:  # noqa: F821
    """Mean absolute points per input and model: which inputs move the forecast most overall."""
    out = {}
    for name, rows in shap.groupby("model"):
        cols = [c for c in rows.columns if c.startswith("shap_") and rows[c].notna().any()]
        ranked = rows[cols].abs().mean().sort_values(ascending=False)
        out[name] = {c.removeprefix("shap_"): round(float(v), 5) for c, v in ranked.items()}
    return out
