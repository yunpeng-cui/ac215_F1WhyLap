"""Three models and their explanations, in the shape the live runner and the replay need.

The backtest shortlisted three and could not separate them: EBM 0.01876 all-laps and 0.00940
late, LightGBM 0.01899 / 0.01020, conditional logit 0.01934 / 0.01068, with every paired
bootstrap interval containing zero. Since the evaluation cannot choose, the product shows all
three and lets a viewer choose - and that is only honest if all three really run on every tick
rather than one running and two being redrawn from a cache.

This module is the seam between the model work and the live plumbing. It owns no feature logic
and no model definitions: the models come from the backtest's own factories, so what is served
during a session is fitted by the same code that produced the numbers above. A second
implementation of any of it is how a live model starts quietly disagreeing with its evaluation.

All three run on **F0+F1**. LightGBM scored its best on F0+F1+F2, but F2 needs circuit history
at serving time - another lookup that can fail mid-session - and paired against F0+F1 the
difference is t = +0.23, which is nothing. One feature path for three models is worth more than
a difference the evaluation cannot see.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from backtest import FACTORIES, Config
from explain import evidence, explain_change, explain_level, render, render_level, scorer_for, shap_summary

MODEL_IDS = ("condlogit", "lightgbm", "ebm")
TARGETS = {"won": 1, "podium": 3}
BUNDLE_FILE = "models.joblib"

# Inputs a viewer can check against a timing screen. They travel with every explanation whether
# or not the model leaned on them this lap, because the first layer of a sentence is "what
# happened", and "nothing visible happened" is itself worth being able to say.
LEGIBLE = (
    "Position",
    "GapToLeader",
    "GapToAhead",
    "TyreLife",
    "Compound",
    "Stops",
    "PitThisLap",
    "LapsRemaining",
    "is_sc",
    "is_vsc",
)

# The configurations the sweep selected, by primary Brier with the closing-quarter gate.
PARAMS = {
    "condlogit": {"l2": 1e-5},
    "lightgbm": {"n_estimators": 100, "num_leaves": 31, "min_child_samples": 1120, "reg_lambda": 1.0},
    "ebm": {
        "interactions": 10,
        "outer_bags": 1,
        "learning_rate": 0.10,
        "max_rounds": 200,
        "max_bins": 64,
        "early_stopping_rounds": 20,
    },
}


def _config(model_id: str) -> Config:
    return Config(model=model_id, features=("F1",), params=dict(PARAMS[model_id]))


# ---------- fitting ----------


def check_contiguous(groups) -> np.ndarray:
    """Rows of one snapshot must sit together in the table. Refuse if they do not.

    The conditional logit finds its groups by scanning for runs of equal values, so a table
    sorted by driver rather than by lap leaves nearly every group a single row. It does not
    raise: it trains on a table where almost nothing is a contest and produces a model whose
    scores mean nothing, with no warning anywhere. That cost most of an evening to find once,
    and the clue was a fit running five times too fast rather than a number being wrong.

    So the caller is not trusted to have sorted. One pass, and the failure is loud.
    """
    groups = np.asarray(groups)
    if len(groups) == 0:
        return groups
    runs = len(np.flatnonzero(groups[1:] != groups[:-1])) + 1
    if runs != len(np.unique(groups)):
        raise ValueError(
            "rows of a snapshot are not contiguous: sort by ['Season', 'Round', 'LapNumber'] "
            "before fitting, or the conditional logit silently trains on single-row groups"
        )
    return groups


def fit_all(frame: pd.DataFrame, numeric: list[str], categorical: list[str], groups=None) -> dict:
    """One bundle per model, each fitted on the rows handed in.

    `groups` marks which rows share a snapshot. The conditional logit needs it - its likelihood
    is a softmax over the cars in one lap - and produces both targets from that single fit. The
    two tree models are per-row binary classifiers and are fitted once per target.
    """
    design = frame[numeric + categorical]
    bundles = {}
    for model_id in MODEL_IDS:
        config = _config(model_id)
        probe = FACTORIES[model_id](numeric, categorical, config)
        if getattr(probe, "provides_all_targets", False):
            if groups is None:
                raise ValueError(f"{model_id} needs `groups`: its likelihood is per lap")
            probe.fit(design, frame["won"], groups=check_contiguous(groups))
            models = dict.fromkeys(TARGETS, probe)
        else:
            models = {}
            for target in TARGETS:
                model = FACTORIES[model_id](numeric, categorical, config)
                model.fit(design, frame[target])
                models[target] = model
        bundles[model_id] = {
            "models": models,
            "numeric": list(numeric),
            "categorical": list(categorical),
            "params": dict(PARAMS[model_id]),
        }
    return bundles


def save_bundles(bundles: dict, directory: str | Path) -> str:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / BUNDLE_FILE
    joblib.dump(bundles, path)
    return str(path)


def load_bundles(directory: str | Path) -> dict:
    """Ordinary exceptions, not `SystemExit`.

    A library that raises `SystemExit` cannot be caught by the `except Exception` a caller would
    reasonably write, because it descends from `BaseException` - so a runner with a fallback path
    exits instead of falling back. That is a script's way of quitting and does not belong here.
    """
    path = Path(directory) / BUNDLE_FILE
    if not path.exists():
        raise FileNotFoundError(f"no model bundle at {path}; run the fit step first")
    bundles = joblib.load(path)
    missing = [m for m in MODEL_IDS if m not in bundles]
    if missing:
        raise ValueError(f"bundle is missing {missing}; it was built before all three were added")
    return bundles


# ---------- predicting ----------


def normalise(values: np.ndarray, groups: np.ndarray, total: int, rounds: int = 20) -> np.ndarray:
    """Scale each snapshot to sum to `total`, with nobody above 100% and the total preserved.

    Scaling and then clipping at 1.0 loses whatever was clipped: the podium figures came out
    summing to 2.90-2.97 instead of 3.00, worst on the two tree models, because a near-certain
    car was cut back to 1.0 and the probability it gave up went nowhere. Three podium numbers
    side by side that do not add to three is the kind of thing a viewer checks.

    So the excess is poured back into the cars that are not yet capped, and the process repeats
    until nothing is over 1.0 or there is nobody left to pour into - the usual water-filling.
    It terminates because each round caps at least one more car, and `rounds` is a backstop
    against a pathological snapshot rather than the normal exit.
    """
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    out = np.zeros_like(values)
    for group in pd.unique(groups):
        here = groups == group
        block = values[here]
        amount = float(block.sum())
        if amount <= 0:
            out[here] = block
            continue
        scaled = block / amount * total
        for _ in range(rounds):
            over = scaled > 1.0
            if not over.any():
                break
            excess = float(scaled[over].sum()) - float(over.sum())
            scaled[over] = 1.0
            free = ~over & (scaled > 0)
            if not free.any() or excess <= 0:
                break
            scaled[free] += excess * scaled[free] / float(scaled[free].sum())
        out[here] = np.clip(scaled, 0.0, 1.0)
    return out


def _columns(frame: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """The design matrix, with any column the feed has not produced yet filled in as missing.

    The fill value has to be `nan` for a numeric column rather than `pd.NA`: `pd.NA` makes the
    column object-dtype, and the conditional logit casts its whole matrix to float, which raises
    on an NAType. That would take down a tick early in a session, when the derived columns are
    exactly the ones not populated yet.
    """
    out = frame.copy()
    for column in bundle["numeric"]:
        if column not in out.columns:
            out[column] = np.nan
        out[column] = pd.to_numeric(out[column], errors="coerce").astype(float)
    for column in bundle["categorical"]:
        if column not in out.columns:
            out[column] = None
    return out[bundle["numeric"] + bundle["categorical"]]


def predict_all(frame: pd.DataFrame, bundles: dict, groups, target: str = "won") -> dict:
    """`{model_id: probabilities}`, each normalised within its snapshot."""
    groups = check_contiguous(groups)
    out = {}
    for model_id in MODEL_IDS:
        bundle = bundles[model_id]
        design = _columns(frame, bundle)
        model = bundle["models"][target]
        if getattr(model, "provides_all_targets", False):
            # Already a distribution over the cars in the snapshot; rescaling would undo it.
            out[model_id] = np.asarray(model.predict_target(design, target, groups=groups), dtype=float)
        else:
            raw = np.asarray(model.predict_proba(design)[:, 1], dtype=float)
            out[model_id] = normalise(raw, groups, TARGETS[target])
    return out


# ---------- explaining ----------


def _scored(frame: pd.DataFrame, bundle: dict, drivers):
    model = bundle["models"]["won"]
    scorer = scorer_for(model, bundle["numeric"] + bundle["categorical"])
    return scorer.score(_columns(frame, bundle), list(drivers))


def explain_all(
    now: pd.DataFrame,
    previous: pd.DataFrame | None,
    bundles: dict,
    driver: str,
    keys: tuple,
    as_of: str,
    driver_column: str = "DriverId",
    language: str = "en",
) -> dict:
    """`{model_id: {"pack": ..., "lines": [...]}}` for one driver, across one pair of snapshots.

    `previous` may be None on the first snapshot of a session, in which case only the standing
    picture is produced - who the threats are - because there is no move to explain yet. That is
    the honest output there rather than a change measured against an invented starting point.

    Nothing here reads beyond the two frames handed in, which is what makes the replay and the
    live path produce identical text for the same lap.
    """
    out = {}
    for model_id in MODEL_IDS:
        bundle = bundles[model_id]
        after = _scored(now, bundle, now[driver_column].astype(str))
        if driver not in after.drivers:
            continue
        level = explain_level(after, driver)
        if previous is None:
            pack = {
                "season": int(keys[0]),
                "round": int(keys[1]),
                "lap": int(keys[2]),
                "as_of": as_of,
                "model_version": model_id,
                "driver": driver,
                "level": level.to_dict(),
            }
            pack["shap"] = shap_summary(after, driver, None, model_id)
            out[model_id] = {"pack": pack, "lines": render_level(pack, language)}
            continue

        before = _scored(previous, bundle, previous[driver_column].astype(str))
        if driver not in before.drivers:
            continue
        change = explain_change(before, after, driver)
        # The raw values for the inputs this model leaned on, plus the ones a viewer can check
        # on a timing screen either way. Passing the whole design matrix would put thirty-seven
        # rows in every pack, per model, per lap - most of them inputs nobody can see.
        carried = [term for term, _z, _p in change.driver_features.top(5)]
        columns = [c for c in dict.fromkeys([*LEGIBLE, *carried]) if c in now.columns]
        pack = evidence(
            keys,
            model_id,
            as_of,
            change,
            level,
            before_row=_row(previous, driver_column, driver),
            after_row=_row(now, driver_column, driver),
            observed_columns=columns,
        )
        pack["shap"] = shap_summary(after, driver, change, model_id)
        out[model_id] = {"pack": pack, "lines": render(pack, language) + render_level(pack, language)}
    return out


def _row(frame: pd.DataFrame, driver_column: str, driver: str):
    hit = frame[frame[driver_column].astype(str) == driver]
    return None if hit.empty else hit.iloc[-1]


def leader(probabilities: dict, drivers) -> str:
    """Whoever the models most agree is in front, which is the car a viewer is watching.

    Averaging the three rather than following one of them keeps the explanation panel from
    jumping to a different driver every time the selected model changes - the models disagree
    about the level far more than about the order.
    """
    drivers = list(drivers)
    mean = np.mean([probabilities[m] for m in MODEL_IDS], axis=0)
    return str(drivers[int(np.argmax(mean))])
