"""Leakage-aware causal-window models for the WhyLap sequence feasibility study.

This module deliberately has no dependency on the production API or frontend.  It uses a
small NumPy encoder so the feasibility experiment is reproducible in the repository's existing
model-trainer environment without downloading a deep-learning framework.

Every next-lap output here is a forecast of the following lap-aligned state. It is not an
attribution or causal explanation of the current winner probability.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RACE = ["Season", "Round"]
SNAPSHOT = ["Season", "Round", "LapNumber"]
DRIVER_SEQUENCE = ["Season", "Round", "DriverId"]
FIRST_SEALED_SEASON = 2025

STATE_FEATURES = [
    "Position",
    "GapToLeader",
    "GapToAhead",
    "GapToBehind",
    "PaceRel3",
    "TyreLife",
    "Stops",
    "OwesStop",
    "PitThisLap",
    "OutLap",
    "RaceProgress",
    "is_sc",
    "is_vsc",
    "is_red",
    "Rainfall",
    "TrackTemp",
    "GridPosition",
    "QualiGapPct",
    "TeamForm3",
]

# `Stops` increments on the lap after the in-lap, so its next-lap change is almost always already
# announced by the current `PitThisLap`. `PitThisLap` itself is the target that carries a real
# pit-entry forecast (a car not pitting now that pits on the next lap).
FORECAST_FEATURES = ["Position", "GapToLeader", "PaceRel3", "TyreLife", "Stops", "PitThisLap"]


def load_history(path: Path, max_season: int = FIRST_SEALED_SEASON - 1, columns: list[str] | None = None) -> pd.DataFrame:
    """Read only seasons <= max_season, filtered inside the Parquet reader.

    Filtering after a full read would still materialise sealed rows in this process, which is
    what the strict protocol forbids. The assertion is a second line of defence.
    """
    if max_season >= FIRST_SEALED_SEASON:
        raise ValueError(f"seasons >= {FIRST_SEALED_SEASON} are sealed test data")
    frame = pd.read_parquet(path, columns=columns, filters=[("Season", "<=", max_season)])
    assert_no_sealed(frame)
    return frame


def assert_no_sealed(frame: pd.DataFrame) -> None:
    if len(frame) and int(frame["Season"].max()) >= FIRST_SEALED_SEASON:
        raise ValueError("sealed test seasons reached a fit or transform")


@dataclass
class Standardizer:
    median: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        values = np.asarray(values, dtype=float)
        with np.errstate(all="ignore"):
            median = np.nanmedian(values, axis=0)
        median = np.where(np.isfinite(median), median, 0.0)
        filled = np.where(np.isfinite(values), values, median)
        scale = np.std(filled, axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
        return cls(median=median, scale=scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        filled = np.where(np.isfinite(values), values, self.median)
        return (filled - self.median) / self.scale

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float) * self.scale + self.median


@dataclass
class WindowTable:
    frame: pd.DataFrame
    values: np.ndarray
    next_delta: np.ndarray
    next_mask: np.ndarray
    prev_delta: np.ndarray
    prev_mask: np.ndarray
    current: np.ndarray
    feature_names: list[str]


def race_order(frame: pd.DataFrame) -> pd.Series:
    """Stable chronological integer order; never infer chronology from row order."""
    keys = frame[RACE].drop_duplicates().sort_values(RACE).reset_index(drop=True)
    lookup = {(int(r.Season), int(r.Round)): i for i, r in keys.iterrows()}
    return pd.Series(
        [lookup[(int(s), int(r))] for s, r in frame[RACE].itertuples(index=False, name=None)],
        index=frame.index,
        dtype=int,
    )


def split_prior(frame: pd.DataFrame, season: int, round_: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows from races strictly before (season, round), and that race's own rows."""
    prior = (frame.Season < season) | ((frame.Season == season) & (frame.Round < round_))
    target = (frame.Season == season) & (frame.Round == round_)
    return frame[prior].copy(), frame[target].copy()


def build_windows(frame: pd.DataFrame, history: int = 4) -> WindowTable:
    """Create windows only inside a driver/race after the race split is already known.

    The current lap is included, matching the information set of the fixed F0+F1 baselines.
    Field context is a permutation-invariant mean/std/min/max over the current lap-aligned field.
    Missing-history and missing-value masks are explicit inputs.
    """
    if history < 1:
        raise ValueError("history must be at least one")
    required = set(RACE + ["DriverId", "LapNumber", "won"] + STATE_FEATURES)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if frame.duplicated(SNAPSHOT + ["DriverId"]).any():
        raise ValueError("duplicate driver rows inside a lap snapshot")
    assert_no_sealed(frame)

    out = frame.sort_values(DRIVER_SEQUENCE + ["LapNumber"]).copy()
    blocks: list[np.ndarray] = []
    names: list[str] = []
    grouped = out.groupby(DRIVER_SEQUENCE, sort=False, observed=True)
    for lag in range(history - 1, -1, -1):
        shifted = grouped[STATE_FEATURES].shift(lag).to_numpy(dtype=float)
        blocks.extend([shifted, np.isfinite(shifted).astype(float)])
        names.extend([f"lag{lag}_{c}" for c in STATE_FEATURES])
        names.extend([f"lag{lag}_{c}_observed" for c in STATE_FEATURES])

    by_snapshot = out.groupby(SNAPSHOT, sort=False, observed=True)[STATE_FEATURES]
    for stat, values in (
        ("mean", by_snapshot.transform("mean")),
        ("std", by_snapshot.transform("std")),
        ("min", by_snapshot.transform("min")),
        ("max", by_snapshot.transform("max")),
    ):
        blocks.append(values.to_numpy(dtype=float))
        names.extend([f"field_{stat}_{c}" for c in STATE_FEATURES])
    blocks.append(out.groupby(SNAPSHOT, sort=False, observed=True)["DriverId"].transform("size").to_numpy()[:, None])
    names.append("field_size")

    current = out[FORECAST_FEATURES].to_numpy(dtype=float)
    next_state = grouped[FORECAST_FEATURES].shift(-1).to_numpy(dtype=float)
    next_lap = grouped["LapNumber"].shift(-1)
    consecutive = next_lap.eq(out["LapNumber"] + 1).to_numpy()[:, None]
    delta = next_state - current
    mask = np.isfinite(delta) & consecutive
    delta = np.where(mask, delta, 0.0)

    # The change over the lap just completed; used only by the constant-trend forecast baseline.
    prev_state = grouped[FORECAST_FEATURES].shift(1).to_numpy(dtype=float)
    prev_lap = grouped["LapNumber"].shift(1)
    prev_consecutive = prev_lap.eq(out["LapNumber"] - 1).to_numpy()[:, None]
    prev_delta = current - prev_state
    prev_mask = np.isfinite(prev_delta) & prev_consecutive
    prev_delta = np.where(prev_mask, prev_delta, 0.0)

    return WindowTable(
        frame=out.reset_index(drop=True),
        values=np.concatenate(blocks, axis=1),
        next_delta=delta,
        next_mask=mask.astype(float),
        prev_delta=prev_delta,
        prev_mask=prev_mask.astype(float),
        current=current,
        feature_names=names,
    )


def snapshot_codes(frame: pd.DataFrame) -> np.ndarray:
    return pd.factorize(pd.MultiIndex.from_frame(frame[SNAPSHOT]), sort=False)[0]


def grouped_softmax(scores: np.ndarray, groups: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float).reshape(-1)
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    peak = np.full(inverse.max() + 1 if len(inverse) else 0, -np.inf)
    np.maximum.at(peak, inverse, scores)
    exp = np.exp(np.clip(scores - peak[inverse], -40, 0))
    return exp / np.bincount(inverse, weights=exp)[inverse]


class _Adam:
    def __init__(self, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.state: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.t = 0

    def step(self, model: "CausalWindowMLP", grads: dict[str, np.ndarray], lrs: dict[str, float]) -> None:
        self.t += 1
        for name, grad in grads.items():
            m, v = self.state.get(name, (np.zeros_like(grad), np.zeros_like(grad)))
            m = self.beta1 * m + (1 - self.beta1) * grad
            v = self.beta2 * v + (1 - self.beta2) * grad**2
            self.state[name] = (m, v)
            if lrs[name] == 0:
                continue
            m_hat = m / (1 - self.beta1**self.t)
            v_hat = v / (1 - self.beta2**self.t)
            setattr(model, name, getattr(model, name) - lrs[name] * m_hat / (np.sqrt(v_hat) + self.eps))


class CausalWindowMLP:
    """One-hidden-layer causal encoder shared by a winner head and a next-lap forecast head.

    `fit_joint` minimises L_win + lambda * L_next on the same snapshot batches, so both heads send
    gradients into one encoder. lambda = 0 is exactly winner-only training. `pretrain` trains the
    encoder and forecast head on L_next alone. A flattened window is a feasibility substitute for
    a GRU/TCN, not a claim about the final architecture.
    """

    ENCODER = ("w1", "b1")
    WINNER = ("ww", "bw")
    FORECAST = ("wp", "bp")

    def __init__(self, inputs: int, hidden: int = 24, outputs: int = len(FORECAST_FEATURES), seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / max(inputs, 1)), (inputs, hidden))
        self.b1 = np.zeros(hidden)
        self.wp = rng.normal(0, 0.05, (hidden, outputs))
        self.bp = np.zeros(outputs)
        self.ww = rng.normal(0, 0.05, hidden)
        self.bw = np.zeros(())

    def copy(self) -> "CausalWindowMLP":
        return copy.deepcopy(self)

    def parameters(self) -> dict[str, np.ndarray]:
        return {name: np.array(getattr(self, name), copy=True) for name in self.ENCODER + self.WINNER + self.FORECAST}

    def encode(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x @ self.w1 + self.b1)

    def _apply(self, grads, lr, encoder_lr_scale, optimizer, adam):
        lrs = {name: lr * (encoder_lr_scale if name in self.ENCODER else 1.0) for name in grads}
        if optimizer == "adam":
            adam.step(self, grads, lrs)
            return
        for name, grad in grads.items():
            if lrs[name]:
                setattr(self, name, getattr(self, name) - lrs[name] * grad)

    def pretrain(
        self,
        x: np.ndarray,
        target: np.ndarray,
        mask: np.ndarray,
        epochs: int = 5,
        batch_size: int = 2048,
        lr: float = 0.01,
        seed: int = 0,
        optimizer: str = "sgd",
    ) -> list[float]:
        """Next-lap state-delta regression only (masked MSE on standardised deltas)."""
        rng = np.random.default_rng(seed)
        adam = _Adam()
        history = []
        for _ in range(epochs):
            order = rng.permutation(len(x))
            total_loss = 0.0
            total_weight = 0.0
            for start in range(0, len(order), batch_size):
                idx = order[start : start + batch_size]
                xb, yb, mb = x[idx], target[idx], mask[idx]
                h = self.encode(xb)
                error = (h @ self.wp + self.bp - yb) * mb
                denom = max(float(mb.sum()), 1.0)
                total_loss += float((error**2).sum())
                total_weight += float(mb.sum())
                dp = 2 * error / denom
                dz = (dp @ self.wp.T) * (1 - h**2)
                grads = {"wp": h.T @ dp, "bp": dp.sum(axis=0), "w1": xb.T @ dz, "b1": dz.sum(axis=0)}
                self._apply(grads, lr, 1.0, optimizer, adam)
            history.append(total_loss / max(total_weight, 1.0))
        return history

    def fit_joint(
        self,
        x: np.ndarray,
        frame: pd.DataFrame,
        target: np.ndarray | None = None,
        mask: np.ndarray | None = None,
        lam: float = 0.0,
        epochs: int = 8,
        snapshots_per_batch: int = 256,
        lr: float = 0.01,
        encoder_lr_scale: float = 1.0,
        seed: int = 0,
        optimizer: str = "sgd",
    ) -> list[dict[str, float]]:
        """Minimise L_win + lam * L_next over snapshot batches with one shared encoder.

        L_win is the mean negative log-likelihood of the winner under the snapshot softmax.
        L_next is the masked MSE of the standardised next-lap deltas of the same rows.
        With lam == 0 the forecast head receives a zero gradient and is never changed.
        """
        if lam < 0:
            raise ValueError("lambda must be non-negative")
        if lam > 0 and (target is None or mask is None):
            raise ValueError("a positive lambda needs next-lap targets and mask")
        groups = snapshot_codes(frame)
        labels = frame["won"].to_numpy(dtype=float)
        unique = np.unique(groups)
        rng = np.random.default_rng(seed)
        adam = _Adam()
        history = []
        for _ in range(epochs):
            rng.shuffle(unique)
            win_loss = next_loss = next_weight = 0.0
            seen = 0
            for start in range(0, len(unique), snapshots_per_batch):
                selected = unique[start : start + snapshots_per_batch]
                idx = np.flatnonzero(np.isin(groups, selected))
                xb, yb, gb = x[idx], labels[idx], groups[idx]
                h = self.encode(xb)
                prob = grouped_softmax(h @ self.ww + self.bw, gb)
                win_loss -= float(np.log(np.clip(prob[yb > 0.5], 1e-12, 1)).sum())
                seen += len(selected)
                ds = (prob - yb) / max(len(selected), 1)
                grads = {"ww": h.T @ ds, "bw": np.asarray(ds.sum())}
                dh = ds[:, None] * self.ww[None, :]
                if lam > 0:
                    mb = mask[idx]
                    error = (h @ self.wp + self.bp - target[idx]) * mb
                    denom = max(float(mb.sum()), 1.0)
                    next_loss += float((error**2).sum())
                    next_weight += float(mb.sum())
                    dp = lam * 2 * error / denom
                    grads.update({"wp": h.T @ dp, "bp": dp.sum(axis=0)})
                    dh = dh + dp @ self.wp.T
                dz = dh * (1 - h**2)
                grads.update({"w1": xb.T @ dz, "b1": dz.sum(axis=0)})
                self._apply(grads, lr, encoder_lr_scale, optimizer, adam)
            history.append(
                {
                    "win_nll": win_loss / max(seen, 1),
                    "next_mse": next_loss / next_weight if next_weight else float("nan"),
                }
            )
        return history

    def fit_winner(self, x: np.ndarray, frame: pd.DataFrame, **kwargs) -> list[dict[str, float]]:
        return self.fit_joint(x, frame, lam=0.0, **kwargs)

    def predict_winner(self, x: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
        return grouped_softmax(self.encode(x) @ self.ww + self.bw, snapshot_codes(frame))

    def predict_delta(self, x: np.ndarray) -> np.ndarray:
        return self.encode(x) @ self.wp + self.bp


def score_predictions(frame: pd.DataFrame, probability: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Winner metrics plus the per-race series needed for paired comparisons.

    Returns per-race race-weighted Brier (lap mean, then race mean) and per-race row-pooled Brier.
    """
    scored = frame[SNAPSHOT + ["won", "RaceProgress"]].copy()
    scored["probability"] = probability
    scored["sq"] = (scored["probability"] - scored["won"]) ** 2
    per_lap = scored.groupby(SNAPSHOT, observed=True)["sq"].mean()
    per_race = pd.DataFrame(
        {
            "race_weighted": per_lap.groupby(level=[0, 1]).mean(),
            "row": scored.groupby(RACE, observed=True)["sq"].mean(),
        }
    )
    picks = scored.loc[scored.groupby(SNAPSHOT, observed=True)["probability"].idxmax(), "won"]
    metrics = {
        "rows": int(len(scored)),
        "races": int(len(per_race)),
        "row_brier": float(scored["sq"].mean()),
        "race_weighted_brier": float(per_race["race_weighted"].mean()),
        "top_pick": float(picks.mean()),
    }
    for label, low, high in (("early", 0, 0.25), ("middle", 0.25, 0.75), ("late", 0.75, 1.01)):
        here = scored[(scored.RaceProgress > low) & (scored.RaceProgress <= high)]
        metrics[f"{label}_row_brier"] = float(here["sq"].mean()) if len(here) else None
        if len(here):
            lap = here.groupby(SNAPSHOT, observed=True)["sq"].mean()
            metrics[f"{label}_race_weighted_brier"] = float(lap.groupby(level=[0, 1]).mean().mean())
        else:
            metrics[f"{label}_race_weighted_brier"] = None
    return metrics, per_race


def paired_bootstrap(
    candidate: pd.Series, baseline: pd.Series, draws: int = 5000, seed: int = 0
) -> dict[str, float | list[float]]:
    """Race-level paired bootstrap of candidate minus baseline (negative = candidate better)."""
    joined = pd.concat([candidate.rename("candidate"), baseline.rename("baseline")], axis=1).dropna()
    delta = (joined.candidate - joined.baseline).to_numpy()
    rng = np.random.default_rng(seed)
    samples = delta[rng.integers(0, len(delta), (draws, len(delta)))].mean(axis=1)
    return {
        "races": int(len(delta)),
        "mean_candidate_minus_baseline": float(delta.mean()),
        "candidate_wins": int((delta < 0).sum()),
        "ci95": [float(x) for x in np.quantile(samples, [0.025, 0.975])],
        "per_race_delta": {f"{s}-{r:02d}": float(d) for (s, r), d in zip(joined.index, delta)},
    }


def forecast_metrics(table: WindowTable, predicted_delta: np.ndarray | None) -> dict:
    """Per-target one-lap forecast errors against simple baselines, in original units.

    Persistence predicts no change. Constant trend repeats the change over the lap just completed
    (zero where that lap is missing). Tyre ageing predicts +1 lap of tyre life. MAE favours the
    conditional median (zero for these zero-inflated deltas) and the models are trained with
    squared error, so RMSE is reported beside MAE and neither is presented alone.

    Two event targets. `StopIncrement` (Stops rises next lap) is nearly a bookkeeping consequence
    of the current in-lap flag, so it is scored against the `pit_flag_rule` (PitThisLap == 1 now).
    `PitEntry` is the real forecast: among cars not pitting now, does the car pit on the next lap.
    """
    actual, valid = table.next_delta, table.next_mask.astype(bool)
    trend = np.where(table.prev_mask > 0, table.prev_delta, 0.0)
    column = {name: i for i, name in enumerate(FORECAST_FEATURES)}
    out: dict[str, dict] = {}

    def errors(values, i):
        here = valid[:, i]
        if not here.any():
            return None, None
        diff = values[here] - actual[here, i]
        return float(np.abs(diff).mean()), float(np.sqrt((diff**2).mean()))

    for name, extra in (
        ("Position", {}),
        ("GapToLeader", {"trend": trend}),
        ("PaceRel3", {"trend": trend}),
        ("TyreLife", {"ageing": np.ones_like(actual)}),
    ):
        i = column[name]
        block = {"rows": int(valid[:, i].sum())}
        block["persistence_mae"], block["persistence_rmse"] = errors(np.zeros(len(actual)), i)
        for label, values in extra.items():
            block[f"{label}_mae"], block[f"{label}_rmse"] = errors(values[:, i], i)
        if predicted_delta is not None:
            block["model_mae"], block["model_rmse"] = errors(predicted_delta[:, i], i)
            for metric in ("mae", "rmse"):
                reference = block[f"persistence_{metric}"]
                block[f"model_{metric}_skill_vs_persistence"] = (
                    1 - block[f"model_{metric}"] / reference if reference else None
                )
        if name == "Position":
            here = valid[:, i]
            block["changed_rate"] = float((actual[here, i] != 0).mean()) if here.any() else None
        out[name] = block

    stops, pit = column["Stops"], column["PitThisLap"]
    here = valid[:, stops]
    event = actual[here, stops] > 0.5
    block = {"rows": int(here.sum()), "event_rate": float(event.mean()) if here.any() else None}
    block.update(_event_scores("pit_flag_rule", event, table.current[here, pit], threshold=0.5))
    if predicted_delta is not None:
        block.update(_event_scores("model", event, predicted_delta[here, stops], threshold=0.5))
    out["StopIncrement"] = block

    here = valid[:, pit] & (table.current[:, pit] < 0.5)
    event = actual[here, pit] > 0.5
    block = {"rows": int(here.sum()), "event_rate": float(event.mean()) if here.any() else None,
             "persistence_recall": 0.0}
    if predicted_delta is not None:
        block.update(_event_scores("model", event, predicted_delta[here, pit], threshold=0.5))
    out["PitEntry"] = block
    return out


def _event_scores(prefix: str, event: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    if not len(event):
        return {}
    flagged = score > threshold
    hits = int((flagged & event).sum())
    return {
        f"{prefix}_precision": hits / int(flagged.sum()) if flagged.any() else None,
        f"{prefix}_recall": hits / int(event.sum()) if event.any() else None,
        f"{prefix}_flag_rate": float(flagged.mean()),
        f"{prefix}_average_precision": _average_precision(event, score) if event.any() else None,
    }


def _average_precision(truth: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score, kind="stable")
    hits = truth[order].astype(float)
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / max(hits.sum(), 1))
