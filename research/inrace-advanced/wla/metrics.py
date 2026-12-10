"""Metrics for both tracks. Aggregation is always explicit: snapshot -> race -> mean over races.

Paired comparisons resample whole races (never rows).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12


# ---------------------------------------------------------------- Track A


def outcome_metrics(pred: pd.DataFrame, prob: str = "win_prob", label: str = "won") -> dict:
    """pred has race_id, snap_id, RaceProgress, phase and the probability/label columns."""
    p = pred[prob].to_numpy(float)
    y = pred[label].to_numpy(float)
    se = (p - y) ** 2
    d = pred.assign(_se=se, _ll=-(y * np.log(np.clip(p, EPS, 1)) + (1 - y) * np.log(np.clip(1 - p, EPS, 1))))
    snap = d.groupby(["race_id", "snap_id"]).agg(se=("_se", "mean"), ll=("_ll", "mean"), phase=("phase", "first"))
    race = snap.groupby("race_id")[["se", "ll"]].mean()
    out = {
        "rows": int(len(d)), "snapshots": int(len(snap)), "races": int(len(race)),
        "brier_race_weighted": float(race["se"].mean()),
        "brier_row_pooled": float(se.mean()),
        "binary_logloss_race_weighted": float(race["ll"].mean()),
    }  # fmt: skip
    for ph, s in snap.groupby("phase"):
        out[f"brier_race_weighted_{ph}"] = float(s.groupby("race_id")["se"].mean().mean())
    if label == "won":
        w = d[d[label] == 1]
        sw = w.groupby(["race_id", "snap_id"])[prob].first()
        out["categorical_logloss_race_weighted"] = float((-np.log(np.clip(sw, EPS, 1))).groupby("race_id").mean().mean())
        top = d.loc[d.groupby("snap_id")[prob].idxmax()]
        out["top_pick_accuracy_race_weighted"] = float(top.groupby("race_id")[label].mean().mean())
        sums = d.groupby("snap_id")[prob].sum()
        out["max_abs_prob_sum_error"] = float(np.abs(sums - 1).max())
    else:
        sums = d.groupby("snap_id")[prob].sum()
        out["mean_snapshot_prob_sum"] = float(sums.mean())  # independent sigmoids: not constrained to 3
    out["ece_10bin"] = ece(p, y)
    return out


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return [{"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int((idx == b).sum()),
             "mean_pred": float(p[idx == b].mean()) if (idx == b).any() else None,
             "freq": float(y[idx == b].mean()) if (idx == b).any() else None} for b in range(bins)]  # fmt: skip


def per_race_brier(pred: pd.DataFrame, prob: str, label: str) -> pd.Series:
    se = (pred[prob] - pred[label]) ** 2
    return pred.assign(_se=se).groupby(["race_id", "snap_id"])["_se"].mean().groupby("race_id").mean()


# ---------------------------------------------------------------- paired race bootstrap


def paired_race_bootstrap(model: pd.Series, base: pd.Series, draws: int = 5000, seed: int = 0) -> dict:
    """Per-race metric of model and baseline (lower = better). Difference = model - base."""
    j = pd.concat([model.rename("m"), base.rename("b")], axis=1).dropna()
    diff = (j["m"] - j["b"]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), size=(draws, len(diff)))].mean(1)
    return {
        "races": int(len(diff)),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "model_better_races": int((diff < 0).sum()),
        "relative_change": float(diff.mean() / j["b"].mean()) if j["b"].mean() else None,
    }


# ---------------------------------------------------------------- Track B


def regression_metrics(df: pd.DataFrame, truth: str, forecast: str, persistence: str, trend: str | None = None) -> dict:
    """df rows with a valid target. Returns pooled and race-averaged MAE/RMSE and skill."""
    e = df[forecast] - df[truth]
    ep = df[persistence] - df[truth]
    out = {
        "rows": int(len(df)), "races": int(df["race_id"].nunique()),
        "mae": float(e.abs().mean()), "rmse": float(np.sqrt((e ** 2).mean())),
        "persistence_mae": float(ep.abs().mean()), "persistence_rmse": float(np.sqrt((ep ** 2).mean())),
    }  # fmt: skip
    race_mae = df.assign(_e=e.abs()).groupby("race_id")["_e"].mean()
    out["mae_race_mean"] = float(race_mae.mean())
    out["mae_skill_vs_persistence"] = 1 - out["mae"] / out["persistence_mae"] if out["persistence_mae"] else None
    out["rmse_skill_vs_persistence"] = 1 - out["rmse"] / out["persistence_rmse"] if out["persistence_rmse"] else None
    if trend is not None and df[trend].notna().all():
        et = df[trend] - df[truth]
        out["trend_mae"] = float(et.abs().mean())
        out["trend_rmse"] = float(np.sqrt((et ** 2).mean()))
    return out


def per_race_mae(df: pd.DataFrame, truth: str, forecast: str) -> pd.Series:
    return (df[forecast] - df[truth]).abs().groupby(df["race_id"]).mean()


def event_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = y.astype(int)
    prev = float(y.mean())
    out = {"rows": int(len(y)), "prevalence": prev, "brier": float(((p - y) ** 2).mean()),
           "brier_prevalence_baseline": float(((prev - y) ** 2).mean())}  # fmt: skip
    if 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, p))
        out["roc_auc"] = float(roc_auc_score(y, p))
    thr = np.quantile(p, 1 - prev) if prev > 0 else 0.5  # predict the same number of positives as the base rate
    yhat = p >= thr
    tp = int((yhat & (y == 1)).sum())
    out["precision_at_base_rate"] = tp / max(int(yhat.sum()), 1)
    out["recall_at_base_rate"] = tp / max(int(y.sum()), 1)
    return out


def multiclass_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = y.astype(int)
    onehot = np.eye(p.shape[1])[y]
    prior = onehot.mean(0)
    out = {
        "rows": int(len(y)), "class_prevalence": prior.tolist(),
        "brier": float(((p - onehot) ** 2).sum(1).mean()),
        "brier_prior_baseline": float(((prior - onehot) ** 2).sum(1).mean()),
        "logloss": float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)).mean()),
        "logloss_prior_baseline": float(-np.log(np.clip(prior[y], EPS, 1)).mean()),
    }  # fmt: skip
    from sklearn.metrics import average_precision_score

    for k, name in enumerate(["lose", "same", "gain"]):
        if 0 < (y == k).sum() < len(y):
            out[f"pr_auc_{name}"] = float(average_precision_score(y == k, p[:, k]))
    return out
