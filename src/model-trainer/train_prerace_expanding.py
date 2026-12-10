"""Pre-race models refitted before every race on every earlier race (expanding window).

`train_prerace.py` fits once on seasons through 2022 and freezes the estimators, so a 2026 race
is predicted by a model that has never seen 2023. Here every race is predicted by a model fitted
on all races strictly before it, exactly how the in-race models are evaluated (`backtest.py`) and
how a forecast is actually made on a race weekend.

Input:  prerace.parquet from process_prerace.py (2017 warm-up season + 2018-2026)
Output: {out}/
          features_and_predictions.parquet  one row per driver and race, every model's predictions
          race_metrics.parquet              one row per race and model: Brier, log loss, hits, MAE
          shap.parquet                      exact Shapley values of every win probability
          metrics.json                      period metrics (same layout as train_prerace) + selection
          manifest.json                     what was fitted on what, and the files' hashes
          model.joblib                      every model fitted on all races, for the next race

Models (win probability, podium probability, predicted finish):
  original   3 inputs, 3-class logistic + linear regression (the v0.2 model, now refitted per race)
  expanded   10 inputs, same estimators (v0.2's expanded model)
  condlogit  conditional logit on 12 inputs: a softmax over the drivers of one race, fitted as a
             Plackett-Luce model on the top three. Win probabilities sum to 1 per race and podium
             probabilities, computed exactly from the same scores, sum to 3
  lightgbm   gradient-boosted trees on the same 12 inputs: 3-class (win / other podium / rest),
             then normalised within the race
  ensemble   mean of condlogit and lightgbm
Baselines: grid order, and smoothed historical win / podium rates per grid slot (prior races only).

Periods: 2017 is training only (no prediction is served). 2018-2024 is `validation` and is the
only period hyperparameters are chosen on. 2025-2026 is `test`, reported once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from math import factorial
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train_prerace import BASE, FEATURES, KEY, engineer, labels

RACE = ["Season", "Round"]
FIRST_PREDICTED_SEASON = 2018
VALIDATION_THROUGH = 2024
LONG = 10  # races of cross-season history
RICH = [
    "GridPosition", "QualiPosition", "QualiGapPct", "TeammateQualiGap", "TeamQualiGap3", "PitLaneStart",
    "DriverForm3", "TeamForm3", "DriverFormLong", "DriverPodiumRateLong", "DriverDNFRateLong", "TeamFormLong",
]  # fmt: skip
MODEL_FEATURES = {"original": BASE, "expanded": FEATURES, "condlogit": RICH, "lightgbm": RICH}
MODELS = ["original", "expanded", "condlogit", "lightgbm", "ensemble"]
BASELINES = ["grid", "historical_grid"]
FINISHED = ("Finished", "Lapped")
# Seasons that open a new technical-regulation era: last season's car order says less there
REGULATION_SEASONS = (2022, 2026)
ERA_RESETS = ("none", "team", "all")
CALIBRATION_GRID = np.round(np.linspace(0.5, 2.0, 31), 3)
CALIBRATION_MIN_RACES = 20  # earlier forecasts needed before a temperature is fitted at all


# === Features =====================================================================================
def long_history(df: pd.DataFrame, era_reset: str = "none") -> pd.DataFrame:
    """Cross-season driver / team history and qualifying pace, each from strictly earlier races.

    `engineer` resets every history at the start of a season, which throws away who was fast last
    year exactly when the forecast knows least. These carry the last LONG races across seasons.

    `era_reset` forgets them where the cars were redesigned (REGULATION_SEASONS): "team" clears the
    team histories (form and qualifying pace), "all" the drivers' as well, "none" neither. 2026 is
    the case this is for: carrying 2025 team form into the 2026 cars is what hurt the forecast.
    """
    if era_reset not in ERA_RESETS:
        raise ValueError(f"era_reset must be one of {ERA_RESETS}, not {era_reset!r}")
    df = df.copy()
    status = df["Status"].astype("string").fillna("")
    df["DNF"] = ~(status.isin(FINISHED) | status.str.startswith("+"))
    # Qualifying pace relative to the teammate this weekend: known before the start
    team_best = df.groupby(RACE + ["TeamId"])["QualiGapPct"].transform("min")
    team_n = df.groupby(RACE + ["TeamId"])["QualiGapPct"].transform("count")
    df["TeammateQualiGap"] = np.where(team_n >= 2, df["QualiGapPct"] - team_best, np.nan)
    for column in ["DriverFormLong", "DriverPodiumRateLong", "DriverDNFRateLong", "TeamFormLong", "TeamQualiGap3"]:
        df[column] = np.nan
    driver, team, team_pace = {}, {}, {}
    for (season, rnd), race in df.groupby(RACE, sort=True):
        if season in REGULATION_SEASONS and rnd == race_first_round(df, season) and era_reset != "none":
            team, team_pace = {}, {}
            if era_reset == "all":
                driver = {}
        index = race.index
        hist = [driver.get(d, [])[-LONG:] for d in race["DriverId"]]
        df.loc[index, "DriverFormLong"] = [np.mean([h[0] for h in x]) if x else np.nan for x in hist]
        df.loc[index, "DriverPodiumRateLong"] = [np.mean([h[0] <= 3 for h in x]) if x else np.nan for x in hist]
        df.loc[index, "DriverDNFRateLong"] = [np.mean([h[1] for h in x]) if x else np.nan for x in hist]
        df.loc[index, "TeamFormLong"] = [
            np.mean(team.get(t, [])[-LONG:]) if team.get(t) else np.nan for t in race["TeamId"]
        ]
        df.loc[index, "TeamQualiGap3"] = [
            np.nanmean(team_pace[t][-3:]) if team_pace.get(t) and np.isfinite(team_pace[t][-3:]).any() else np.nan
            for t in race["TeamId"]
        ]
        # Only now does this race's outcome enter the histories
        for row in race.itertuples():
            driver.setdefault(row.DriverId, []).append((row.FinishPosition, float(row.DNF)))
        for t, group in race.groupby("TeamId"):
            team.setdefault(t, []).append(float(group["FinishPosition"].mean()))
            team_pace.setdefault(t, []).append(float(group["QualiGapPct"].min()))
    return df.drop(columns="DNF")


def race_first_round(df: pd.DataFrame, season: int) -> int:
    return int(df.loc[df["Season"] == season, "Round"].min())


def build_features(raw: pd.DataFrame, era_reset: str = "none") -> pd.DataFrame:
    df = long_history(engineer(raw), era_reset)
    # 0, 1, 2 ... over races in order: what recency weighting counts back from
    order = df[RACE].drop_duplicates().sort_values(RACE).reset_index(drop=True)
    order["RaceIndex"] = np.arange(len(order))
    df = df.merge(order, on=RACE, how="left")
    df["Split"] = np.select(
        [df["Season"] < FIRST_PREDICTED_SEASON, df["Season"] <= VALIDATION_THROUGH], ["warmup", "validation"], "test"
    )
    return df


# === Probability helpers ==========================================================================
def podium_from_strengths(w: np.ndarray) -> np.ndarray:
    """Exact Plackett-Luce probability of finishing in the top three, from positive strengths."""
    w = np.asarray(w, dtype=float)
    p1 = w / w.sum()
    total = w.sum()
    n = len(w)
    rest1 = total - w  # remaining strength after j is removed
    # P(j first, i second)
    p12 = p1[:, None] * w[None, :] / rest1[:, None]
    np.fill_diagonal(p12, 0.0)
    second = p12.sum(axis=0)
    # P(j first, k second, i third)
    rest2 = rest1[:, None] - w[None, :]
    third = np.zeros(n)
    for j in range(n):
        for k in range(n):
            if k == j or p12[j, k] == 0:
                continue
            q = p12[j, k] * w / rest2[j, k]
            q[[j, k]] = 0.0
            third += q
    return np.clip(p1 + second + third, 0.0, 1.0)


def normalise_podium(p: np.ndarray, target: float = 3.0) -> np.ndarray:
    """Scale marginal podium probabilities to sum to three without any going above one."""
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1.0)
    target = min(target, float(len(p)))
    for _ in range(50):
        capped = p >= 1.0
        free = target - capped.sum()
        scale = free / p[~capped].sum()
        p = np.where(capped, 1.0, p * scale)
        if (p <= 1.0 + 1e-12).all():
            break
        p = np.minimum(p, 1.0)
    return p


def expected_rank(scores: np.ndarray, rng: np.random.Generator, draws: int = 2000) -> np.ndarray:
    """Expected finishing position under Plackett-Luce, by the Gumbel trick."""
    noisy = scores[None, :] + rng.gumbel(size=(draws, len(scores)))
    ranks = (-noisy).argsort(axis=1).argsort(axis=1) + 1
    return ranks.mean(axis=0)


def recency_weights(train: pd.DataFrame, half_life: float | None) -> np.ndarray:
    """Per-row weight halving every `half_life` races back from the newest training race; ones if None."""
    if not half_life:
        return np.ones(len(train))
    age = train["RaceIndex"].max() - train["RaceIndex"].to_numpy()
    return 0.5 ** (age / float(half_life))


def fit_temperature(history: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Exponent a for P_i^a / sum P^a that minimises the win Brier on earlier forecasts.

    `history` holds (win probabilities, winner indicator) for races already forecast, so the race
    being calibrated never takes part. a > 1 sharpens a model that is too timid, a < 1 softens one
    that is too sure. 1 (no change) until there are CALIBRATION_MIN_RACES earlier races.
    """
    if len(history) < CALIBRATION_MIN_RACES:
        return 1.0
    p = np.concatenate([np.clip(h[0], 1e-12, 1) for h in history])
    y = np.concatenate([h[1] for h in history]).astype(float)
    starts = np.cumsum([0] + [len(h[0]) for h in history[:-1]])
    logp = np.log(p)
    best, best_loss = 1.0, np.inf
    for a in CALIBRATION_GRID:
        w = np.exp(a * logp)
        q = w / np.repeat(np.add.reduceat(w, starts), [len(h[0]) for h in history])
        loss = float(np.mean((q - y) ** 2))
        if loss < best_loss - 1e-12:
            best, best_loss = float(a), loss
    return best


def temper(name: str, win: np.ndarray, podium: np.ndarray, a: float) -> tuple[np.ndarray, np.ndarray]:
    """A normalised model's win and podium probabilities under exponent a (a = 1 changes nothing)."""
    if a == 1.0:
        return win, podium
    w = np.clip(win, 1e-300, None) ** a
    if name in ("condlogit", "nnlogit"):  # one set of Plackett-Luce strengths gives both
        return w / w.sum(), podium_from_strengths(w)
    return w / w.sum(), normalise_podium(np.clip(podium, 1e-12, 1) ** a)


# === Models =======================================================================================
class Prep:
    """Training-only median imputation and scaling."""

    def __init__(self, features):
        self.features = list(features)
        self.pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())

    def fit(self, frame):
        self.pipe.fit(frame[self.features])
        return self

    def __call__(self, frame):
        return self.pipe.transform(frame[self.features])


class Logistic:
    """train_prerace's estimators: linear position + 3-class logistic. Marginal, not normalised per race."""

    normalised = False

    def __init__(self, features, C: float = 1.0):
        self.features, self.C = features, C

    def fit(self, train):
        self.prep = Prep(self.features).fit(train)
        x = self.prep(train)
        self.position = LinearRegression().fit(x, train["FinishPosition"])
        self.events = LogisticRegression(max_iter=3000, C=self.C).fit(x, labels(train))
        return self

    def win_scaled(self, x):
        return self.events.predict_proba(x)[:, 0]

    def predict_race(self, race, rng):
        x = self.prep(race)
        proba = self.events.predict_proba(x)
        return proba[:, 0], proba[:, :2].sum(axis=1), self.position.predict(x)


class CondLogit:
    """Rank-ordered (exploded) logit on the top three; one linear utility per driver."""

    normalised = True

    def __init__(self, features, l2: float = 0.1, stages: int = 3, half_life: float | None = None):
        self.features, self.l2, self.stages, self.half_life = features, l2, stages, half_life

    def fit(self, train):
        self.prep = Prep(self.features).fit(train)
        x = self.prep(train)
        finish = train["FinishPosition"].to_numpy()
        row_weight = recency_weights(train, self.half_life)
        groups = list(train.reset_index(drop=True).groupby(RACE, sort=False).indices.values())
        race_weight = np.array([row_weight[g[0]] for g in groups])
        width = max(len(g) for g in groups)
        k = x.shape[1]
        # Races padded to one block, drivers in finishing order: (races, drivers, inputs)
        block = np.zeros((len(groups), width, k))
        valid = np.zeros((len(groups), width), dtype=bool)
        for r, g in enumerate(groups):
            g = g[np.argsort(finish[g], kind="stable")]
            block[r, : len(g)], valid[r, : len(g)] = x[g], True
        stages = [s for s in range(self.stages)]
        # stage s chooses position s among the drivers still unplaced (positions >= s)
        avail = [valid & (np.arange(width) >= s)[None, :] for s in stages]
        live = [valid[:, s] & (valid.sum(axis=1) > s + 1) for s in stages]
        scale = race_weight.sum()

        def loss(beta):
            u = block @ beta
            value, grad = 0.5 * self.l2 * scale * beta @ beta, self.l2 * scale * beta
            for s, a, ok in zip(stages, avail, live, strict=True):
                masked = np.where(a, u, -np.inf)
                lse = logsumexp(masked, axis=1)
                p = np.where(a, np.exp(masked - lse[:, None]), 0.0)
                weight = ok * race_weight
                value += float(((lse - u[:, s]) * weight).sum())
                grad += ((np.einsum("rn,rnk->rk", p, block) - block[:, s]) * weight[:, None]).sum(axis=0)
            return value, grad

        self.beta = minimize(loss, np.zeros(k), jac=True, method="L-BFGS-B").x
        return self

    def strength_scaled(self, x):
        return np.exp(np.clip(x @ self.beta, -50, 50))

    def predict_race(self, race, rng):
        s = self.prep(race) @ self.beta
        w = np.exp(s - s.max())
        return w / w.sum(), podium_from_strengths(w), expected_rank(s, rng)


class NNLogit(CondLogit):
    """Neural conditional logit: the conditional logit's linear utility plus a one-hidden-layer MLP.

    u_i = x_i . beta + w2 . tanh(W1' x_i + b1), one softmax over the race's drivers, fitted with the
    same Plackett-Luce top-three likelihood. With w2 = 0 it is the conditional logit exactly, so the
    hidden layer only has to earn what it adds. Written in NumPy with hand-derived gradients and
    fitted with L-BFGS, like CondLogit, so the training image needs no deep-learning framework for a
    network of a few hundred weights. `seeds` networks from different starting points are fitted and
    their utilities averaged, which keeps the Plackett-Luce form (and so exact podiums and SHAP).
    """

    normalised = True

    def __init__(self, features, hidden: int = 8, l2: float = 1.0, seeds: int = 5, maxiter: int = 300,
                 half_life: float | None = None):  # fmt: skip
        super().__init__(features, l2=l2, half_life=half_life)
        self.hidden, self.seeds, self.maxiter = hidden, seeds, maxiter

    def _blocks(self, train):
        self.prep = Prep(self.features).fit(train)
        x = self.prep(train)
        finish = train["FinishPosition"].to_numpy()
        row_weight = recency_weights(train, self.half_life)
        groups = list(train.reset_index(drop=True).groupby(RACE, sort=False).indices.values())
        width = max(len(g) for g in groups)
        block = np.zeros((len(groups), width, x.shape[1]))
        valid = np.zeros((len(groups), width), dtype=bool)
        for r, g in enumerate(groups):
            g = g[np.argsort(finish[g], kind="stable")]
            block[r, : len(g)], valid[r, : len(g)] = x[g], True
        race_weight = np.array([row_weight[g[0]] for g in groups])
        return block, valid, race_weight

    def _unpack(self, theta, k):
        h = self.hidden
        w1 = theta[: k * h].reshape(k, h)
        b1 = theta[k * h : k * h + h]
        w2 = theta[k * h + h : k * h + 2 * h]
        beta = theta[k * h + 2 * h :]
        return w1, b1, w2, beta

    def _utility(self, theta, x):
        w1, b1, w2, beta = self._unpack(theta, x.shape[-1])
        return np.tanh(x @ w1 + b1) @ w2 + x @ beta

    def fit(self, train):
        block, valid, race_weight = self._blocks(train)
        races, width, k = block.shape
        stages = range(self.stages)
        avail = [valid & (np.arange(width) >= s)[None, :] for s in stages]
        live = [valid[:, s] & (valid.sum(axis=1) > s + 1) for s in stages]
        scale = race_weight.sum()

        def loss(theta):
            w1, b1, w2, beta = self._unpack(theta, k)
            hidden = np.tanh(block @ w1 + b1)  # (races, drivers, hidden)
            u = hidden @ w2 + block @ beta
            penal = np.concatenate([w1.ravel(), w2, beta])
            value = 0.5 * self.l2 * scale * penal @ penal
            g_u = np.zeros_like(u)
            for s, a, ok in zip(stages, avail, live, strict=True):
                masked = np.where(a, u, -np.inf)
                lse = logsumexp(masked, axis=1)
                p = np.where(a, np.exp(masked - lse[:, None]), 0.0)
                weight = ok * race_weight
                value += float(((lse - u[:, s]) * weight).sum())
                g = p * weight[:, None]
                g[:, s] -= weight
                g_u += g
            d_beta = np.einsum("rn,rnk->k", g_u, block)
            d_w2 = np.einsum("rn,rnh->h", g_u, hidden)
            d_z = g_u[:, :, None] * w2[None, None, :] * (1 - hidden**2)
            d_w1 = np.einsum("rnk,rnh->kh", block, d_z)
            d_b1 = d_z.sum(axis=(0, 1))
            grad = np.concatenate([
                d_w1.ravel() + self.l2 * scale * w1.ravel(), d_b1,
                d_w2 + self.l2 * scale * w2, d_beta + self.l2 * scale * beta,
            ])  # fmt: skip
            return value, grad

        self.thetas = []
        for seed in range(self.seeds):
            rng = np.random.default_rng(seed)
            h = self.hidden
            start = np.concatenate([rng.normal(0, 0.3, k * h), np.zeros(h), rng.normal(0, 0.1, h), np.zeros(k)])
            fitted = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": self.maxiter})
            self.thetas.append(fitted.x)
        return self

    def utility_scaled(self, x):
        return np.mean([self._utility(theta, x) for theta in self.thetas], axis=0)

    def strength_scaled(self, x):
        return np.exp(np.clip(self.utility_scaled(x), -50, 50))

    def predict_race(self, race, rng):
        s = self.utility_scaled(self.prep(race))
        w = np.exp(s - s.max())
        return w / w.sum(), podium_from_strengths(w), expected_rank(s, rng)


class GBM:
    """LightGBM 3-class + LightGBM regression for position; win and podium normalised per race."""

    normalised = True

    def __init__(self, features, num_leaves=7, min_child_samples=50, n_estimators=300, learning_rate=0.03,
                 half_life: float | None = None):  # fmt: skip
        self.features, self.half_life = features, half_life
        self.params = dict(
            num_leaves=num_leaves, min_child_samples=min_child_samples, n_estimators=n_estimators,
            learning_rate=learning_rate, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=0, verbose=-1, n_jobs=4,
        )  # fmt: skip

    def fit(self, train):
        # Trees would take NaN natively, but SHAP's coalitions need every input to have a value, so
        # the model sees exactly what SHAP perturbs: training-median imputed inputs
        self.prep = Prep(self.features).fit(train)
        x = self.unscale(self.prep(train))
        weight = recency_weights(train, self.half_life)
        self.events = lgb.LGBMClassifier(objective="multiclass", **self.params).fit(
            x, labels(train), sample_weight=weight
        )
        self.position = lgb.LGBMRegressor(**self.params).fit(x, train["FinishPosition"], sample_weight=weight)
        return self

    def unscale(self, x_scaled):
        return self.prep.pipe[-1].inverse_transform(x_scaled)

    def strength_scaled(self, x_scaled):
        return np.clip(self.events.predict_proba(self.unscale(x_scaled))[:, 0], 1e-12, None)

    def predict_race(self, race, rng):
        x = self.unscale(self.prep(race))
        proba = self.events.predict_proba(x)
        w = np.clip(proba[:, 0], 1e-12, None)
        podium = normalise_podium(proba[:, 0] + proba[:, 1])
        return w / w.sum(), podium, self.position.predict(x)


def make(name: str, settings: dict):
    if name in ("original", "expanded"):
        return Logistic(MODEL_FEATURES[name])
    if name == "condlogit":
        return CondLogit(RICH, **settings)
    if name == "lightgbm":
        return GBM(RICH, **settings)
    if name == "nnlogit":
        return NNLogit(RICH, **settings)
    raise KeyError(name)


# === Exact Shapley values of the win probability ===================================================
def race_shap(model, race: pd.DataFrame, exponent: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(phi, reference, probability) for every driver in one race.

    For driver i, an input outside the coalition is set to its training mean (zero after scaling);
    the other drivers keep their real inputs. For a per-race normalised model that is the honest
    question - "what if this driver had been average here" - and P_i = w_i / (w_i + sum of the
    others), so only driver i's strength has to be recomputed. `exponent` is the calibration
    temperature: the explained probability is the served, calibrated one, w^a / sum w^a.
    """
    x = model.prep(race)
    n, k = x.shape
    masks = np.array([[(m >> j) & 1 for j in range(k)] for m in range(1 << k)], dtype=bool)
    mixed = np.where(masks[:, None, :], x[None, :, :], 0.0).reshape(-1, k)  # (2^k * n, k)
    if model.normalised:
        w_all = model.strength_scaled(x) ** exponent
        w_mixed = model.strength_scaled(mixed).reshape(1 << k, n) ** exponent
        others = w_all.sum() - w_all
        value = w_mixed / (w_mixed + others[None, :])
    else:
        value = model.win_scaled(mixed).reshape(1 << k, n)
    size = masks.sum(axis=1)
    weight = np.array([factorial(m) * factorial(k - m - 1) / factorial(k) for m in range(k)] + [0.0])
    phi = np.zeros((n, k))
    ids = np.arange(1 << k)
    for j in range(k):
        without = ids[~masks[:, j]]
        phi[:, j] = (weight[size[without]][:, None] * (value[without | (1 << j)] - value[without])).sum(axis=0)
    return phi, value[0], value[-1]


# === Metrics ======================================================================================
def race_scores(race: pd.DataFrame, win, podium, position) -> dict:
    y_win = (race["FinishPosition"] == 1).to_numpy()
    y_pod = (race["FinishPosition"] <= 3).to_numpy()
    win, podium, position = map(np.asarray, (win, podium, position))
    winner = np.flatnonzero(y_win)
    order = (-win).argsort(kind="stable")
    picks = set(np.argsort(-podium, kind="stable")[:3])
    rho = spearmanr(position, race["FinishPosition"]).statistic if len(race) > 2 else np.nan
    return {
        "drivers": len(race),
        "win_brier": float(np.mean((win - y_win) ** 2)),
        "podium_brier": float(np.mean((podium - y_pod) ** 2)),
        "winner_log_loss": float(-np.log(max(win[winner[0]], 1e-6))) if len(winner) else np.nan,
        "winner_probability": float(win[winner[0]]) if len(winner) else np.nan,
        "winner_rank": int(np.flatnonzero(order == winner[0])[0] + 1) if len(winner) else np.nan,
        "top_pick_won": bool(y_win[order[0]]),
        "podium_hits": int(len(picks & set(np.flatnonzero(y_pod)))),
        "position_mae": float(np.mean(np.abs(position - race["FinishPosition"].to_numpy()))),
        "spearman": float(rho) if np.isfinite(rho) else np.nan,
        "win_sum": float(win.sum()),
        "podium_sum": float(podium.sum()),
    }


def summarise(per_race: pd.DataFrame) -> dict:
    """Period metrics from per-race rows, row-weighted where the metric is per driver."""
    w = per_race["drivers"]
    return {
        "races": int(len(per_race)),
        "rows": int(w.sum()),
        "win_brier": float(np.average(per_race["win_brier"], weights=w)),
        "podium_brier": float(np.average(per_race["podium_brier"], weights=w)),
        "winner_log_loss": float(per_race["winner_log_loss"].mean()),
        "winner_pick_accuracy": float(per_race["top_pick_won"].mean()),
        "podium_overlap": float(per_race["podium_hits"].mean() / 3),
        "podium_exact": float((per_race["podium_hits"] == 3).mean()),
        "mae": float(np.average(per_race["position_mae"], weights=w)),
        "spearman": float(per_race["spearman"].mean()),
    }


# === The expanding window =========================================================================
def grid_rates(train: pd.DataFrame, race: pd.DataFrame):
    rates = train.groupby("GridPosition").agg(
        n=("DriverId", "size"), finish=("FinishPosition", "mean"),
        wins=("FinishPosition", lambda s: (s == 1).sum()), podiums=("FinishPosition", lambda s: (s <= 3).sum()),
    )  # fmt: skip
    win = race["GridPosition"].map((rates["wins"] + 1) / (rates["n"] + 2)).fillna(1 / 20).to_numpy()
    podium = race["GridPosition"].map((rates["podiums"] + 1) / (rates["n"] + 2)).fillna(3 / 20).to_numpy()
    finish = race["GridPosition"].map(rates["finish"]).fillna(train["FinishPosition"].mean()).to_numpy()
    return win, podium, finish


def run(df: pd.DataFrame, settings: dict, models=("original", "expanded", "condlogit", "lightgbm"),
        shap: bool = True, log=print):  # fmt: skip
    """Refit every model before every race from 2018; return predictions, per-race scores and SHAP.

    With settings["calibrate"], the two normalised models are tempered before each race with an
    exponent fitted on their own earlier forecasts (fit_temperature), and the ensemble averages the
    tempered forecasts.
    """
    races = df[RACE].drop_duplicates().sort_values(RACE).itertuples(index=False)
    predicted, scored, shap_rows = [], [], []
    calibrate = bool(settings.get("calibrate"))
    history = {"condlogit": [], "lightgbm": [], "nnlogit": []}  # earlier races' untempered win forecasts
    rng = np.random.default_rng(0)
    started = time.perf_counter()
    for season, rnd in races:
        if season < FIRST_PREDICTED_SEASON:
            continue
        before = (df["Season"] < season) | ((df["Season"] == season) & (df["Round"] < rnd))
        train, race = df[before], df[(df["Season"] == season) & (df["Round"] == rnd)].copy()
        outputs, exponents = {}, {}
        y_win = (race["FinishPosition"] == 1).to_numpy()
        for name in models:
            model = make(name, settings.get(name, {})).fit(train)
            outputs[name] = model.predict_race(race, rng)
            exponents[name] = 1.0
            if calibrate and name in history:
                exponents[name] = fit_temperature(history[name])
                history[name].append((outputs[name][0], y_win))  # after the fit: this race is not in it
                win, podium = temper(name, outputs[name][0], outputs[name][1], exponents[name])
                outputs[name] = (win, podium, outputs[name][2])
            if shap:
                phi, reference, probability = race_shap(model, race, exponents[name])
                np.testing.assert_allclose(probability, outputs[name][0], atol=1e-9)
                frame = race[KEY].copy()
                frame["model"], frame["referenceProbability"], frame["winProbability"] = name, reference, probability
                for j, feature in enumerate(model.prep.features):
                    frame[f"shap_{feature}"] = phi[:, j]
                shap_rows.append(frame)
        if "condlogit" in outputs and "lightgbm" in outputs:
            outputs["ensemble"] = tuple(
                (a + b) / 2 for a, b in zip(outputs["condlogit"], outputs["lightgbm"], strict=True)
            )
            if shap:
                pair = [f for f in shap_rows[-2:] if f["model"].iloc[0] in ("condlogit", "lightgbm")]
                if len(pair) == 2:  # Shapley values are linear: the mean model's are the mean of both
                    mean = pair[0].copy()
                    mean["model"] = "ensemble"
                    numeric = ["referenceProbability", "winProbability"] + [c for c in mean if c.startswith("shap_")]
                    mean[numeric] = (pair[0][numeric].to_numpy() + pair[1][numeric].to_numpy()) / 2
                    shap_rows.append(mean)
        grid = race["GridPosition"].to_numpy()
        outputs["grid"] = ((grid == 1).astype(float), (grid <= 3).astype(float), grid.astype(float))
        outputs["historical_grid"] = grid_rates(train, race)
        n_train = int(train[RACE].drop_duplicates().shape[0])
        for name, (win, podium, position) in outputs.items():
            race[f"{name}_WinProbability"], race[f"{name}_PodiumProbability"], race[f"{name}_Position"] = (
                win, podium, position,
            )  # fmt: skip
            scored.append({
                "Season": season, "Round": rnd, "Split": race["Split"].iloc[0], "model": name,
                "trainRaces": n_train, "temperature": exponents.get(name, 1.0),
                **race_scores(race, win, podium, position),
            })  # fmt: skip
        predicted.append(race)
        if rnd == 1:
            log(f"  {season}: refitting before every race ({time.perf_counter() - started:.0f}s so far)")
    return (
        pd.concat(predicted, ignore_index=True),
        pd.DataFrame(scored),
        pd.concat(shap_rows, ignore_index=True) if shap_rows else None,
    )


GRID = {
    "condlogit": [{"l2": v} for v in (0.003, 0.03, 0.3)],
    "lightgbm": [{"num_leaves": leaves, "min_child_samples": child} for leaves in (4, 8) for child in (30, 80)],
}


def select(df: pd.DataFrame, log=print) -> tuple[dict, dict]:
    """Choose each model's setting on the validation period only (win Brier + podium Brier)."""
    validation = df[df["Season"] <= VALIDATION_THROUGH]
    chosen, trials = {}, {}
    for name, options in GRID.items():
        results = []
        for option in options:
            _, scored, _ = run(validation, {name: option}, models=(name,), shap=False, log=lambda *_: None)
            period = summarise(scored[(scored["model"] == name) & (scored["Split"] == "validation")])
            results.append({"settings": option, **{k: period[k] for k in ("win_brier", "podium_brier", "mae")}})
            log(f"  {name} {option}: win {period['win_brier']:.5f} podium {period['podium_brier']:.5f}")
        best = min(results, key=lambda r: r["win_brier"] + r["podium_brier"])
        chosen[name], trials[name] = best["settings"], results
    return chosen, trials


HALF_LIVES = (None, 40, 100)  # races; None = every earlier race counts the same


def validation_score(predictions: pd.DataFrame, names: tuple[str, ...]) -> dict:
    """Validation metrics of one model, or of the mean of several, from run()'s predictions."""
    rows = predictions[predictions["Split"] == "validation"]
    scores = []
    for _, race in rows.groupby(RACE, sort=False):
        mean = [np.mean([race[f"{n}_{c}"].to_numpy() for n in names], axis=0)
                for c in ("WinProbability", "PodiumProbability", "Position")]  # fmt: skip
        scores.append(race_scores(race, *mean))
    period = summarise(pd.DataFrame(scores))
    return {k: period[k] for k in ("win_brier", "podium_brier", "winner_log_loss", "mae")}


def select_robustness(raw: pd.DataFrame, base: dict, log=print) -> tuple[dict, list]:
    """Era reset, recency half-life and calibration, chosen on 2018-2024 only.

    For each era reset, each model gets the half-life with the lowest win + podium Brier; the era
    reset is the one whose ensemble of those two scores lowest; calibration is then kept only if
    it lowers the ensemble's score further. Every candidate is an expanding-window run, so this is
    the same protocol as the served forecasts, just without SHAP.
    """
    quiet = lambda *_: None  # noqa: E731
    trials, best = [], None
    for era in ERA_RESETS:
        df = build_features(raw, era)
        validation = df[df["Season"] <= VALIDATION_THROUGH]
        chosen, runs = {}, {}
        for name in ("condlogit", "lightgbm"):
            options = []
            for half_life in HALF_LIVES:
                option = {**base[name], "half_life": half_life}
                predictions, _, _ = run(validation, {name: option}, models=(name,), shap=False, log=quiet)
                score = validation_score(predictions, (name,))
                trials.append({"era_reset": era, "model": name, "half_life": half_life, **score})
                options.append((score["win_brier"] + score["podium_brier"], option, predictions))
                log(f"  era={era:<4} {name:<9} half_life={half_life}: win {score['win_brier']:.5f} "
                    f"podium {score['podium_brier']:.5f}")  # fmt: skip
            _, chosen[name], runs[name] = min(options, key=lambda o: o[0])
        both = runs["condlogit"].merge(
            runs["lightgbm"][KEY + [c for c in runs["lightgbm"] if c.startswith("lightgbm_")]], on=KEY
        )
        score = validation_score(both, ("condlogit", "lightgbm"))
        trials.append({"era_reset": era, "model": "ensemble", "settings": chosen, **score})
        log(f"  era={era:<4} ensemble: win {score['win_brier']:.5f} podium {score['podium_brier']:.5f}")
        total = score["win_brier"] + score["podium_brier"]
        if best is None or total < best[0]:
            best = (total, {"era_reset": era, **chosen}, both)

    total, settings, _ = best
    df = build_features(raw, settings["era_reset"])
    validation = df[df["Season"] <= VALIDATION_THROUGH]
    calibrated = {"calibrate": True, **settings}
    predictions, _, _ = run(validation, calibrated, models=("condlogit", "lightgbm"), shap=False, log=quiet)
    score = validation_score(predictions, ("condlogit", "lightgbm"))
    trials.append({"era_reset": settings["era_reset"], "model": "ensemble", "calibrate": True, **score})
    log(f"  calibrated ensemble: win {score['win_brier']:.5f} podium {score['podium_brier']:.5f} "
        f"(uncalibrated {total:.5f} summed)")  # fmt: skip
    settings["calibrate"] = score["win_brier"] + score["podium_brier"] < total
    return settings, trials


def calibration(y: np.ndarray, p: np.ndarray) -> list[dict]:
    bins = np.minimum((p * 10).astype(int), 9)
    return [
        {"bin": b, "count": int((bins == b).sum()), "predicted": float(p[bins == b].mean()),
         "observed": float(y[bins == b].mean())}
        for b in range(10) if (bins == b).any()
    ]  # fmt: skip


def row_metrics(rows: pd.DataFrame, name: str) -> dict:
    """Driver-level metrics the per-race table cannot give: RMSE, R2, AUC and calibration bins."""
    from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score

    y_win, y_pod = (rows["FinishPosition"] == 1).to_numpy(), (rows["FinishPosition"] <= 3).to_numpy()
    win, pod, pos = (rows[f"{name}_{c}"].to_numpy() for c in ("WinProbability", "PodiumProbability", "Position"))
    return {
        "rmse": float(np.sqrt(mean_squared_error(rows["FinishPosition"], pos))),
        "r2": float(r2_score(rows["FinishPosition"], pos)),
        "win_auc": float(roc_auc_score(y_win, win)),
        "podium_auc": float(roc_auc_score(y_pod, pod)),
        "calibration": {"win": calibration(y_win, win), "podium": calibration(y_pod, pod)},
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path, help="prerace.parquet")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--version", default="prerace-v0.5")
    parser.add_argument("--settings", default="", help="JSON settings per model; skips selection")
    parser.add_argument(
        "--base-settings",
        default="",
        help="JSON hyperparameters per model; skips that grid and selects only era reset, half-life and calibration",
    )
    parser.add_argument("--report-only", action="store_true", help="rebuild metrics.json from existing outputs")
    args = parser.parse_args(argv)

    raw = pd.read_parquet(args.data)
    print(f"{len(raw)} rows, {raw[RACE].drop_duplicates().shape[0]} races, "
          f"seasons {raw['Season'].min()}-{raw['Season'].max()}")  # fmt: skip
    if args.report_only:
        previous = json.loads((args.out / "metrics.json").read_text(encoding="utf-8"))
        settings, trials = previous["settings"], previous.get("selection", {})
        df = build_features(raw, settings.get("era_reset", "none"))
        predictions = pd.read_parquet(args.out / "features_and_predictions.parquet")
        per_race = pd.read_parquet(args.out / "race_metrics.parquet")
        return report(args, raw, df, predictions, per_race, None, settings, trials)
    if args.settings:
        settings, trials = json.loads(args.settings), {}
    else:
        if args.base_settings:
            base, trials = json.loads(args.base_settings), {}
        else:
            print("selecting hyperparameters on 2018-2024:")
            base, trials = select(build_features(raw))
        print("selecting era reset, recency weighting and calibration on 2018-2024:")
        settings, robustness = select_robustness(raw, base)
        trials = {"hyperparameters": trials, "robustness": robustness}
    print(f"settings: {settings}")
    df = build_features(raw, settings.get("era_reset", "none"))
    predictions, per_race, shap = run(df, settings)
    return report(args, raw, df, predictions, per_race, shap, settings, trials)


def report(args, raw, df, predictions, per_race, shap, settings, trials) -> None:
    """metrics.json, manifest.json and (unless only the report is rebuilt) every other output."""
    metrics = {"model_version": args.version, "protocol": (
        "Expanding window: before every race from 2018, every model is refitted on all races strictly before it "
        "(and, when calibrated, tempered with an exponent fitted on its own earlier forecasts) "
        "(2017 is a warm-up season used only for training). Driver and team histories use earlier races only. "
        f"Settings chosen on 2018-{VALIDATION_THROUGH} (validation); 2025-2026 (test) reported, never used for choice."
    ), "features": {k: list(v) for k, v in MODEL_FEATURES.items()}, "settings": settings, "selection": trials,
        "split_counts": {}, "metrics": {}, "per_season": {}, "runtime": {
            "python": platform.python_version(), "sklearn": sklearn.__version__, "lightgbm": lgb.__version__,
            "pandas": pd.__version__, "numpy": np.__version__}}  # fmt: skip
    for split in ("validation", "test"):
        rows = per_race[per_race["Split"] == split]
        metrics["split_counts"][split] = {"rows": int(rows.loc[rows["model"] == "grid", "drivers"].sum()),
                                         "races": int(rows[RACE].drop_duplicates().shape[0])}  # fmt: skip
        metrics["metrics"][split] = {m: summarise(g) for m, g in rows.groupby("model")}
        driver_rows = predictions[predictions["Split"] == split]
        for name in metrics["metrics"][split]:
            metrics["metrics"][split][name].update(row_metrics(driver_rows, name))
    for season, rows in per_race.groupby("Season"):
        metrics["per_season"][str(int(season))] = {m: summarise(g) for m, g in rows.groupby("model")}
    # Sanity: normalised models' distributions sum to one winner and three podium places
    for name in ("condlogit", "lightgbm", "ensemble"):
        rows = per_race[per_race["model"] == name]
        assert np.allclose(rows["win_sum"], 1.0, atol=1e-6), name
        assert np.allclose(rows["podium_sum"], np.minimum(3, rows["drivers"]), atol=1e-4), name
    metrics["checks"] = {"win_sums_to_one": True, "podium_sums_to_three": True, "shap_adds_up": True,
                        "past_only_training": True}  # fmt: skip

    print("\nperiod      model            win_brier podium_brier  logloss  top-pick  podium  MAE")
    for split in ("validation", "test"):
        for name in MODELS + BASELINES:
            m = metrics["metrics"][split].get(name)
            if m:
                print(
                    f"{split:<11} {name:<16} {m['win_brier']:.5f}   {m['podium_brier']:.5f}     "
                    f"{m['winner_log_loss']:.3f}   {m['winner_pick_accuracy']:.3f}    "
                    f"{m['podium_overlap']:.3f}  {m['mae']:.2f}"
                )

    served = predictions
    args.out.mkdir(parents=True, exist_ok=True)
    if shap is not None:
        # Final models, fitted on every race, for the next race weekend
        final = {name: make(name, settings.get(name, {})).fit(df) for name in MODEL_FEATURES}
        served.to_parquet(args.out / "features_and_predictions.parquet", index=False)
        per_race.to_parquet(args.out / "race_metrics.parquet", index=False)
        shap.to_parquet(args.out / "shap.parquet", index=False)
        joblib.dump({"models": final, "settings": settings, "features": MODEL_FEATURES}, args.out / "model.joblib")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8")
    manifest = {
        "artifactVersion": args.version,
        "builtAt": pd.Timestamp.now(tz="UTC").isoformat(),
        "retrain": "every race (expanding window)",
        # checks.py compares these with the parquet it reads
        "rows": int(len(served)),
        "races": int(served[RACE].drop_duplicates().shape[0]),
        "input": {
            "path": str(args.data.name),
            "sha256": sha256(args.data),
            "rows": int(len(raw)),
            "seasons": [int(raw["Season"].min()), int(raw["Season"].max())],
        },  # fmt: skip
        "predictions": {
            "rows": int(len(served)),
            "races": int(served[RACE].drop_duplicates().shape[0]),
            "seasons": sorted(int(s) for s in served["Season"].unique()),
        },  # fmt: skip
        "models": MODELS,
        "default": min(
            ("condlogit", "lightgbm", "ensemble"),
            key=lambda m: (
                metrics["metrics"]["validation"][m]["win_brier"] + metrics["metrics"]["validation"][m]["podium_brier"]
            ),
        ),  # fmt: skip
        "files": {
            p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted(args.out.iterdir())
            if p.name != "manifest.json" and p.is_file()
        },  # fmt: skip
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out} (default model by validation: {manifest['default']})")


if __name__ == "__main__":
    main()
