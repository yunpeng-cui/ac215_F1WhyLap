"""Track B: race-dynamics forecasting (five families) on the shared data contract.

All families predict the DELTA y[t+h] - now[t] for each continuous target separately (level
forecast = now + delta). Each target keeps its own mask; nothing is summed across units.

Families: persistence / constant trend / ARX (ridge, exact lags + exogenous) | LightGBM (exact
lags, per target) | LSTM, GRU (sequence-to-one, standardized masked multi-target loss) | Kalman
(local linear trend per driver-race, causal filter reset per race, noise fitted on training races,
exogenous ridge correction fitted on training rows) | TFT (wla.nets.TFT).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import data as D
from . import nets
from .train import DEVICE, Windows, fit, n_params, seed_all, to_dev

TARGETS = list(C.DYN_TARGETS)
STATIC_NUM = ["GridPosition", "QualiGapPct", "TeamForm3", "PitLaneStart"]
KNOWN = ["RaceProgress", "LapsRemaining"]


class DynData:
    def __init__(self, frame: pd.DataFrame, fold: D.Fold, lookback: int, h: int):
        self.frame, self.fold, self.lookback, self.h = frame, fold, lookback, h
        rid = frame["race_id"].to_numpy()
        self.tg = D.dynamics_targets(frame, h)
        any_target = self.tg[[f"y_{t}" for t in TARGETS]].notna().any(axis=1).to_numpy() | self.tg["has_next"].to_numpy()
        self.rows = {n: np.flatnonzero(np.isin(rid, r) & any_target) for n, r in
                     [("train", fold.inner_train), ("val", fold.inner_val), ("test", fold.test_races)]}  # fmt: skip
        self.pre = D.Preprocessor().fit(frame.iloc[np.flatnonzero(np.isin(rid, fold.inner_train))])
        self.X, self.cats = self.pre.transform(frame)
        self.win_left = D.window_index(frame, lookback)
        self.win = Windows(self.X, self.win_left)
        self.prev = D.window_index(frame, 2)[:, 0]  # exact t-1 row or -1
        self.delta = self.tg[[f"d_{t}" for t in TARGETS]].to_numpy(np.float32)
        self.now = self.tg[[f"now_{t}" for t in TARGETS]].to_numpy(np.float64)
        tr = self.rows["train"]
        self.d_mean = np.nanmean(self.delta[tr], 0)
        self.d_std = np.nanstd(self.delta[tr], 0) + 1e-8
        self.own_lags = D.own_lag_deltas(frame, self.now)  # [N, T, 5] exact lag deltas of each target's own series

    def trend_forecast(self, rows):
        prev = self.prev[rows]
        nowp = np.where(prev[:, None] >= 0, self.now[np.maximum(prev, 0)], np.nan)
        slope = self.now[rows] - nowp
        tr = self.now[rows] + self.h * slope
        return np.where(np.isnan(tr), self.now[rows], tr)  # no previous value -> persistence (counted)

    def pred_frame(self, rows, delta_hat: np.ndarray, family: str) -> pd.DataFrame:
        f = self.frame.iloc[rows]
        out = pd.DataFrame({"Season": f["Season"].values, "Round": f["Round"].values, "DriverId": f["DriverId"].values,
                            "LapNumber": f["LapNumber"].values, "race_id": f["race_id"].values,
                            "regime": self.tg["regime"].values[rows], "phase": self.tg["phase"].values[rows],
                            "horizon": self.h, "family": family})  # fmt: skip
        trend = self.trend_forecast(rows)
        for j, t in enumerate(TARGETS):
            out[f"now_{t}"] = self.now[rows, j]
            out[f"y_{t}"] = self.tg[f"y_{t}"].values[rows]
            out[f"pred_{t}"] = self.now[rows, j] + delta_hat[:, j]
            out[f"trend_{t}"] = trend[:, j]
        return out


# ---------------------------------------------------------------- classical families


def exog_matrix(dd: DynData, rows, j=None, lags=True):
    x = dd.X[rows]
    if not lags:
        return x
    own = dd.own_lags[rows] if j is None else dd.own_lags[rows, j]
    own = own.reshape(len(rows), -1)
    return np.concatenate([x, np.nan_to_num(own), np.isnan(own).astype(np.float32)], 1)


def run_arx(dd: DynData, cfg: dict, seed: int):
    from sklearn.linear_model import Ridge

    tr, va, te = dd.rows["train"], dd.rows["val"], dd.rows["test"]
    out = np.zeros((len(te), len(TARGETS)))
    info = {}
    for j, t in enumerate(TARGETS):
        m_tr = ~np.isnan(dd.delta[tr, j])
        m_va = ~np.isnan(dd.delta[va, j])
        Xtr, Xva = exog_matrix(dd, tr[m_tr], j), exog_matrix(dd, va[m_va], j)
        # standardize lag columns on training rows (features are already standardized)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        best = None
        for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
            mdl = Ridge(alpha=alpha).fit((Xtr - mu) / sd, dd.delta[tr[m_tr], j])
            mae = np.abs(mdl.predict((Xva - mu) / sd) - dd.delta[va[m_va], j]).mean()
            if best is None or mae < best[0]:
                best = (mae, alpha, mdl)
        out[:, j] = best[2].predict((exog_matrix(dd, te, j) - mu) / sd)
        info[t] = {"alpha": best[1], "inner_val_mae": float(best[0]), "rows_train": int(m_tr.sum())}
    return out, info


def run_lgbm(dd: DynData, cfg: dict, seed: int, quantiles=None):
    import lightgbm as lgb

    tr, va, te = dd.rows["train"], dd.rows["val"], dd.rows["test"]
    tree = dict(cfg.get("tree", {}))
    lags = tree.pop("tree_lags", cfg.get("tree_lags", 3))

    def design(rows, j):
        idx = dd.win_left[rows][:, -lags:]
        Xl = np.vstack([dd.X, np.full((1, dd.X.shape[1]), np.nan, np.float32)])[np.where(idx < 0, len(dd.X), idx)]
        return np.concatenate([Xl.reshape(len(rows), -1), dd.own_lags[rows, j]], 1)

    out = np.zeros((len(te), len(TARGETS)))
    qout = {}
    info = {}
    for j, t in enumerate(TARGETS):
        m_tr = ~np.isnan(dd.delta[tr, j])
        m_va = ~np.isnan(dd.delta[va, j])
        Xtr, ytr = design(tr[m_tr], j), dd.delta[tr[m_tr], j]
        Xva, yva = design(va[m_va], j), dd.delta[va[m_va], j]
        params = dict(n_estimators=1500, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.7,
                      subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=63, random_state=seed,
                      verbose=-1, n_jobs=cfg.get("threads", 4))  # fmt: skip
        params.update(tree)
        # objective L1 targets the conditional median = the MAE-optimal point forecast
        mdl = lgb.LGBMRegressor(objective=cfg.get("objective", "l1"), **params)
        mdl.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), callbacks=[lgb.early_stopping(50, verbose=False)])
        Xte = design(te, j)
        out[:, j] = mdl.predict(Xte)
        info[t] = {"best_iteration": int(mdl.best_iteration_ or 0)}
        for q in quantiles or []:
            mq = lgb.LGBMRegressor(objective="quantile", alpha=q, **params)
            mq.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), callbacks=[lgb.early_stopping(50, verbose=False)])
            qout.setdefault(q, np.zeros_like(out))[:, j] = mq.predict(Xte)
    return out, info, qout


# ---------------------------------------------------------------- Kalman local linear trend


def _series_layout(dd: DynData):
    f = dd.frame
    g = f["group_id"].to_numpy()
    lap = f["LapNumber"].to_numpy()
    return g, lap


def kalman_filter(y: np.ndarray, g: np.ndarray, lap: np.ndarray, q_level: float, q_slope: float, r: float, h: int):
    """Causal local-linear-trend filter, vectorised over all driver-race series.

    y may contain NaN (missing observation -> predict only). Returns for every row the h-step-ahead
    forecast made with information up to and including that row (no smoother, reset per series).
    """
    n_g = g.max() + 1
    max_lap = lap.max() + 1
    Y = np.full((n_g, max_lap), np.nan)
    Y[g, lap] = y
    x = np.zeros((n_g, 2))
    P = np.tile(np.diag([1e6, 1e6]), (n_g, 1, 1))  # diffuse start per series
    started = np.zeros(n_g, bool)
    Fm = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = np.diag([q_level, q_slope])
    out = np.full((n_g, max_lap), np.nan)
    for t in range(max_lap):
        obs = Y[:, t]
        # time update (only for series that have started)
        x = np.where(started[:, None], x @ Fm.T, x)
        P = np.where(started[:, None, None], Fm @ P @ Fm.T + Q, P)
        m = ~np.isnan(obs)
        init = m & ~started
        x[init] = np.stack([obs[init], np.zeros(init.sum())], 1)
        P[init] = np.diag([r, r])  # unknown initial slope: same order as the observation noise
        started |= init
        upd = m & ~init
        if upd.any():
            S = P[upd, 0, 0] + r
            K = P[upd, :, 0] / S[:, None]
            innov = obs[upd] - x[upd, 0]
            x[upd] = x[upd] + K * innov[:, None]
            P[upd] = P[upd] - K[:, :, None] * P[upd, 0, :][:, None, :]
        out[:, t] = np.where(started, x[:, 0] + h * x[:, 1], np.nan)
    return out[g, lap]


def run_kalman(dd: DynData, cfg: dict, seed: int):
    from sklearn.linear_model import Ridge

    g, lap = _series_layout(dd)
    tr, va, te = dd.rows["train"], dd.rows["val"], dd.rows["test"]
    out = np.zeros((len(te), len(TARGETS)))
    info = {}
    rng = np.random.default_rng(seed)
    for j, t in enumerate(TARGETS):
        y = dd.now[:, j]
        scale = np.nanvar(np.diff(y[tr][~np.isnan(y[tr])])) + 1e-12
        best = None
        # noise parameters by grid search on the TRAINING races' one-step-ahead filter error (no test data)
        for ql in [0.01, 0.1, 1.0]:
            for qs in [0.0, 0.001, 0.01]:
                for rr in [0.1, 1.0, 10.0]:
                    fc = kalman_filter(y, g, lap, ql * scale, qs * scale, rr * scale, dd.h)
                    m = ~np.isnan(dd.delta[tr, j]) & ~np.isnan(fc[tr])
                    sub = tr[m]
                    if len(sub) > 40000:
                        sub = rng.choice(sub, 40000, replace=False)
                    mae = np.nanmean(np.abs(fc[sub] - dd.tg[f"y_{t}"].values[sub]))
                    if best is None or mae < best[0]:
                        best = (mae, (ql, qs, rr), fc)
        fc = best[2]
        kal_delta = np.where(np.isnan(fc), 0.0, fc - dd.now[:, j])
        kal_delta = np.where(np.isnan(dd.now[:, j]), 0.0, kal_delta)
        # exogenous correction: ridge on current known features, fitted on training rows only
        m_tr = ~np.isnan(dd.delta[tr, j])
        resid = dd.delta[tr[m_tr], j] - kal_delta[tr[m_tr]]
        Xtr = dd.X[tr[m_tr]]
        best_r = None
        m_va = ~np.isnan(dd.delta[va, j])
        for alpha in [1.0, 100.0, 10000.0]:
            mdl = Ridge(alpha=alpha).fit(Xtr, resid)
            mae = np.abs(kal_delta[va[m_va]] + mdl.predict(dd.X[va[m_va]]) - dd.delta[va[m_va], j]).mean()
            if best_r is None or mae < best_r[0]:
                best_r = (mae, alpha, mdl)
        out[:, j] = kal_delta[te] + best_r[2].predict(dd.X[te])
        info[t] = {"noise_grid_best(q_level,q_slope,r)/var(diff)": best[1], "train_filter_mae": float(best[0]),
                   "exog_alpha": best_r[1], "inner_val_mae": float(best_r[0]),
                   "note": "series = the target's own 'now' value; GapPairFixed uses the GapToAhead series"}  # fmt: skip
    return out, info


# ---------------------------------------------------------------- neural families


def _std_targets(dd: DynData, rows):
    d = (dd.delta[rows] - dd.d_mean) / dd.d_std
    return torch.from_numpy(np.nan_to_num(d).astype(np.float32)), torch.from_numpy(~np.isnan(d))


def _masked_mse(pred, y, m):
    return ((pred - y) ** 2 * m).sum() / m.sum().clamp(min=1)


def _tft_inputs(dd: DynData, x, lens, rows):
    names = dd.pre.feature_names
    known_i = [names.index(k) for k in KNOWN]
    static_i = [names.index(k) for k in STATIC_NUM]
    obs_i = [i for i in range(len(names)) if i not in known_i + static_i]
    f = dd.frame.iloc[rows]
    total = (f["LapNumber"] / f["RaceProgress"].clip(lower=1e-6)).to_numpy()
    rp_f = (f["LapNumber"].to_numpy() + dd.h) / total
    lr_f = np.maximum(f["LapsRemaining"].to_numpy() - dd.h, 0)
    kf = np.stack([(rp_f - dd.pre.means["RaceProgress"]) / dd.pre.stds["RaceProgress"],
                   (lr_f - dd.pre.means["LapsRemaining"]) / dd.pre.stds["LapsRemaining"]], -1)[:, None, :]  # fmt: skip
    cur = x[torch.arange(len(rows)), lens - 1]
    return dict(static_num=cur[:, static_i], observed=x[..., obs_i], known_hist=x[..., known_i],
                known_fut=torch.from_numpy(kf.astype(np.float32)), lens=lens), len(obs_i)  # fmt: skip


def build_dyn_net(family: str, dd: DynData, cfg: dict):
    nf, H, dr, layers = dd.pre.n_features, cfg["hidden"], cfg["dropout"], cfg["layers"]
    if family == "tft":
        n_obs = nf - len(KNOWN) - len(STATIC_NUM)
        return nets.TFT(dd.pre.cat_sizes, len(STATIC_NUM), n_obs, len(KNOWN), len(TARGETS), d_model=H, dropout=dr)
    enc = nets.RNNEncoder(nf, H, layers, dr, family)
    return nets.SeqRegressor(enc, dd.pre.cat_sizes, len(TARGETS), H, dr)


def _net_forward(family, model, dd, rows):
    x, lens = dd.win.get(rows)
    cats = torch.from_numpy(dd.cats[rows] if getattr(dd, "use_ids", True) else np.zeros_like(dd.cats[rows]))
    if family == "tft":
        kw, _ = _tft_inputs(dd, x, lens, rows)
        return model(cats=to_dev(cats), **to_dev(kw))
    return model(to_dev(x), lens, to_dev(cats))


def run_neural(family: str, dd: DynData, cfg: dict, seed: int, log=None):
    seed_all(seed)
    torch.set_num_threads(cfg.get("threads", 4))
    dd.use_ids = cfg.get("use_ids", True)
    model = build_dyn_net(family, dd, cfg).to(DEVICE)
    tr = dd.rows["train"]
    bs = cfg["batch_rows"]
    n_batches = int(np.ceil(len(tr) / bs))
    state = {"p": np.random.permutation(tr)}
    val_rows = dd.rows["val"]

    def step(i):
        if i == 0:
            state["p"] = np.random.permutation(tr)
        rows = state["p"][i * bs:(i + 1) * bs]
        y, m = _std_targets(dd, rows)
        return _masked_mse(_net_forward(family, model, dd, rows), to_dev(y), to_dev(m))

    def val_loss():
        tot, cnt = 0.0, 0.0
        for i in range(0, len(val_rows), 4096):
            rows = val_rows[i:i + 4096]
            y, m = _std_targets(dd, rows)
            p = _net_forward(family, model, dd, rows).cpu()
            tot += float(((p - y) ** 2 * m).sum())
            cnt += float(m.sum())
        return tot / cnt

    info = fit(model, step, val_loss, n_batches, lr=cfg["lr"], weight_decay=cfg.get("wd", 1e-4), epochs=cfg["epochs"],
               patience=cfg["patience"], log=log, max_minutes=cfg.get("max_minutes"))  # fmt: skip
    model.eval()
    te = dd.rows["test"]
    outs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(te), 4096):
            outs.append(_net_forward(family, model, dd, te[i:i + 4096]).cpu().numpy())
    info["test_inference_seconds"] = time.perf_counter() - t0
    info["params"] = n_params(model)
    pred = np.concatenate(outs) * dd.d_std + dd.d_mean
    return pred, info, model


# ---------------------------------------------------------------- event targets (h = 1)


EVENTS = {"pit_entry": 2, "pos_class": 3}


def run_events(family: str, dd: DynData, cfg: dict, seed: int):
    """pit entry next lap (among cars not pitting now) and gain/same/lose position class."""
    tr, va, te = dd.rows["train"], dd.rows["val"], dd.rows["test"]
    res = {}
    if family in ("logistic", "lgbm"):
        from sklearn.linear_model import LogisticRegression

        import lightgbm as lgb

        for ev in EVENTS:
            y = dd.tg[ev].to_numpy()
            m_tr, m_va, m_te = (~np.isnan(y[r]) for r in (tr, va, te))
            Xtr, Xva, Xte = (exog_matrix(dd, r[m]) if family == "logistic" else _tree_events_X(dd, r[m])
                             for r, m in ((tr, m_tr), (va, m_va), (te, m_te)))  # fmt: skip
            if family == "logistic":
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
                mdl = LogisticRegression(C=1.0, max_iter=2000).fit((Xtr - mu) / sd, y[tr[m_tr]].astype(int))
                p = mdl.predict_proba((Xte - mu) / sd)
            else:
                mdl = (lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                                          subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=seed,
                                          verbose=-1, n_jobs=cfg.get("threads", 4)))  # fmt: skip
                mdl.fit(Xtr, y[tr[m_tr]].astype(int), eval_X=(Xva,), eval_y=(y[va[m_va]].astype(int),),
                        callbacks=[lgb.early_stopping(100, verbose=False)])  # fmt: skip
                p = mdl.predict_proba(Xte)
            res[ev] = (te[m_te], p if ev == "pos_class" else p[:, 1])
        return res, {}
    # recurrent classifier: one encoder, two heads (pit BCE, position-class CE), masked per target
    seed_all(seed)
    torch.set_num_threads(cfg.get("threads", 4))
    use_ids = cfg.get("use_ids", True)

    def cats_of(rows):  # identity embeddings off -> unknown index (fix: this path ignored use_ids before 2026-12-09 23:45Z)
        return torch.from_numpy(dd.cats[rows] if use_ids else np.zeros_like(dd.cats[rows]))

    enc = nets.RNNEncoder(dd.pre.n_features, cfg["hidden"], cfg["layers"], cfg["dropout"], family)
    model = nets.SeqRegressor(enc, dd.pre.cat_sizes, 4, cfg["hidden"], cfg["dropout"]).to(DEVICE)
    pit = dd.tg["pit_entry"].to_numpy()
    pc = dd.tg["pos_class"].to_numpy()
    bs = cfg["batch_rows"]
    state = {"p": np.random.permutation(tr)}

    def loss_rows(rows):
        x, lens = dd.win.get(rows)
        o = model(to_dev(x), lens, to_dev(cats_of(rows))).cpu()
        yp, yc = pit[rows], pc[rows]
        mp, mc = torch.from_numpy(~np.isnan(yp)), torch.from_numpy(~np.isnan(yc))
        lp = torch.nn.functional.binary_cross_entropy_with_logits(o[mp, 0], torch.from_numpy(yp[~np.isnan(yp)].astype(np.float32))) if mp.any() else 0
        lc = torch.nn.functional.cross_entropy(o[mc, 1:], torch.from_numpy(yc[~np.isnan(yc)].astype(np.int64))) if mc.any() else 0
        return lp + lc

    def step(i):
        if i == 0:
            state["p"] = np.random.permutation(tr)
        return loss_rows(state["p"][i * bs:(i + 1) * bs])

    def val_loss():
        return float(np.mean([float(loss_rows(va[i:i + 4096])) for i in range(0, len(va), 4096)]))

    info = fit(model, step, val_loss, int(np.ceil(len(tr) / bs)), lr=cfg["lr"], epochs=cfg["epochs"],
               patience=cfg["patience"], max_minutes=cfg.get("max_minutes"))  # fmt: skip
    model.eval()
    with torch.no_grad():
        o = torch.cat([model(to_dev(dd.win.get(te[i:i + 4096])[0]), dd.win.get(te[i:i + 4096])[1],
                             to_dev(cats_of(te[i:i + 4096]))).cpu() for i in range(0, len(te), 4096)])
    p_pit = torch.sigmoid(o[:, 0]).numpy()
    p_cls = torch.softmax(o[:, 1:], -1).numpy()
    for ev, p in (("pit_entry", p_pit), ("pos_class", p_cls)):
        m = ~np.isnan(dd.tg[ev].to_numpy()[te])
        res[ev] = (te[m], p[m])
    info["params"] = n_params(model)
    return res, info


def _tree_events_X(dd: DynData, rows, lags=3):
    idx = dd.win_left[rows][:, -lags:]
    Xl = np.vstack([dd.X, np.full((1, dd.X.shape[1]), np.nan, np.float32)])[np.where(idx < 0, len(dd.X), idx)]
    return Xl.reshape(len(rows), -1)
