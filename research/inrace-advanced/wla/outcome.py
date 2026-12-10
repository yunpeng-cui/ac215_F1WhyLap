"""Track A: final-outcome (winner / podium) models on lap-aligned snapshots.

Every model in a fold sees the same rows, the same preprocessing (fitted on inner-train races), the
same snapshots and the same exclusions. Winner probabilities are a masked softmax per snapshot
(sum = 1 by construction); podium is an independent sigmoid per driver (NOT constrained to sum 3).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import config as C
from . import data as D
from . import nets
from .train import DEVICE, Windows, fit, n_params, seed_all, to_dev, train_epochs

NEURAL = {"mlp_current", "mlp_flat", "lstm", "gru", "transformer", "gnn", "condlogit"}
TREES = {"lgbm_current", "lgbm_lag"}


class FoldData:
    """Feature matrix, windows and snapshot tables for one fold (fit on inner-train only)."""

    def __init__(self, frame: pd.DataFrame, fold: D.Fold, lookback: int, task: str):
        self.frame, self.fold, self.task, self.lookback = frame, fold, task, lookback
        rid = frame["race_id"].to_numpy()
        self.rows = {name: np.flatnonzero(np.isin(rid, races)) for name, races in
                     [("train", fold.inner_train), ("val", fold.inner_val), ("test", fold.test_races),
                      ("full", fold.train_races)]}  # fmt: skip
        self.pre = D.Preprocessor().fit(frame.iloc[self.rows["train"]])
        X, self.cats = self.pre.transform(frame)
        self.X = X
        self.win_left = D.window_index(frame, lookback)
        self.win = Windows(X, self.win_left)
        self.label = frame[task].to_numpy(np.float32)
        self.pos = frame["Position"].to_numpy(np.int64)
        self.team = self.cats[:, 1]
        self.use_ids = True  # set per job; False zeroes DriverId/TeamId/EventName embeddings (unknown index)
        self.snaps, self.excluded = {}, {}
        for name, rows in self.rows.items():
            sid, mat = D.snapshot_table(frame, rows)
            if task == "won":
                has = (np.where(mat >= 0, self.label[np.maximum(mat, 0)], 0) > 0).any(1)
                self.excluded[name] = [int(s) for s in sid[~has]]
                sid, mat = sid[has], mat[has]
            self.snaps[name] = (sid, mat)

    def batch(self, split: str, which: np.ndarray):
        sid, mat = self.snaps[split]
        m = mat[which]
        mask = torch.from_numpy(m >= 0)
        rows = m[m >= 0]
        x, lens = self.win.get(rows)
        safe = np.maximum(m, 0)
        cats = self.cats[rows] if self.use_ids else np.zeros_like(self.cats[rows])
        return dict(x=x, lens=lens, cats=torch.from_numpy(cats), snap_mask=mask,
                    pos=torch.from_numpy(np.where(m >= 0, self.pos[safe], -100)),
                    team=torch.from_numpy(np.where(m >= 0, self.team[safe], 0)),
                    y=torch.from_numpy(np.where(m >= 0, self.label[safe], 0)), rows=rows)  # fmt: skip


def build_net(name: str, fd: FoldData, cfg: dict):
    nf, L, H, dr, layers = fd.pre.n_features, fd.lookback, cfg["hidden"], cfg["dropout"], cfg["layers"]
    if name == "gnn":
        return nets.GNNScorer(nf, fd.pre.cat_sizes, H, dr, layers=max(2, layers), edge_idx=(0, 1, 4))
    if name == "condlogit":
        return nets.LinearScorer(nf)  # plain conditional logit on current features, no identity embeddings
    enc = {
        "mlp_current": lambda: nets.MLPEncoder(nf, L, H, dr, "current"),
        "mlp_flat": lambda: nets.MLPEncoder(nf, L, H, dr, "flat"),
        "lstm": lambda: nets.RNNEncoder(nf, H, layers, dr, "lstm"),
        "gru": lambda: nets.RNNEncoder(nf, H, layers, dr, "gru"),
        "transformer": lambda: nets.TransformerEncoder(nf, L, H, layers, dr),
    }[name]()
    return nets.SnapshotScorer(enc, fd.pre.cat_sizes, H, dr)


def _loss(task, scores, b):
    m = b["snap_mask"]
    if task == "won":
        logp = torch.log_softmax(scores, -1)
        return -(logp * b["y"]).sum(-1).mean()  # snapshot categorical cross-entropy
    return F.binary_cross_entropy_with_logits(scores[m], b["y"][m])


def _forward(model, name, b):
    return model(b["x"], b["lens"], b["cats"], b["snap_mask"], pos=b["pos"], team=b["team"])


def _scores(model, name, fd, split, bs=256):
    model.eval()
    sid, mat = fd.snaps[split]
    out = []
    with torch.no_grad():
        for i in range(0, len(sid), bs):
            b = fd.batch(split, np.arange(i, min(i + bs, len(sid))))
            out.append((_forward(model, name, to_dev(b)).cpu(), b))
    return out


def _probs(task, scores, mask, temp=1.0, platt=(1.0, 0.0)):
    if task == "won":
        return torch.softmax(scores / temp, -1)[mask]
    return torch.sigmoid(platt[0] * scores[mask] + platt[1])


def _fit_calibration(task, val_out):
    """Winner: one temperature; podium: Platt (a, b). Fitted on inner-validation races only."""
    if task == "won":
        s = torch.cat([F.pad(o[0], (0, 24 - o[0].shape[1]), value=-1e9) for o in val_out])
        y = torch.cat([F.pad(o[1]["y"], (0, 24 - o[1]["y"].shape[1])) for o in val_out])
        logt = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([logt], max_iter=100)

        def closure():
            opt.zero_grad()
            loss = -(torch.log_softmax(s / logt.exp(), -1) * y).sum(-1).mean()
            loss.backward()
            return loss

        opt.step(closure)
        return {"temperature": float(logt.exp())}
    s = torch.cat([o[0][o[1]["snap_mask"]] for o in val_out])
    y = torch.cat([o[1]["y"][o[1]["snap_mask"]] for o in val_out])
    ab = torch.tensor([1.0, 0.0], requires_grad=True)
    opt = torch.optim.LBFGS([ab], max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(ab[0] * s + ab[1], y)
        loss.backward()
        return loss

    opt.step(closure)
    return {"platt": [float(ab[0]), float(ab[1])]}


def run_neural(name: str, fd: FoldData, cfg: dict, seed: int, log=None) -> tuple[pd.DataFrame, dict, object]:
    seed_all(seed)
    torch.set_num_threads(cfg.get("threads", 8))
    fd.use_ids = cfg.get("use_ids", True)
    model = build_net(name, fd, cfg).to(DEVICE)
    sid, _ = fd.snaps["train"]
    bs = cfg["batch_snapshots"]
    perm = {"p": np.random.permutation(len(sid))}
    n_batches = int(np.ceil(len(sid) / bs))

    def train_step(i):
        if i == 0:
            perm["p"] = np.random.permutation(len(sid))
        b = to_dev(fd.batch("train", perm["p"][i * bs:(i + 1) * bs]))
        return _loss(fd.task, _forward(model, name, b), b)

    def val_loss():
        outs = _scores(model, name, fd, "val")
        tot = sum(float(_loss(fd.task, s, b)) * len(b["y"]) for s, b in outs)
        return tot / sum(len(b["y"]) for _, b in outs)

    info = fit(model, train_step, val_loss, n_batches, lr=cfg["lr"], weight_decay=cfg.get("wd", 1e-4),
               epochs=cfg["epochs"], patience=cfg["patience"], log=log, max_minutes=cfg.get("max_minutes"))  # fmt: skip
    if cfg.get("refit_full"):
        # refit from scratch on ALL earlier races (inner train + inner val) for the early-stopped epoch count;
        # no held-out races remain, so no calibration step (temperature 1 / identity Platt)
        n_ep = info["best_epoch"] + 1
        seed_all(seed)
        model = build_net(name, fd, cfg).to(DEVICE)
        fsid, _ = fd.snaps["full"]
        fperm = {"p": np.random.permutation(len(fsid))}

        def full_step(i):
            if i == 0:
                fperm["p"] = np.random.permutation(len(fsid))
            b = to_dev(fd.batch("full", fperm["p"][i * bs:(i + 1) * bs]))
            return _loss(fd.task, _forward(model, name, b), b)

        info["refit_curve"] = train_epochs(model, full_step, int(np.ceil(len(fsid) / bs)), n_ep, cfg["lr"], cfg.get("wd", 1e-4))
        info["refit_epochs"] = n_ep
        model.eval()
        cal = {}
    else:
        cal = _fit_calibration(fd.task, _scores(model, name, fd, "val"))
    t0 = time.perf_counter()
    test_out = _scores(model, name, fd, "test")
    infer_s = time.perf_counter() - t0
    rows, raw, calp = [], [], []
    for s, b in test_out:
        rows.append(b["rows"])
        raw.append(_probs(fd.task, s, b["snap_mask"]).numpy())
        calp.append(_probs(fd.task, s, b["snap_mask"], cal.get("temperature", 1.0), cal.get("platt", (1.0, 0.0))).numpy())
    pred = _pred_frame(fd, np.concatenate(rows), np.concatenate(calp), np.concatenate(raw))
    info.update(cal)
    info["params"] = n_params(model)
    info["test_inference_seconds"] = infer_s
    info["test_snapshots"] = int(len(fd.snaps["test"][0]))
    return pred, info, model


def _pred_frame(fd: FoldData, rows, prob, prob_raw):
    f = fd.frame.iloc[rows]
    return pd.DataFrame({
        "Season": f["Season"].values, "Round": f["Round"].values, "LapNumber": f["LapNumber"].values,
        "DriverId": f["DriverId"].values, "race_id": f["race_id"].values, "snap_id": f["snap_id"].values,
        "Position": f["Position"].values, "RaceProgress": f["RaceProgress"].values,
        "phase": pd.cut(f["RaceProgress"], [-1, 1 / 3, 2 / 3, 10], labels=["early", "middle", "late"]).astype(str).values,
        "label": fd.label[rows], "prob": prob, "prob_uncalibrated": prob_raw,
    })  # fmt: skip


# ---------------------------------------------------------------- non-neural baselines


def lag_matrix(fd: FoldData, rows: np.ndarray, lags: int) -> np.ndarray:
    """Exact lag features: the window rows themselves (NaN when the lap does not exist)."""
    idx = fd.win_left[rows][:, -lags:]
    feat = np.vstack([fd.X, np.full((1, fd.X.shape[1]), np.nan, np.float32)])[np.where(idx < 0, len(fd.X), idx)]
    return feat.reshape(len(rows), -1)


def run_tree(name: str, fd: FoldData, cfg: dict, seed: int) -> tuple[pd.DataFrame, dict, object]:
    import lightgbm as lgb

    lags = 1 if name == "lgbm_current" else cfg.get("tree", {}).get("tree_lags", cfg.get("tree_lags", 5))

    def design(split):
        rows = np.concatenate([m[m >= 0] for m in [fd.snaps[split][1]]])
        Xm = lag_matrix(fd, rows, lags)
        if cfg.get("tree_ids", False):  # identity categoricals are off by default (production trees do not use them)
            Xm = np.concatenate([Xm, fd.cats[rows].astype(np.float32)], 1)
        return rows, Xm

    tr_rows, Xtr = design("train")
    va_rows, Xva = design("val")
    te_rows, Xte = design("test")
    cat_cols = list(range(Xtr.shape[1] - 3, Xtr.shape[1])) if cfg.get("tree_ids", False) else []
    params = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1,
                  n_jobs=cfg.get("threads", 4))  # fmt: skip
    params.update({k: v for k, v in cfg.get("tree", {}).items() if k != "tree_lags"})
    model = lgb.LGBMClassifier(**params)
    t0 = time.time()
    model.fit(Xtr, fd.label[tr_rows], eval_X=(Xva,), eval_y=(fd.label[va_rows],),
              categorical_feature=cat_cols or "auto", callbacks=[lgb.early_stopping(100, verbose=False)])  # fmt: skip
    if cfg.get("refit_full"):  # refit on all earlier races with the early-stopped number of trees
        full_rows, Xfull = design("full")
        refit = dict(params, n_estimators=max(int(model.best_iteration_ or 1), 1))
        model = lgb.LGBMClassifier(**refit)
        model.fit(Xfull, fd.label[full_rows], categorical_feature=cat_cols or "auto")
    train_s = time.time() - t0
    t1 = time.perf_counter()
    p = model.predict_proba(Xte)[:, 1]
    infer_s = time.perf_counter() - t1
    pred = _pred_frame(fd, te_rows, p, p)
    if fd.task == "won":  # normalise within snapshot (row-level classifier -> snapshot distribution)
        pred["prob"] = pred["prob"] / pred.groupby("snap_id")["prob"].transform("sum")
    return pred, {"train_seconds": train_s, "best_iteration": int(getattr(model, "best_iteration_", 0) or model.n_estimators),
                  "test_inference_seconds": infer_s, "params": int(model.booster_.num_trees())}, model  # fmt: skip


def run_leader(fd: FoldData) -> pd.DataFrame:
    rows = np.concatenate([m[m >= 0] for m in [fd.snaps["test"][1]]])
    k = 1 if fd.task == "won" else 3
    p = (fd.pos[rows] <= k).astype(float)
    return _pred_frame(fd, rows, p, p)
