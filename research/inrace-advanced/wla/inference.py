"""Track B inference contract: fit / predict / save / load with an explicit persistence fallback.

The forecaster consumes processed-schema lap rows of ONE race up to an as-of lap (no labels, no
future rows) and emits one record per (driver, target, horizon):

  race_id, season, round, driver_id, source_lap, as_of_lap, horizon, target, point_forecast,
  current_value, quantiles (only when validated), units, model, model_version, data_version,
  generated_at, data_age_laps, quality_flags[], fallback, status

`status` is always "retrospective-lap-aligned" in this prototype: the input rows are lap-aligned
snapshots, not wall-clock as-of data. A live mode needs an event-time builder (see README).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import data as D

TARGETS = list(C.DYN_TARGETS)
VERSION = "dyn-lgbm-0.1"
REQUIRED = ["Season", "Round", "DriverId", "LapNumber", "Position", "GapToLeader", "RaceProgress", "LapsRemaining"]


class DynamicsForecaster:
    # tuned on dev2023 (configs/dynamics_selected_lgbm_screen.json): leaves 63, min child 50
    TREE = {"num_leaves": 63, "min_child_samples": 50}

    def __init__(self, horizon: int = 1, lags: int = 3, quantiles=(0.1, 0.9), max_age_laps: int = 0, seed: int = 17):
        self.horizon, self.lags, self.quantiles, self.max_age, self.seed = horizon, lags, tuple(quantiles), max_age_laps, seed
        self.pre: D.Preprocessor | None = None
        self.models: dict = {}
        self.qmodels: dict = {}
        self.meta: dict = {}

    # ------------------------------------------------------------ features (identical for fit and predict)

    def _features(self, frame: pd.DataFrame):
        X, _ = self.pre.transform(frame)
        now = D.now_matrix(frame)
        own = D.own_lag_deltas(frame, now)
        idx = D.window_index(frame, self.lags)
        Xl = np.vstack([X, np.full((1, X.shape[1]), np.nan, np.float32)])[np.where(idx < 0, len(X), idx)]
        Xl = Xl.reshape(len(frame), -1)
        return {t: np.concatenate([Xl, own[:, j]], 1) for j, t in enumerate(TARGETS)}, now

    # ------------------------------------------------------------ fit

    def fit(self, frame: pd.DataFrame, inner_val_races: int = 8, threads: int = 4, train_through: int | None = None) -> "DynamicsForecaster":
        """train_through: last season allowed in the training frame. Default = last dev season (2024);
        2025 may be passed only after it was opened (configs/trackB_2025_freeze.json). 2026 never trains."""
        import lightgbm as lgb

        limit = C.MAX_DEV_SEASON if train_through is None else int(train_through)
        if limit >= 2026 or int(frame["Season"].max()) > limit:
            raise D.SealedSeasonError(f"training frame reaches season {int(frame['Season'].max())} (allowed <= {limit})")
        races = D.race_list(frame)
        inner_train, inner_val = races[:-inner_val_races], races[-inner_val_races:]
        rid = frame["race_id"].to_numpy()
        self.pre = D.Preprocessor().fit(frame[np.isin(rid, inner_train)])
        feats, now = self._features(frame)
        tg = D.dynamics_targets(frame, self.horizon)
        tr, va = np.isin(rid, inner_train), np.isin(rid, inner_val)
        params = dict(n_estimators=1500, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.7,
                      subsample_freq=1, colsample_bytree=0.5, max_bin=63, random_state=self.seed, verbose=-1, n_jobs=threads)  # fmt: skip
        params.update(self.TREE)
        val_report = {}
        for t in TARGETS:
            d = tg[f"d_{t}"].to_numpy()
            mtr, mva = tr & ~np.isnan(d), va & ~np.isnan(d)
            cb = [lgb.early_stopping(50, verbose=False)]
            m = lgb.LGBMRegressor(objective="l1", **params).fit(feats[t][mtr], d[mtr], eval_X=(feats[t][mva],), eval_y=(d[mva],), callbacks=cb)
            self.models[t] = m.booster_
            qs = {}
            for q in self.quantiles:
                mq = lgb.LGBMRegressor(objective="quantile", alpha=q, **params).fit(
                    feats[t][mtr], d[mtr], eval_X=(feats[t][mva],), eval_y=(d[mva],), callbacks=cb)
                qs[q] = mq.booster_
            self.qmodels[t] = qs
            lo, hi = (qs[q].predict(feats[t][mva]) for q in (min(self.quantiles), max(self.quantiles)))
            val_report[t] = {"inner_val_rows": int(mva.sum()), "inner_val_interval_coverage": float(((d[mva] >= lo) & (d[mva] <= hi)).mean()),
                             "inner_val_interval_width": float((hi - lo).mean())}  # fmt: skip
        self.meta = {
            "model": "lightgbm-l1-per-target", "model_version": VERSION, "tree_params": params, "horizon": self.horizon, "lags": self.lags,
            "quantiles": list(self.quantiles), "trained_races": races, "inner_val_races": inner_val,
            "data_version": "processed v0.4 (dev copy <= 2024)", "fitted_at": datetime.now(timezone.utc).isoformat(),
            "units": {t: v["units"] for t, v in C.DYN_TARGETS.items()}, "inner_val": val_report,
            # an interval is shown only if its held-out coverage was validated (set by replay/validation)
            "interval_validated": {t: False for t in TARGETS},
        }  # fmt: skip
        return self

    # ------------------------------------------------------------ predict

    def predict(self, laps: pd.DataFrame, as_of_lap: int | None = None, status: str = "retrospective-lap-aligned") -> pd.DataFrame:
        """laps: processed-schema rows of one race with LapNumber <= as_of_lap. Labels are ignored."""
        generated = datetime.now(timezone.utc).isoformat()
        flags_global = []
        missing = [c for c in REQUIRED if c not in laps]
        if missing:
            raise ValueError(f"missing required columns {missing}")
        laps = laps.drop(columns=[c for c in C.FORBIDDEN if c in laps])  # labels are never needed
        if laps[["Season", "Round"]].drop_duplicates().shape[0] != 1:
            raise ValueError("predict() takes one race")
        as_of = int(laps["LapNumber"].max()) if as_of_lap is None else int(as_of_lap)
        if (laps["LapNumber"] > as_of).any():
            raise ValueError("rows after the as-of lap were supplied")
        for col in set(C.NUMERIC) - {"CleanNow", "LapTimeRel_ff", "LapTimeSec_ff", "FieldSize"} - set(laps):
            laps[col] = np.nan
            flags_global.append(f"missing_column:{col}")
        for col in ["TeamId", "EventName", "Compound", "LapTimeRel", "LapTimeSec"]:
            if col not in laps:
                laps[col] = np.nan if col.startswith("Lap") else "UNKNOWN"
        f = D.prepare(laps)
        latest = f.loc[f.groupby("DriverId")["LapNumber"].idxmax()]
        try:
            feats, now = self._features(f)
            model_ok = True
        except Exception as exc:  # noqa: BLE001
            now = D.now_matrix(f)
            model_ok, flags_global = False, flags_global + [f"model_error:{type(exc).__name__}"]
        li = latest.index.to_numpy()
        batch_pt, batch_q = {}, {}
        if model_ok:
            for t in TARGETS:
                batch_pt[t] = self.models[t].predict(feats[t][li])
                batch_q[t] = {str(k): m.predict(feats[t][li]) for k, m in self.qmodels[t].items()}
        recs = []
        for n, i in enumerate(li):
            r = f.loc[i]
            age = as_of - int(r["LapNumber"])
            for j, t in enumerate(TARGETS):
                flags = list(flags_global)
                cur = now[i, j]
                point, q, fallback = None, None, False
                if age > self.max_age:
                    flags.append("stale_driver_state")  # no forecast from an old state
                elif np.isnan(cur):
                    flags.append("no_current_value")
                elif not model_ok:
                    point, fallback = float(cur), True
                else:
                    point = float(cur + batch_pt[t][n])
                    if self.meta["interval_validated"].get(t):
                        q = {k: float(cur + v[n]) for k, v in batch_q[t].items()}
                    if not np.isfinite(point):
                        point, fallback = float(cur), True
                        flags.append("non_finite_model_output")
                if fallback:
                    flags.append("persistence_fallback")
                if t == "GapToAhead":
                    flags.append("car_ahead_may_change")
                if t == "LapTimeRel":
                    flags.append("conditional_on_clean_target_lap")
                recs.append({
                    "race_id": int(r["race_id"]), "season": int(r["Season"]), "round": int(r["Round"]),
                    "driver_id": r["DriverId"], "source_lap": int(r["LapNumber"]), "as_of_lap": as_of,
                    "horizon": self.horizon, "target": t, "point_forecast": point,
                    "current_value": None if np.isnan(cur) else float(cur), "quantiles": q,
                    "units": C.DYN_TARGETS[t]["units"], "model": self.meta["model"],
                    "model_version": self.meta["model_version"], "data_version": self.meta["data_version"],
                    "generated_at": generated, "data_age_laps": age, "quality_flags": flags, "fallback": fallback,
                    "status": status,
                })  # fmt: skip
        return pd.DataFrame(recs)

    # ------------------------------------------------------------ persistence

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for t in TARGETS:
            self.models[t].save_model(str(path / f"{t}__point.txt"))
            for q, m in self.qmodels[t].items():
                m.save_model(str(path / f"{t}__q{q}.txt"))
        (path / "preprocessor.json").write_text(json.dumps(self.pre.to_dict()))
        meta = dict(self.meta, horizon=self.horizon, lags=self.lags, max_age_laps=self.max_age)
        files = sorted(p for p in path.glob("*.txt")) + [path / "preprocessor.json"]
        meta["file_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        (path / "meta.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, path: Path) -> "DynamicsForecaster":
        import lightgbm as lgb

        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        for name, h in meta["file_sha256"].items():
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != h:
                raise ValueError(f"artifact file changed: {name}")
        self = cls(horizon=meta["horizon"], lags=meta["lags"], quantiles=meta["quantiles"], max_age_laps=meta["max_age_laps"])
        self.meta = meta
        self.pre = D.Preprocessor.from_dict(json.loads((path / "preprocessor.json").read_text()))
        for t in TARGETS:
            self.models[t] = lgb.Booster(model_file=str(path / f"{t}__point.txt"))
            self.qmodels[t] = {q: lgb.Booster(model_file=str(path / f"{t}__q{q}.txt")) for q in meta["quantiles"]}
        return self
