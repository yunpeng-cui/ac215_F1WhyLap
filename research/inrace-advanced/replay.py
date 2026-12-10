"""Fit a Track B artifact on races before a cutoff, then replay later races lap by lap.

At every as-of lap only rows with LapNumber <= as-of are passed to predict(); the realised values are
joined afterwards for scoring. Writes artifacts/<name>/ and results/<replay_id>/ (JSONL + metrics).

  .venv\\Scripts\\python.exe replay.py --cutoff 202419 --races 202419,202420,202421,202422,202423,202424
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from wla import config as C
from wla import data as D
from wla.inference import TARGETS, DynamicsForecaster

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", type=int, default=202419, help="train on races with race_id < cutoff")
    ap.add_argument("--races", default="202419,202420,202421,202422,202423,202424")
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--name", default=None)
    ap.add_argument("--refit", action="store_true")
    a = ap.parse_args()
    name = a.name or f"dyn-lgbm-h{a.horizon}-lt{a.cutoff}"
    art = HERE / "artifacts" / name
    frame = D.load_dev()
    if a.refit or not (art / "meta.json").exists():
        t0 = time.time()
        fc = DynamicsForecaster(horizon=a.horizon).fit(frame[frame.race_id < a.cutoff].reset_index(drop=True))
        fc.save(art)
        print(f"fitted in {time.time() - t0:.0f}s -> {art}")
    fc = DynamicsForecaster.load(art)
    races = [int(r) for r in a.races.split(",")]
    assert all(r >= a.cutoff for r in races), "replay races must be after the training cutoff"
    out = C.RESULTS / f"replay-{name}"
    out.mkdir(parents=True, exist_ok=True)
    recs, lat = [], []
    raw_cols = [c for c in frame.columns if c not in {"race_id", "snap_id", "group_id", "CleanNow", "LapTimeRel_ff", "LapTimeSec_ff", "FieldSize"}]
    for rid in races:
        race = frame[frame.race_id == rid][raw_cols]
        for lap in range(1, int(race.LapNumber.max()) + 1):
            seen = race[race.LapNumber <= lap]  # nothing after the as-of lap is visible
            t0 = time.perf_counter()
            p = fc.predict(seen, as_of_lap=lap)
            lat.append(time.perf_counter() - t0)
            recs.append(p)
    pred = pd.concat(recs, ignore_index=True)
    def clean(v):
        return None if isinstance(v, float) and not np.isfinite(v) else v

    with open(out / "forecasts.jsonl", "w") as fh:
        for r in pred.to_dict("records"):
            fh.write(json.dumps({k: clean(v) for k, v in r.items()}, default=str, allow_nan=False) + "\n")
    # score against realised values (joined only now)
    tg = D.dynamics_targets(frame, a.horizon)
    real = frame[["race_id", "DriverId", "LapNumber"]].join(tg[[f"y_{t}" for t in TARGETS]])
    metrics = {"races": races, "forecast_records": int(len(pred)), "latency_ms_p50": float(np.median(lat) * 1e3),
               "latency_ms_p95": float(np.quantile(lat, 0.95) * 1e3), "targets": {}}  # fmt: skip
    for t in TARGETS:
        s = pred[pred.target == t].merge(real.rename(columns={"DriverId": "driver_id", "LapNumber": "source_lap"}),
                                         on=["race_id", "driver_id", "source_lap"], how="left")  # fmt: skip
        ok = s.point_forecast.notna() & s[f"y_{t}"].notna()
        e = (s.point_forecast - s[f"y_{t}"])[ok]
        ep = (s.current_value - s[f"y_{t}"])[ok]
        metrics["targets"][t] = {
            "records": int((pred.target == t).sum()), "scored": int(ok.sum()),
            "fallback_records": int(s.fallback.sum()), "no_forecast_records": int(s.point_forecast.isna().sum()),
            "mae": float(e.abs().mean()), "persistence_mae": float(ep.abs().mean()),
            "mae_skill_vs_persistence": float(1 - e.abs().mean() / ep.abs().mean()),
        }  # fmt: skip
    # interval coverage on the replay races (computed from the saved quantile models, not shown to users unless validated)
    feats_frame = frame[frame.race_id.isin(races)]
    full = D.prepare(feats_frame[raw_cols])
    feats, now = fc._features(full)
    tg2 = D.dynamics_targets(full, a.horizon)
    for j, t in enumerate(TARGETS):
        d = tg2[f"d_{t}"].to_numpy()
        m = ~np.isnan(d) & ~np.isnan(now[:, j])
        lo = fc.qmodels[t][min(fc.quantiles)].predict(feats[t][m])
        hi = fc.qmodels[t][max(fc.quantiles)].predict(feats[t][m])
        cov = float(((d[m] >= lo) & (d[m] <= hi)).mean())
        nominal = max(fc.quantiles) - min(fc.quantiles)
        metrics["targets"][t].update({"interval_nominal": nominal, "interval_coverage": cov,
                                      "interval_mean_width": float((hi - lo).mean()),
                                      "pinball_lo": float(np.mean(np.maximum(min(fc.quantiles) * (d[m] - lo), (min(fc.quantiles) - 1) * (d[m] - lo)))),
                                      "pinball_hi": float(np.mean(np.maximum(max(fc.quantiles) * (d[m] - hi), (max(fc.quantiles) - 1) * (d[m] - hi))))})  # fmt: skip
        # consistency: lap-by-lap replay point forecast == batch forecast on the full race frame
        batch = now[:, j] + fc.models[t].predict(feats[t])
        s = pred[(pred.target == t) & pred.point_forecast.notna() & ~pred.fallback]
        key = full[["race_id", "DriverId", "LapNumber"]].assign(batch=batch).rename(columns={"DriverId": "driver_id", "LapNumber": "source_lap"})
        jj = s.merge(key, on=["race_id", "driver_id", "source_lap"])
        metrics["targets"][t]["replay_vs_batch_max_abs_diff"] = float((jj.point_forecast - jj.batch).abs().max())
    # an interval is shown to users only if its held-out coverage is within 5 points of nominal
    meta_path = art / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["interval_validated"] = {t: abs(v["interval_coverage"] - v["interval_nominal"]) <= 0.05 for t, v in metrics["targets"].items()}
    meta["interval_validation"] = {"races": races, "rule": "|coverage - nominal| <= 0.05 on replay races after the training cutoff",
                                   "coverage": {t: v["interval_coverage"] for t, v in metrics["targets"].items()},
                                   "note": "replay races are 2024 validation races, not an untouched test"}  # fmt: skip
    meta_path.write_text(json.dumps(meta, indent=1))
    metrics["interval_validated"] = meta["interval_validated"]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
