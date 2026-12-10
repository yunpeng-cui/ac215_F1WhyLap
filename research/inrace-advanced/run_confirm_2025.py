"""Track B confirmatory test on the 2025 season, exactly as frozen in configs/trackB_2025_freeze.json.

One fit on 2018-2024 (early stopping on the last 8 races of 2024), evaluated on every 2025 race in
processed v0.4. No tuning or changes after the data are read. 2026 stays sealed.

  .venv\\Scripts\\python.exe run_confirm_2025.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from wla import config as C
from wla import data as D
from wla import dynamics as Y
from wla import metrics as M
from wla import runlog
from wla.inference import DynamicsForecaster

HERE = Path(__file__).parent
FREEZE = HERE / "configs" / "trackB_2025_freeze.json"
RUN = C.RESULTS / "B-test2025-frozen"
SEASON = 2025


def main():
    freeze = json.loads(FREEZE.read_text())
    test_manifest = D.build_test_snapshot(SEASON, FREEZE)
    frame = D.load_dev_and_test(SEASON, FREEZE)
    races = D.race_list(frame)
    train = [r for r in races if r < SEASON * 100]
    test = [r for r in races if r // 100 == SEASON]
    fold = D.Fold(f"test{SEASON}", test, train, train[:-8], train[-8:])
    tree = freeze["primary_model"]["selected_cfg"]["tree"]
    cfg = {"tree": dict(tree), "threads": 8}
    runlog.manifest(RUN, {
        "track": "B", "scheme": f"test{SEASON}-frozen", "test_seasons_opened": [SEASON], "still_sealed": [2026],
        "freeze_record": str(FREEZE.relative_to(HERE)), "freeze_sha256": D.sha256(FREEZE),
        "code_note": "code hash differs from the freeze hash only by the freeze-gated test loader in wla/data.py and this script",
        "test_snapshot": test_manifest | {"raw_files": len(test_manifest["raw_files"])},
        "folds": [fold.as_dict()], "families": ["persistence", "trend", "arx", "lgbm"], "horizons": [1, 3, 5],
    })  # fmt: skip
    (RUN / "predictions").mkdir(parents=True, exist_ok=True)
    (RUN / "logs").mkdir(parents=True, exist_ok=True)
    for h in (1, 3, 5):
        dd = Y.DynData(frame, fold, 10, h)
        for fam, fn in (("lgbm", lambda: Y.run_lgbm(dd, cfg, 17)[:2]), ("arx", lambda: Y.run_arx(dd, cfg, 17))):
            t0 = time.time()
            delta, info = fn()
            pred = dd.pred_frame(dd.rows["test"], delta, fam).assign(cfg="frozen" if fam == "lgbm" else "common", seed=17, fold=fold.name)
            pred.to_parquet(RUN / "predictions" / f"{fam}__h{h}.parquet", index=False)
            info = {"family": fam, "horizon": h, "seconds": time.time() - t0, "fit": info, "config": cfg, "fold": fold.name, "seed": 17}
            (RUN / "logs" / f"{fam}__h{h}.json").write_text(json.dumps(info, indent=1, default=str))
            print(f"h{h} {fam} done in {info['seconds']:.0f}s", flush=True)
        if h == 1:
            res, _ = Y.run_events("lgbm", dd, cfg, 17)
            ev = {}
            for e, (rows, p) in res.items():
                y = dd.tg[e].to_numpy()[rows]
                ev[e] = M.event_metrics(y, p) if e == "pit_entry" else M.multiclass_metrics(y, p)
            (RUN / "events_h1.json").write_text(json.dumps(ev, indent=1))
    primary_analysis()
    intervals(frame, train)


def primary_analysis():
    """Pre-registered test: per primary target at H=1, LightGBM vs persistence, 99% race-bootstrap CI below 0."""
    freeze = json.loads(FREEZE.read_text())
    pr = pd.read_parquet(RUN / "predictions" / "lgbm__h1.parquet")
    rng = np.random.default_rng(0)
    out = {}
    for t in freeze["targets"]["primary_h1"] + freeze["targets"]["diagnostic_h1"]:
        m = pr[f"y_{t}"].notna() & pr[f"now_{t}"].notna()
        g = pr[m]
        model = (g[f"pred_{t}"] - g[f"y_{t}"]).abs().groupby(g["race_id"]).mean()
        base = (g[f"now_{t}"] - g[f"y_{t}"]).abs().groupby(g["race_id"]).mean()
        diff = (model - base).to_numpy()
        boots = diff[rng.integers(0, len(diff), size=(5000, len(diff)))].mean(1)
        ci99 = [float(np.quantile(boots, 0.005)), float(np.quantile(boots, 0.995))]
        out[t] = {"races": int(len(diff)), "rows": int(m.sum()), "mean_diff": float(diff.mean()), "ci99": ci99,
                  "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                  "races_better": int((diff < 0).sum()), "pooled_skill": float(1 - (g[f"pred_{t}"] - g[f"y_{t}"]).abs().mean()
                                                                                / (g[f"now_{t}"] - g[f"y_{t}"]).abs().mean()),
                  "validation_2024_skill": freeze["validation_expectation_2024"][t],
                  "primary": t in freeze["targets"]["primary_h1"], "meets_hypothesis": bool(ci99[1] < 0)}  # fmt: skip
    prim = [v for v in out.values() if v["primary"]]
    verdict = "confirmed" if all(v["meets_hypothesis"] for v in prim) else "partially confirmed"
    (RUN / "primary_test.json").write_text(json.dumps({"verdict": verdict, "targets": out}, indent=1))
    print(json.dumps({"verdict": verdict, **{k: (round(v["pooled_skill"], 3), v["meets_hypothesis"]) for k, v in out.items()}}))


def intervals(frame, train):
    """q0.1/q0.9 artifact trained on the same races; coverage on 2025 (secondary). Saved for the website."""
    dev = frame[frame["race_id"].isin(train)].reset_index(drop=True)
    art = HERE / "artifacts" / "dyn-lgbm-h1-le2024"
    if (art / "meta.json").exists():
        fc = DynamicsForecaster.load(art)
    else:
        fc = DynamicsForecaster(horizon=1).fit(dev, threads=8)
        fc.save(art)
    test = frame[frame["Season"] == SEASON].reset_index(drop=True)
    feats, now = fc._features(test)
    tg = D.dynamics_targets(test, 1)
    cov = {}
    for j, t in enumerate(Y.TARGETS):
        d = tg[f"d_{t}"].to_numpy()
        m = ~np.isnan(d) & ~np.isnan(now[:, j])
        lo = fc.qmodels[t][min(fc.quantiles)].predict(feats[t][m])
        hi = fc.qmodels[t][max(fc.quantiles)].predict(feats[t][m])
        point = fc.models[t].predict(feats[t][m])
        cov[t] = {"rows": int(m.sum()), "coverage_80": float(((d[m] >= lo) & (d[m] <= hi)).mean()),
                  "mean_width": float((hi - lo).mean()),
                  "artifact_point_skill": float(1 - np.abs(point - d[m]).mean() / np.abs(d[m]).mean()),
                  "within_5pp": bool(abs(((d[m] >= lo) & (d[m] <= hi)).mean() - 0.8) <= 0.05)}  # fmt: skip
    (RUN / "intervals_2025.json").write_text(json.dumps(cov, indent=1))
    meta = json.loads((art / "meta.json").read_text())
    meta["interval_validated"] = {t: v["within_5pp"] for t, v in cov.items()}
    meta["interval_validation"] = {"season": SEASON, "rule": "|coverage - 0.8| <= 0.05 on the confirmatory 2025 season",
                                   "coverage": {t: v["coverage_80"] for t, v in cov.items()}}  # fmt: skip
    (art / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({t: round(v["coverage_80"], 3) for t, v in cov.items()}))


if __name__ == "__main__":
    main()
