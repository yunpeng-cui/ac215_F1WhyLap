"""Track B runner: (family, config, seed, fold, horizon) jobs -> results/<run_id>/.

  .venv\\Scripts\\python.exe run_dynamics.py --scheme dev2023 --grid dev --families lstm,gru,tft --seeds 17 --run-id B-dev2023
  .venv\\Scripts\\python.exe run_dynamics.py --scheme val2024 --grid common --horizons 1 --run-id B-val2024-h1
Re-running the same command skips finished jobs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

BASE = dict(hidden=64, dropout=0.1, layers=1, lr=1e-3, wd=1e-4, epochs=50, patience=7, batch_rows=512,
            lookback=10, max_minutes=30, threads=4)  # fmt: skip
CLASSICAL = ["arx", "lgbm", "kalman"]
NEURAL = ["lstm", "gru", "tft"]
EVENTS = ["ev_logistic", "ev_lgbm", "ev_lstm", "ev_gru"]
ALL = CLASSICAL + NEURAL + EVENTS


def grid(name, fam):
    if name.endswith("noids"):  # same grid with identity embeddings switched off (neural models only)
        base = name[: -len("noids")]
        if base == "selected":
            sel = json.loads((Path(__file__).parent / "configs" / "dynamics_selected_noids.json").read_text())
            key = fam.replace("ev_", "")
            return [dict(BASE, **{**sel[key], "use_ids": False}, cfg="selected_noids")] if key in sel else grid("selected", fam)
        return [dict(c, use_ids=False, cfg=c["cfg"] + "_noids") for c in grid(base, fam)]
    if fam == "lgbm" and name == "dev":  # 8 tree configs, chosen on dev2023 only
        opts = [dict(num_leaves=nl, min_child_samples=mc) for nl, mc in itertools.product([15, 31, 63], [50, 200])] + [
            dict(num_leaves=31, min_child_samples=100, learning_rate=0.02), dict(num_leaves=31, min_child_samples=100, tree_lags=6)]
        return [dict(BASE, tree=o, cfg="tree_" + "_".join(f"{k}{v}" for k, v in o.items())) for o in opts]
    if fam == "lgbm" and name == "selected":
        sel = json.loads((Path(__file__).parent / "configs" / "dynamics_selected.json").read_text())
        if "lgbm" in sel:
            return [dict(BASE, **sel["lgbm"], cfg="selected")]
    if name == "common" or fam in CLASSICAL or fam in ("ev_logistic", "ev_lgbm"):
        return [dict(BASE, cfg="common")]
    if name == "dev":  # 8 configs per recurrent/TFT family, chosen on dev2023 only
        opts = [dict(lookback=lb, hidden=h) for lb, h in itertools.product([5, 10], [32, 64])] + [
            dict(lookback=20, hidden=64), dict(lookback=10, hidden=64, layers=2),
            dict(lookback=10, hidden=64, dropout=0.2), dict(lookback=10, hidden=64, lr=3e-4)]
        return [dict(BASE, **o, cfg="_".join(f"{k}{v}" for k, v in o.items())) for o in opts]
    if name == "selected":
        sel = json.loads((Path(__file__).parent / "configs" / "dynamics_selected.json").read_text())
        return [dict(BASE, **sel[fam.replace("ev_", "")], cfg="selected")]
    raise ValueError(name)


_CACHE = {}


def _job(a):
    import numpy as np
    import pandas as pd
    import torch

    from wla import data as D
    from wla import dynamics as Y
    from wla import metrics as M

    out = Path(a["out"])
    tag = f"{a['family']}__{a['cfg']['cfg']}__s{a['seed']}__h{a['h']}__{a['fold']}"
    path = out / "predictions" / f"{tag}.parquet"
    if path.exists():
        return {"tag": tag, "skipped": True}
    if "frame" not in _CACHE:
        _CACHE["frame"] = D.load_dev()
    frame = _CACHE["frame"]
    fold = next(f for f in D.make_folds(frame, a["scheme"]) if f.name == a["fold"])
    key = (fold.name, a["cfg"]["lookback"], a["h"])
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE["frame"] = frame
        _CACHE[key] = Y.DynData(frame, fold, a["cfg"]["lookback"], a["h"])
    dd = _CACHE[key]
    fam, t0 = a["family"], time.time()
    try:
        model = None
        if fam.startswith("ev_"):
            res, info = Y.run_events(fam[3:], dd, a["cfg"], a["seed"])
            parts, metr = [], {}
            for ev, (rows, p) in res.items():
                y = dd.tg[ev].to_numpy()[rows]
                metr[ev] = M.event_metrics(y, p) if ev == "pit_entry" else M.multiclass_metrics(y, p)
                f = dd.frame.iloc[rows]
                df = pd.DataFrame({"Season": f["Season"].values, "Round": f["Round"].values, "DriverId": f["DriverId"].values,
                                   "LapNumber": f["LapNumber"].values, "race_id": f["race_id"].values, "event": ev, "y": y,
                                   "regime": dd.tg["regime"].values[rows]})  # fmt: skip
                if p.ndim == 1:
                    df["p"] = p
                else:
                    for k in range(p.shape[1]):
                        df[f"p{k}"] = p[:, k]
                parts.append(df)
            pred = pd.concat(parts, ignore_index=True)
        else:
            if fam == "arx":
                delta, info = Y.run_arx(dd, a["cfg"], a["seed"])
            elif fam == "lgbm":
                delta, info, _ = Y.run_lgbm(dd, a["cfg"], a["seed"])
            elif fam == "kalman":
                delta, info = Y.run_kalman(dd, a["cfg"], a["seed"])
            else:
                delta, info, model = Y.run_neural(fam, dd, a["cfg"], a["seed"])
            pred = dd.pred_frame(dd.rows["test"], delta, fam)
            metr = {}
            for t in Y.TARGETS:
                m = pred[f"y_{t}"].notna() & pred[f"now_{t}"].notna()
                metr[t] = M.regression_metrics(pred[m], f"y_{t}", f"pred_{t}", f"now_{t}", f"trend_{t}")
                metr[t]["coverage_of_target_rows"] = float(m.sum() / max(pred[f"y_{t}"].notna().sum(), 1))
    except Exception:  # noqa: BLE001
        (out / "failures").mkdir(parents=True, exist_ok=True)
        (out / "failures" / f"{tag}.txt").write_text(traceback.format_exc())
        return {"tag": tag, "error": True}
    pred = pred.assign(cfg=a["cfg"]["cfg"], seed=a["seed"], fold=fold.name, horizon=a["h"])
    for sub in ["predictions", "logs", "checkpoints"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    info = dict(info, wall_seconds=time.time() - t0, metrics=metr, config=a["cfg"], fold=fold.name, seed=a["seed"],
                family=fam, horizon=a["h"])  # fmt: skip
    (out / "logs" / f"{tag}.json").write_text(json.dumps(info, indent=1, default=str))
    try:
        from wla import tracking

        tracking.publish(out / "logs" / f"{tag}.json", out)
    except Exception as exc:  # noqa: BLE001
        print(f"wandb publish failed for {tag}: {exc}", flush=True)
    if model is not None:
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "preprocessor": dd.pre.to_dict(), "config": a["cfg"],
                    "d_mean": dd.d_mean.tolist(), "d_std": dd.d_std.tolist()}, out / "checkpoints" / f"{tag}.pt")  # fmt: skip
    pred.to_parquet(path, index=False)
    summary = {t: round(v.get("mae_skill_vs_persistence", np.nan), 4) for t, v in metr.items() if isinstance(v, dict) and "mae" in v}
    return {"tag": tag, "seconds": round(time.time() - t0), "mae_skill": summary}


def job(a):
    """Run one job and always release cached GPU memory (many workers share one GPU)."""
    try:
        return _job(a)
    finally:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="val2024")
    ap.add_argument("--grid", default="common")
    ap.add_argument("--families", default=",".join(ALL))
    ap.add_argument("--seeds", default="17,42,2026")
    ap.add_argument("--horizons", default="1")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    from wla import config as C
    from wla import data as D
    from wla import runlog

    frame = D.load_dev()
    folds = D.make_folds(frame, a.scheme)
    out = C.RESULTS / a.run_id
    fams, seeds, hs = a.families.split(","), [int(s) for s in a.seeds.split(",")], [int(h) for h in a.horizons.split(",")]
    jobs = []
    for fam in fams:
        for cfg in grid(a.grid, fam):
            for h in hs:
                if fam.startswith("ev_") and h != 1:
                    continue
                for s in (seeds if fam in NEURAL + ["ev_lstm", "ev_gru"] else seeds[:1]):
                    for f in folds:
                        jobs.append(dict(family=fam, cfg=cfg, seed=s, h=h, fold=f.name, scheme=a.scheme, out=str(out)))
    runlog.manifest(out, {"track": "B", "scheme": a.scheme, "grid": a.grid, "families": fams, "seeds": seeds,
                          "horizons": hs, "folds": [f.as_dict() for f in folds], "n_jobs": len(jobs), "base_config": BASE,
                          "targets": __import__("wla.config", fromlist=["x"]).DYN_TARGETS})  # fmt: skip
    print(f"{len(jobs)} jobs -> {out}", flush=True)
    jobs.sort(key=lambda j: (j["fold"], j["h"], j["cfg"]["lookback"], j["family"]))
    import multiprocessing

    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(jobs)}] {json.dumps(fu.result())}", flush=True)


if __name__ == "__main__":
    main()
