"""Track A runner: every (model, config, seed, fold) job, saved to results/<run_id>/.

Examples (Windows, from research/inrace-advanced):
  .venv\\Scripts\\python.exe run_outcome.py --scheme dev2023 --task won --grid dev --run-id A-dev2023-won
  .venv\\Scripts\\python.exe run_outcome.py --scheme val2024 --task won --grid common --run-id A-val2024-won
Existing job outputs are skipped, so a stopped run can be resumed with the same command.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

BASE = dict(hidden=64, dropout=0.1, layers=1, lr=1e-3, wd=1e-4, epochs=50, patience=7, batch_snapshots=64,
            lookback=10, max_minutes=25, threads=4)  # fmt: skip
ALL = ["leader", "condlogit", "lgbm_current", "lgbm_lag", "mlp_current", "mlp_flat", "lstm", "gru", "transformer", "gnn"]
HISTORY = {"mlp_flat", "lstm", "gru", "transformer", "lgbm_lag"}


def grid(name: str, model: str) -> list[dict]:
    if name.endswith("refit"):  # early-stop on inner val, then refit on all earlier races
        return [dict(c, refit_full=True, cfg=c["cfg"] + "_refit") for c in grid(name[: -len("refit")], model)]
    if name.endswith("noids"):  # same grid with identity embeddings switched off (neural models only)
        base = name[: -len("noids")]
        if base == "selected":
            sel = json.loads((Path(__file__).parent / "configs" / "outcome_selected_noids.json").read_text())
            key = model.replace("ev_", "")
            return [dict(BASE, **{**sel[key], "use_ids": False}, cfg="selected_noids")] if key in sel else grid("selected", model)
        return [dict(c, use_ids=False, cfg=c["cfg"] + "_noids") for c in grid(base, model)]
    if model == "leader":
        return [dict(BASE, cfg="common")]
    if model in {"lgbm_current", "lgbm_lag"}:
        if name == "dev":  # 8 tree configs, chosen on dev2023 only
            opts = [dict(num_leaves=nl, min_child_samples=mc, learning_rate=lr)
                    for nl, mc, lr in itertools.product([15, 31, 63], [50, 200], [0.03])][:6] + [
                dict(num_leaves=31, min_child_samples=100, learning_rate=0.01),
                dict(num_leaves=31, min_child_samples=100, learning_rate=0.03, tree_lags=10)]
            return [dict(BASE, tree=o, cfg="tree_" + "_".join(f"{k}{v}" for k, v in o.items())) for o in opts]
        if name == "selected":
            sel = json.loads((Path(__file__).parent / "configs" / "outcome_selected.json").read_text())
            return [dict(BASE, **sel[model], cfg="selected")]
        return [dict(BASE, cfg="common")]
    if name == "common":
        return [dict(BASE, cfg="common")]
    if name == "dev":  # 8 configs per neural family (handoff cap); the first 4 are the original screen
        if model == "condlogit":
            opts = [dict(lr=1e-3), dict(lr=3e-3), dict(lr=3e-4), dict(lr=1e-3, wd=1e-2)]
        elif model in HISTORY:
            opts = [dict(lookback=lb, hidden=h) for lb, h in itertools.product([5, 10], [32, 64])] + [
                dict(lookback=20, hidden=64), dict(lookback=10, hidden=64, layers=2),
                dict(lookback=10, hidden=64, dropout=0.2), dict(lookback=10, hidden=64, lr=3e-4)]
        else:
            opts = [dict(hidden=h, dropout=d) for h, d in itertools.product([32, 64], [0.1, 0.2])] + [
                dict(hidden=128, dropout=0.2), dict(hidden=64, dropout=0.1, layers=2),
                dict(hidden=64, dropout=0.1, lr=3e-4), dict(hidden=64, dropout=0.2, wd=1e-3)]
        return [dict(BASE, **o, cfg="_".join(f"{k}{v}" for k, v in o.items())) for o in opts]
    if name == "selected":
        sel = json.loads((Path(__file__).parent / "configs" / "outcome_selected.json").read_text())
        return [dict(BASE, **sel[model], cfg="selected")]
    raise ValueError(name)


_CACHE = {}


def _job(args: dict) -> dict:
    import numpy as np  # noqa: F401
    import torch

    from wla import data as D
    from wla import metrics as M
    from wla import outcome as O

    out_dir = Path(args["out"])
    tag = f"{args['model']}__{args['cfg']['cfg']}__s{args['seed']}__{args['fold']}"
    pred_path = out_dir / "predictions" / f"{tag}.parquet"
    if pred_path.exists():
        return {"tag": tag, "skipped": True}
    key = ("frame",)
    if key not in _CACHE:
        _CACHE[key] = D.load_dev()
    frame = _CACHE[key]
    fold = next(f for f in D.make_folds(frame, args["scheme"]) if f.name == args["fold"])
    fkey = (fold.name, args["cfg"]["lookback"], args["task"])
    if fkey not in _CACHE:
        _CACHE[fkey] = O.FoldData(frame, fold, args["cfg"]["lookback"], args["task"])
    fd = _CACHE[fkey]
    t0 = time.time()
    try:
        m = args["model"]
        if m == "leader":
            pred, info, model = O.run_leader(fd), {}, None
        elif m in O.TREES:
            pred, info, model = O.run_tree(m, fd, args["cfg"], args["seed"])
        else:
            pred, info, model = O.run_neural(m, fd, args["cfg"], args["seed"])
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
        (out_dir / "failures").mkdir(parents=True, exist_ok=True)
        (out_dir / "failures" / f"{tag}.txt").write_text(err)
        return {"tag": tag, "error": err}
    pred = pred.assign(model=m, cfg=args["cfg"]["cfg"], seed=args["seed"], fold=fold.name)
    label = args["task"]
    metr = M.outcome_metrics(pred.rename(columns={"label": label, "prob": "p"}), "p", label)
    info.update({"wall_seconds": time.time() - t0, "metrics": metr, "config": args["cfg"], "fold": fold.name,
                 "seed": args["seed"], "model": m, "excluded_snapshots": fd.excluded})  # fmt: skip
    for sub in ["predictions", "logs", "checkpoints"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    (out_dir / "logs" / f"{tag}.json").write_text(json.dumps(info, indent=1, default=str))
    try:
        from wla import tracking

        tracking.publish(out_dir / "logs" / f"{tag}.json", out_dir)
    except Exception as exc:  # noqa: BLE001 - tracking must never lose a finished job
        print(f"wandb publish failed for {tag}: {exc}", flush=True)
    if model is not None and hasattr(model, "state_dict"):
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "preprocessor": fd.pre.to_dict(), "config": args["cfg"]},
                   out_dir / "checkpoints" / f"{tag}.pt")  # fmt: skip
    pred.to_parquet(pred_path, index=False)  # written last = job complete
    return {"tag": tag, "brier_rw": metr["brier_race_weighted"], "seconds": info["wall_seconds"]}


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
    ap.add_argument("--task", default="won", choices=["won", "podium", "top10"])
    ap.add_argument("--grid", default="common")
    ap.add_argument("--models", default=",".join(ALL))
    ap.add_argument("--seeds", default="17,42,2026")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()

    from wla import config as C
    from wla import data as D
    from wla import runlog

    frame = D.load_dev()
    folds = D.make_folds(frame, a.scheme)
    out = C.RESULTS / a.run_id
    models = a.models.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    jobs = []
    for m in models:
        for cfg in grid(a.grid, m):
            if a.epochs:
                cfg = dict(cfg, epochs=a.epochs)
            for s in (seeds if m not in {"leader"} else seeds[:1]):
                for f in folds:
                    jobs.append(dict(model=m, cfg=cfg, seed=s, fold=f.name, scheme=a.scheme, task=a.task, out=str(out)))
    runlog.manifest(out, {"track": "A", "task": a.task, "scheme": a.scheme, "grid": a.grid, "models": models,
                          "seeds": seeds, "folds": [f.as_dict() for f in folds], "n_jobs": len(jobs),
                          "base_config": BASE})  # fmt: skip
    print(f"{len(jobs)} jobs -> {out}", flush=True)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    # group jobs by fold/lookback so each worker reuses its cached FoldData
    jobs.sort(key=lambda j: (j["fold"], j["cfg"]["lookback"], j["model"]))
    import multiprocessing

    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            print(f"[{i}/{len(jobs)}] {json.dumps({k: v for k, v in r.items() if k != 'error'})}"
                  + (" ERROR" if "error" in r else ""), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
