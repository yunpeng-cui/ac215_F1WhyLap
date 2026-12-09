"""Does a neural conditional logit beat the served pre-race models? An experiment, not a release.

The candidate is `NNLogit` in train_prerace_expanding.py: the conditional logit's linear utility plus
a one-hidden-layer MLP, fitted with the same Plackett-Luce top-three likelihood, refitted before every
race on every earlier race and calibrated on its own earlier forecasts, exactly like the served
models. Each configuration is one expanding-window pass over 2018-2026 (configurations run in
parallel); only 2018-2024 rows are used to choose, and 2025-2026 is reported for the chosen one.

Three ways the network could earn a place, each compared with the served v0.5 ensemble:
  nnlogit                       the network on its own
  ensemble + nnlogit            mean of conditional logit, LightGBM and the network
  lightgbm + nnlogit            the network in place of the conditional logit

    python run_prerace_nn_experiment.py --data <prerace.parquet> --served <artifacts/prerace-v0.5> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CONFIGS = [
    {"hidden": 8, "l2": 0.3},
    {"hidden": 8, "l2": 0.03},
    {"hidden": 8, "l2": 0.003},
    {"hidden": 16, "l2": 0.03},
    {"hidden": 16, "l2": 0.003},
]


def one_config(args: tuple[str, dict]) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """One expanding-window pass of the calibrated network over every race (worker process)."""
    import train_prerace_expanding as t

    data, config = args
    df = t.build_features(pd.read_parquet(data))
    started = time.perf_counter()
    predictions, scored, _ = t.run(df, {"calibrate": True, "nnlogit": config}, models=("nnlogit",), shap=False,
                                   log=lambda *_: None)  # fmt: skip
    scored["seconds"] = time.perf_counter() - started
    keep = t.KEY + ["Split", "FinishPosition"] + [c for c in predictions if c.startswith("nnlogit_")]
    return config, predictions[keep].assign(**{"config": json.dumps(config)}), scored


def scores(frame: pd.DataFrame, names: tuple[str, ...], split: str) -> pd.DataFrame:
    """Per-race scores of one model or of the mean of several, for one period."""
    import train_prerace_expanding as t

    rows = []
    for (season, rnd), race in frame[frame["Split"] == split].groupby(t.RACE, sort=True):
        mean = [np.mean([race[f"{n}_{c}"].to_numpy() for n in names], axis=0)
                for c in ("WinProbability", "PodiumProbability", "Position")]  # fmt: skip
        rows.append({"Season": season, "Round": rnd, **t.race_scores(race, *mean)})
    return pd.DataFrame(rows)


def paired(a: pd.DataFrame, b: pd.DataFrame, metric: str, rng) -> dict:
    d = (a.set_index(["Season", "Round"])[metric] - b.set_index(["Season", "Round"])[metric]).dropna().to_numpy()
    boot = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi), "better": int((d < 0).sum()), "races": len(d)}


def main() -> None:
    import train_prerace_expanding as t

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--served", required=True, type=Path, help="published prerace-v0.5 folder")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=len(CONFIGS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # Set before the workers start, so each one's BLAS reads it at import: five processes that each
    # took every core would spend the run fighting over them
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "3"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(one_config, [(str(args.data), c) for c in CONFIGS]))

    served = pd.read_parquet(args.served / "features_and_predictions.parquet")
    served_cols = (
        t.KEY
        + ["Split", "FinishPosition"]
        + [
            c
            for c in served
            if c.split("_")[0] in ("condlogit", "lightgbm") and c.endswith(("Probability", "Position"))
        ]
    )
    served = served[served_cols]

    def total(frame: pd.DataFrame) -> float:
        summary = t.summarise(frame)
        return summary["win_brier"] + summary["podium_brier"]

    report = {"configs": [], "protocol": __doc__.split("\n\n")[1].replace("\n", " ")}
    best = None
    for config, predictions, scored in runs:
        merged = served.merge(predictions.drop(columns=["Split", "FinishPosition", "config"]), on=t.KEY)
        entry = {"config": config, "seconds": float(scored["seconds"].iloc[0]),
                 "temperature_2024": float(scored.loc[scored["Season"] == 2024, "temperature"].mean())}  # fmt: skip
        for label, names in (("nnlogit", ("nnlogit",)), ("ensemble+nnlogit", ("condlogit", "lightgbm", "nnlogit")),
                             ("lightgbm+nnlogit", ("lightgbm", "nnlogit"))):  # fmt: skip
            summary = t.summarise(scores(merged, names, "validation"))
            entry[label] = {k: summary[k] for k in ("win_brier", "podium_brier", "winner_log_loss", "mae")}
            candidate = (summary["win_brier"] + summary["podium_brier"], label, names, config, merged)
            if best is None or candidate[0] < best[0]:
                best = candidate
        report["configs"].append(entry)
        labels = ("nnlogit", "ensemble+nnlogit", "lightgbm+nnlogit")
        line = "  ".join(f"{k} {entry[k]['win_brier']:.5f}/{entry[k]['podium_brier']:.5f}" for k in labels)
        print(f"{config}: {line}", flush=True)

    reference = ("condlogit", "lightgbm")
    _, label, names, config, merged = best
    rng = np.random.default_rng(0)
    report["chosen"] = {"candidate": label, "config": config}
    report["served_ensemble_validation"] = t.summarise(scores(merged, reference, "validation"))
    for split in ("validation", "test"):
        mine, theirs = scores(merged, names, split), scores(merged, reference, split)
        report[split] = {
            "candidate": t.summarise(mine),
            "served_ensemble": t.summarise(theirs),
            "difference": {m: paired(mine, theirs, m, rng) for m in ("win_brier", "podium_brier", "winner_log_loss")},
        }
    report["beats_served_on_validation"] = total(scores(merged, names, "validation")) < total(
        scores(merged, reference, "validation")
    )
    (args.out / "nn_experiment.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    pd.concat([r[1] for r in runs]).to_parquet(args.out / "nn_predictions.parquet", index=False)
    print(json.dumps({k: report[k] for k in ("chosen", "beats_served_on_validation")}, indent=2))
    for split in ("validation", "test"):
        c, s, d = report[split]["candidate"], report[split]["served_ensemble"], report[split]["difference"]
        print(f"{split}: {label} win {c['win_brier']:.5f} podium {c['podium_brier']:.5f} logloss "
              f"{c['winner_log_loss']:.3f} | served win {s['win_brier']:.5f} podium {s['podium_brier']:.5f} "
              f"logloss {s['winner_log_loss']:.3f} | win diff {d['win_brier']['mean']:+.5f} "
              f"[{d['win_brier']['low']:+.5f},{d['win_brier']['high']:+.5f}]")  # fmt: skip


if __name__ == "__main__":
    main()
