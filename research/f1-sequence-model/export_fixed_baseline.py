"""Export winner-only row-level predictions for a fixed repository baseline on selected races.

The repository backtest also fits a podium model for every non-softmax baseline. That second fit
is unrelated to the winner comparison, so this exporter fits only the `won` target while keeping
the repository's feature builder, model factory, per-race expanding window, race-order holdout
and per-lap normalisation unchanged. Seasons after `--max-season` are removed by Parquet
predicate pushdown and are never materialised. The repository feature cache is deliberately not
used: cached tables were built over every season.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from provenance import code_state, sha256

PRESETS = {
    # Deployment-comparable fixed F0+F1 EBM. It is also the validation-best EBM configuration.
    "ebm-f0f1": {
        "model": "ebm",
        "features": ("F1",),
        "params": {
            "interactions": 10,
            "outer_bags": 1,
            "learning_rate": 0.10,
            "max_rounds": 200,
            "max_bins": 64,
            "early_stopping_rounds": 20,
        },
    },
    # Validation-best LightGBM in docs/modeling/EXPERIMENTS.md: F0+F1+F2, 100 trees, monotone.
    "lightgbm-f0f1f2": {
        "model": "lightgbm",
        "features": ("F1", "F2"),
        "params": {
            "n_estimators": 100,
            "num_leaves": 31,
            "min_child_samples": 1120,
            "reg_lambda": 1.0,
            "monotone": True,
        },
    },
    # Deployment F0+F1 LightGBM. Used only to prove this exporter reproduces the frozen artifact.
    "lightgbm-f0f1": {
        "model": "lightgbm",
        "features": ("F1",),
        "params": {"n_estimators": 100, "num_leaves": 31, "min_child_samples": 1120, "reg_lambda": 1.0},
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--rounds", default="1,12,24", help="comma list or 'all'")
    parser.add_argument("--max-season", type=int, default=2024)
    parser.add_argument("--seed", type=int, default=0, help="repository backtest default")
    args = parser.parse_args()

    trainer = Path(__file__).resolve().parents[2] / "src" / "model-trainer"
    sys.path.insert(0, str(trainer))
    from backtest import FACTORIES, RACE_KEY, SNAPSHOT, Config, normalise, prepare_features, race_index

    preset = PRESETS[args.preset]
    config = Config(model=preset["model"], features=preset["features"], seed=args.seed, params=dict(preset["params"]))
    source = args.data / "inrace.parquet"
    meta = json.loads((args.data / "_meta_inrace.json").read_text(encoding="utf-8"))
    frame = pd.read_parquet(source, filters=[("Season", "<=", args.max_season)])
    if frame.Season.max() > args.max_season:
        raise RuntimeError("predicate pushdown failed: sealed seasons were materialised")
    prepared, numeric, categorical = prepare_features(frame, meta, config, verbose=True, cache=None)
    races = race_index(prepared)
    prepared = prepared.merge(races, on=RACE_KEY, how="left")
    available = sorted(races[races.Season == args.season].Round.astype(int))
    rounds = available if args.rounds == "all" else [int(x) for x in args.rounds.split(",") if x]
    factory = FACTORIES[config.model]

    chunks, fits = [], []
    started = time.perf_counter()
    for round_ in rounds:
        race_order = int(races[(races.Season == args.season) & (races.Round == round_)].order.iloc[0])
        train = prepared[prepared.order < race_order]
        test = prepared[prepared.order == race_order].sort_values(SNAPSHOT).copy()
        train_races = int(train[RACE_KEY].drop_duplicates().shape[0])
        print(f"fit {args.preset} {args.season}-{round_:02d} on {train_races} races", flush=True)
        before = time.perf_counter()
        model = factory(numeric, categorical, config)
        # Same call as backtest.run with uniform weights: LightGBM holds out whole races.
        kwargs = {"order": train["order"].to_numpy()} if getattr(model, "needs_race_order", False) else {}
        model.fit(train[numeric + categorical], train["won"], **kwargs)
        raw = pd.Series(model.predict_proba(test[numeric + categorical])[:, 1], index=test.index)
        test["win_prob"] = normalise(test, raw, 1)
        chunks.append(test[SNAPSHOT + ["DriverId", "win_prob"]])
        fits.append(
            {
                "season": args.season,
                "round": round_,
                "train_races": train_races,
                "seconds": time.perf_counter() - before,
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    prediction_path = args.out / "predictions.parquet"
    pd.concat(chunks, ignore_index=True).to_parquet(prediction_path, index=False)
    manifest = {
        "preset": args.preset,
        "model": config.model,
        "features": ["F0", *config.features],
        "numeric": numeric,
        "categorical": categorical,
        "params": preset["params"],
        "season": args.season,
        "rounds": rounds,
        "seed": args.seed,
        "target": "won only (podium model not fitted)",
        "normalisation": "repository backtest.normalise, per lap, total 1",
        "source": str(source),
        "source_sha256": sha256(source),
        "data_filter": f"pyarrow predicate pushdown Season <= {args.max_season}",
        "max_season_materialised": int(frame.Season.max()),
        "test_seasons_opened": [],
        "predictions_sha256": sha256(prediction_path),
        "code_state": code_state(),
        "fits": fits,
        "seconds": time.perf_counter() - started,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps({k: manifest[k] for k in ("preset", "rounds", "predictions_sha256", "seconds")}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
