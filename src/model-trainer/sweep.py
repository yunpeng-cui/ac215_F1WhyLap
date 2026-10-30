"""Run one model across feature sets and hyperparameters, and say which differences are real.

    uv run python sweep.py --data <root>/processed/v0.4 --model condlogit --out <root>/sweeps

Two things this does that a loop of `backtest.py` calls would not:

**It builds each feature set once.** F2 takes about 460s over the full table. Rebuilding it for
every value of a hyperparameter that has nothing to do with it would dominate the run time.

**It tests the differences instead of printing them.** The race-to-race spread of win Brier
inside a single configuration is about 0.0149, against between-configuration differences of about
0.0005. With a grid this size some configuration will look best by chance, so every result is
reported as a paired per-race comparison against the baseline, with a t statistic, over the same
races. The headline number is the late-race block: overall Brier is dominated by early and
mid-race rows, and the failure this work exists to fix is in the closing quarter.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings
from dataclasses import asdict, replace
from pathlib import Path

import features as feature_sets
import numpy as np
import pandas as pd
import tracking
from backtest import Config, evaluate, git_commit, prepare_features, race_weighted_brier, run
from sklearn.exceptions import ConvergenceWarning

LATE_STAGE = 0.75

# Feature sets worth separating. F2 and F3 are kept out of the smaller combinations because the
# first experiment showed they add nothing to a linear model and cost accuracy late; `all` is
# included to test whether a different model can absorb what logistic regression could not.
FEATURE_GRID = {
    "F0": (),
    "F0+F1": ("F1",),
    # F0+F4 is deliberately absent. F1 is the one set measured to help every model, so identity
    # without it answers a question nobody is asking; F4 is only interesting on top of F1.
    "F0+F1+F4": ("F1", "F4"),
    # F4 split in half, to say which part costs the accuracy rather than guessing from the whole.
    "F0+F1+F4H": ("F1", "F4H"),
    "F0+F1+F4I": ("F1", "F4I"),
    # F2 and F3 were last measured before the pit-cost feature was repaired and while F4 still
    # used an expanding history, so their earlier verdict was reached on a broken baseline.
    "F0+F1+F2": ("F1", "F2"),
    "F0+F1+F3": ("F1", "F3"),
    "F0+F1+F2+F3": ("F1", "F2", "F3"),
    "F0+all": ("F1", "F2", "F3", "F4"),
}

PARAM_GRID = {
    # The first pass put the optimum on the edge of the grid at 0.01 and the trend was
    # monotone, so it is extended downwards; 10.0 is dropped as clearly too strong.
    "condlogit": {"l2": [0.0, 0.00001, 0.0001, 0.001, 0.01, 0.1]},
    "logreg": {"C": [1.0, 10.0, 100.0, 1000.0]},
    # Capacity and regularisation are what matter first; learning rate is held at the default and
    # tuned only if the best setting sits on an edge of this grid.
    # `won` is constant across a driver's whole race, so 134,904 training rows carry only about
    # 2,400 independent outcomes, each repeated ~56 times. Capacity has to be judged against
    # 2,400, which is why the tree count is in the grid (measured optimum near 50, not the old
    # fixed 400) and why min_child_samples is quoted in driver-races rather than rows.
    "lightgbm": {
        "n_estimators": [40, 80, 160],
        "num_leaves": [15, 31],
        "min_child_samples": [280, 1120],  # about 5 and 20 driver-races
        # Listed so --params may override it. F4 brings six monotone constraints of its own, and
        # a constraint the data disagrees with cannot be shrunk away: the model is forced to keep
        # a direction it would otherwise drop.
        "monotone": [True],
        "reg_lambda": [1.0, 10.0],
    },
    # An EBM bags several models per fit and a backtest refits 48 times per configuration, so
    # the grid is small by necessity. `interactions` is the knob that matters: at zero the model
    # is purely additive, which is what buys the readable shape functions.
    # Settled by probe: at the library's own pace one fit takes 294s, which is 235 minutes for a
    # single backtest configuration. Raising the learning rate and capping rounds brings that to
    # 59s with better accuracy, so the cheap settings are the defaults here and `interactions`
    # is the only thing swept - it is what decides whether the model is additive at all.
    "ebm": {
        "interactions": [0, 10],
        "outer_bags": [1],
        "learning_rate": [0.10],
        "max_rounds": [200],
        "max_bins": [64],
        "early_stopping_rounds": [20],
    },
    # A ranker's score is not a probability. `temperature` is the mapping, swept rather than
    # assumed, so that a failure to calibrate shows up as a result instead of a bug.
    "lambdarank": {"n_estimators": [80], "temperature": [0.5, 1.0, 2.0, 4.0]},
}


def per_race_brier(predictions: pd.DataFrame, late: bool = False) -> pd.Series:
    """Win Brier for each race, so configurations can be compared on the same races.

    Averaged within a lap before being averaged within the race, matching the race-weighted
    figure the summary reports; pooling the rows instead would let the longer laps of a race
    with a full field outweigh the later ones after retirements.
    """
    rows = predictions[predictions.RaceProgress > LATE_STAGE] if late else predictions
    return race_weighted_brier(rows, "won", "win_prob")[1]


def paired(candidate: pd.Series, baseline: pd.Series) -> tuple[float, float]:
    """Mean improvement over the baseline on the same races, and its t statistic."""
    diff = (baseline - candidate).dropna()
    if len(diff) < 2 or diff.std(ddof=1) == 0:
        return float(diff.mean() if len(diff) else 0.0), 0.0
    return float(diff.mean()), float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", default="condlogit")
    parser.add_argument("--period", default="validation", choices=["validation", "test"])
    parser.add_argument(
        "--features", default=None, help="comma separated names from the feature grid; default is all of them"
    )
    parser.add_argument(
        "--params",
        default=None,
        help="JSON overriding the parameter grid for this run. Ranges narrow as evidence "
        "comes in, and passing it on the command line records which range a run used.",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument(
        "--retrain-every",
        type=int,
        default=1,
        help="races between refits. 1 is the realistic cadence; a larger step trades realism for "
        "time and is recorded in the config, so the two can never be confused afterwards.",
    )
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=None,
        help="directory to keep built feature tables in. F2 takes about 10 minutes to build and "
        "every model that uses it pays that again; the key carries the feature version, so a "
        "definition change invalidates the entry instead of quietly reusing it.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    # Stamped once per sweep, so every row written by this pass carries the same value and
    # two passes over the same configuration can be told apart in the appended file.
    started_at = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")

    meta = json.loads((args.data / "_meta_inrace.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(args.data / "inrace.parquet")
    wanted = [s.strip() for s in args.features.split(",")] if args.features else list(FEATURE_GRID)
    grid = PARAM_GRID.get(args.model, {})
    if args.params:
        override = json.loads(args.params)
        unknown = set(override) - set(grid)
        if unknown and grid:
            # A typo would otherwise sweep the default range silently and look like a real result.
            raise SystemExit(f"--params names {sorted(unknown)}; {args.model} takes {sorted(grid)}")
        grid = {**grid, **override}
        print(f"parameter grid overridden on the command line: {grid}", flush=True)
    names, values = list(grid), [grid[k] for k in grid]
    combos = [dict(zip(names, v, strict=True)) for v in itertools.product(*values)] or [{}]

    print(
        f"model={args.model}  period={args.period}  "
        f"{len(wanted)} feature sets x {len(combos)} parameter settings = "
        f"{len(wanted) * len(combos)} runs"
    )
    print(f"data: {len(df):,} rows, {df.groupby(['Season', 'Round']).ngroups} races\n", flush=True)

    results, baseline_races, baseline_late = [], None, None
    per_race: list[pd.DataFrame] = []
    for feature_name in wanted:
        sets = FEATURE_GRID[feature_name]
        started = time.perf_counter()
        base_config = Config(model=args.model, features=sets, seed=args.seed, retrain_every=args.retrain_every)
        prepared = prepare_features(df, meta, base_config, verbose=False, cache=args.feature_cache)
        print(
            f"[{feature_name}] features built in {time.perf_counter() - started:.0f}s "
            f"({len(prepared[1])} numeric + {len(prepared[2])} categorical)",
            flush=True,
        )

        for params in combos:
            config = replace(base_config, params=dict(params))
            started = time.perf_counter()
            # "l2=0.0" rather than "l20.0", which reads as the single number 20.0.
            label = "-".join(f"{k}={v}" for k, v in params.items()) or "default"
            run_name = f"{args.model}-{feature_name}-{label}"
            # Opened before the backtest, not after, so its charts fill in race by race instead
            # of appearing all at once when the run is already over.
            tracked = (
                tracking.start_run(
                    run_name,
                    {
                        **asdict(config),
                        "period": args.period,
                        "feature_set": feature_name,
                        "features_version": feature_sets.FEATURES_VERSION,
                        "n_numeric": len(prepared[1]),
                        "n_categorical": len(prepared[2]),
                        "data_version": meta.get("version"),
                        "data_rows": len(df),
                        "code_commit": git_commit(),
                    },
                    tags=[args.model, feature_name, args.period]
                    # Which F4 is in force only matters to a run that actually uses F4.
                    + ([f"f4-{feature_sets.F4_VARIANT}"] if "F4" in sets else []),
                    group=f"{args.model}-{args.period}",
                )
                if args.wandb
                else None
            )
            # Each config fits one model per race per target. A fit that stops because it ran
            # out of iterations is reported as a count rather than as a warning in the log: an
            # unattended sweep scrolls past warnings, and a number can be checked afterwards.
            with warnings.catch_warnings(record=True) as raised:
                warnings.simplefilter("always")
                predictions = run(
                    df,
                    meta,
                    config,
                    args.period,
                    verbose=False,
                    prepared=prepared,
                    on_race=(tracked.log if tracked else None),
                )
            unconverged = sum(1 for w in raised if issubclass(w.category, ConvergenceWarning))
            metrics = evaluate(predictions)
            elapsed = time.perf_counter() - started

            races, late = per_race_brier(predictions), per_race_brier(predictions, late=True)
            if baseline_races is None:
                baseline_races, baseline_late = races, late
            gain, t = paired(races, baseline_races)
            gain_late, t_late = paired(late, baseline_late)

            overall = metrics["all"]
            late_block = metrics["by_stage"].get("75-100%", {})
            row = {
                "features": feature_name,
                **{k: v for k, v in params.items()},
                "win_brier": overall["win_brier"]["model"],
                "gain_vs_F0": gain,
                "t": t,
                "late_win_brier": late_block.get("win_brier", {}).get("model"),
                "late_baseline": late_block.get("win_brier", {}).get("baseline"),
                "late_gain_vs_F0": gain_late,
                "t_late": t_late,
                "top_pick": overall["winner_top_pick"]["model"],
                "seconds": round(elapsed, 1),
                "unconverged_fits": unconverged,
            }
            results.append(row)
            # Kept so any two configurations can be compared on the same races later. Storing
            # only the comparison against the first row of this sweep makes every other pairing
            # impossible after the fact, and pairings across sweeps impossible entirely.
            per_race.append(
                pd.DataFrame(
                    {
                        "run_started": started_at,
                        "model": args.model,
                        "features": feature_name,
                        "config": label,
                        "Season": races.index.get_level_values(0),
                        "Round": races.index.get_level_values(1),
                        "brier": races.to_numpy(),
                        "late_brier": late.reindex(races.index).to_numpy(),
                    }
                )
            )
            beats = "ok   " if (row["late_win_brier"] or 1) < (row["late_baseline"] or 0) else "LOSES"
            print(
                f"  {str(params):<16} win {row['win_brier']:.5f}  late {row['late_win_brier']:.5f} "
                f"vs {row['late_baseline']:.5f} {beats}  t_late {t_late:+5.1f}  {elapsed:.0f}s"
                + (f"  [{unconverged} FITS DID NOT CONVERGE]" if unconverged else ""),
                flush=True,
            )

            if tracked is not None:
                tracked.finish(
                    {
                        **tracking.summary_metrics(metrics, args.period),
                        "seconds": round(elapsed, 1),
                        "paired/gain_vs_first": gain,
                        "paired/t": t,
                        "paired/late_gain_vs_first": gain_late,
                        "paired/t_late": t_late,
                        "val/unconverged_fits": unconverged,
                    }
                )

    table = pd.DataFrame(results)
    print("\n" + "=" * 100, flush=True)
    print(f"{args.model}: every row compared with the first row on the same races", flush=True)
    print("=" * 100, flush=True)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.5f}"), flush=True)

    # Selection is on every lap, not on the closing quarter. The late slice is a quarter of
    # the rows and the stretch where the leader baseline is strongest, so ranking by it means
    # choosing a configuration on the strip of data most favourable to one particular
    # comparison. Late-race strength is a gate instead: whatever its average, a configuration
    # that cannot beat "the leader wins" in the closing laps is not worth shipping.
    ranked = table.sort_values("win_brier")
    best = ranked.iloc[0]

    def label(row):
        return f"{row['features']} { {k: row[k] for k in grid} }"

    print("")
    print(f"best over all laps: {label(best)}  win Brier {best['win_brier']:.5f}")
    passes = ranked[ranked["late_win_brier"] < ranked["late_baseline"]]
    if passes.empty:
        print("none beat the leader baseline in the closing laps, so none is shippable yet")
    else:
        gated = passes.iloc[0]
        print(
            f"best that also clears the late-race gate: {label(gated)}  "
            f"win Brier {gated['win_brier']:.5f}  late {gated['late_win_brier']:.5f} "
            f"vs {gated['late_baseline']:.5f}  t_late {gated['t_late']:+.1f}  "
            f"({len(passes)} of {len(ranked)} configurations clear it)"
        )
    print("A |t| under about 2 means the difference is not distinguishable from race-to-race noise.", flush=True)

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        tag = "-".join(sorted(wanted)).replace("+", "") if args.features else "allsets"
        name = f"{args.model}-{tag}-{args.period}.csv"
        # Append rather than replace. Keying the file on model and feature set alone is not
        # enough: a second run over a different parameter range has the same key, and an
        # overwrite silently destroyed a completed 24-configuration grid. An experiment log
        # only ever grows; `run_started` tells two passes over the same configuration apart.
        table.insert(0, "run_started", started_at)
        target = args.out / name
        if target.exists():
            table = pd.concat([pd.read_csv(target), table], ignore_index=True)
        table.to_csv(target, index=False)
        print(f"written to {target} ({len(table)} rows in total)", flush=True)

        races_path = args.out / f"{args.model}-{tag}-{args.period}-perrace.parquet"
        detail = pd.concat(per_race, ignore_index=True)
        if races_path.exists():
            detail = pd.concat([pd.read_parquet(races_path), detail], ignore_index=True)
        detail.to_parquet(races_path, index=False)
        print(f"per-race scores in {races_path} ({len(detail):,} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
