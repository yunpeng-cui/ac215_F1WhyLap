"""Does driver identity still say anything once the state model has spoken?

The state model is frozen. On top of its probabilities a per-driver offset is fitted, shrunk
towards zero by a Gaussian prior, and the question is only whether the corrected model beats the
one it was built from, on races neither of them trained on.

The protocol is the part that matters, so it is spelled out rather than assumed:

  * **The base predictions are out-of-fold.** Every race, in the pool and in the validation
    season alike, is predicted by a model trained only on strictly earlier races. A correction
    fitted on in-sample predictions learns to repair memorised fit.
  * **The prior scale is chosen before 2024 is touched.** Candidate sigmas are compared on an
    inner split inside the pool - fitted on races before the last pool season, scored on that
    season - and the winner is then applied to 2024 once. 2024 has already picked features and
    hyperparameters; picking a prior on it too would be one more pass of selection on the same
    small set.
  * **The comparison is paired by race.** Two models that both struggle on a wet race look far
    apart when their scores are averaged separately and very close when the difference is taken
    race by race. With 24 races the paired difference is the only honest view.

    uv run python correction.py --data <processed/v0.4> --model condlogit --features F1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from backtest import Config, prepare_features, race_weighted_brier, run
from offsets import DriverOffsets, HierarchicalOffsets

RACE = ["Season", "Round"]
SIGMAS = (0.05, 0.1, 0.2, 0.4, 0.8)
# The hierarchical layer has three widths. Sweeping all three would spend the inner split on a
# grid it cannot resolve, so the team width tracks the driver width and the slope is held at a
# fifth of it: a slope is estimated from the same races as the level and has strictly less to
# go on, so letting it roam buys a fit that cannot repeat.
STAGE_RATIO = 0.2
LATE_STAGE = 0.75


def out_of_fold(df: pd.DataFrame, meta: dict, config: Config, prepared) -> pd.DataFrame:
    """One out-of-fold prediction per driver-lap, for the pool and the validation season."""
    frames = []
    for period in ("pool", "validation"):
        out = run(df, meta, config, period, verbose=False, prepared=prepared)
        frames.append(out.assign(period=period))
        print(f"  {period:<11} {len(out):>7,} rows over {out.groupby(RACE).ngroups:>3} races", flush=True)
    both = pd.concat(frames, ignore_index=True)
    return both.rename(columns={"win_prob": "base_prob", "train_races": "base_from_races"})


def build_layer(sigma: float, hierarchical: bool):
    """One sigma controls all three widths, in the fixed ratio documented above."""
    if not hierarchical:
        return DriverOffsets(sigma=sigma)
    return HierarchicalOffsets(sigma=sigma, sigma_team=sigma, sigma_stage=sigma * STAGE_RATIO)


def walk(history: pd.DataFrame, evaluate_on: pd.DataFrame, sigma: float, hierarchical: bool = False) -> pd.DataFrame:
    """Fit the offsets on everything strictly earlier, then correct one race. Repeat."""
    corrected = []
    for (season, rnd), race in evaluate_on.groupby(RACE, sort=True):
        earlier = history[(history.Season < season) | ((history.Season == season) & (history.Round < rnd))]
        if earlier.empty:
            continue
        layer = build_layer(sigma, hierarchical).fit(earlier)
        corrected.append(race.assign(corrected_prob=layer.transform(race), fitted_on=layer.n_races_))
    return pd.concat(corrected, ignore_index=True) if corrected else pd.DataFrame()


def score(frame: pd.DataFrame, column: str, late: bool = False) -> tuple[float, pd.Series]:
    rows = frame[frame.RaceProgress > LATE_STAGE] if late else frame
    return race_weighted_brier(rows, "won", column)


def paired(frame: pd.DataFrame, late: bool = False) -> dict:
    """Race-by-race difference between the base model and the corrected one."""
    _, base = score(frame, "base_prob", late)
    _, fixed = score(frame, "corrected_prob", late)
    diff = (base - fixed).dropna()  # positive means the correction helped
    if len(diff) < 2 or diff.std(ddof=1) == 0:
        return {"mean": float(diff.mean()) if len(diff) else 0.0, "t": 0.0, "better": 0, "races": len(diff)}
    return {
        "mean": float(diff.mean()),
        "t": float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))),
        "better": int((diff > 0).sum()),
        "races": len(diff),
        "worst": float(diff.min()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", default="condlogit")
    parser.add_argument("--features", default="F1")
    parser.add_argument("--params", default=None, help="JSON for the base model, e.g. '{\"l2\": 0.0}'")
    parser.add_argument(
        "--hierarchical",
        action="store_true",
        help="add a team-season term and a driver term that varies with race progress",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    df = pd.read_parquet(args.data / "inrace.parquet")
    meta = json.loads((args.data / "_meta_inrace.json").read_text(encoding="utf-8"))
    sets = tuple(s.strip() for s in args.features.split(",") if s.strip())
    config = Config(model=args.model, features=sets, params=json.loads(args.params) if args.params else {})
    print(f"base model: {args.model} on F0+{'+'.join(sets)} {config.params}\n", flush=True)

    prepared = prepare_features(df, meta, config, verbose=False)
    base = out_of_fold(df, meta, config, prepared)
    pool, validation = base[base.period == "pool"], base[base.period == "validation"]

    # --- the prior scale, chosen inside the pool and never on 2024 ---
    inner_season = int(pool.Season.max())
    inner_eval = pool[pool.Season == inner_season]
    inner_history = pool[pool.Season < inner_season]
    print(
        f"choosing sigma on {inner_season} ({inner_eval.groupby(RACE).ngroups} races), "
        f"fitted on {inner_history.groupby(RACE).ngroups} earlier races",
        flush=True,
    )

    chosen, best = None, None
    for sigma in SIGMAS:
        walked = walk(inner_history, inner_eval, sigma, args.hierarchical)
        if walked.empty:
            continue
        overall, _ = score(walked, "corrected_prob")
        stats = paired(walked)
        print(f"  sigma {sigma:<5} brier {overall:.5f}   gain {stats['mean']:+.5f}  t {stats['t']:+5.1f}", flush=True)
        if best is None or overall < best:
            chosen, best = sigma, overall
    if chosen is None:
        print("no sigma could be evaluated; stopping")
        return 1
    print(f"\nchosen sigma {chosen}, on {inner_season} alone\n", flush=True)

    # --- the one pass over 2024 ---
    walked = walk(base, validation, chosen, args.hierarchical)
    rows = []
    for label, late in (("all laps", False), ("closing quarter", True)):
        base_b, _ = score(walked, "base_prob", late)
        fixed_b, _ = score(walked, "corrected_prob", late)
        stats = paired(walked, late)
        rows.append({"stage": label, "base": base_b, "corrected": fixed_b, **stats})
        print(
            f"{label:<16} base {base_b:.5f} -> corrected {fixed_b:.5f}   "
            f"gain {stats['mean']:+.5f}  t {stats['t']:+5.1f}  "
            f"better on {stats['better']}/{stats['races']} races",
            flush=True,
        )

    final = build_layer(chosen, args.hierarchical).fit(base)
    table = final.table()
    print(f"\noffsets fitted on all {final.n_races_} races, {final.n_groups_} snapshots:")
    print(pd.concat([table.head(6), table.tail(4)]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(
        f"\nlargest relative odds change: {table.odds_multiplier.max():.2f}x up, "
        f"{table.odds_multiplier.min():.2f}x down"
    )

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        kind = "hier" if args.hierarchical else "driver"
        pd.DataFrame(rows).to_csv(args.out / f"correction-{kind}-{args.model}-{'-'.join(sets)}.csv", index=False)
        table.to_csv(args.out / f"offsets-{kind}-{args.model}-{'-'.join(sets)}.csv", index=False)
        if args.hierarchical:
            teams = pd.DataFrame(
                [
                    {"team_season": k, "delta": v, "odds_multiplier": float(np.exp(v))}
                    for k, v in final.team_offsets_.items()
                ]
            ).sort_values("delta", ascending=False)
            teams.to_csv(args.out / f"teams-{args.model}-{'-'.join(sets)}.csv", index=False)
            print("")
            print("top team-seasons:")
            print(teams.head(5).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
