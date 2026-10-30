"""Compare two configurations race by race, which is the only honest comparison at this size.

Two models that both struggle on a wet race look far apart when their season averages are
subtracted and very close when the difference is taken race by race. With 24 validation races
the spread of either model's own scores is about 0.015, while the spread of the difference is
often an order of magnitude smaller: a gap of 0.0003 between two averages says nothing on its
own, and says a good deal once it is paired.

Reports, for each stage:

  * the mean paired difference and a t statistic over races;
  * a bootstrap interval resampling whole races, because the race is the unit of evaluation;
  * a block bootstrap over adjacent races, since form and regulations drift through a season
    and neighbouring races are not independent draws;
  * how many races improved, and whether a handful of them carry the whole result.

With 24 races neither interval is generous. They are reported so the width is visible rather
than assumed away.

    uv run --project src/model-trainer python scripts/compare_configs.py <sweeps> \
        --a condlogit/F0+F1/l2=1e-05 --b lightgbm/F0+F1+F2/n_estimators=80
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

DRAWS = 10_000
BLOCK = 3


def load(folder: Path) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in glob.glob(str(folder / "*perrace*.parquet"))]
    if not frames:
        raise SystemExit(f"no per-race files under {folder.resolve()}")
    return pd.concat(frames, ignore_index=True)


def pick(table: pd.DataFrame, selector: str) -> pd.DataFrame:
    """`model/features/config-fragment`. The fragment need only be unique."""
    model, features, fragment = selector.split("/", 2)
    rows = table[
        (table.model == model) & (table.features == features) & table.config.str.contains(fragment, regex=False)
    ]
    if rows.empty:
        raise SystemExit(f"nothing matches {selector!r}")
    configs = rows.config.unique()
    if len(configs) > 1:
        # "l2=0.0" is a prefix of "l2=0.0001", so an exact match wins over a containing one.
        # "l2=0.0" is a prefix of "l2=0.0001", so an exact match wins over a containing one.
        exact = [c for c in configs if c == fragment]
        if len(exact) != 1:
            raise SystemExit(f"{selector!r} matches {len(configs)}: {sorted(configs)}")
        rows = rows[rows.config == exact[0]]
    # A configuration re-run later appears twice; the latest pass is the one that counts.
    latest = rows.run_started.max()
    return rows[rows.run_started == latest].set_index(["Season", "Round"]).sort_index()


def bootstrap(diff: np.ndarray, block: int = 1, draws: int = DRAWS, seed: int = 0) -> tuple[float, float]:
    """Percentile interval for the mean. `block` > 1 resamples runs of adjacent races."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    if block <= 1:
        picks = rng.integers(0, n, size=(draws, n))
        means = diff[picks].mean(axis=1)
    else:
        count = int(np.ceil(n / block))
        starts = rng.integers(0, max(n - block + 1, 1), size=(draws, count))
        index = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(draws, -1)[:, :n]
        means = diff[np.clip(index, 0, n - 1)].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def report(a: pd.DataFrame, b: pd.DataFrame, column: str, label: str) -> None:
    joined = a[[column]].join(b[[column]], lsuffix="_a", rsuffix="_b").dropna()
    diff = (joined[f"{column}_a"] - joined[f"{column}_b"]).to_numpy()  # positive means B is better
    n = len(diff)
    mean, sd = float(diff.mean()), float(diff.std(ddof=1))
    t = mean / (sd / np.sqrt(n)) if sd > 0 else 0.0

    print(f"\n{label}  ({n} races)")
    print(f"  A {joined[f'{column}_a'].mean():.5f}   B {joined[f'{column}_b'].mean():.5f}")
    print(f"  paired difference {mean:+.5f}   t {t:+.2f}   B better on {int((diff > 0).sum())}/{n} races")
    for label_b, block in (("bootstrap over races    ", 1), (f"block bootstrap ({BLOCK} races)", BLOCK)):
        lo, hi = bootstrap(diff, block=block)
        verdict = "excludes 0" if lo * hi > 0 else "includes 0"
        print(f"  {label_b}  [{lo:+.5f}, {hi:+.5f}]  {verdict}")

    order = np.argsort(-np.abs(diff))
    share = abs(diff[order[:3]]).sum() / max(abs(diff).sum(), 1e-12)
    print(f"  the three largest races carry {share:.0%} of the total movement")
    for i in order[:3]:
        season, rnd = joined.index[i]
        print(f"    {season} round {rnd:<2} {diff[i]:+.5f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweeps", type=Path)
    parser.add_argument("--a", required=True, help="model/features/config-fragment")
    parser.add_argument("--b", required=True)
    args = parser.parse_args()

    table = load(args.sweeps)
    a, b = pick(table, args.a), pick(table, args.b)
    print(f"A = {args.a}\nB = {args.b}\npositive differences favour B")
    report(a, b, "brier", "all laps")
    report(a, b, "late_brier", "closing quarter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
