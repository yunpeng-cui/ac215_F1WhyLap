"""Consolidate every sweep CSV into one leaderboard under the agreed decision rule.

Primary criterion is the Brier score over every lap. The closing-quarter figure is a gate, not
the ranking: it covers a quarter of the rows and is the stretch where the leader baseline is
strongest, so ranking on it would mean choosing a configuration on the slice of data most
favourable to one particular comparison.

    uv run --project src/model-trainer python scripts/summarise_sweeps.py <sweeps-dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PARAMS = ("l2", "C", "n_estimators", "num_leaves", "min_child_samples", "reg_lambda")


def load(folder: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(folder.glob("*-validation.csv")):
        frame = pd.read_csv(path)
        frame["model"] = path.name.split("-")[0]
        frames.append(frame)
    if not frames:
        raise SystemExit(f"no sweep CSVs under {folder.resolve()}")
    return pd.concat(frames, ignore_index=True)


def describe(row: pd.Series) -> str:
    bits = [f"{name}={row[name]:g}" for name in PARAMS if name in row and pd.notna(row[name])]
    return ", ".join(bits) or "default"


def main() -> int:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "sweeps")
    table = load(folder)
    # A configuration re-run later appears once per pass in the appended results file. Keeping
    # both puts the same row in the leaderboard twice and inflates the count of how much was
    # tried; the latest pass is the one that counts.
    keys = ["model", "features"] + [c for c in PARAMS if c in table]
    if "run_started" in table:
        table = table.sort_values("run_started").drop_duplicates(subset=keys, keep="last")
    table["clears_gate"] = table["late_win_brier"] < table["late_baseline"]
    table["config"] = table.apply(describe, axis=1)
    ranked = table.sort_values("win_brier").reset_index(drop=True)

    print(f"{len(ranked)} configurations from {ranked['model'].nunique()} models\n")
    header = f"{'':>3}  {'model':<10} {'features':<10} {'all':>8} {'late':>8} {'gate':>5} {'t_late':>7}  config"
    print(header)
    print("-" * len(header))
    for i, row in ranked.head(15).iterrows():
        gate = "ok" if row["clears_gate"] else "no"
        print(
            f"{i + 1:>3}  {row['model']:<10} {row['features']:<10} {row['win_brier']:>8.5f} "
            f"{row['late_win_brier']:>8.5f} {gate:>5} {row['t_late']:>+7.1f}  {row['config']}"
        )

    passing = ranked[ranked["clears_gate"]]
    print()
    if passing.empty:
        print("nothing clears the late-race gate yet")
    else:
        best = passing.iloc[0]
        print(f"best shippable: {best['model']} on {best['features']} ({best['config']})")
        print(
            f"  all laps {best['win_brier']:.5f}   closing quarter {best['late_win_brier']:.5f} "
            f"vs {best['late_baseline']:.5f}   t_late {best['t_late']:+.1f}"
        )
        print(f"  {len(passing)} of {len(ranked)} configurations clear the gate")

    if "unconverged_fits" in ranked:
        bad = ranked[ranked["unconverged_fits"].fillna(0) > 0]
        print(f"\nconfigurations with fits that ran out of iterations: {len(bad)}")
        for _, row in bad.head(5).iterrows():
            print(f"  {row['model']} {row['features']} {row['config']}: {int(row['unconverged_fits'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
