"""Score one race the way the released in-race bundle scored every other: a backtest of one race.

`backtest_job.py` reruns a whole period, which is the right tool when a period is being opened and
far too much when one race joins a period that is already served - an EBM rerun of 2025-2026 is
over an hour to add a single race. This runs `backtest.py` itself, with the released bundle's
configuration (`backtest_job.released_config`) and the same loop, fitting on every race strictly
before this one, but with the period narrowed to the one race. Its output has backtest.py's layout,
so `publish_backtest.py --only-new --keep-metrics` adds it exactly as it adds anything else.

Used for 2025 round 6 (Miami), which joined the training table after its tyre data was repaired
(`src/data-collector/repair_fastf1_tyres.py`).

    python scripts/backtest_one_race.py --model ebm --season 2025 --round 6 --out <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src" / "model-trainer"), str(REPO / "src" / "data-collector")]

import backtest  # noqa: E402
from backtest_job import backtest_command, released_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["condlogit", "lightgbm", "ebm"])
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--data", type=Path, default=REPO / "data" / "processed" / "v0.4")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    period = "test" if args.season in backtest.TEST_SEASONS else "validation"
    command = backtest_command(released_config(args.model), period, args.data, args.out)

    def one_race(races, _period):
        chosen = races[(races.Season == args.season) & (races.Round == args.round)]
        if chosen.empty:
            raise SystemExit(f"{args.season} round {args.round} is not in {args.data}")
        return chosen

    backtest.period_races = one_race
    args.out.mkdir(parents=True, exist_ok=True)
    sys.argv = command[1:]  # backtest.py's own argument parser reads the released configuration
    return backtest.main()


if __name__ == "__main__":
    raise SystemExit(main())
