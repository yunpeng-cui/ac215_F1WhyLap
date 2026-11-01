"""Add one finished race to the training table: collect, process, merge, publish.

This closes the loop that `retrain_job.py` sits at the end of. Until now the three steps between
a chequered flag and a trainable table ran on a laptop, so an automatic retrain could only ever
refit the same data - which `--require-race` refuses, loudly, rather than hiding.

    collect_openf1   OPENF1_ROUNDS=n, DATA_VERSION=v0.3   ->  raw/v0.3
    process_inrace   DATA_VERSION=v0.3                    ->  processed/v0.3
    merge_processed  v0.2 + v0.3                          ->  processed/v0.4
    dvc add / push

**The merge is not optional and is the step most easily left out.** `process_inrace` maps
`raw/{V}` to `processed/{V}` through a single version variable, so it cannot produce v0.4 at all:
v0.4 is the FastF1-era v0.2 concatenated with the OpenF1-era v0.3. A job that ran only the first
two steps would write a perfectly correct `processed/v0.3`, report success, and leave the table
the models train on untouched.

## Why each step is checked rather than trusted

Every step here succeeds without necessarily having done anything. `collect_openf1` skips a race
it has already saved and prints that it did. `process_inrace` excludes a race that fails its
quality gate and carries on with the rest. `merge_processed` concatenates whatever it is given.
None of that is wrong - each is the right behaviour for the step in isolation - but chained
together they can report four successes and produce a table without the race in it.

So after each step this asks the only question that matters: **is the race in the output now?**
A stage that ran fine and did not add the race stops the job and says which stage.

## Running it

Collection needs no credentials for a finished race. OpenF1's free tier serves historical
sessions; the sponsor account is for live ones, and `openf1_client` sends credentials only if it
finds them. During a live session OpenF1 restricts everything, including past sessions, so this
should not be run inside one - `race_ready` already refuses then, for its own reasons.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for package in ("data-collector", "data-processor", "model-trainer"):
    path = REPO / "src" / package
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
sys.path.insert(0, str(REPO / "scripts"))

from pipeline_log import log_event, monitored_step  # noqa: E402

RAW_VERSION = "v0.3"       # the OpenF1 collector's raw layout
MERGED_VERSION = "v0.4"    # the training table: v0.2 + v0.3
LEGACY_VERSION = "v0.2"    # FastF1 era, irreplaceable (ADR-004), merged in unchanged


def races_in(table: Path) -> set[tuple[int, int]]:
    """(season, round) pairs present in a processed table, or an empty set if it is not there."""
    if not table.exists():
        return set()
    frame = pd.read_parquet(table, columns=["Season", "Round"]).drop_duplicates()
    return {(int(s), int(r)) for s, r in frame.to_numpy()}


def run(label: str, command: list[str], env: dict[str, str]) -> None:
    """One pipeline step, with its output kept. A step that fails stops the job.

    `RuntimeError`, not `SystemExit`: this runs inside `monitored_step`, whose `except
    Exception` does not catch a `BaseException`. Exiting that way skips the step_failed line,
    so a failed run in Cloud Logging would show a step that started and never ended.
    """
    started = time.perf_counter()
    result = subprocess.run(command, cwd=REPO, env={**os.environ, **env}, capture_output=True, text=True)
    tail = (result.stdout or "").strip().splitlines()[-3:]
    log_event(
        "stage_done" if result.returncode == 0 else "stage_failed",
        f"[collect] {label}: {' | '.join(tail) if tail else 'no output'}",
        severity="INFO" if result.returncode == 0 else "ERROR",
        stage=label,
        returncode=result.returncode,
        durationS=round(time.perf_counter() - started, 1),
    )
    if result.returncode != 0:
        raise RuntimeError(f"{label} failed:\n{(result.stdout or '')[-800:]}\n{(result.stderr or '')[-800:]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--round", type=int, required=True, help="championship round, as Ergast numbers it")
    parser.add_argument("--data-root", default=str(REPO / "data"), help="holds raw/ and processed/")
    parser.add_argument("--pull", action="store_true", help="dvc pull the current raw and processed data first")
    parser.add_argument("--push", action="store_true", help="dvc add and push the result")
    parser.add_argument(
        "--skip-ready-check",
        action="store_true",
        help="collect without checking the result has settled. For backfilling old races, never "
        "for one that has just finished.",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    merged = data_root / "processed" / MERGED_VERSION / "inrace.parquet"
    staged = data_root / "processed" / RAW_VERSION / "inrace.parquet"
    want = (args.season, args.round)
    python = sys.executable

    with monitored_step("collect-race", season=args.season, round=args.round) as step:
        if args.pull:
            run("dvc pull", ["dvc", "pull", "data/raw.dvc", "data/processed.dvc"], {})

        if want in races_in(merged):
            log_event(
                "nothing_to_do",
                f"[collect] {args.season} round {args.round} is already in the training table",
                season=args.season, round=args.round,
            )  # fmt: skip
            return 0

        if not args.skip_ready_check:
            import race_ready

            verdict = race_ready.check(args.season, args.round)
            log_event(
                "race_ready" if verdict.ready else "race_not_ready",
                f"[collect] {verdict.reason}",
                severity="INFO",
                **verdict.as_dict(),
            )
            if not verdict.ready:
                return 0  # not an error: "not yet" is the usual answer

        shared = {"DATA_ROOT": str(data_root), "PYTHONUNBUFFERED": "1"}
        raw_marker = data_root / "raw" / RAW_VERSION / "event" / f"{args.season}_{args.round:02d}.parquet"

        # 1. collect. `event` is written last, so its presence means the race is complete.
        run(
            "collect",
            [python, str(REPO / "src" / "data-collector" / "collect_openf1.py")],
            {**shared, "DATA_VERSION": RAW_VERSION,
             "OPENF1_SEASONS": str(args.season), "OPENF1_ROUNDS": f"{args.round}-{args.round}"},
        )  # fmt: skip
        if not raw_marker.exists():
            raise RuntimeError(
                f"collect reported success but {raw_marker} is missing, so the race was not saved. "
                "OpenF1 may not carry it, or it is not a championship round in Ergast."
            )

        # 2. process into the staging table for this collector's era.
        run(
            "process",
            [python, str(REPO / "src" / "data-processor" / "process_inrace.py")],
            {**shared, "DATA_VERSION": RAW_VERSION},
        )
        if want not in races_in(staged):
            raise RuntimeError(
                f"process reported success but {args.season} round {args.round} is not in {staged}. "
                "The processor excluded it - read its step_done line for the reason - and a race "
                "it refuses is not a race to train on."
            )

        # 3. merge into the table the models actually read.
        run(
            "merge",
            [python, str(REPO / "scripts" / "merge_processed.py"),
             "--out", str(data_root / "processed" / MERGED_VERSION),
             str(data_root / "processed" / LEGACY_VERSION), str(data_root / "processed" / RAW_VERSION)],
            shared,
        )  # fmt: skip
        if want not in races_in(merged):
            raise RuntimeError(f"merge reported success but {args.season} round {args.round} is not in {merged}")

        total = len(races_in(merged))
        log_event(
            "race_added",
            f"[collect] {args.season} round {args.round} is in the training table; {total} races total",
            season=args.season, round=args.round, racesTotal=total,
        )  # fmt: skip

        if args.push:
            run("dvc add", ["dvc", "add", "data/raw", "data/processed"], {})
            run("dvc push", ["dvc", "push"], {})

        step.update(racesTotal=total, pushed=bool(args.push))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
