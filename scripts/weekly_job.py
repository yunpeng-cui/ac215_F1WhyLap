"""The whole weekly loop in one run: a finished race goes from OpenF1 to a fitted bundle.

Two jobs already do the halves. `collect_job` takes a chequered flag to a row in the training
table; `retrain_job` takes that table to a scored bundle. Until now the schedule pointed at the
second one alone, and that is not a loop: `retrain_job --auto` derives its cut from the table, so
with nobody running the collector it would find the same newest race every Monday, decide it had
already trained to that cut, and exit 0. A weekly job that correctly does nothing, forever.

So this runs them in order, and the order is the only thing it adds:

    collect_job --season S --round R --pull --push     OpenF1 -> raw -> processed -> v0.4 -> bucket
    retrain_job --auto S                               v0.4 -> fit -> tripwire -> candidate

## Which race

The newest round of the season whose race date has passed, taken from Ergast's calendar rather
than from a round number somebody has to edit every fortnight. It is deliberately *not* filtered
against the training table here: `collect_job` already answers "is it in there already?" and says
so on its own log line, and asking twice in two places is how the two answers start to differ.

A race on today's date is still picked. `race_ready` then refuses it with a reason naming the
hours remaining, which is the useful outcome - a run on race day that says "4.1h of 6 required"
is worth more than one that silently reaches back to the previous race.

## What it publishes, and what it does not

With `--out-prefix` the fitted bundle is copied to `<prefix>/<season>-<round>/`, which is a plain
GCS path and **not** what the deployed service reads. The service gets its bundle from
`data/artifacts/inrace-live.dvc`, whose md5 only changes in a commit - so promoting a candidate is
a person's edit with a diff and a review, exactly as section 5 of `docs/design/AUTO_RETRAIN.md` asks, and
no job here can change what the product tells a viewer.

The directory is named for the race this run was *about*, not for the cut `retrain_job` derived.
Those agree whenever the collection succeeded, which is the only case where anything is written.

## The pointers, which are not a nicety

`dvc push` uploads content addressed by md5, and the `.dvc` file is the only thing that names it.
A container that collects, pushes and exits has put a race in the bucket and destroyed the index
to it: the blobs are there and nothing can find them. So the updated `data/raw.dvc` and
`data/processed.dvc` are published too - to `--pointer-prefix` as the working copy the next run
reads, and into the candidate directory as an immutable record of what this bundle was fitted on.

Reading them back at the *start* of a run is what keeps the loop from losing races, and
`sync_pointers` has the incident that proves it. Publishing happens even on a week where the fit
decides it has nothing to do, because the collection may still have added something.

## Where this runs

In the retrain image, which is the only place all three source packages share one environment.
Both halves are launched with `sys.executable`, so whatever interpreter starts this must be able
to import the collector, the processor and the trainer. On a laptop those live in three separate
`.venv`s and this will stop at the first import; run the two halves by hand there instead.

## Exit codes

0 for both "the bundle was refitted" and "there was nothing to do today" - a quiet week is the
expected answer most Mondays, and a schedule that paged somebody for one would be turned off
within a month. Non-zero means a step failed, which is the case a person should look at.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for package in ("data-collector", "data-processor", "model-trainer"):
    path = REPO / "src" / package
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
sys.path.insert(0, str(REPO / "scripts"))

from pipeline_log import log_event, monitored_step  # noqa: E402

MERGED_VERSION = "v0.4"  # the training table both halves agree on; see collect_job
# The bundle the tripwire compares against. The image ships the pointer, not the 2.6 MB it names.
INCUMBENT_POINTER = "data/artifacts/inrace-live.dvc"
# DVC's remote is content-addressed: `dvc push` uploads blobs keyed by md5 and the `.dvc` file is
# the only thing that names them. A container that pushes and then exits has put the data in the
# bucket and thrown away the index to it. These travel with the candidate so a person can commit
# them - and so the bundle is traceable to the exact table it was fitted on, which CLAUDE.md asks
# of every model artifact.
POINTERS = ("data/raw.dvc", "data/processed.dvc")
# Where the loop keeps its own copy of those pointers between runs. See `sync_pointers`.
POINTER_PREFIX = "gs://ac215-f1whylap-data/pointers"


def finished_rounds(season: int, today: date | None = None) -> list[tuple[int, str]]:
    """(round, race date) for every round of `season` whose race date has arrived, oldest first.

    Keyed on the official calendar, for the reason `collect_openf1.ergast_rounds` documents at
    length: OpenF1's session list carries events that were dropped from the championship, so the
    nth race session is not round n and the two numberings differ by two late in 2026.

    A list rather than the newest one alone, which is what this returned until 2026 round 19 went
    missing and stayed missing. That race was refused twice on the Monday after it - correctly,
    both times: once because it had ended 1.7 hours earlier and the six-hour settling window had
    not passed, and once because OpenF1 and the official classification still disagreed about P7
    to P9 while a stewards' decision was in flight. Neither refusal is a failure; `race_ready`
    doing its job is the point of it. But the next run a week later asked only for the newest
    race, got round 20, collected it, and never looked back. A race deferred for a week was
    therefore deferred for ever, and nothing in the logs said so - both runs ended `step_done`.

    Returning every finished round makes the loop converge instead: `collect_job` already reports
    and skips a race that is in the table, so re-offering one costs a check and catches up
    anything an earlier week declined.
    """
    from collect_openf1 import ergast_rounds

    today = today or date.today()
    past = {rnd: when for when, rnd in ergast_rounds(season).items() if when <= today.isoformat()}
    return sorted(past.items())


def run(label: str, command: list[str]) -> int:
    """One half of the loop, with its output streamed rather than captured.

    Streamed on purpose: both halves already emit one JSON line per step through `pipeline_log`,
    and those lines are the record of the run in Cloud Logging. Capturing them to re-print a tail
    would turn a searchable structured log into a blob of text inside one log entry.
    """
    started = time.perf_counter()
    result = subprocess.run(command, cwd=REPO, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    log_event(
        "stage_done" if result.returncode == 0 else "stage_failed",
        f"[weekly] {label} exited {result.returncode}",
        severity="INFO" if result.returncode == 0 else "ERROR",
        stage=label,
        returncode=result.returncode,
        durationS=round(time.perf_counter() - started, 1),
    )
    return result.returncode


def put(paths: list[Path], destination: str) -> None:
    """Copy a few small files to a GCS prefix, through the gcsfs that `dvc[gs]` already brings."""
    import fsspec  # noqa: PLC0415 - only needed when something is actually published

    filesystem = fsspec.filesystem("gcs")
    for path in paths:
        filesystem.put_file(str(path), f"{destination.rstrip('/')}/{path.name}")


def sync_pointers(prefix: str) -> None:
    """Replace the image's DVC pointers with the ones the last run published.

    **This is the difference between a loop and a loop that loses data.** The image ships
    `data/raw.dvc` and `data/processed.dvc` as they were on the day it was built, and nothing
    rebuilds it when a race is collected. A run that trusts them pulls an old table, and then the
    collector rebuilds the merged table *from that old table* and pushes the result - so the
    bucket would lose every race collected since the image was built, and the run would report
    success with a race count nobody compares against anything.

    It is not hypothetical. On 2026-11-01 a cloud refit named for the 188-race table logged
    `206,875 rows, 187 races` and passed its own tripwire: the race added that morning was simply
    not in what the image's pointer named.

    These pointers really live in git, and this job cannot reach git - a container with a
    deploy key that can read the repository is a much larger thing than the problem deserves. So
    the bucket holds the loop's own copy: written at the end of every run, read at the start of
    the next, with the image's baked copies serving only as the bootstrap for the first one.

    The copy in the bucket and the copy in git can drift, and only one direction is harmless.
    Collection is append-only, so git is normally behind and catching up is a fast-forward; a
    person who collects on a laptop and commits must publish here too, or the next run reverts
    them. `deploy/README.md` says so where someone promoting a candidate will read it.
    """
    import fsspec  # noqa: PLC0415

    filesystem = fsspec.filesystem("gcs")
    for name in POINTERS:
        remote = f"{prefix.rstrip('/')}/{Path(name).name}"
        local = REPO / name
        if not filesystem.exists(remote):
            log_event(
                "pointer_bootstrap",
                f"[weekly] {remote} does not exist yet; using the pointer baked into the image",
                pointer=name, remote=remote,
            )  # fmt: skip
            continue
        before = local.read_text(encoding="utf-8") if local.exists() else ""
        filesystem.get_file(remote, str(local))
        changed = local.read_text(encoding="utf-8") != before
        log_event(
            "pointer_synced",
            f"[weekly] {name} taken from {remote}"
            + (" (it differed from the image's)" if changed else " (identical to the image's)"),
            pointer=name, remote=remote, changed=changed,
        )  # fmt: skip


def fetch_incumbent() -> bool:
    """Materialise the bundle the new fit will be compared against. True if it is there now.

    Without it `retrain_job` does the documented thing and reports "no incumbent to compare
    against" - which is to say the tripwire silently becomes a no-op, and a run with a broken
    upstream would publish a candidate and log a clean pass. So this is attempted and its outcome
    is recorded either way, rather than being left to show up as an absence in the gate lines.
    """
    target = REPO / "data" / "artifacts" / "inrace-live"
    if target.exists():
        return True
    result = subprocess.run(["dvc", "pull", INCUMBENT_POINTER], cwd=REPO, capture_output=True, text=True)
    ok = result.returncode == 0 and target.exists()
    log_event(
        "incumbent_fetched" if ok else "incumbent_missing",
        f"[weekly] incumbent bundle {'pulled' if ok else 'unavailable'}: the tripwire "
        f"{'has' if ok else 'has no'} a baseline",
        severity="INFO" if ok else "WARNING",
        pointer=INCUMBENT_POINTER,
        returncode=result.returncode,
    )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, required=True, help="the season the schedule is following")
    parser.add_argument("--data-root", default=str(REPO / "data"), help="holds raw/ and processed/")
    parser.add_argument(
        "--incumbent",
        default=str(REPO / "data" / "artifacts" / "inrace-live"),
        help="the bundle the new fit is compared against, for the tripwire",
    )
    parser.add_argument(
        "--out-prefix",
        help="gs:// prefix for the fitted bundle. A per-race directory is appended. This is a "
        "candidate location, not what the service serves - see the module docstring.",
    )
    parser.add_argument(
        "--pointer-prefix",
        default=POINTER_PREFIX,
        help="gs:// prefix holding the DVC pointers this loop maintains between runs. Pass an "
        "empty string to trust the pointers baked into the image, which is only right for a "
        "one-off run on an image built from the current table - see `sync_pointers`.",
    )
    parser.add_argument(
        "--catch-up",
        type=int,
        default=4,
        help="how many of the most recent finished races to offer the collector, oldest first. "
        "Four covers a race `race_ready` declines for a few weeks while a stewards' decision "
        "settles, which is what it is for; the ones already in the table are skipped and cost a "
        "check each. 0 offers the whole season, which is how a gap further back is filled.",
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="refit even when no race was added since the bundle in place, because the training "
        "code changed. Passed through to `retrain_job --refit`; .github/workflows/retrain.yml uses it.",
    )
    parser.add_argument(
        "--candidate-name",
        help="directory under --out-prefix for the candidate, instead of <season>-<round>. A run "
        "started by a code change names it after the commit, so it never overwrites a race's.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="say which races this would run for, and stop. Nothing is collected, fitted or pushed.",
    )
    args = parser.parse_args()
    python = sys.executable

    with monitored_step("weekly", season=args.season) as step:
        finished = finished_rounds(args.season)
        if not finished:
            log_event(
                "nothing_to_do",
                f"[weekly] no {args.season} race has taken place yet",
                season=args.season,
            )  # fmt: skip
            return 0
        # The newest `--catch-up` finished races, oldest first, rather than the newest alone.
        # `collect_job` reports and skips one that is already in the table, so the ones already
        # collected cost a check each and any race an earlier week declined is offered again.
        due = finished[-args.catch_up :] if args.catch_up > 0 else finished
        log_event(
            "races_selected",
            f"[weekly] {args.season} rounds {due[0][0]}-{due[-1][0]} are on the calendar and "
            f"have run; offering {len(due)} to the collector, oldest first",
            season=args.season, rounds=[rnd for rnd, _ in due],
            newest=due[-1][0], newestDate=due[-1][1],
        )  # fmt: skip
        if args.dry_run:
            return 0

        if args.pointer_prefix:
            sync_pointers(args.pointer_prefix)

        for rnd, when in due:
            collect = [
                python, str(REPO / "scripts" / "collect_job.py"),
                "--season", str(args.season), "--round", str(rnd),
                "--data-root", args.data_root, "--pull", "--push",
            ]  # fmt: skip
            if run(f"collect-{rnd}", collect) != 0:
                # Stop rather than retrain. The two halves are not independent: a collection that
                # failed leaves the table exactly as it was, and `retrain_job --auto` would then
                # do the honest thing and report nothing to do - a tidy pair of log lines that
                # together say the loop ran fine, for a week in which it did not run at all.
                # RuntimeError rather than SystemExit, here and below: `monitored_step` catches
                # Exception, so a BaseException exits without its step_failed line and the run
                # reads, in Cloud Logging, as one that started and never finished.
                #
                # Stopping on the first failure rather than carrying on to the newer races: they
                # are collected oldest first so that the table grows in race order, and a gap
                # punched in the middle of it is the thing this loop exists to avoid.
                raise RuntimeError(
                    f"collection failed on {args.season} round {rnd} ({when}); "
                    "not retraining on a table with a hole in it"
                )

        # Both of these happen before the fit, not after. The pointers describe what `collect_job`
        # has just pushed, and that is worth keeping whether or not the retrain then decides it
        # has nothing to do.
        pointers = [REPO / name for name in POINTERS]
        if args.pointer_prefix:
            # The working copy the next run reads. Without this the loop is open: the data is in
            # the bucket and the only index to it dies with the container.
            put(pointers, args.pointer_prefix)
            log_event(
                "pointers_published",
                f"[weekly] the pointers for the pushed data are now at {args.pointer_prefix}",
                destination=args.pointer_prefix, files=list(POINTERS),
            )  # fmt: skip

        name = args.candidate_name or f"{args.season}-{rnd:02d}"
        candidate = f"{args.out_prefix.rstrip('/')}/{name}" if args.out_prefix else None
        if candidate:
            # A second, immutable copy beside the bundle, so the candidate says for itself which
            # table it was fitted on rather than pointing at a location that keeps moving.
            put(pointers, candidate)

        fetch_incumbent()

        retrain = [
            python, str(REPO / "scripts" / "retrain_job.py"),
            "--processed", str(Path(args.data_root) / "processed" / MERGED_VERSION),
            "--auto", str(args.season),
            "--incumbent", args.incumbent,
        ]  # fmt: skip
        if candidate:
            retrain += ["--out", candidate]
        if args.refit:
            retrain.append("--refit")
        if run("retrain", retrain) != 0:
            raise RuntimeError("retrain failed; the bundle in place is unchanged")

        step.update(round=rnd, raceDate=when, published=bool(args.out_prefix))
    log_event("weekly_done", f"[weekly] {args.season} round {rnd} run finished", season=args.season, round=rnd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
