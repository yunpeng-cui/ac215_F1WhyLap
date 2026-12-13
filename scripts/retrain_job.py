"""Refit the three live models in a job, when a race has finished and its data has settled.

This is the cloud half of `docs/design/AUTO_RETRAIN.md`. It is deliberately thin: the fit it performs is
`live_runner.fit`, imported, not reimplemented. The laptop and the job therefore produce the same
artifact from the same code, which is the whole of ADR-012 - a second implementation of the fit
is how a live model starts quietly disagreeing with its own evaluation.

What this adds around that call is the three things a job needs and an interactive run does not:

  * **a reason to run at all** - the race must be over *and settled*, which is not the same thing
    (see `--require-race`, and section 1 of the design: 2024 round 14's winner changed hours after
    the flag, when Russell was disqualified);
  * **a tripwire** before anything is published, described honestly below;
  * **one JSON line per step**, so the run is searchable next to everything else in Cloud Logging
    rather than being a wall of text somebody has to read.

## What the tripwire is, and what it is not

After fitting, the new bundle is scored on a **fixed** period - 2024, 24 races - and compared with
the bundle it would replace, scored the same way. Publication is refused if the score worsens by
more than `REGRESSION` relative.

**This is not a measure of how good the model is, and it must never be quoted as one.** The new
bundle was fitted on every race before the next one, which includes all of 2024, so it is being
scored in-sample. So is the incumbent. Both numbers are optimistic by an unknown amount and
neither is an estimate of anything.

What the comparison *is* good for is detecting that the pipeline broke. A changed column, a bad
join, a corrupted parquet, a feature that silently became all-null - each of those craters even an
in-sample score, and that is the failure this catches. One extra race out of ~190 should move the
number very little; a large move means something upstream is wrong and a person should look.

The honest alternative - holding out the newest race and scoring on it - is one race, which is far
too noisy to gate on, and it would also spend the newest race on measurement instead of training.

## The floor, beside the tripwire

The tripwire is relative, so it says nothing when there is no incumbent and cannot notice a bundle
that was already bad. The **floor** is absolute, against the leader rule ("the car in P1 now
wins") on the same 2024 period: every model's all-laps win Brier must beat it, and the primary
model's must also beat it over the closing quarter of each race (`RaceProgress > LATE_STAGE`) -
the late-race gate the sweep used to pick the configuration (`sweep.py`). See `floor_check`. It is also
in-sample, so passing it is a minimum, not a claim; failing it means the bundle is not worth
publishing whatever else is true. Both must pass; `gate.json` records each separately.

**The evaluation period is fixed on purpose and this job will not widen it.** Extending the
backtest to cover a newly finished race means *evaluating* on 2025-2026, and the moment such a
score is looked at and acted on, those seasons stop being an unbiased estimate. That is a decision
about what the project may claim, it belongs to a person, and an automated job that quietly made
it would leave no trace that it had.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "model-trainer"))
sys.path.insert(0, str(REPO / "scripts"))

import live_explain  # noqa: E402
from pipeline_log import log_event, monitored_step  # noqa: E402

# The period the tripwire is measured on. Fixed, and not a parameter: see the module docstring.
GATE_SEASON = 2024
# Relative worsening of the all-laps win Brier that refuses a publish. A tripwire for a broken
# pipeline, not a model-selection rule - one race in ~190 should move this by far less.
REGRESSION = 0.05
# Laps past this share of race distance are the "closing quarter", where the floor is applied.
# The same cut as the sweep's late-race gate and the backtest's 75-100% stage.
LATE_STAGE = 0.75
# The model whose probability the product shows as the headline; `live_runner.PRIMARY_MODEL`,
# repeated rather than imported because live_runner pulls in sklearn at import time.
PRIMARY_MODEL = "condlogit"
SNAPSHOT = ["Season", "Round", "LapNumber"]


def earlier(frame: pd.DataFrame, season: int, rnd: int) -> pd.DataFrame:
    """Races strictly before this one - the expanding window, as one cut."""
    return frame[(frame["Season"] < season) | ((frame["Season"] == season) & (frame["Round"] < rnd))]


def race_brier(frame: pd.DataFrame, probabilities: np.ndarray) -> float:
    """Win Brier, equal-weighted by race rather than by row.

    Race-equal-weighted because a long race would otherwise count for more than a short one, and
    nothing about a race's length makes its prediction more important.
    """
    scored = pd.DataFrame(
        {
            "Season": frame["Season"].to_numpy(),
            "Round": frame["Round"].to_numpy(),
            "error": (probabilities - frame["won"].to_numpy()) ** 2,
        }
    )
    return float(scored.groupby(["Season", "Round"])["error"].mean().mean())


def predict_period(bundles: dict, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Every model's win probabilities on the gate period, and the rows they belong to."""
    period = frame[frame["Season"] == GATE_SEASON]
    if period.empty:
        raise ValueError(f"the gate period {GATE_SEASON} is not in this table; refusing to publish blind")
    ordered = period.sort_values(SNAPSHOT, kind="stable").reset_index(drop=True)
    groups = ordered.groupby(SNAPSHOT, sort=False).ngroup().to_numpy()
    live_explain.check_contiguous(groups)
    predicted = live_explain.predict_all(ordered, bundles, groups, target="won")
    return ordered, {str(m): np.asarray(p, dtype=float) for m, p in predicted.items()}


def score_bundle(bundles: dict, frame: pd.DataFrame, numeric: list[str], categorical: list[str]) -> dict[str, float]:
    """All three models on the gate period. In-sample - read the module docstring before quoting."""
    ordered, predicted = predict_period(bundles, frame)
    return {model_id: race_brier(ordered, p) for model_id, p in predicted.items()}


def leader_brier(rows: pd.DataFrame) -> float:
    """The leader rule - "the car in P1 now wins" - scored like a model.

    The naive baseline the whole in-race study is measured against (`backtest.py`, `checks.py`).
    """
    return race_brier(rows, (rows["Position"] == 1).astype(float).to_numpy())


def late_scores(ordered: pd.DataFrame, predicted: dict[str, np.ndarray]) -> tuple[dict[str, float], float]:
    """Closing-quarter win Brier of every model, and of the leader rule on the same laps.

    The closing quarter is where the leader rule is strongest, so it is the hard half of the floor.
    """
    late = (ordered["RaceProgress"] > LATE_STAGE).to_numpy()
    if not late.any():
        raise ValueError("the gate period has no closing-quarter laps; refusing to publish blind")
    rows = ordered[late].reset_index(drop=True)
    return {m: race_brier(rows, p[late]) for m, p in predicted.items()}, leader_brier(rows)


def floor_check(
    scores: dict[str, float],
    leader: float,
    late: dict[str, float],
    leader_late: float,
    primary: str = PRIMARY_MODEL,
) -> tuple[bool, list[str]]:
    """The absolute floor. Returns (ok, one line per rule and model).

    * every model, over all laps, must beat the leader rule;
    * the primary model - the one whose number the product shows - must also beat it over the
      closing quarter, the late-race gate the sweep selected its configuration with.

    Unlike the relative tripwire it needs no incumbent, so it also guards the very first bundle.
    The closing-quarter rule is on the primary model only because that is the claim the product
    makes: the LightGBM and EBM bundles are shown beside it for comparison and, measured on
    2026-12-13 on the served bundle, lose to the leader rule late in a race even in-sample
    (0.0146 and 0.0173 against 0.0105), while still beating it over all laps.
    """
    ok, lines = True, []
    for model_id in sorted(scores):
        passed = scores[model_id] < leader
        ok = ok and passed
        lines.append(
            f"{model_id}: all laps {scores[model_id]:.5f} vs leader rule {leader:.5f} "
            f"{'ok' if passed else 'BELOW FLOOR'}"
        )
    if primary not in late:
        return False, [*lines, f"{primary}: the primary model is missing from the bundle BELOW FLOOR"]
    passed = late[primary] < leader_late
    lines.append(
        f"{primary}: closing quarter {late[primary]:.5f} vs leader rule {leader_late:.5f} "
        f"{'ok' if passed else 'BELOW FLOOR'}"
    )
    return ok and passed, lines


def compare(new: dict[str, float], old: dict[str, float] | None) -> tuple[bool, list[str]]:
    """Does the new bundle pass the tripwire? Returns (ok, one line per model)."""
    if not old:
        return True, [f"{m}: {v:.5f} (no incumbent to compare against)" for m, v in sorted(new.items())]
    ok, lines = True, []
    for model_id in sorted(new):
        before = old.get(model_id)
        if before is None:
            lines.append(f"{model_id}: {new[model_id]:.5f} (new model, no incumbent)")
            continue
        # Lower Brier is better, so a positive change is a worsening.
        change = (new[model_id] - before) / before if before else 0.0
        verdict = "ok" if change <= REGRESSION else "REGRESSION"
        if change > REGRESSION:
            ok = False
        lines.append(f"{model_id}: {before:.5f} -> {new[model_id]:.5f} ({change:+.1%}) {verdict}")
    return ok, lines


def upload(local: Path, destination: str) -> None:
    """Copy the fitted bundle, and the gate that let it through, to a GCS prefix.

    Through `fsspec`/`gcsfs` rather than `gcloud storage cp`. The original one-liner assumed a
    gcloud CLI, and the image this runs in is `python:3.12-slim` with no CLI in it at all - so the
    first run that was ever asked to publish would have been the run that discovered this, which
    is the worst possible time. `gcsfs` is already present as part of `dvc[gs]` and reads the same
    application-default credentials DVC does, so this adds no dependency and no second identity.
    """
    import fsspec  # noqa: PLC0415 - only needed when something is actually published

    filesystem = fsspec.filesystem("gcs")
    prefix = destination.rstrip("/")
    for path in sorted(p for p in local.rglob("*") if p.is_file()):
        filesystem.put_file(str(path), f"{prefix}/{path.relative_to(local).as_posix()}")


def pull_processed() -> None:
    """Fetch the training table named by the DVC pointer the image ships.

    A failure here stops the run. A job that trained on whatever happened to be in the image
    would produce a plausible bundle from stale data and say nothing about it.
    """
    result = subprocess.run(["dvc", "pull", "data/processed.dvc"], cwd=REPO, capture_output=True, text=True)
    output = (result.stdout or result.stderr).strip()
    last = output.splitlines()[-1] if output else "no output"
    log_event(
        "data_pulled" if result.returncode == 0 else "data_pull_failed",
        f"[retrain] dvc pull: {last}",
        severity="INFO" if result.returncode == 0 else "ERROR",
        returncode=result.returncode,
    )
    if result.returncode != 0:
        raise SystemExit(f"dvc pull failed: {result.stderr[-500:]}")


def resolve_auto(args) -> tuple[int, int, str] | None:
    """Work out the cut from the table, or decide there is nothing to do.

    The rule is simply "train on everything that is in the table", which keeps a schedule honest
    without anyone editing a round number every fortnight. Two things are checked first.

    The newest race in the table must have **settled** - `race_ready` compares two independent
    classifications, see its docstring - because a race collected minutes after the flag can
    still have its result changed by the stewards, and a bundle fitted on the provisional order
    is wrong in a way nothing downstream would reveal.

    And if that race is already the one the published bundle was fitted before, there is nothing
    to do. Saying so and exiting 0 is the expected answer most weeks; a schedule that treated a
    quiet week as a failure would page somebody every Monday.
    """
    import race_ready

    table = Path(args.processed) / "inrace.parquet"
    if not table.exists():
        raise FileNotFoundError(f"{table} is missing; the job has no input")
    frame = pd.read_parquet(table, columns=["Season", "Round"])
    rows = frame[frame["Season"] == args.auto]
    if rows.empty:
        log_event("nothing_to_do", f"[retrain] the table holds no {args.auto} race yet", season=args.auto)
        return None
    newest = int(rows["Round"].max())

    verdict = race_ready.check(args.auto, newest)
    log_event(
        "race_ready" if verdict.ready else "race_not_ready",
        f"[retrain] newest race in the table is {args.auto} round {newest}: {verdict.reason}",
        severity="INFO",
        **verdict.as_dict(),
    )
    if not verdict.ready:
        return None

    # Nothing to do if the bundle already in place was fitted on exactly this cut. Without this a
    # weekly schedule refits an unchanged table every Monday, publishes a bundle identical to the
    # one it replaces, and burns a VM to do it - and because the tripwire compares the new fit
    # against the old one, it would report a tidy +0.0% every time and look like it was working.
    # `--refit` lifts that: when the *code* changed, the same cut fitted again is a different
    # bundle, and refitting it is the point (.github/workflows/retrain.yml).
    cut = already_trained_to(args.incumbent)
    if cut == (args.auto, newest + 1) and not getattr(args, "refit", False):
        log_event(
            "nothing_to_do",
            f"[retrain] the bundle in place was already fitted before {cut[0]} round {cut[1]}; "
            "no race has been added since",
            season=cut[0], beforeRound=cut[1],
        )  # fmt: skip
        return None
    return args.auto, newest + 1, f"{args.auto}:{newest}"


def already_trained_to(incumbent: str | None) -> tuple[int, int] | None:
    """The cut the bundle in place was fitted before, read from its own manifest.

    `live_runner.fit` records this as free text - "2026 round 19 (exclusive)" - so it is parsed
    rather than read from a field. Returning None when there is no manifest, or when it says
    something this cannot parse, means the run proceeds: refitting once too often costs a few
    cents, while skipping a refit that was needed leaves a stale model serving a race.
    """
    if not incumbent:
        return None
    path = Path(incumbent) / "manifest.json"
    if not path.exists():
        return None
    try:
        text = str(json.loads(path.read_text(encoding="utf-8"))["trainedOn"]["upTo"])
        season, rnd = re.search(r"(\d{4})\s+round\s+(\d+)", text).groups()
        return int(season), int(rnd)
    except (KeyError, ValueError, AttributeError, OSError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", required=True, help="directory holding inrace.parquet and _meta_inrace.json")
    parser.add_argument("--before-season", type=int, help="omit with --auto")
    parser.add_argument("--before-round", type=int, help="the race about to be predicted; omit with --auto")
    parser.add_argument(
        "--auto",
        type=int,
        metavar="SEASON",
        help="derive the cut from the table instead of being told it: train on everything up to "
        "and including the newest race present, having first checked that race has settled. This "
        "is what a schedule should run - a fixed round number would be wrong by the next race.",
    )
    parser.add_argument("--out", help="gs:// prefix to publish the bundle to; omitted means fit and score only")
    parser.add_argument(
        "--incumbent",
        help="directory holding the bundle this would replace, for the tripwire. Without it the "
        "comparison is skipped and the run says so rather than inventing a baseline.",
    )
    parser.add_argument(
        "--require-race",
        metavar="SEASON:ROUND",
        help="refuse to run unless this race is already in the training table. For an automatic "
        "retrain after a race, name that race: it is the one the new bundle is supposed to have "
        "learned from, and its absence is silent otherwise.",
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="with --auto, fit even if the bundle in place was already fitted on this cut. For a "
        "change to the training code, where the same data gives a different bundle.",
    )
    parser.add_argument(
        "--pull",
        action="store_true",
        help="run `dvc pull` first. The container ships the pointers, not the data: the training "
        "table changes every race weekend and the image does not.",
    )
    args = parser.parse_args()
    if not args.auto and (args.before_season is None or args.before_round is None):
        parser.error("pass --auto SEASON, or both --before-season and --before-round")

    started = time.perf_counter()
    if args.pull:
        pull_processed()
    if args.auto:
        resolved = resolve_auto(args)
        if resolved is None:
            return 0  # nothing to do today; said on its own log line, and not a failure
        args.before_season, args.before_round, args.require_race = resolved

    with monitored_step("retrain", beforeSeason=args.before_season, beforeRound=args.before_round) as step:
        meta_path = Path(args.processed) / "_meta_inrace.json"
        table_path = Path(args.processed) / "inrace.parquet"
        for path in (meta_path, table_path):
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; the job has no input")

        frame = pd.read_parquet(table_path)
        history = earlier(frame, args.before_season, args.before_round)
        races = history.groupby(["Season", "Round"]).ngroups
        newest_season = int(history.Season.max())
        newest_round = int(history[history.Season == newest_season].Round.max())
        log_event(
            "input_loaded",
            f"[retrain] {len(history):,} rows, {races} races before {args.before_season} round {args.before_round}",
            rows=len(history),
            races=races,
            newest=f"{newest_season} round {newest_round}",
        )
        if history.empty:
            raise ValueError(f"no races before {args.before_season} round {args.before_round}")

        # The whole point of an automatic retrain is that the race which just finished is now in
        # the training data. Nothing here guarantees that: `race_ready` says the *result* has
        # settled, but the table only gains the race once it has been collected, processed and
        # pushed - steps that still run on a laptop. Without this check the job would refit on an
        # unchanged table, produce a bundle identical to the one it replaces, pass its own
        # tripwire with a change of +0.0%, and publish it as "now including Mexico". Every number
        # would look right and the race would simply not be in there.
        if args.require_race:
            season_text, _, round_text = args.require_race.partition(":")
            want = (int(season_text), int(round_text))
            present = {(int(s), int(r)) for s, r in history[["Season", "Round"]].drop_duplicates().to_numpy()}
            if want not in present:
                raise RuntimeError(
                    f"{want[0]} round {want[1]} is not in {table_path}; the training table has not "
                    f"been updated since that race (newest is {newest_season} round {newest_round}). "
                    "Collect and process it, push with DVC, then run this again."
                )
            log_event(
                "required_race_present",
                f"[retrain] {want[0]} round {want[1]} is in the training table",
                season=want[0], round=want[1],
            )  # fmt: skip

        # The fit itself is live_runner's, imported rather than copied.
        import live_runner  # noqa: PLC0415 - imported late so --help works without sklearn

        with tempfile.TemporaryDirectory() as work:
            previous_dir = live_runner.MODEL_DIR
            live_runner.MODEL_DIR = work
            try:
                live_runner.fit(args.processed, args.before_season, args.before_round)
            finally:
                live_runner.MODEL_DIR = previous_dir

            bundles = live_explain.load_bundles(work)
            manifest = json.loads((Path(work) / "manifest.json").read_text(encoding="utf-8"))
            numeric, categorical = manifest["numeric"], manifest["categorical"]

            ordered, predicted = predict_period(bundles, history)
            new_scores = {m: race_brier(ordered, p) for m, p in predicted.items()}
            new_late, leader_late = late_scores(ordered, predicted)
            old_scores = None
            if args.incumbent and Path(args.incumbent).exists():
                old_scores = score_bundle(live_explain.load_bundles(args.incumbent), history, numeric, categorical)

            regression_ok, regression_lines = compare(new_scores, old_scores)
            leader_all = leader_brier(ordered)
            floor_ok, floor_lines = floor_check(new_scores, leader_all, new_late, leader_late)
            ok = regression_ok and floor_ok
            lines = regression_lines + floor_lines
            for line in lines:
                log_event("gate", f"[retrain] {line}", severity="INFO" if ok else "ERROR", inSample=True)
            # Said on every run, not only when someone asks: this number is in-sample and is a
            # tripwire for a broken pipeline, never a measure of the model.
            log_event(
                "gate_done",
                f"[retrain] tripwire {'passed' if ok else 'FAILED'} on {GATE_SEASON}"
                " (in-sample, not a performance estimate)",
                severity="INFO" if ok else "ERROR",
                passed=ok,
                period=GATE_SEASON,
                inSample=True,
                newScores=new_scores,
                incumbentScores=old_scores,
                threshold=REGRESSION,
                regressionPassed=regression_ok,
                floorPassed=floor_ok,
                lateScores=new_late,
                leaderAll=leader_all,
                leaderLate=leader_late,
            )
            (Path(work) / "gate.json").write_text(
                json.dumps(
                    {
                        "period": GATE_SEASON,
                        "inSample": True,
                        "note": "a tripwire for a broken pipeline, not a performance estimate",
                        "threshold": REGRESSION,
                        "new": new_scores,
                        "incumbent": old_scores,
                        "regression": {"threshold": REGRESSION, "passed": regression_ok},
                        "floor": {
                            "rule": "every model: all-laps win Brier < leader rule; "
                            f"{PRIMARY_MODEL}: closing-quarter (RaceProgress > {LATE_STAGE}) win Brier < leader rule",
                            "leader": leader_all,
                            "late": new_late,
                            "leaderLate": leader_late,
                            "passed": floor_ok,
                        },
                        "passed": ok,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            if not ok:
                # Keep the incumbent. A silent fallback is worse than a crash, because a crash
                # gets looked at - so this fails loudly and publishes nothing.
                # RuntimeError rather than SystemExit: this is inside `monitored_step`, which
                # catches Exception, and a BaseException would slip past it and leave the step
                # unterminated in the log - a failed run that looks merely unfinished.
                failed = [name for name, passed in (("regression", regression_ok), ("floor", floor_ok)) if not passed]
                raise RuntimeError(
                    f"gate failed ({', '.join(failed)}); the incumbent bundle is kept and nothing was published"
                )

            if args.out:
                upload(Path(work), args.out.rstrip("/") + "/")
                log_event("published", f"[retrain] bundle published to {args.out}", destination=args.out)
            else:
                log_event("not_published", "[retrain] --out was not given, so nothing was published")

            step.update(rows=len(history), races=races, models=sorted(new_scores), passed=ok)
    log_event("retrain_done", f"[retrain] finished in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
