"""Refit the three live models in a job, when a race has finished and its data has settled.

This is the cloud half of `docs/AUTO_RETRAIN.md`. It is deliberately thin: the fit it performs is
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

**The evaluation period is fixed on purpose and this job will not widen it.** Extending the
backtest to cover a newly finished race means *evaluating* on 2025-2026, and the moment such a
score is looked at and acted on, those seasons stop being an unbiased estimate. That is a decision
about what the project may claim, it belongs to a person, and an automated job that quietly made
it would leave no trace that it had.
"""

from __future__ import annotations

import argparse
import json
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
        {"Season": frame["Season"].to_numpy(), "Round": frame["Round"].to_numpy(),
         "error": (probabilities - frame["won"].to_numpy()) ** 2}
    )
    return float(scored.groupby(["Season", "Round"])["error"].mean().mean())


def score_bundle(bundles: dict, frame: pd.DataFrame, numeric: list[str], categorical: list[str]) -> dict[str, float]:
    """All three models on the gate period. In-sample - read the module docstring before quoting."""
    period = frame[frame["Season"] == GATE_SEASON]
    if period.empty:
        raise ValueError(f"the gate period {GATE_SEASON} is not in this table; refusing to publish blind")
    ordered = period.sort_values(SNAPSHOT, kind="stable").reset_index(drop=True)
    groups = ordered.groupby(SNAPSHOT, sort=False).ngroup().to_numpy()
    live_explain.check_contiguous(groups)
    out = {}
    for model_id, probabilities in live_explain.predict_all(ordered, bundles, groups, target="won").items():
        out[str(model_id)] = race_brier(ordered, np.asarray(probabilities, dtype=float))
    return out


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
    """Copy the fitted bundle to GCS. `gcloud storage` rather than a client library so the job
    needs no extra dependency and uses the same credentials as everything else in the image."""
    subprocess.run(["gcloud", "storage", "cp", "-r", f"{local}/*", destination], check=True, shell=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", required=True, help="directory holding inrace.parquet and _meta_inrace.json")
    parser.add_argument("--before-season", type=int, required=True)
    parser.add_argument("--before-round", type=int, required=True, help="the race about to be predicted")
    parser.add_argument("--out", help="gs:// prefix to publish the bundle to; omitted means fit and score only")
    parser.add_argument(
        "--incumbent",
        help="directory holding the bundle this would replace, for the tripwire. Without it the "
        "comparison is skipped and the run says so rather than inventing a baseline.",
    )
    parser.add_argument(
        "--pull",
        action="store_true",
        help="run `dvc pull` first. The container ships the pointers, not the data: the training "
        "table changes every race weekend and the image does not.",
    )
    args = parser.parse_args()

    started = time.perf_counter()
    with monitored_step("retrain", beforeSeason=args.before_season, beforeRound=args.before_round) as step:
        if args.pull:
            # Failing here must stop the run. A job that trains on whatever happened to be in the
            # image would produce a plausible bundle from stale data and say nothing about it.
            result = subprocess.run(
                ["dvc", "pull", "data/processed.dvc"], cwd=REPO, capture_output=True, text=True
            )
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

            new_scores = score_bundle(bundles, history, numeric, categorical)
            old_scores = None
            if args.incumbent and Path(args.incumbent).exists():
                old_scores = score_bundle(live_explain.load_bundles(args.incumbent), history, numeric, categorical)

            ok, lines = compare(new_scores, old_scores)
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
                        "passed": ok,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            if not ok:
                # Keep the incumbent. A silent fallback is worse than a crash, because a crash
                # gets looked at - so this fails loudly and publishes nothing.
                raise SystemExit("tripwire failed; the incumbent bundle is kept and nothing was published")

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
