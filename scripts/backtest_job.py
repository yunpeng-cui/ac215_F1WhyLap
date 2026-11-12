"""Run one expanding-window backtest in a job, and publish what it produced.

This exists to extend a released model's predictions from the validation period (2024) to the
test period (2025-2026), so Replay can offer those seasons at all. `retrain_job` deliberately
refuses to do this, and its docstring says why: widening the evaluation is "a decision about what
the project may claim, it belongs to a person, and an automated job that quietly made it would
leave no trace that it had". This job is the person's instrument, not the schedule's - nothing
calls it on a timer, and it writes the metrics it produced into its own output so the claim and
the number that justified it travel together.

Three things it adds around `backtest.py`, each because the cloud is not a laptop:

  * **the configuration comes from the published manifest, not from flags.** A test-period run is
    only comparable with the released validation run if it is the *same* configuration, and the
    way that goes wrong is somebody retyping `{"l2": 1e-05}` and getting it subtly different. The
    manifest is what was actually released, so it is the source.
  * **the pointers are synced from the bucket first.** `retrain_job.pull_processed` fetches the
    pointer the image ships, which is right for a fit that happens straight after a build and
    wrong here: the loop has been collecting races every Monday, and an image built last week
    names a table two races short. The backtest would then run, succeed, and quietly evaluate on
    less data than exists.
  * **the output is uploaded.** `backtest.py --out` writes with pathlib, and a Vertex worker's
    disk goes with the worker.

    python scripts/backtest_job.py --model condlogit --period test \\
        --out gs://ac215-f1whylap-data/backtests/test/condlogit
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "model-trainer"))
sys.path.insert(0, str(REPO / "src" / "data-collector"))
sys.path.insert(0, str(REPO / "scripts"))

from pipeline_log import log_event, monitored_step  # noqa: E402
from weekly_job import POINTER_PREFIX, put, sync_pointers  # noqa: E402

ARTIFACTS = REPO / "data" / "artifacts"
ARTIFACT_NAME = "inrace-{model}-f0f1-v0.4"
MERGED_VERSION = "v0.4"


def released_config(model: str) -> dict:
    """The configuration the released bundle for `model` was actually produced with."""
    manifest = json.loads((ARTIFACTS / ARTIFACT_NAME.format(model=model) / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    # `backtest.py` has no --era-from-season flag, so an era-weighted release could not be
    # reproduced from the CLI and this job would silently run a differently weighted model under
    # the released model's name. The three released configurations are all uniform; if that ever
    # changes this must fail rather than approximate.
    if config.get("weighting") != "uniform" and config.get("era_from_season") is not None:
        raise RuntimeError(
            f"{model} was released with weighting={config['weighting']!r} and "
            f"era_from_season={config['era_from_season']}, which backtest.py cannot be told from "
            "the command line; this job would run a different model under the same name"
        )
    return config


def backtest_command(config: dict, period: str, data: Path, out: Path) -> list[str]:
    command = [
        sys.executable, str(REPO / "src" / "model-trainer" / "backtest.py"),
        "--data", str(data), "--period", period,
        "--model", config["model"],
        "--retrain-every", str(config.get("retrain_every", 1)),
        "--weighting", config.get("weighting", "uniform"),
        "--half-life-races", str(config.get("half_life_races", 60.0)),
        "--seed", str(config.get("seed", 0)),
        "--params", json.dumps(config.get("params", {}), separators=(",", ":")),
        "--out", str(out),
    ]  # fmt: skip
    features = config.get("features") or []
    if features:
        command += ["--features", ",".join(features)]
    if not config.get("normalise_per_lap", True):
        command.append("--no-normalise")
    if config.get("use_extra"):
        command.append("--use-extra")
    return command


def pull(target: str) -> None:
    result = subprocess.run(["dvc", "pull", target], cwd=REPO, capture_output=True, text=True)
    output = (result.stdout or result.stderr).strip()
    log_event(
        "data_pulled" if result.returncode == 0 else "data_pull_failed",
        f"[backtest] dvc pull {target}: {output.splitlines()[-1] if output else 'no output'}",
        severity="INFO" if result.returncode == 0 else "ERROR",
        returncode=result.returncode,
    )
    if result.returncode != 0:
        # RuntimeError, not SystemExit: `monitored_step` catches Exception, so a BaseException
        # leaves the run with no step_failed line and it reads as one that never finished.
        raise RuntimeError(f"dvc pull {target} failed: {result.stderr[-400:]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["condlogit", "lightgbm", "ebm"])
    parser.add_argument(
        "--period", default="test", choices=["validation", "test", "pool"],
        help="'test' is 2025-2026 and is the held-out period; see the module docstring.",
    )
    parser.add_argument("--data-root", default=str(REPO / "data"))
    parser.add_argument("--out", default="", help="gs:// prefix for predictions.parquet and run.json")
    parser.add_argument(
        "--pointer-prefix", default=POINTER_PREFIX,
        help="gs:// prefix holding the pointers the weekly loop maintains. Pass an empty string "
        "to trust the pointers baked into the image, which is only right for an image built from "
        "the current table.",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the command and stop")
    args = parser.parse_args()

    started = time.perf_counter()
    with monitored_step("backtest", model=args.model, period=args.period) as step:
        config = released_config(args.model)
        log_event(
            "config_read",
            f"[backtest] {args.model} released configuration: features={config.get('features')} "
            f"params={config.get('params')} retrain_every={config.get('retrain_every')}",
            model=args.model, config=config,
        )  # fmt: skip

        if args.pointer_prefix:
            sync_pointers(args.pointer_prefix)
        data = Path(args.data_root) / "processed" / MERGED_VERSION

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "backtest"
            out.mkdir(parents=True)
            command = backtest_command(config, args.period, data, out)
            if args.dry_run:
                print(" ".join(command))
                return 0

            pull("data/processed.dvc")
            log_event("backtest_start", f"[backtest] {args.model} over the {args.period} period")
            result = subprocess.run(command, cwd=REPO)
            if result.returncode != 0:
                raise RuntimeError(f"backtest exited {result.returncode}")

            run = json.loads((out / "run.json").read_text(encoding="utf-8"))
            # Counted from the predictions themselves rather than taken from `fits`. They are the
            # same number only while retrain_every is 1, and the count that matters here is how
            # many races Replay will be able to offer.
            import pandas as pd  # noqa: PLC0415 - already a dependency of everything above

            predictions = pd.read_parquet(out / "predictions.parquet", columns=["Season", "Round"])
            races = int(predictions.groupby(["Season", "Round"]).ngroups)
            seasons = sorted(int(s) for s in predictions["Season"].unique())

            # The numbers, in the log as well as in the file. This is the record that evaluating
            # on the held-out period is supposed to leave behind, and a file in a bucket is easy
            # to regenerate differently later; a log line is timestamped and immutable.
            log_event(
                "backtest_done",
                f"[backtest] {args.model} {args.period}: {races} races over {seasons}, "
                f"{run.get('fits')} retrains in {run.get('seconds')}s",
                model=args.model, period=args.period, races=races, seasons=seasons,
                dataRows=run.get("data_rows"), fits=run.get("fits"), seconds=run.get("seconds"),
                codeCommit=run.get("code_commit"), metrics=run.get("metrics"),
            )  # fmt: skip
            step.update(races=races, fits=run.get("fits"))

            if args.out:
                # Flat: the backtest writes predictions.parquet and run.json side by side and no
                # subdirectories, so `put`'s name-only destination loses nothing here.
                put(sorted(p for p in out.rglob("*") if p.is_file()), args.out)
                log_event("published", f"[backtest] output at {args.out}", destination=args.out)
            else:
                log_event("not_published", "[backtest] --out was not given, so nothing was kept")

    log_event("backtest_job_done", f"[backtest] finished in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
