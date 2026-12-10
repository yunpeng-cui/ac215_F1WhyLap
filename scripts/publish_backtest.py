"""Add a held-out backtest to the released bundle it extends, locally and reversibly.

`backtest_job.py` leaves `predictions.parquet` and `run.json` in a bucket. Those are not servable
on their own - the backtest keeps only the columns a metric needs, so there is no driver code,
team, tyre or gap in them and the replay draws all four. `export_inrace_artifact.build` is the
step that joins them back onto the processed table, and it is called here rather than
reimplemented: it already decides that the join is inner on purpose, that a scored row with no
match means the two sources disagree about what the race was, and that `split` comes from the
run's own period.

What is left for this script is the merge: a released bundle holds the validation period, this
adds the test period beside it, and nothing may be lost or doubled in between.

Local and not a job, because the result is a DVC pointer in a commit - the mechanism by which
what the service serves changes only through a person's diff.

It refuses rather than merges when either of two things is true, both of which would otherwise
produce a plausible file:

  * **the two sets share a (Season, Round).** Validation is 2024 and test is 2025-2026, so an
    overlap means one of them is not the period its name claims, and the API would be handed two
    probabilities for the same lap with no rule for choosing between them.
  * **the columns differ.** This is what caught the first attempt: raw backtest output has 11
    columns and a served bundle has 21, so merging them directly would have written nulls into
    every display field for 43 races.

`metrics.json` already keys on period, so the test numbers go in beside the validation ones
rather than over them. The manifest's `rows` and `races` are updated to describe the file,
because that is what they are for: `checks.py` compares them with the parquet it has just read
and reports the artifact failed when they disagree. Leaving them at the released validation
values - which is what this did first - deployed a service whose own integrity check called all
three models broken while they served correctly. The `periods` list carries the per-period
breakdown those fields used to imply.

    python scripts/publish_backtest.py --model condlogit \\
        --from gs://ac215-f1whylap-data/backtests/test/condlogit

**Adding races to a period that is already served** (``--only-new``): the weekly loop keeps
collecting, so a rerun of the test period covers every race the bundle has plus the new ones. The
served races are kept exactly as they are and only the races the bundle lacks are appended. Not
replaced, because their explanation packs were verified against the served probabilities to 1e-6
and the conditional logit's optimiser does not reproduce itself bit for bit (it lands within
0.025 of the served values on 2025-2026, which is not 1e-6). Before appending, every race in both
files is compared and the largest difference is printed, so a rerun that disagrees badly with what
is served is visible rather than silently ignored.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "data-processor"))

from export_inrace_artifact import build as export_artifact  # noqa: E402

ARTIFACTS = REPO / "data" / "artifacts"
ARTIFACT_NAME = "inrace-{model}-f0f1-v0.4"
RACE_KEY = ["Season", "Round"]


def fetch(prefix: str, into: Path) -> dict:
    """Bring the backtest's two files down, and hand back its run manifest."""
    import fsspec

    filesystem, path = fsspec.core.url_to_fs(prefix.rstrip("/"))
    into.mkdir(parents=True, exist_ok=True)
    for name in ("predictions.parquet", "run.json"):
        filesystem.get(f"{path}/{name}", str(into / name))
    return json.loads((into / "run.json").read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["condlogit", "lightgbm", "ebm"])
    parser.add_argument("--from", dest="source", required=True, help="gs:// prefix from backtest_job")
    parser.add_argument("--processed", default=str(REPO / "data" / "processed" / "v0.4"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--only-new", action="store_true",
        help="append only races the served bundle does not have; keep served races unchanged",
    )
    parser.add_argument(
        "--keep-metrics", action="store_true",
        help="leave metrics.json alone: the run scored only the appended races (backtest_one_race.py), "
        "so its metrics describe them, not the period",
    )
    args = parser.parse_args()

    model_id = ARTIFACT_NAME.format(model=args.model)
    bundle = ARTIFACTS / model_id
    served_path = bundle / "predictions.parquet"
    if not served_path.exists():
        raise SystemExit(f"{served_path} is not restored; run dvc pull first")

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        run = fetch(args.source, staging / "backtest")
        period = run.get("period", "test")
        print(f"{args.model}: backtest covers the {period} period")
        # The same join the released bundle was built with, into a scratch directory.
        exported = Path(export_artifact(str(staging / "backtest"), args.processed, model_id, str(staging / "out")))
        incoming = pd.read_parquet(exported / "predictions.parquet")
        served = pd.read_parquet(served_path)

        missing = set(served.columns) - set(incoming.columns)
        extra = set(incoming.columns) - set(served.columns)
        if missing or extra:
            raise SystemExit(
                f"column mismatch after export: missing {sorted(missing)}, extra {sorted(extra)}. "
                "The served bundle and this export were produced by different code."
            )

        before = set(map(tuple, served[RACE_KEY].drop_duplicates().to_numpy()))
        after = set(map(tuple, incoming[RACE_KEY].drop_duplicates().to_numpy()))
        overlap = sorted(before & after)
        if overlap and args.only_new:
            key = RACE_KEY + ["LapNumber", "DriverId"]
            both = incoming.merge(served[key + ["win_prob"]], on=key, suffixes=("", "_served"))
            drift = (both["win_prob"] - both["win_prob_served"]).abs()
            print(f"  {len(overlap)} races already served: kept as served "
                  f"(rerun differs by at most {drift.max():.2e}, median {drift.median():.2e})")  # fmt: skip
            incoming = incoming[[tuple(k) not in before for k in incoming[RACE_KEY].to_numpy()]]
            after = set(map(tuple, incoming[RACE_KEY].drop_duplicates().to_numpy()))
            if not after:
                print("  nothing new to add")
                return 0
            overlap = []
        if overlap:
            raise SystemExit(
                f"{len(overlap)} races are in both files, first {overlap[:3]}. One of them is not "
                "the period its name claims; merging would give the API two probabilities per lap."
            )

        merged = pd.concat([served, incoming], ignore_index=True)
        merged = merged.sort_values(RACE_KEY + ["LapNumber", "DriverId"]).reset_index(drop=True)

        print(f"  served   {len(served):>7} rows  {len(before):>3} races  {sorted({s for s, _ in before})}")
        print(f"  adding   {len(incoming):>7} rows  {len(after):>3} races  {sorted({s for s, _ in after})}")
        print(f"  after    {len(merged):>7} rows  {len(before | after):>3} races")
        print(f"  split    {merged['split'].value_counts().to_dict()}")

        if args.dry_run:
            print("  (dry run: nothing written)")
            return 0

        # Kept beside the file until the pointer is committed: `dvc add` rewrites in place and
        # the previous content is then only recoverable through the cache.
        backup = served_path.with_suffix(f".parquet.before-{period}")
        shutil.copy2(served_path, backup)
        merged.to_parquet(served_path, index=False)

        metrics_path = bundle / "metrics.json"
        if not args.keep_metrics:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            metrics.setdefault("metrics", {})[period] = {model_id: run["metrics"]}
            metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        manifest_path = bundle / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        periods = [p for p in manifest.get("periods", []) if p.get("period") != period]
        if not periods:
            periods = [{
                "period": manifest.get("period"),
                "races": manifest.get("races"),
                "rows": manifest.get("rows"),
            }]
        previous = next((p for p in manifest.get("periods", []) if p.get("period") == period), {})
        added = {"added": sorted(f"{s}_{r:02d}" for s, r in after)} if args.keep_metrics else {}
        periods.append({
            "period": period,
            # Counted from the merged file: with --only-new the period holds served races too
            "races": int(merged.loc[merged["split"] == period, RACE_KEY].drop_duplicates().shape[0]),
            "rows": int((merged["split"] == period).sum()),
            # With --keep-metrics the run scored only the appended races; the period's own timing
            # and fit count stay those of the run that produced its metrics
            "seconds": previous.get("seconds") if args.keep_metrics else run.get("seconds"),
            "fits": previous.get("fits") if args.keep_metrics else run.get("fits"),
            **added,
            "codeCommit": run.get("code_commit"),
            "dataRows": run.get("data_rows"),
        })
        manifest["periods"] = periods
        # Describe the file, not the release. See the module docstring.
        manifest["rows"] = int(len(merged))
        manifest["races"] = len(before | after)
        manifest["period"] = "+".join(
            str(entry["period"]) for entry in periods if entry.get("period")
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"\n  wrote {served_path}")
    print(f"  previous content at {backup} - delete it once you are satisfied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
