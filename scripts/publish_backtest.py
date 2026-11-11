"""Merge a held-out backtest into the released bundle it extends, locally and reversibly.

`backtest_job.py` leaves `predictions.parquet` and `run.json` in the bucket. This brings those
rows into `data/artifacts/inrace-<model>-f0f1-v0.4/predictions.parquet`, which is the file the
API serves, so Replay can offer the seasons they cover.

It is a local script and not a job on purpose. The result is a DVC pointer in a commit, and the
point of that - stated in `docs/AUTO_RETRAIN.md` section 5 and again in `deploy/README.md` - is
that what the service serves changes only through a person's diff. Nothing here pushes.

What it checks before writing anything, because each of these has a quiet failure mode:

  * **the two sets must not overlap.** Validation is 2024 and test is 2025-2026, so a shared
    (Season, Round) means one of the files is not what its name says, and concatenating would
    leave the API with two probabilities for the same lap and no rule for choosing.
  * **the columns must match.** A backtest run from different code can produce a column the
    served file does not have, and the resulting parquet would carry nulls the API never expects.
  * **`split` must say which period a row came from.** The column already exists and currently
    reads `validation` throughout; it is how anyone looking at the file later can tell the
    evaluated-once rows from the tuned-on ones.

`metrics.json` is deliberately left alone. It reports validation, and the test numbers belong in
the experiment record as a separate measurement, not as a replacement that quietly makes the two
look like one continuous evaluation.

    python scripts/publish_backtest.py --model condlogit \\
        --from gs://ac215-f1whylap-data/backtests/test/condlogit
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO / "data" / "artifacts"
ARTIFACT_NAME = "inrace-{model}-f0f1-v0.4"
RACE_KEY = ["Season", "Round"]


def read_remote(prefix: str, name: str) -> Path:
    """Fetch one file out of the backtest's staging prefix into a scratch copy."""
    import fsspec

    filesystem, path = fsspec.core.url_to_fs(prefix.rstrip("/"))
    local = REPO / ".staging-backtest" / name
    local.parent.mkdir(parents=True, exist_ok=True)
    filesystem.get(f"{path}/{name}", str(local))
    return local


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["condlogit", "lightgbm", "ebm"])
    parser.add_argument("--from", dest="source", required=True, help="gs:// prefix from backtest_job")
    parser.add_argument("--period", default="test", help="the value written into the split column")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    bundle = ARTIFACTS / ARTIFACT_NAME.format(model=args.model)
    served = bundle / "predictions.parquet"
    if not served.exists():
        raise SystemExit(f"{served} is not restored; run dvc pull first")

    existing = pd.read_parquet(served)
    incoming = pd.read_parquet(read_remote(args.source, "predictions.parquet"))
    run = json.loads(read_remote(args.source, "run.json").read_text(encoding="utf-8"))

    missing = set(existing.columns) - set(incoming.columns)
    extra = set(incoming.columns) - set(existing.columns)
    if missing or extra:
        raise SystemExit(
            f"column mismatch: the backtest is missing {sorted(missing)} and adds {sorted(extra)}. "
            "These two files were produced by different code; merging them would hand the API a "
            "table with columns it does not expect."
        )

    before = set(map(tuple, existing[RACE_KEY].drop_duplicates().to_numpy()))
    after = set(map(tuple, incoming[RACE_KEY].drop_duplicates().to_numpy()))
    overlap = sorted(before & after)
    if overlap:
        raise SystemExit(
            f"{len(overlap)} races are in both files, first {overlap[:3]}. One of them is not the "
            "period its name claims; concatenating would give the API two probabilities per lap."
        )

    incoming = incoming.copy()
    incoming["split"] = args.period
    merged = pd.concat([existing, incoming], ignore_index=True)
    merged = merged.sort_values(RACE_KEY + ["LapNumber", "DriverId"]).reset_index(drop=True)

    print(f"{args.model}:")
    print(f"  served now   {len(existing):>7} rows  {len(before):>3} races  {sorted({s for s, _ in before})}")
    print(f"  adding       {len(incoming):>7} rows  {len(after):>3} races  {sorted({s for s, _ in after})}")
    print(f"  after        {len(merged):>7} rows  {len(before | after):>3} races")
    print(f"  split column {merged['split'].value_counts().to_dict()}")
    print(f"  backtest ran {run.get('fits')} retrains in {run.get('seconds')}s at commit {run.get('code_commit')}")

    if args.dry_run:
        print("\n(dry run: nothing written)")
        return 0

    # A copy of what was there, next to it, until the pointer is committed. `dvc add` rewrites the
    # file in place and the previous content is only recoverable through the cache.
    backup = served.with_suffix(".parquet.before-" + args.period)
    shutil.copy2(served, backup)
    merged.to_parquet(served, index=False)

    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    periods = manifest.get("periods") or [{"period": manifest.get("period"), "races": manifest.get("races"), "rows": manifest.get("rows")}]
    periods = [p for p in periods if p.get("period") != args.period]
    periods.append({
        "period": args.period,
        "races": len(after),
        "rows": int(len(incoming)),
        "seconds": run.get("seconds"),
        "fits": run.get("fits"),
        "codeCommit": run.get("code_commit"),
        "metrics": run.get("metrics"),
    })
    manifest["periods"] = periods
    # `period`, `races` and `rows` stay as they were: they describe the validation run this
    # bundle was released from, and other things read them. The added list is what says the file
    # now holds more than that.
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"\nwrote {served}")
    print(f"previous content kept at {backup} until you are satisfied; delete it before committing")
    print("\nnext:")
    print(f"  uvx --python 3.12 --from dvc-gs dvc add {served.relative_to(REPO).as_posix()}")
    print("  uvx --python 3.12 --from dvc-gs dvc push")
    print(f"  git add {bundle.relative_to(REPO).as_posix()} && git commit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
