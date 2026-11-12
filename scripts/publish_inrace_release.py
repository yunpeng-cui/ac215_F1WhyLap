"""Publish the three in-race models, their explanations, and the list that names them.

`publish_artifacts.py` publishes one in-race model, copied from `DATA_ROOT/models/<version>/`
and chosen by an environment variable. That is the right shape for the model `make pipeline`
trains. It is the wrong shape for these three, which come from backtests rather than from a
training run, carry no `model.joblib` because the backtest does not keep one, and are
accompanied by explanation files that currently live outside the repository altogether.

So this is a second entry point rather than a change to that one, and it covers the whole set:

    data/artifacts/inrace-{condlogit,lightgbm,ebm}-f0f1-v0.4/   replay predictions
    data/artifacts/inrace-live/models.joblib                    the fitted live bundle
    data/artifacts/explanations/<season>-<round>-<model>.json.gz per-driver explanations
    data/artifacts/release.json                                 what all of the above is

The explanations are the reason this exists. The API reads them from
`WHYLAP_EXPLANATION_ROOT`, which defaults to a directory *outside* the repository. Locally that
works and nobody notices; deployed, the directory is not there and the page serves three empty
explanation panels with no error anywhere. Copying them in is most of the job.

This does not push. `dvc push` sends data to a shared bucket and is left to a person, who gets
the exact command printed at the end.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO / "data" / "artifacts"
EXPLANATIONS = ARTIFACTS / "explanations"
sys.path.insert(0, str(REPO / "src" / "model-trainer"))

from live_explain import MODEL_IDS  # noqa: E402

ARTIFACT_NAME = "inrace-{model}-f0f1-v0.4"
# Over this and git refuses it anyway (`check-added-large-files`, 1000 KB), so it goes to DVC.
DVC_OVER_BYTES = 900_000


def superseded(folder: Path, keep: set[str]) -> list[Path]:
    """Earlier runs of the generator that are no longer what the API serves.

    They are listed rather than globbed away because a stale explanation file is the most
    misleading thing in this set: it is the same shape as a current one, describes the same race,
    and is wrong about what the model said. Deleting by name, after printing the names, is the
    only version of this worth doing.
    """
    return sorted(p for p in folder.glob("*") if p.is_file() and p.name not in keep)


def dvc_add(path: Path) -> bool:
    """Track one file with DVC. Returns False if DVC is unavailable rather than raising: the
    copying is still worth doing, and the operator can run `dvc add` afterwards."""
    try:
        subprocess.run(
            ["uvx", "--from", "dvc-gs", "dvc", "add", str(path.relative_to(REPO))],
            cwd=REPO,
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"    dvc add failed: {detail.strip().splitlines()[-1] if detail.strip() else exc}")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--explanations-from",
        type=Path,
        required=True,
        help="where explain_race.py wrote its output (outside the repo by default)",
    )
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--round", type=int, default=20)
    parser.add_argument("--no-dvc", action="store_true", help="copy and report, track nothing")
    args = parser.parse_args()

    # Either spelling. `explain_race` writes `.json.gz` now - a pack is ~9.8 MB of JSON and
    # ~1.5 MB compressed - and packs published before that are still valid, so looking for one
    # name only would report every model as MISSING against a directory that has them all.
    wanted = set()
    for model in MODEL_IDS:
        stem = f"{args.season}-{args.round:02d}-{model}"
        found = next((f"{stem}{ext}" for ext in (".json.gz", ".json")
                      if (args.explanations_from / f"{stem}{ext}").exists()), None)
        wanted.add(found or f"{stem}.json.gz")
    EXPLANATIONS.mkdir(parents=True, exist_ok=True)

    print("explanations")
    stale = superseded(args.explanations_from, wanted)
    if stale:
        print(f"  {len(stale)} superseded file(s) in the source directory, not copied:")
        for path in stale:
            print(f"    {path.name}")
    copied = []
    for name in sorted(wanted):
        source = args.explanations_from / name
        if not source.exists():
            print(f"  MISSING {name} - run explain_race.py for that model first")
            continue
        target = EXPLANATIONS / name
        shutil.copy2(source, target)
        copied.append(target)
        print(f"  {name}  {target.stat().st_size / 1e6:.1f} MB")

    print("replay artifacts")
    tracked, untracked = [], []
    for model in MODEL_IDS:
        folder = ARTIFACTS / ARTIFACT_NAME.format(model=model)
        predictions = folder / "predictions.parquet"
        if not predictions.exists():
            print(f"  MISSING {folder.name}/predictions.parquet")
            continue
        print(f"  {folder.name}  {predictions.stat().st_size / 1e6:.1f} MB")
        (tracked if predictions.stat().st_size > DVC_OVER_BYTES else untracked).append(predictions)

    # The live bundle is deliberately git-ignored (.gitignore: data/artifacts/inrace-live/): it
    # is refitted on the laptop before each session and the cloud has no use for it, because the
    # collector does not run there. Publishing it would only be needed if live collection moved
    # to the cloud, which is a separate decision with an unanswered question in front of it
    # (whether OpenF1 serves cloud IP ranges at all).
    bundle = ARTIFACTS / "inrace-live" / "models.joblib"
    if bundle.exists():
        print(f"live bundle\n  {bundle.name}  {bundle.stat().st_size / 1e6:.1f} MB  (local only, not published)")

    big = [p for p in copied if p.stat().st_size > DVC_OVER_BYTES] + tracked
    small = [p for p in copied if p.stat().st_size <= DVC_OVER_BYTES] + untracked

    if not args.no_dvc and big:
        print(f"tracking {len(big)} file(s) with DVC")
        for path in big:
            print(f"  {path.relative_to(REPO)}")
            dvc_add(path)

    print("")
    print(f"{len(small)} file(s) small enough for git, {len(big)} for DVC")
    print("next, by hand:")
    print("  uvx --from dvc-gs dvc push          # sends the data to the bucket")
    print("  python scripts/release_manifest.py --explanations data/artifacts/explanations")
    print("  git add data/artifacts && git commit")
    print("")
    print("and the deployed service needs:")
    print("  WHYLAP_EXPLANATION_ROOT=data/artifacts/explanations")
    print("  (its default points outside the repository, where the cloud has nothing)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
