"""The single list of what is published, and the hashes that make it checkable.

Three models are served and the evaluation cannot separate them, so "which three" has to be one
list rather than a convention repeated in four places. Before this, the answer lived in
`live_explain.MODEL_IDS`, in the API's model registry, in whatever the frontend happened to
render, and in whichever artifact directories existed on disk - and those four drifted apart
within a day: the registry listed an EBM that had no replay artifact, so the page offered a
model it could not draw.

So this writes one file, and everything downstream reads it:

    data/artifacts/release.json

What it records per model, and why each field is here rather than inferred:

    feature set, hyperparameters, seed   what was fitted; the sweep chose these and nothing else
                                         should be able to claim the same name
    training cut, data version           what it was fitted on
    sha256 of every published file       whether what is on disk is what was measured
    available                            whether the replay artifact actually exists, so the
                                         page can grey out a model instead of failing on it
    verification                         how many published probabilities the explanations were
                                         checked against, and how many matched

The last one is the point of the exercise. "Same configuration" is not checkable; "1213 of 1213
published probabilities reproduced to 1e-6" is, and it is the difference between claiming the
explanation describes the deployed model and having shown it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "model-trainer"))

from live_explain import MODEL_IDS, PARAMS  # noqa: E402

FEATURE_SETS = ("F0", "F1")
ARTIFACT_NAME = "inrace-{model}-f0f1-v0.4"
EXPLANATION_NAME = "{season}-{round:02d}-{model}.json"
CHECKED = re.compile(r"(\d+) probabilities checked, (match|\d+ MISMATCHED)")


def digest(path: Path) -> str | None:
    if not path.exists():
        return None
    reader = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            reader.update(block)
    return reader.hexdigest()


def artifact_block(directory: Path) -> dict:
    """Every published file with its hash, so a cloud copy can be compared to this one.

    `cloudbuild.yaml` restores a fixed pair of DVC files today, which is how a model can be
    available locally and missing in the deployed service with nothing to notice it. A manifest
    that lists the files by hash makes that a check rather than a surprise.
    """
    if not directory.exists():
        return {"available": False, "path": str(directory.relative_to(ROOT)), "files": {}}
    files = {
        item.name: {"sha256": digest(item), "bytes": item.stat().st_size}
        for item in sorted(directory.iterdir())
        if item.is_file()
    }
    return {
        "available": "predictions.parquet" in files,
        "path": str(directory.relative_to(ROOT)),
        "files": files,
    }


def verification_block(path: Path) -> dict:
    """What the explanation for this model was checked against, read from its own file."""
    if not path.exists():
        return {"available": False}
    body = json.loads(path.read_text(encoding="utf-8"))
    laps = sum(len(rows) for rows in body.get("drivers", {}).values())
    return {
        "available": True,
        "path": str(path.name),
        "sha256": digest(path),
        "modelVersion": body.get("modelVersion"),
        "language": body.get("language"),
        "explanationVersion": body.get("explanationVersion"),
        "drivers": len(body.get("drivers", {})),
        "explanations": laps,
        # Read from the file rather than passed in. A count typed on a command line is a
        # number nobody re-derives: it stays at 1213 while the file underneath is regenerated
        # with 900, and the manifest goes on asserting a check that no longer happened.
        "verification": body.get("verification"),
    }


def _checks(explained: Path, override: dict | None) -> dict:
    """What the explanation file says it was checked against, unless the caller overrides it."""
    if override:
        return override
    if not explained.exists():
        return {"checked": 0, "matched": 0, "against": None}
    body = json.loads(explained.read_text(encoding="utf-8"))
    return body.get("verification") or {"checked": 0, "matched": 0, "against": None}


def build(artifacts: Path, explanations: Path, season: int, rnd: int, checks: dict) -> dict:
    models = {}
    for model_id in MODEL_IDS:
        directory = artifacts / ARTIFACT_NAME.format(model=model_id)
        explained = explanations / EXPLANATION_NAME.format(season=season, round=rnd, model=model_id)
        models[model_id] = {
            "featureSets": list(FEATURE_SETS),
            "params": PARAMS[model_id],
            "seed": 0,
            "dataVersion": "v0.4",
            "retrain": "every race (expanding window)",
            "replay": artifact_block(directory),
            "explanations": verification_block(explained),
            "verification": _checks(explained, checks.get(model_id)),
        }
    live = artifacts / "inrace-live"
    return {
        "builtAt": datetime.now(UTC).isoformat(timespec="seconds"),
        "models": list(MODEL_IDS),
        "note": (
            "All three run on F0+F1. LightGBM scored marginally better on F0+F1+F2, but the "
            "paired difference was t=+0.23 and F2 needs a circuit-history lookup at serving "
            "time. This is the deployment configuration, not three separately-tuned bests."
        ),
        "live": {
            "path": str(live.relative_to(ROOT)),
            "bundle": digest(live / "models.joblib"),
            "manifest": digest(live / "manifest.json"),
        },
        "detail": models,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=ROOT / "data" / "artifacts")
    parser.add_argument("--explanations", type=Path, required=True)
    parser.add_argument("--season", type=int, default=2024)
    parser.add_argument("--round", type=int, default=20)
    parser.add_argument(
        "--checked",
        default="{}",
        help="JSON override; by default the counts are read from each explanation file",
    )
    args = parser.parse_args()

    body = build(args.artifacts, args.explanations, args.season, args.round, json.loads(args.checked))
    out = args.artifacts / "release.json"
    out.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")

    for model_id, block in body["detail"].items():
        replay = "ready" if block["replay"]["available"] else "NO REPLAY ARTIFACT"
        explained = block["explanations"]
        said = f"{explained['explanations']} explanations" if explained["available"] else "no explanations"
        check = block["verification"]
        proven = (
            f"{check.get('matched', 0)}/{check.get('checked', 0)} probabilities reproduced"
            if check.get("checked")
            else "not verified"
        )
        print(f"  {model_id:10s} {replay:20s} {said:22s} {proven}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
