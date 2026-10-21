#!/usr/bin/env python3
"""Validate the restored pre-race training input without requiring engineered features."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_BYTES = 114_541
EXPECTED_SHA256 = "2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba"
KEYS = ["Season", "Round", "DriverId"]
REQUIRED_COLUMNS = [
    "Season",
    "Round",
    "DriverId",
    "TeamId",
    "GridPosition",
    "FinishPosition",
    "QualiPosition",
    "QualiGapPct",
    "PitLaneStart",
    "QualiPositionMissing",
    "Q1Missing",
]
SPLITS = {
    "train": {"seasons": list(range(2018, 2023)), "rows": 2038, "races": 102},
    "validation": {"seasons": [2023], "rows": 439, "races": 22},
    "test": {"seasons": [2024, 2025], "rows": 958, "races": 48},
}
SNAPSHOT_SOURCES = [
    "prerace-v02-With dashboard/train_models.py",
    "reproduction/validate_prerace_dvc.py",
    "reproduction/run-prerace-dvc-restore.sh",
    "reproduction/compare_results.py",
    "data/training-inputs/prerace-v02/prerace_v02_clean.parquet.dvc",
]


class ValidationFailure(Exception):
    """Raised when a restored file fails the pre-race input contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def capture_snapshot(
    root: Path,
    path: Path,
    image_id: str,
    dvc_version: str,
    remote_url: str,
) -> None:
    status = git(root, "status", "--porcelain=v1")
    diff = subprocess.run(
        ["git", "diff", "--binary", "HEAD", "--"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout
    sources: dict[str, str] = {}
    for relative in SNAPSHOT_SOURCES:
        source = root / relative
        if source.is_file():
            sources[relative] = sha256_file(source)
    snapshot: dict[str, Any] = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "commit": git(root, "rev-parse", "HEAD").strip(),
        "branch": git(root, "branch", "--show-current").strip(),
        "uncommitted_changes": status.splitlines(),
        "git_status_sha256": hashlib.sha256(status.encode()).hexdigest(),
        "tracked_diff": {
            "sha256": hashlib.sha256(diff).hexdigest(),
            "bytes": len(diff),
        },
        "source_sha256": sources,
        "dvc_version": dvc_version,
        "dvc_remote_url": remote_url,
        "prerace_image_id": image_id,
        "note": "Untracked files are listed in git status and identified by source hashes where applicable.",
    }
    with path.open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2, sort_keys=True)
        stream.write("\n")


def validate(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValidationFailure(f"Restored input does not exist: {path}")
    size = path.stat().st_size
    digest = sha256_file(path)
    if size != EXPECTED_BYTES:
        raise ValidationFailure(f"Size mismatch: expected {EXPECTED_BYTES}, observed {size}.")
    if digest != EXPECTED_SHA256:
        raise ValidationFailure(f"SHA-256 mismatch: expected {EXPECTED_SHA256}, observed {digest}.")

    frame = pd.read_parquet(path)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValidationFailure(f"Required cleaned source columns are missing: {missing_columns}")
    if len(frame) != 3435:
        raise ValidationFailure(f"Expected 3435 rows, observed {len(frame)}.")
    if frame[KEYS].isna().any().any():
        raise ValidationFailure("Season/Round/DriverId keys contain null values.")
    if frame.duplicated(KEYS).any():
        raise ValidationFailure("Season/Round/DriverId keys are not unique.")
    if frame["TeamId"].isna().any():
        raise ValidationFailure("TeamId contains nulls; required for historical team features.")

    finish = pd.to_numeric(frame["FinishPosition"], errors="coerce")
    if finish.isna().any() or not np.isfinite(finish.to_numpy(dtype=float)).all():
        raise ValidationFailure("FinishPosition contains missing or non-finite labels.")
    if ((finish < 1) | (finish % 1 != 0)).any():
        raise ValidationFailure("FinishPosition labels must be positive integers.")
    labels = np.where(finish == 1, 0, np.where(finish <= 3, 1, 2))
    split_counts: dict[str, dict[str, int]] = {}
    label_counts: dict[str, dict[str, int]] = {}
    split_membership: dict[str, list[dict[str, int]]] = {}
    for name, expected in SPLITS.items():
        mask = frame["Season"].isin(expected["seasons"])
        part = frame.loc[mask]
        race_pairs = part[["Season", "Round"]].drop_duplicates()
        observed = {"rows": int(len(part)), "races": int(len(race_pairs))}
        split_counts[name] = observed
        if observed != {"rows": expected["rows"], "races": expected["races"]}:
            raise ValidationFailure(
                f"{name} split counts mismatch: observed {observed}, "
                f"expected rows={expected['rows']} races={expected['races']}."
            )
        values = sorted(set(map(int, labels[mask.to_numpy()])))
        label_counts[name] = {
            str(value): int((labels[mask.to_numpy()] == value).sum())
            for value in values
        }
        if name == "train" and values != [0, 1, 2]:
            raise ValidationFailure(f"Training labels are not all usable classes: {values}.")
        split_membership[name] = [
            {"Season": int(season), "Round": int(round_number)}
            for season, round_number in race_pairs.sort_values(["Season", "Round"])
            .itertuples(index=False, name=None)
        ]

    assigned = sum(len(items) for items in split_membership.values())
    all_races = frame[["Season", "Round"]].drop_duplicates()
    if assigned != len(all_races) or len(all_races) != 172:
        raise ValidationFailure(
            f"Split seasons do not cover exactly 172 races: assigned={assigned}, "
            f"total={len(all_races)}."
        )

    return {
        "status": "passed",
        "input_path": str(path.resolve()),
        "size_bytes": size,
        "sha256": digest,
        "rows": int(len(frame)),
        "races": int(len(all_races)),
        "required_source_columns": REQUIRED_COLUMNS,
        "required_columns_present": True,
        "unique_non_null_season_round_driverid_keys": True,
        "team_ids_non_null": True,
        "finish_position_labels": {
            "non_null_finite_positive_integers": True,
            "mapping": {"0": "winner", "1": "other podium finisher", "2": "outside podium"},
            "classes_by_split": label_counts,
        },
        "split_protocol": "Season 2018-2022 train; 2023 validation; 2024-2025 test.",
        "split_counts": split_counts,
        "split_race_membership": split_membership,
        "validated_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--dvc-version", required=True)
    parser.add_argument("--remote-url", required=True)
    args = parser.parse_args()
    try:
        report = validate(args.input)
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        capture_snapshot(
            args.repo_root.resolve(),
            args.snapshot,
            args.image_id,
            args.dvc_version,
            args.remote_url,
        )
    except (OSError, subprocess.CalledProcessError, ValidationFailure) as error:
        print(f"B-prime validation failed: {error}", file=sys.stderr)
        return 1
    print(
        f"validation=PASSED rows={report['rows']} races={report['races']} "
        f"splits={json.dumps(report['split_counts'], sort_keys=True)}"
    )
    print(f"input_path={report['input_path']}")
    print(f"input_size_bytes={report['size_bytes']}")
    print(f"input_sha256={report['sha256']}")
    print(f"validation_report={args.report}")
    print(f"code_environment_snapshot={args.snapshot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
