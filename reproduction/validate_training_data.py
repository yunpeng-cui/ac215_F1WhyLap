#!/usr/bin/env python3
"""Retrieve generation-pinned frozen inputs and validate model-training tables."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BUCKET = "ac215-f1whylap-data"
GCS_OBJECTS = {
    "inrace.parquet": ("processed/v0.2/inrace.parquet", 6_819_063),
    "_meta_inrace.json": ("processed/v0.2/_meta_inrace.json", 928),
    "race_quality.parquet": ("processed/v0.2/race_quality.parquet", 19_277),
}
REPORT_NAMES = (
    "input-provenance.json",
    "validation-failure.json",
    "pre-race-validation.json",
    "in-race-validation.json",
    "split-membership.json",
    "missing-values.json",
)
PRE_RACE_FILE = "prerace-v02-With dashboard/prerace_v02_clean.parquet"
PRE_RACE_REQUIRED = (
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
)
PRE_RACE_SOURCE_FEATURES = (
    "GridPosition",
    "QualiPosition",
    "QualiGapPct",
    "PitLaneStart",
    "QualiPositionMissing",
    "Q1Missing",
)
PRE_RACE_SPLITS = {
    "train": {"rows": 2038, "races": 102, "years": list(range(2018, 2023))},
    "validation": {"rows": 439, "races": 22, "years": [2023]},
    "test": {"rows": 958, "races": 48, "years": [2024, 2025]},
}
IN_RACE_SPLITS = {
    "train": {"rows": 136_033, "races": 124},
    "test": {"rows": 51_106, "races": 46},
}
EXPECTED_EXCLUSIONS = {
    (2021, 12, "only 3 of 39 laps run"),
    (2025, 6, "35% of lap rows have no tyre data"),
}


class ValidationFailure(Exception):
    """Raised when observed data does not satisfy the frozen-input contract."""


def safe_error_message(error: Exception) -> str:
    message = str(error)
    message = re.sub(r"ya29\.[A-Za-z0-9._-]+", "[REDACTED_TOKEN]", message)
    message = re.sub(
        r"(?i)(access_token|refresh_token|id_token|authorization)(\s*[:=]\s*)\S+",
        r"\1\2[REDACTED]",
        message,
    )
    return message[:1000]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for block in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def write_json_exclusive(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file_obj:
        json.dump(data, file_obj, indent=2)
        file_obj.write("\n")


def update_owned_json(path: Path, data: dict[str, Any]) -> None:
    """Update the provenance report created by this run; never create over an existing report."""
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("x", encoding="utf-8") as file_obj:
        json.dump(data, file_obj, indent=2)
        file_obj.write("\n")
        file_obj.flush()
        os.fsync(file_obj.fileno())
    os.replace(temporary, path)


def download_pinned_generation(
    bucket: Any, object_name: str, generation: int, file_obj: Any
) -> Any:
    """Download one explicit object generation with the same generation precondition."""
    pinned = bucket.blob(object_name, generation=generation)
    pinned.reload(if_generation_match=generation)
    if int(pinned.generation) != generation:
        raise ValidationFailure(
            f"Requested generation {generation} is unavailable for {pinned.name}."
        )
    pinned.download_to_file(
        file_obj,
        if_generation_match=generation,
        checksum="auto",
    )
    return pinned


def worker_main(input_dir: Path, provenance_path: Path, source_provenance_path: Path) -> int:
    """Download only the approved objects at generations recorded by a prior attempt."""
    from google.auth import default
    from google.cloud import storage

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    source_provenance = json.loads(source_provenance_path.read_text(encoding="utf-8"))
    if source_provenance.get("status") != "downloaded":
        raise ValidationFailure(
            f"Source provenance is not a successful download report: {source_provenance_path}"
        )
    source_objects = source_provenance.get("objects", {})
    if set(source_objects) != set(GCS_OBJECTS):
        raise ValidationFailure(
            f"Source provenance does not contain exactly the approved object names: {source_provenance_path}"
        )

    provenance["status"] = "reading_remote_metadata"
    provenance["metadata_check_started_utc"] = utc_now()
    provenance["source_provenance_path"] = str(source_provenance_path)
    provenance["source_attempt"] = source_provenance.get("attempt")
    update_owned_json(provenance_path, provenance)

    metadata: dict[str, dict[str, Any]] = {}
    mismatches: list[str] = []

    try:
        credentials, project = default()
        client = storage.Client(credentials=credentials, project=project)
        bucket = client.bucket(BUCKET)
        for filename, (object_name, expected_size) in GCS_OBJECTS.items():
            source_record = source_objects[filename]
            if source_record.get("uri") != f"gs://{BUCKET}/{object_name}":
                raise ValidationFailure(
                    f"Source provenance URI does not match the approved object for {filename}."
                )
            generation = source_record.get("generation")
            if not isinstance(generation, int) or generation <= 0:
                raise ValidationFailure(
                    f"Source provenance has no valid generation for gs://{BUCKET}/{object_name}."
                )

            pinned = bucket.blob(object_name, generation=generation)
            pinned.reload(if_generation_match=generation)
            if int(pinned.generation) != generation:
                raise ValidationFailure(
                    f"Requested generation {generation} is unavailable for gs://{BUCKET}/{object_name}."
                )
            size = int(pinned.size)
            fields = {
                "uri": f"gs://{BUCKET}/{object_name}",
                "object_name": object_name,
                "generation": int(generation),
                "size_bytes": size,
                "expected_observed_size_bytes": expected_size,
                "pinned_from_provenance": str(source_provenance_path),
                "metadata_retrieved_utc": utc_now(),
                "metadata": {
                    "metageneration": int(pinned.metageneration) if pinned.metageneration else None,
                    "updated": pinned.updated.isoformat() if pinned.updated else None,
                    "etag": pinned.etag,
                    "md5_hash": pinned.md5_hash,
                    "crc32c": pinned.crc32c,
                    "storage_class": pinned.storage_class,
                    "content_type": pinned.content_type,
                },
            }
            metadata[filename] = fields
            provenance["objects"] = metadata
            provenance["status"] = "reading_remote_metadata"
            update_owned_json(provenance_path, provenance)
            print(
                f"{fields['uri']}: generation={generation} size={size} "
                f"expected_size={expected_size} "
                f"md5={fields['metadata']['md5_hash']} "
                f"crc32c={fields['metadata']['crc32c']}",
                flush=True,
            )
            if size != expected_size:
                mismatches.append(
                    f"{fields['uri']} has {size} bytes; previously observed size was {expected_size} bytes"
                )

        provenance["objects"] = metadata
        if mismatches:
            provenance["status"] = "metadata_mismatch"
            provenance["failures"] = mismatches
            provenance["metadata_check_completed_utc"] = utc_now()
            update_owned_json(provenance_path, provenance)
            for mismatch in mismatches:
                print(f"STOP before download: {mismatch}", flush=True)
            return 2

        provenance["status"] = "downloading_generation_pinned_objects"
        provenance["download_started_utc"] = utc_now()
        update_owned_json(provenance_path, provenance)

        for filename, (object_name, expected_size) in GCS_OBJECTS.items():
            destination = input_dir / filename
            partial_path = destination.with_name(f"{destination.name}.partial")
            if destination.exists() or partial_path.exists():
                raise ValidationFailure(
                    f"Refusing to overwrite existing input or partial download: {destination}"
                )

            generation = metadata[filename]["generation"]
            download_started = utc_now()
            with partial_path.open("xb") as file_obj:
                download_pinned_generation(bucket, object_name, generation, file_obj)
                file_obj.flush()
                os.fsync(file_obj.fileno())

            local_size = partial_path.stat().st_size
            local_hash = sha256_file(partial_path)
            metadata[filename].update(
                {
                    "download_started_utc": download_started,
                    "download_completed_utc": utc_now(),
                    "local_partial_path": str(partial_path),
                    "local_size_bytes": local_size,
                    "local_sha256": local_hash,
                    "download_checksum": "google-cloud-storage checksum=auto",
                }
            )
            provenance["objects"] = metadata
            update_owned_json(provenance_path, provenance)

            if local_size != expected_size:
                raise ValidationFailure(
                    f"Downloaded byte count mismatch for gs://{BUCKET}/{object_name}: "
                    f"expected {expected_size}, got {local_size}; partial file preserved."
                )

            # A hard link fails rather than replacing a destination created concurrently.
            os.link(partial_path, destination)
            partial_path.unlink()
            metadata[filename]["local_path"] = str(destination)
            metadata[filename].pop("local_partial_path", None)
            provenance["objects"] = metadata
            update_owned_json(provenance_path, provenance)
            print(
                f"downloaded {destination}: bytes={local_size} sha256={local_hash} "
                f"generation={generation}",
                flush=True,
            )

        provenance["status"] = "downloaded"
        provenance["download_completed_utc"] = utc_now()
        update_owned_json(provenance_path, provenance)
        return 0
    except Exception as error:
        provenance["status"] = "download_failed"
        provenance["failure_type"] = type(error).__name__
        provenance["failure_detail"] = safe_error_message(error)
        provenance["failure_note"] = (
            "Download did not complete. Existing files and any .partial files were preserved; "
            "no credential or exception contents are recorded."
        )
        provenance["objects"] = metadata
        provenance["failure_recorded_utc"] = utc_now()
        update_owned_json(provenance_path, provenance)
        print(
            f"Generation-pinned GCS retrieval failed ({type(error).__name__}): "
            f"{safe_error_message(error)}. Partial evidence is preserved in {provenance_path}.",
            flush=True,
        )
        return 1


def check_imports(interpreter: Path, modules: tuple[str, ...]) -> tuple[bool, str]:
    code = (
        "import importlib, importlib.metadata as m; "
        f"modules={modules!r}; "
        "[importlib.import_module(name) for name in modules]; "
        "print(' '.join(f'{name}={m.version(dist)}' for name, dist in "
        "[('gcsfs','gcsfs'),('google-cloud-storage','google-cloud-storage'),"
        "('google-auth','google-auth')]))"
    )
    result = subprocess.run(
        [str(interpreter), "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0, (result.stdout + result.stderr).strip()


def preflight_packages(dvc_python: Path) -> dict[str, Any]:
    local_modules = ("numpy", "pandas", "pyarrow")
    missing_local = [
        module for module in local_modules if importlib.util.find_spec(module) is None
    ]
    if missing_local:
        raise ValidationFailure(
            f"Host Python lacks required validation packages: {missing_local}. No download was "
            "attempted. An isolated option is: "
            "uv venv /tmp/ac215-validation-b --python 3.14 && "
            "uv pip install --python /tmp/ac215-validation-b/bin/python "
            "numpy==2.5.3 pandas==2.3.3 pyarrow==26.0.0. "
            "Stop and request approval before installing."
        )

    import numpy
    import pandas
    import pyarrow

    if not dvc_python.is_file():
        raise ValidationFailure(f"Configured DVC Python interpreter is missing: {dvc_python}")

    required_gcs = ("gcsfs", "google.auth", "google.cloud.storage")
    packages_ok, package_output = check_imports(dvc_python, required_gcs)
    if not packages_ok:
        raise ValidationFailure(
            "The existing DVC Python environment lacks a required GCS package. "
            "No download was attempted. An isolated option is: "
            "uv venv /tmp/ac215-gcs-b --python 3.14 && "
            "uv pip install --python /tmp/ac215-gcs-b/bin/python "
            "gcsfs==2026.10.1 google-cloud-storage==3.17.1 google-auth==2.62.0. "
            "Stop and request approval before installing or changing the configured interpreter."
        )

    versions = {
        "validation_python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "pyarrow": pyarrow.__version__,
        "dvc_python": str(dvc_python),
        "gcs_packages": package_output,
    }
    print("Package preflight passed:", json.dumps(versions, sort_keys=True), flush=True)
    return versions


def row_count(df: Any, keys: list[str]) -> int:
    return int(df[keys].drop_duplicates().shape[0])


def source_commit(root: Path, relative_path: str) -> str:
    return git_output(root, "log", "-1", "--format=%H", "--", relative_path)


def validate_prerace(root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    import numpy as np
    import pandas as pd

    source = root / PRE_RACE_FILE
    if not source.is_file():
        raise ValidationFailure(f"Tracked pre-race training input is missing: {source}")
    git_output(root, "ls-files", "--error-unmatch", "--", PRE_RACE_FILE)

    sha256 = sha256_file(source)
    head_blob = git_output(root, "rev-parse", f"HEAD:{PRE_RACE_FILE}")
    worktree_blob = git_output(root, "hash-object", str(source))
    if worktree_blob != head_blob:
        raise ValidationFailure(
            "The pre-race input differs from its committed HEAD blob; refusing to validate "
            "a modified training input."
        )

    df = pd.read_parquet(source)
    missing_columns = sorted(set(PRE_RACE_REQUIRED) - set(df.columns))
    if missing_columns:
        raise ValidationFailure(f"Pre-race input is missing required source columns: {missing_columns}")
    if len(df) != 3435 or row_count(df, ["Season", "Round"]) != 172:
        raise ValidationFailure(
            f"Pre-race row/race count mismatch: rows={len(df)}, "
            f"races={row_count(df, ['Season', 'Round'])}; expected 3435 / 172."
        )
    if df.duplicated(["Season", "Round", "DriverId"]).any():
        raise ValidationFailure("Pre-race input contains duplicate Season/Round/DriverId keys.")
    if df[["Season", "Round", "DriverId"]].isna().any().any():
        raise ValidationFailure("Pre-race race-driver keys contain nulls.")
    if df["TeamId"].isna().any():
        raise ValidationFailure("Pre-race TeamId values are missing; historical team features would be unusable.")

    finish = pd.to_numeric(df["FinishPosition"], errors="coerce")
    if finish.isna().any() or not np.isfinite(finish.to_numpy(dtype=float)).all():
        raise ValidationFailure("Pre-race FinishPosition contains missing or non-finite targets.")
    if ((finish < 1) | (finish % 1 != 0)).any():
        raise ValidationFailure("Pre-race FinishPosition contains non-positive or non-integral targets.")
    mapped_target = np.where(finish == 1, 0, np.where(finish <= 3, 1, 2))

    split = pd.Series(index=df.index, dtype="object")
    split.loc[df["Season"].between(2018, 2022)] = "train"
    split.loc[df["Season"] == 2023] = "validation"
    split.loc[df["Season"].isin([2024, 2025])] = "test"
    if split.isna().any():
        raise ValidationFailure(
            f"Pre-race input has seasons outside the declared splits: "
            f"{sorted(map(int, df.loc[split.isna(), 'Season'].unique()))}"
        )

    split_counts: dict[str, dict[str, int]] = {}
    split_membership: dict[str, list[dict[str, int]]] = {}
    missing_by_split: dict[str, dict[str, int]] = {}
    target_values: dict[str, list[int]] = {}
    for name, expected in PRE_RACE_SPLITS.items():
        part = df.loc[split == name]
        races = row_count(part, ["Season", "Round"])
        split_counts[name] = {"rows": int(len(part)), "races": races}
        split_membership[name] = [
            {"Season": int(season), "Round": int(round_number)}
            for season, round_number in part[["Season", "Round"]]
            .drop_duplicates()
            .sort_values(["Season", "Round"])
            .itertuples(index=False, name=None)
        ]
        missing_by_split[name] = {
            column: int(part[column].isna().sum())
            for column in PRE_RACE_SOURCE_FEATURES
            if part[column].isna().any()
        }
        target_values[name] = sorted(set(map(int, mapped_target[split.to_numpy() == name])))
        if split_counts[name] != {key: expected[key] for key in ("rows", "races")}:
            raise ValidationFailure(
                f"Pre-race {name} split mismatch: {split_counts[name]}, "
                f"expected {expected['rows']} rows / {expected['races']} races."
            )

    if target_values["train"] != [0, 1, 2]:
        raise ValidationFailure(
            f"Pre-race training targets do not contain all logistic-regression classes: "
            f"{target_values['train']}."
        )

    split_report = {
        "pre_race": {
            "protocol": "Season <= 2022 train; 2023 validation; 2024-2025 test.",
            "counts": split_counts,
            "race_membership": split_membership,
        }
    }
    missing_report = {
        "pre_race": {
            "source_feature_null_counts": {
                column: int(df[column].isna().sum())
                for column in PRE_RACE_SOURCE_FEATURES
                if df[column].isna().any()
            },
            "source_feature_null_counts_by_split": missing_by_split,
            "training_handling": (
                "train_models.py applies SimpleImputer(strategy='median') before StandardScaler "
                "to model features; DriverForm3, DriverPodiumRate3, TeamForm3, and PriorRaceCount "
                "are engineered in train_models.py and are not required in this cleaned input."
            ),
        }
    }
    report = {
        "status": "passed",
        "path": str(source.relative_to(root)),
        "size_bytes": source.stat().st_size,
        "sha256": sha256,
        "tracked_by_git": True,
        "matches_HEAD_blob": True,
        "head_blob": head_blob,
        "source_commit": source_commit(root, PRE_RACE_FILE),
        "rows": int(len(df)),
        "races": row_count(df, ["Season", "Round"]),
        "unique_race_driver_keys": True,
        "required_source_columns": list(PRE_RACE_REQUIRED),
        "target": {
            "column": "FinishPosition",
            "non_null_finite_positive_integer": True,
            "mapped_classes": {"0": "winner", "1": "other podium finisher", "2": "outside podium"},
            "classes_by_split": target_values,
        },
        "split_counts": split_counts,
        "validated_utc": utc_now(),
    }
    return report, split_report, missing_report


def validate_inrace(input_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    import numpy as np
    import pandas as pd

    data_path = input_dir / "inrace.parquet"
    metadata_path = input_dir / "_meta_inrace.json"
    quality_path = input_dir / "race_quality.parquet"
    for path in (data_path, metadata_path, quality_path):
        if not path.is_file():
            raise ValidationFailure(f"Required downloaded in-race input is missing: {path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    df = pd.read_parquet(data_path)
    quality = pd.read_parquet(quality_path)
    features = metadata.get("features")
    labels = metadata.get("labels")
    categorical = metadata.get("categorical")
    if not isinstance(features, list) or not features or len(features) != len(set(features)):
        raise ValidationFailure("In-race metadata features must be a non-empty unique list.")
    if not isinstance(labels, list) or labels != ["won", "podium"]:
        raise ValidationFailure(f"Unexpected in-race labels in metadata: {labels!r}.")
    if not isinstance(categorical, list) or not set(categorical) <= set(features):
        raise ValidationFailure(
            f"In-race categorical features are not a subset of metadata features: {categorical!r}."
        )

    keys = ["Season", "Round", "DriverId", "LapNumber"]
    required = set(features + labels + keys)
    absent = sorted(required - set(df.columns))
    if absent:
        raise ValidationFailure(f"In-race parquet lacks metadata features/labels/keys: {absent}")
    if metadata.get("version") != "v0.2":
        raise ValidationFailure(f"Expected metadata version v0.2; found {metadata.get('version')!r}.")
    if len(df) != 187_139 or metadata.get("rows") != 187_139:
        raise ValidationFailure(
            f"In-race row count mismatch: parquet={len(df)}, metadata={metadata.get('rows')!r}; "
            "expected 187139."
        )
    if df[keys].isna().any().any():
        raise ValidationFailure("In-race race-driver-lap keys contain nulls.")
    if df.duplicated(keys).any():
        raise ValidationFailure("In-race input contains duplicate Season/Round/DriverId/LapNumber keys.")

    race_table = df[["Season", "Round"]].drop_duplicates()
    race_table["race_key"] = race_table["Season"] * 100 + race_table["Round"]
    race_table = race_table.sort_values("race_key").reset_index(drop=True)
    if len(race_table) != 170 or metadata.get("races_used") != 170:
        raise ValidationFailure(
            f"In-race retained-race mismatch: parquet={len(race_table)}, "
            f"metadata={metadata.get('races_used')!r}; expected 170."
        )
    if race_table["race_key"].duplicated().any():
        raise ValidationFailure("In-race Season/Round values do not produce unique chronological race keys.")

    test_race_keys = set(race_table["race_key"].tail(46))
    row_race_keys = df["Season"] * 100 + df["Round"]
    is_test = row_race_keys.isin(test_race_keys)
    split_counts = {
        "train": {
            "rows": int((~is_test).sum()),
            "races": int(len(race_table) - len(test_race_keys)),
        },
        "test": {"rows": int(is_test.sum()), "races": int(len(test_race_keys))},
    }
    if split_counts != IN_RACE_SPLITS:
        raise ValidationFailure(
            f"TEST_RACES=46 produced unexpected in-race split counts: {split_counts}; "
            f"expected {IN_RACE_SPLITS}."
        )

    label_values: dict[str, dict[str, int]] = {}
    for label in labels:
        values = pd.to_numeric(df[label], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValidationFailure(f"In-race label {label} contains missing or non-finite values.")
        if not values.isin([0, 1]).all():
            raise ValidationFailure(f"In-race label {label} contains values outside binary 0/1.")
        observed = set(map(int, values.unique()))
        if not observed <= {0, 1}:
            raise ValidationFailure(f"In-race label {label} is not binary: {sorted(observed)}.")
        label_values[label] = {str(value): int((values == value).sum()) for value in sorted(observed)}
        for split_name, split_mask in (("train", ~is_test), ("test", is_test)):
            split_observed = set(map(int, values.loc[split_mask].unique()))
            if split_observed != {0, 1}:
                raise ValidationFailure(
                    f"In-race label {label} lacks both binary values in {split_name}: "
                    f"{sorted(split_observed)}."
                )

    if len(quality) != 172 or quality[["Season", "Round"]].isna().any().any():
        raise ValidationFailure(
            f"Race-quality report must have 172 non-null race records; found {len(quality)}."
        )
    if quality.duplicated(["Season", "Round"]).any():
        raise ValidationFailure("Race-quality report contains duplicate Season/Round records.")
    if not {"excluded", "reason"} <= set(quality.columns):
        raise ValidationFailure("Race-quality report lacks excluded/reason fields.")
    excluded = quality.loc[quality["excluded"], ["Season", "Round", "reason"]]
    actual_exclusions = {
        (int(row.Season), int(row.Round), str(row.reason))
        for row in excluded.itertuples(index=False)
    }
    if actual_exclusions != EXPECTED_EXCLUSIONS:
        raise ValidationFailure(
            f"Race-quality exclusions differ from expected records: {sorted(actual_exclusions)}."
        )
    excluded_keys = {(season, round_number) for season, round_number, _ in actual_exclusions}
    input_races = set(
        map(tuple, df[["Season", "Round"]].drop_duplicates().astype(int).itertuples(index=False, name=None))
    )
    if input_races & excluded_keys:
        raise ValidationFailure(f"Excluded races are present in in-race training input: {input_races & excluded_keys}.")

    race_membership = {
        "train": [
            {"Season": int(row.Season), "Round": int(row.Round)}
            for row in race_table.iloc[:-46].itertuples(index=False)
        ],
        "test": [
            {"Season": int(row.Season), "Round": int(row.Round)}
            for row in race_table.iloc[-46:].itertuples(index=False)
        ],
        "first_test_race": {
            "Season": int(race_table.iloc[-46]["Season"]),
            "Round": int(race_table.iloc[-46]["Round"]),
        },
        "last_train_race": {
            "Season": int(race_table.iloc[-47]["Season"]),
            "Round": int(race_table.iloc[-47]["Round"]),
        },
    }
    feature_nulls = {
        feature: int(df[feature].isna().sum())
        for feature in features
        if df[feature].isna().any()
    }
    missing_report = {
        "in_race": {
            "feature_null_counts": feature_nulls,
            "training_handling": {
                "numeric_features": (
                    "SimpleImputer(strategy='median') followed by StandardScaler, "
                    "fit as part of the training pipeline."
                ),
                "categorical_features": (
                    "Converted with astype(str) before fitting, then OneHotEncoder(handle_unknown='ignore'); "
                    "missing categorical values therefore become their string representation."
                ),
            },
        }
    }
    split_membership = {
        "in_race": {
            "protocol": "TEST_RACES=46; last 46 unique Season/Round races chronologically are test.",
            "counts": split_counts,
            "race_membership": race_membership,
        }
    }
    report = {
        "status": "passed",
        "input_files": {
            filename: {
                "path": filename,
                "size_bytes": (input_dir / filename).stat().st_size,
                "sha256": sha256_file(input_dir / filename),
            }
            for filename in ("inrace.parquet", "_meta_inrace.json", "race_quality.parquet")
        },
        "metadata_version": metadata["version"],
        "rows": int(len(df)),
        "retained_races": int(len(race_table)),
        "lap_snapshots": int(df[["Season", "Round", "LapNumber"]].drop_duplicates().shape[0]),
        "features": features,
        "categorical_features": categorical,
        "labels": labels,
        "label_value_counts": label_values,
        "unique_race_driver_lap_keys": True,
        "split_counts": split_counts,
        "race_quality_records": int(len(quality)),
        "excluded_races": [
            {"Season": season, "Round": round_number, "reason": reason}
            for season, round_number, reason in sorted(actual_exclusions)
        ],
        "excluded_races_absent_from_training_input": True,
        "validated_utc": utc_now(),
    }
    return report, split_membership, missing_report


def print_existing_paths(paths: list[Path], input_files: list[Path], report_files: list[Path]) -> None:
    print("Refusing to overwrite existing run inputs or reports:")
    for path in paths:
        kind = "directory" if path.is_dir() else "file"
        size = path.stat().st_size if path.is_file() else None
        print(f"  {path}: {kind}" + (f", {size} bytes" if size is not None else ""))

    present_inputs = sum(path.exists() for path in input_files)
    present_reports = sum(path.exists() for path in report_files)
    if present_inputs == len(input_files) and present_reports == len(report_files):
        state = "complete-looking; verify existing hashes and reports before any reuse"
    elif present_inputs or present_reports:
        state = "partial; preserve it and inspect files before deciding next steps"
    else:
        state = "collision is limited to a temporary or partial path"
    print(f"Run state appears {state}. No files were changed.")
    print("To avoid overwriting evidence, inspect these files and choose a new attempt/run ID if needed.")


def run(args: argparse.Namespace) -> int:
    root = args.project_root.resolve()
    branch = git_output(root, "branch", "--show-current")
    commit = git_output(root, "rev-parse", "HEAD")
    if branch != "MS2":
        raise ValidationFailure(f"Expected branch MS2, found {branch!r}; no download was attempted.")

    run_id = args.run_id
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id) or run_id in {".", ".."}:
        raise ValidationFailure(f"Invalid run ID: {run_id!r}.")
    if args.attempt < 1:
        raise ValidationFailure("Attempt number must be a positive integer.")

    run_data_dir = root / "data" / "reproduction-runs" / run_id
    input_dir = (
        run_data_dir / "inputs"
        if args.attempt == 1
        else run_data_dir / f"attempt-{args.attempt:02d}" / "inputs"
    )
    evidence_dir = root / "docs" / "evidence" / f"reproduction-{run_id}"
    attempt_dir = evidence_dir if args.attempt == 1 else evidence_dir / f"attempt-{args.attempt:02d}"
    report_dir = evidence_dir if args.attempt <= 2 else attempt_dir
    input_names = list(GCS_OBJECTS)
    input_paths = [input_dir / name for name in input_names]
    partial_paths = [path.with_name(f"{path.name}.partial") for path in input_paths]
    provenance_path = attempt_dir / REPORT_NAMES[0]
    report_paths = [report_dir / name for name in REPORT_NAMES]

    input_dir.mkdir(parents=True, exist_ok=True)
    attempt_dir.mkdir(parents=True, exist_ok=True)
    collisions = [path for path in input_paths + partial_paths + report_paths if path.exists()]
    if collisions:
        print_existing_paths(collisions, input_paths, report_paths)
        return 2

    source_provenance_path = args.source_provenance
    if source_provenance_path is None:
        raise ValidationFailure(
            "A successful prior attempt provenance file is required to pin source generations. "
            "Pass --source-provenance; no latest-generation fallback is performed."
        )
    source_provenance_path = source_provenance_path.expanduser().resolve()
    if not source_provenance_path.is_file():
        raise ValidationFailure(
            f"Generation-pinning provenance file is missing: {source_provenance_path}. "
            "No GCS request or download was attempted."
        )

    package_versions = preflight_packages(args.dvc_python.expanduser().resolve())
    pre_report, pre_splits, pre_missing = validate_prerace(root)
    provenance = {
        "run_id": run_id,
        "attempt": args.attempt,
        "status": "starting",
        "started_utc": utc_now(),
        "project_root": str(root),
        "branch": branch,
        "commit": commit,
        "dvc_python": str(args.dvc_python.expanduser().resolve()),
        "source_provenance_path": str(source_provenance_path),
        "package_versions": package_versions,
        "objects": {},
        "note": "GCS object paths are locations; object generations identify the retrieved content generation.",
    }
    write_json_exclusive(provenance_path, provenance)

    worker = subprocess.run(
        [
            str(args.dvc_python.expanduser().resolve()),
            str(Path(__file__).resolve()),
            "--download-worker",
            "--input-dir",
            str(input_dir),
            "--provenance",
            str(provenance_path),
            "--source-provenance",
            str(source_provenance_path),
        ],
        cwd=root,
        check=False,
    )
    if worker.returncode != 0:
        print(
            f"Frozen GCS retrieval did not complete successfully "
            f"(worker exit {worker.returncode}); provenance is preserved at {provenance_path}.",
            flush=True,
        )
        return worker.returncode

    try:
        in_report, in_splits, in_missing = validate_inrace(input_dir)
    except Exception as error:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        provenance["status"] = "input_validation_failed"
        provenance["validation_failure_type"] = type(error).__name__
        provenance["validation_failure"] = str(error)
        provenance["validation_failed_utc"] = utc_now()
        update_owned_json(provenance_path, provenance)
        write_json_exclusive(
            report_dir / "validation-failure.json",
            {
                "status": "failed",
                "stage": "in-race input validation",
                "failure_type": type(error).__name__,
                "failure": safe_error_message(error),
                "recorded_utc": utc_now(),
                "inputs_preserved": True,
                "provenance_path": str(provenance_path.relative_to(root)),
            },
        )
        print(
            f"Input validation failed ({type(error).__name__}): {error}\n"
            f"Downloaded inputs and provenance were preserved; see "
            f"{report_dir / 'validation-failure.json'}.",
            file=sys.stderr,
        )
        return 1
    split_report = {
        "run_id": run_id,
        "attempt": args.attempt,
        "branch": branch,
        "commit": commit,
        **pre_splits,
        **in_splits,
    }
    missing_report = {
        "run_id": run_id,
        "attempt": args.attempt,
        "branch": branch,
        "commit": commit,
        **pre_missing,
        **in_missing,
    }
    reports = {
        report_dir / "pre-race-validation.json": pre_report,
        report_dir / "in-race-validation.json": in_report,
        report_dir / "split-membership.json": split_report,
        report_dir / "missing-values.json": missing_report,
    }
    for path, report in reports.items():
        write_json_exclusive(path, report)

    print("\n=== Checkpoint B validation summary ===")
    print(f"run_id: {run_id}")
    print(f"attempt: {args.attempt}")
    print(f"branch/commit: {branch} {commit}")
    print(
        f"pre-race: {pre_report['path']} | {pre_report['size_bytes']} bytes | "
        f"sha256={pre_report['sha256']}"
    )
    print(
        f"pre-race counts: rows={pre_report['rows']} races={pre_report['races']} "
        f"splits={json.dumps(pre_report['split_counts'], sort_keys=True)}"
    )
    for filename in GCS_OBJECTS:
        record = json.loads(provenance_path.read_text(encoding="utf-8"))["objects"][filename]
        print(
            f"in-race: {record['uri']} -> {record['local_path']} | "
            f"generation={record['generation']} bytes={record['size_bytes']} "
            f"sha256={record['local_sha256']}"
        )
    print(
        f"in-race counts: rows={in_report['rows']} races={in_report['retained_races']} "
        f"snapshots={in_report['lap_snapshots']} "
        f"splits={json.dumps(in_report['split_counts'], sort_keys=True)}"
    )
    print("validation: PASSED")
    for path in [provenance_path, *reports]:
        print(f"report: {path.relative_to(root)}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        default=os.environ.get("REPRO_RUN_ID", "20261020T040920Z"),
        help="Run identifier; defaults to the approved current run or REPRO_RUN_ID.",
    )
    parser.add_argument(
        "--attempt",
        type=int,
        default=1,
        help="Evidence attempt number within the same run ID; later attempts use attempt-NN/.",
    )
    parser.add_argument(
        "--source-provenance",
        type=Path,
        help="Successful prior retrieval report whose exact GCS generations must be reused.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project checkout root (default: current directory).",
    )
    parser.add_argument(
        "--dvc-python",
        type=Path,
        default=Path.home() / ".local/share/whylap-tools/dvc/bin/python",
        help="Existing Python environment used only for ADC-backed GCS access.",
    )
    parser.add_argument("--download-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--input-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--provenance", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.download_worker:
        if args.input_dir is None or args.provenance is None or args.source_provenance is None:
            parser.error("download-worker mode requires --input-dir, --provenance, and --source-provenance")
    return args


def main() -> int:
    args = parse_args()
    if args.download_worker:
        return worker_main(args.input_dir, args.provenance, args.source_provenance)
    try:
        return run(args)
    except ValidationFailure as error:
        print(f"VALIDATION FAILED: {error}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        print(
            f"VALIDATION FAILED: required Git inspection exited with status {error.returncode}.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
