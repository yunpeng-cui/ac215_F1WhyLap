#!/usr/bin/env python3
"""Compare the recorded D/E reproduction outputs with preserved reference artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RUN_ID = "20261020T040920Z"
STARTING_COMMIT = "bcc11c7f09881b6da695efd2b059d746e005388e"
PREDICTION_RTOL = 1e-5
PREDICTION_ATOL = 1e-6
METRIC_ATOL = 1e-6
MAX_KEY_SAMPLES = 20

PRE_KEYS = ["Season", "Round", "DriverId"]
INRACE_KEYS = ["Season", "Round", "LapNumber", "DriverId"]
PRE_REQUIRED = PRE_KEYS + [
    "Split",
    "original_Position",
    "original_WinProbability",
    "original_PodiumProbability",
    "expanded_Position",
    "expanded_WinProbability",
    "expanded_PodiumProbability",
]
INRACE_REQUIRED = INRACE_KEYS + ["split", "win_prob", "podium_prob", "won", "podium"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_key_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def require_successful_stage(
    evidence_dir: Path,
    log_name: str,
    exit_name: str,
    required_log_values: dict[str, str],
    expected_exit_lines: dict[str, str],
) -> tuple[Path, dict[str, str]]:
    log_path = evidence_dir / log_name
    exit_path = evidence_dir / exit_name
    if not log_path.is_file() or not exit_path.is_file():
        raise FileNotFoundError(f"Expected successful stage log/exit record: {log_path}, {exit_path}")
    log_values = read_key_values(log_path)
    exit_text = exit_path.read_text(encoding="utf-8").strip()
    exit_values = read_key_values(exit_path)
    for key, expected in required_log_values.items():
        if log_values.get(key) != expected:
            raise ValueError(f"{log_path}: expected {key}={expected}, got {log_values.get(key)!r}")
    for key, expected in expected_exit_lines.items():
        actual = exit_text if key == "__raw__" else exit_values.get(key)
        if actual != expected:
            raise ValueError(f"{exit_path}: expected {key}={expected}, got {exit_values.get(key)!r}")
    return log_path, log_values


def find_logged_output(log_values: dict[str, str], output_field: str, log_path: Path) -> Path:
    value = log_values.get(output_field)
    if not value:
        raise ValueError(f"{log_path} does not record {output_field}")
    output = Path(value)
    if not output.is_dir():
        raise FileNotFoundError(f"Output path recorded by {log_path} does not exist: {output}")
    return output


def find_inrace_model_output(log_values: dict[str, str], log_path: Path) -> Path:
    paths = log_path.read_text(encoding="utf-8").split("new_output_paths:\n", 1)
    if len(paths) != 2:
        raise ValueError(f"{log_path} has no new_output_paths section")
    metric_paths = [
        Path(line.strip())
        for line in paths[1].splitlines()
        if line.strip().endswith("/metrics.json")
    ]
    if len(metric_paths) != 1:
        raise ValueError(f"{log_path} must record exactly one generated metrics.json path")
    model_output = metric_paths[0].parent
    expected_root = Path(log_values["host_output_directory"]).resolve()
    if model_output.resolve().parent != expected_root:
        raise ValueError(f"Recorded E metrics path is outside the logged output root: {model_output}")
    if not model_output.is_dir():
        raise FileNotFoundError(f"Recorded E model output path does not exist: {model_output}")
    return model_output


def key_tuples(frame: pd.DataFrame, keys: list[str]) -> list[tuple[Any, ...]]:
    return [tuple(row) for row in frame[keys].itertuples(index=False, name=None)]


def serial_key(key: tuple[Any, ...]) -> list[Any]:
    result = []
    for value in key:
        if isinstance(value, (np.integer,)):
            value = int(value)
        elif isinstance(value, (np.floating,)):
            value = float(value)
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        result.append(value)
    return result


def json_number(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def describe_structure(
    run: pd.DataFrame,
    reference: pd.DataFrame,
    keys: list[str],
    required: list[str],
    expected_rows: int,
    expected_races: int,
    split_column: str,
    expected_split_counts: dict[str, int],
    expected_split_races: dict[str, int],
) -> tuple[dict[str, Any], list[Any], list[Any], list[Any], list[Any]]:
    run_cols = list(run.columns)
    ref_cols = list(reference.columns)
    missing_from_run = sorted(set(ref_cols) - set(run_cols))
    extra_in_run = sorted(set(run_cols) - set(ref_cols))
    absent_required_run = sorted(set(required) - set(run_cols))
    absent_required_ref = sorted(set(required) - set(ref_cols))
    missing_key_columns = sorted(set(keys) - set(run_cols)) + sorted(
        set(keys) - set(ref_cols)
    )
    if missing_key_columns:
        report = {
            "run_rows": int(len(run)),
            "reference_rows": int(len(reference)),
            "expected_rows": expected_rows,
            "run_race_count": None,
            "reference_race_count": None,
            "expected_race_count": expected_races,
            "run_columns": run_cols,
            "reference_columns": ref_cols,
            "missing_columns_from_run": missing_from_run,
            "extra_columns_in_run": extra_in_run,
            "required_columns_missing_from_run": absent_required_run,
            "required_columns_missing_from_reference": absent_required_ref,
            "missing_key_columns": sorted(set(missing_key_columns)),
            "dtype_differences": {},
            "run_duplicate_key_count": None,
            "reference_duplicate_key_count": None,
            "run_rows_with_null_keys": None,
            "reference_rows_with_null_keys": None,
            "missing_key_count": None,
            "missing_keys": [],
            "extra_key_count": None,
            "extra_keys": [],
            "missing_race_count": None,
            "missing_races": [],
            "extra_race_count": None,
            "extra_races": [],
            "run_split_row_counts": {},
            "reference_split_row_counts": {},
            "expected_split_row_counts": expected_split_counts,
            "run_split_race_counts": {},
            "reference_split_race_counts": {},
            "expected_split_race_counts": expected_split_races,
            "split_membership_mismatch_count": None,
            "split_membership_mismatches": [],
            "compared_key_count": 0,
            "base_structural_pass": False,
            "key_sample_truncated": False,
            "comparison_limitation": "Key columns are missing; keyed comparisons cannot be performed.",
        }
        return report, [], [], [], []

    dtype_differences = {
        column: {"run": str(run[column].dtype), "reference": str(reference[column].dtype)}
        for column in sorted(set(run_cols) & set(ref_cols))
        if str(run[column].dtype) != str(reference[column].dtype)
    }
    run_dup_count = int(run.duplicated(keys).sum())
    ref_dup_count = int(reference.duplicated(keys).sum())
    key_nulls_run = int(run[keys].isna().any(axis=1).sum())
    key_nulls_ref = int(reference[keys].isna().any(axis=1).sum())
    run_valid_keys = run.loc[~run[keys].isna().any(axis=1)]
    ref_valid_keys = reference.loc[~reference[keys].isna().any(axis=1)]
    run_key_set = set(key_tuples(run_valid_keys, keys))
    ref_key_set = set(key_tuples(ref_valid_keys, keys))
    missing_keys = sorted(ref_key_set - run_key_set, key=repr)
    extra_keys = sorted(run_key_set - ref_key_set, key=repr)
    run_races = set(key_tuples(run[["Season", "Round"]].drop_duplicates(), ["Season", "Round"]))
    ref_races = set(key_tuples(reference[["Season", "Round"]].drop_duplicates(), ["Season", "Round"]))
    run_split_counts = {
        str(key): int(value)
        for key, value in run.groupby(split_column, dropna=False).size().items()
    } if split_column in run else {}
    ref_split_counts = {
        str(key): int(value)
        for key, value in reference.groupby(split_column, dropna=False).size().items()
    } if split_column in reference else {}
    split_mismatches = []
    common_keys = sorted(run_key_set & ref_key_set, key=repr)
    if split_column in run and split_column in reference:
        if not run_dup_count and not ref_dup_count and not key_nulls_run and not key_nulls_ref:
            run_splits = run.set_index(keys)[split_column]
            ref_splits = reference.set_index(keys)[split_column]
            for key in common_keys:
                run_label = run_splits.loc[key]
                ref_label = ref_splits.loc[key]
                if pd.isna(run_label) or pd.isna(ref_label) or run_label != ref_label:
                    split_mismatches.append({
                        "key": serial_key(key),
                        "run": None if pd.isna(run_label) else str(run_label),
                        "reference": None if pd.isna(ref_label) else str(ref_label),
                    })
        else:
            split_mismatches.append({
                "comparison_unavailable": "duplicate or null keys make split membership ambiguous"
            })

    run_split_races: dict[str, int] = {}
    ref_split_races: dict[str, int] = {}
    if split_column in run and {"Season", "Round"} <= set(run.columns):
        run_split_races = {
            str(label): int(count)
            for label, count in run.groupby(split_column)[["Season", "Round"]].apply(
                lambda part: part.drop_duplicates().shape[0]
            ).items()
        }
    if split_column in reference and {"Season", "Round"} <= set(reference.columns):
        ref_split_races = {
            str(label): int(count)
            for label, count in reference.groupby(split_column)[["Season", "Round"]].apply(
                lambda part: part.drop_duplicates().shape[0]
            ).items()
        }

    if run_dup_count or ref_dup_count or key_nulls_run or key_nulls_ref:
        common_keys = []
    report = {
        "run_rows": int(len(run)),
        "reference_rows": int(len(reference)),
        "expected_rows": expected_rows,
        "run_race_count": len(run_races),
        "reference_race_count": len(ref_races),
        "expected_race_count": expected_races,
        "run_columns": run_cols,
        "reference_columns": ref_cols,
        "missing_columns_from_run": missing_from_run,
        "extra_columns_in_run": extra_in_run,
        "required_columns_missing_from_run": absent_required_run,
        "required_columns_missing_from_reference": absent_required_ref,
        "dtype_differences": dtype_differences,
        "run_duplicate_key_count": run_dup_count,
        "reference_duplicate_key_count": ref_dup_count,
        "run_rows_with_null_keys": key_nulls_run,
        "reference_rows_with_null_keys": key_nulls_ref,
        "missing_key_count": len(missing_keys),
        "missing_keys": [serial_key(item) for item in missing_keys],
        "extra_key_count": len(extra_keys),
        "extra_keys": [serial_key(item) for item in extra_keys],
        "missing_race_count": len(ref_races - run_races),
        "missing_races": [serial_key(item) for item in sorted(ref_races - run_races, key=repr)],
        "extra_race_count": len(run_races - ref_races),
        "extra_races": [serial_key(item) for item in sorted(run_races - ref_races, key=repr)],
        "run_split_row_counts": run_split_counts,
        "reference_split_row_counts": ref_split_counts,
        "expected_split_row_counts": expected_split_counts,
        "run_split_race_counts": run_split_races,
        "reference_split_race_counts": ref_split_races,
        "expected_split_race_counts": expected_split_races,
        "split_membership_mismatch_count": len(split_mismatches),
        "split_membership_mismatches": split_mismatches,
        "compared_key_count": len(common_keys),
    }
    base_pass = (
        len(run) == len(reference) == expected_rows
        and len(run_races) == len(ref_races) == expected_races
        and not missing_from_run
        and not extra_in_run
        and not absent_required_run
        and not absent_required_ref
        and not dtype_differences
        and run_dup_count == ref_dup_count == 0
        and key_nulls_run == key_nulls_ref == 0
        and not missing_keys
        and not extra_keys
        and run_races == ref_races
        and run_split_counts == ref_split_counts == expected_split_counts
        and run_split_races == ref_split_races == expected_split_races
        and not split_mismatches
    )
    report["base_structural_pass"] = bool(base_pass)
    report["key_sample_truncated"] = (
        len(missing_keys) > MAX_KEY_SAMPLES
        or len(extra_keys) > MAX_KEY_SAMPLES
        or len(split_mismatches) > MAX_KEY_SAMPLES
    )
    return report, common_keys, missing_keys, extra_keys, split_mismatches


def compare_missing_patterns(
    run: pd.DataFrame,
    reference: pd.DataFrame,
    keys: list[str],
    common_keys: list[tuple[Any, ...]],
) -> dict[str, Any]:
    shared_columns = sorted((set(run.columns) & set(reference.columns)) - set(keys))
    if not common_keys:
        return {
            "shared_non_key_columns": shared_columns,
            "columns_with_pattern_mismatch": [],
            "pattern_mismatch_count": None,
            "details": [],
            "pass": False,
            "comparison_limitation": "No unambiguous common keys are available for missingness comparison.",
        }
    run_aligned = run.set_index(keys).reindex(pd.MultiIndex.from_tuples(common_keys, names=keys))
    ref_aligned = reference.set_index(keys).reindex(pd.MultiIndex.from_tuples(common_keys, names=keys))
    details = []
    for column in shared_columns:
        run_missing = run_aligned[column].isna().to_numpy()
        ref_missing = ref_aligned[column].isna().to_numpy()
        mismatches = np.flatnonzero(run_missing != ref_missing)
        if len(mismatches):
            details.append({
                "column": column,
                "run_missing_count_on_compared_keys": int(run_missing.sum()),
                "reference_missing_count_on_compared_keys": int(ref_missing.sum()),
                "pattern_mismatch_count": int(len(mismatches)),
                "sample_keys": [serial_key(common_keys[int(index)]) for index in mismatches[:MAX_KEY_SAMPLES]],
            })
    return {
        "shared_non_key_columns": shared_columns,
        "columns_with_pattern_mismatch": [item["column"] for item in details],
        "pattern_mismatch_count": sum(item["pattern_mismatch_count"] for item in details),
        "details": details,
        "pass": not details,
    }


def compare_numeric_column(
    run_values: pd.Series,
    reference_values: pd.Series,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    run_numeric = pd.to_numeric(run_values, errors="coerce").to_numpy(dtype=np.float64)
    ref_numeric = pd.to_numeric(reference_values, errors="coerce").to_numpy(dtype=np.float64)
    run_finite = np.isfinite(run_numeric)
    ref_finite = np.isfinite(ref_numeric)
    finite_pairs = run_finite & ref_finite
    abs_diff = np.abs(run_numeric[finite_pairs] - ref_numeric[finite_pairs])
    outside = np.zeros(len(run_numeric), dtype=bool)
    outside[finite_pairs] = ~np.isclose(
        run_numeric[finite_pairs], ref_numeric[finite_pairs], rtol=rtol, atol=atol, equal_nan=False
    )
    outside |= ~finite_pairs
    ref_zero_changed = finite_pairs & (ref_numeric == 0) & (run_numeric != 0)
    relative = np.zeros(len(run_numeric), dtype=np.float64)
    defined_relative = finite_pairs & (ref_numeric != 0)
    relative[defined_relative] = np.abs(run_numeric[defined_relative] - ref_numeric[defined_relative]) / np.abs(
        ref_numeric[defined_relative]
    )
    relative[finite_pairs & (ref_numeric == 0) & (run_numeric == 0)] = 0.0
    relative_values = relative[finite_pairs & ((ref_numeric != 0) | (run_numeric == 0))]
    return {
        "compared_value_count": int(len(run_numeric)),
        "finite_pair_count": int(finite_pairs.sum()),
        "run_nonfinite_count": int((~run_finite).sum()),
        "reference_nonfinite_count": int((~ref_finite).sum()),
        "max_absolute_difference": json_number(float(abs_diff.max())) if len(abs_diff) else None,
        "max_relative_difference": json_number(float(relative_values.max())) if len(relative_values) else None,
        "relative_difference_undefined_for_zero_reference_count": int(ref_zero_changed.sum()),
        "outside_tolerance_count": int(outside.sum()),
        "tolerance": {"rtol": rtol, "atol": atol},
        "pass": bool(not outside.any()),
    }


def compare_predictions(
    run: pd.DataFrame,
    reference: pd.DataFrame,
    keys: list[str],
    common_keys: list[tuple[Any, ...]],
    model_prediction_columns: dict[str, list[str]],
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if not common_keys:
        for model, columns in model_prediction_columns.items():
            result[model] = {
                "compared_row_count": 0,
                "compared_key_count": 0,
                "prediction_columns": columns,
                "column_differences": {},
                "max_absolute_difference": None,
                "max_relative_difference": None,
                "outside_tolerance_count": None,
                "nonfinite_prediction_count": None,
                "probability_bounds": {},
                "numerical_pass": False,
            }
        return result
    index = pd.MultiIndex.from_tuples(common_keys, names=keys)
    run_aligned = run.set_index(keys).reindex(index)
    ref_aligned = reference.set_index(keys).reindex(index)
    for model, columns in model_prediction_columns.items():
        details: dict[str, Any] = {}
        bounds: dict[str, Any] = {}
        for column in columns:
            if column not in run_aligned or column not in ref_aligned:
                details[column] = {"missing_from_run_or_reference": True, "pass": False}
                continue
            details[column] = compare_numeric_column(
                run_aligned[column], ref_aligned[column], rtol=rtol, atol=atol
            )
            if "probability" in column.lower() or column.lower() in {"win_prob", "podium_prob"}:
                values = pd.to_numeric(run_aligned[column], errors="coerce").to_numpy(dtype=np.float64)
                reference_values = pd.to_numeric(ref_aligned[column], errors="coerce").to_numpy(dtype=np.float64)
                finite = np.isfinite(values)
                reference_finite = np.isfinite(reference_values)
                bounds[column] = {
                    "finite_count": int(finite.sum()),
                    "nonfinite_count": int((~finite).sum()),
                    "below_zero_count": int((values[finite] < 0).sum()),
                    "above_one_count": int((values[finite] > 1).sum()),
                    "reference_finite_count": int(reference_finite.sum()),
                    "reference_nonfinite_count": int((~reference_finite).sum()),
                    "reference_below_zero_count": int((reference_values[reference_finite] < 0).sum()),
                    "reference_above_one_count": int((reference_values[reference_finite] > 1).sum()),
                    "pass": bool(
                        finite.all()
                        and (values[finite] >= 0).all()
                        and (values[finite] <= 1).all()
                        and reference_finite.all()
                        and (reference_values[reference_finite] >= 0).all()
                        and (reference_values[reference_finite] <= 1).all()
                    ),
                }
        valid_details = [item for item in details.values() if "outside_tolerance_count" in item]
        total_outside = sum(item["outside_tolerance_count"] for item in valid_details)
        abs_maxes = [item["max_absolute_difference"] for item in valid_details if item["max_absolute_difference"] is not None]
        rel_maxes = [item["max_relative_difference"] for item in valid_details if item["max_relative_difference"] is not None]
        nonfinite_count = sum(
            item["run_nonfinite_count"] + item["reference_nonfinite_count"] for item in valid_details
        )
        result[model] = {
            "compared_row_count": len(common_keys),
            "compared_key_count": len(common_keys),
            "prediction_columns": columns,
            "column_differences": details,
            "max_absolute_difference": max(abs_maxes) if abs_maxes else None,
            "max_relative_difference": max(rel_maxes) if rel_maxes else None,
            "outside_tolerance_count": total_outside,
            "nonfinite_prediction_count": nonfinite_count,
            "probability_bounds": bounds,
            "numerical_pass": (
                len(valid_details) == len(columns)
                and all(item.get("pass", False) for item in details.values())
                and all(item["pass"] for item in bounds.values())
            ),
        }
    return result


def flatten_numbers(value: Any, prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(flatten_numbers(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            flattened.update(flatten_numbers(child, f"{prefix}[{index}]"))
    elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        flattened[prefix] = float(value)
    return flattened


def compare_metrics(run_metrics: dict[str, Any], ref_metrics: dict[str, Any], section: str) -> dict[str, Any]:
    run_flat = flatten_numbers(run_metrics.get(section, {}))
    ref_flat = flatten_numbers(ref_metrics.get(section, {}))
    run_paths = set(run_flat)
    ref_paths = set(ref_flat)
    common_paths = sorted(run_paths & ref_paths)
    values = {}
    for path in common_paths:
        run_value = run_flat[path]
        ref_value = ref_flat[path]
        metric_name = path.rsplit(".", 1)[-1].lower()
        exact_count = metric_name.endswith(("rows", "races", "count"))
        difference = abs(run_value - ref_value)
        finite = math.isfinite(run_value) and math.isfinite(ref_value)
        values[path] = {
            "run": json_number(run_value),
            "reference": json_number(ref_value),
            "absolute_difference": json_number(difference),
            "tolerance": 0.0 if exact_count else METRIC_ATOL,
            "comparison": "exact" if exact_count else "absolute_tolerance",
            "pass": bool(finite and (run_value == ref_value if exact_count else difference <= METRIC_ATOL)),
            "nonfinite": not finite,
        }
    return {
        "run_numeric_metric_count": len(run_paths),
        "reference_numeric_metric_count": len(ref_paths),
        "missing_from_run": sorted(ref_paths - run_paths),
        "extra_in_run": sorted(run_paths - ref_paths),
        "shared_metric_count": len(common_paths),
        "nonfinite_shared_metric_count": sum(item["nonfinite"] for item in values.values()),
        "values": values,
        "outside_tolerance_count": sum(not item["pass"] for item in values.values()),
        "pass": run_paths == ref_paths and all(item["pass"] for item in values.values()),
    }


def runtime_metadata(
    run_metrics: dict[str, Any],
    ref_metrics: dict[str, Any],
    run_image: str,
    locked_environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_runtime = run_metrics.get("runtime") or locked_environment
    ref_runtime = ref_metrics.get("runtime")
    runtime_fields = sorted(
        set(run_runtime or {}) | set(ref_runtime or {})
    )
    runtime_differences = {
        key: {
            "run": (run_runtime or {}).get(key),
            "reference": (ref_runtime or {}).get(key),
        }
        for key in runtime_fields
        if (run_runtime or {}).get(key) != (ref_runtime or {}).get(key)
    }
    run_model_metadata = {
        key: run_metrics.get(key)
        for key in ("model", "features", "baseline_features", "protocol", "data_version")
        if key in run_metrics
    }
    ref_model_metadata = {
        key: ref_metrics.get(key)
        for key in ("model", "features", "baseline_features", "protocol", "data_version")
        if key in ref_metrics
    }
    return {
        "run_image_id": run_image,
        "run_runtime": run_runtime,
        "reference_runtime": ref_runtime,
        "runtime_field_differences": runtime_differences,
        "runtime_comparison": (
            "equal" if run_runtime == ref_runtime else "different"
        ) if run_runtime is not None and ref_runtime is not None else "not_comparable_reference_runtime_unrecorded",
        "run_model_metadata": run_model_metadata,
        "reference_model_metadata": ref_model_metadata,
        "model_metadata_differences": {
            key: {
                "run": run_model_metadata.get(key),
                "reference": ref_model_metadata.get(key),
            }
            for key in sorted(set(run_model_metadata) | set(ref_model_metadata))
            if run_model_metadata.get(key) != ref_model_metadata.get(key)
        },
    }


def file_fingerprint(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def git_evidence(repo_root: Path) -> dict[str, Any]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1"], cwd=repo_root, check=True, capture_output=True, text=True
    ).stdout
    diff = subprocess.run(
        ["git", "diff", "--binary", "HEAD", "--"], cwd=repo_root, check=True, capture_output=True
    ).stdout
    sources = [
        path
        for path in (repo_root / "reproduction").rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix in {".py", ".sh", ".toml", ".lock"}
    ] + [
        repo_root / "reproduction" / "docker" / "Dockerfile.prerace",
        repo_root / "reproduction" / "docker" / "Dockerfile.inrace",
        repo_root / "prerace-v02-With dashboard" / "train_models.py",
        repo_root / "src" / "model-trainer" / "train_inrace.py",
    ]
    source_hashes = {
        str(path.relative_to(repo_root)): sha256(path)
        for path in sources
        if path.is_file()
    }
    return {
        "starting_commit_from_checkpoint_A": STARTING_COMMIT,
        "current_head": head,
        "head_matches_starting_commit": head == STARTING_COMMIT,
        "git_status_porcelain": status.splitlines(),
        "git_status_sha256": hashlib.sha256(status.encode()).hexdigest(),
        "git_diff_head_binary_sha256": hashlib.sha256(diff).hexdigest(),
        "git_diff_head_bytes": len(diff),
        "starting_commit_evidence_path": str(
            (repo_root / "docs/evidence/reproduction-20261020T040920Z/baseline.txt").resolve()
        ),
        "source_sha256": source_hashes,
        "note": "Untracked sources are identified by source_sha256; git diff does not include untracked files.",
    }


def comparison(
    name: str,
    run_path: Path,
    ref_path: Path,
    run_metrics_path: Path,
    ref_metrics_path: Path,
    keys: list[str],
    required: list[str],
    split_col: str,
    expected_rows: int,
    expected_races: int,
    split_rows: dict[str, int],
    split_races: dict[str, int],
    model_prediction_columns: dict[str, list[str]],
    metric_section: str,
    run_image_id: str,
    locked_environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_df = pd.read_parquet(run_path)
    ref_df = pd.read_parquet(ref_path)
    run_metrics = json.loads(run_metrics_path.read_text(encoding="utf-8"))
    ref_metrics = json.loads(ref_metrics_path.read_text(encoding="utf-8"))

    structure, common_keys, _, _, _ = describe_structure(
        run_df,
        ref_df,
        keys,
        required,
        expected_rows,
        expected_races,
        split_col,
        split_rows,
        split_races,
    )
    missing_patterns = compare_missing_patterns(run_df, ref_df, keys, common_keys)
    structure["missing_value_patterns"] = missing_patterns
    structure["structural_pass"] = bool(
        structure["base_structural_pass"] and missing_patterns["pass"]
    )

    predictions = compare_predictions(
        run_df,
        ref_df,
        keys,
        common_keys,
        model_prediction_columns,
        PREDICTION_RTOL,
        PREDICTION_ATOL,
    )
    metrics = compare_metrics(run_metrics, ref_metrics, metric_section)
    models = {}
    for model in model_prediction_columns:
        if name == "prerace":
            metric_model_name = model.lower()
            model_metric_values = {
                key: value
                for key, value in metrics["values"].items()
                if f".{metric_model_name}." in f".{key}."
            }
        elif model == "Win":
            model_metric_values = {
                key: value
                for key, value in metrics["values"].items()
                if "win_brier" in key or "winner_top_pick" in key
            }
        else:
            model_metric_values = {
                key: value
                for key, value in metrics["values"].items()
                if "podium_brier" in key
            }
        model_metric_failures = sum(not item["pass"] for item in model_metric_values.values())
        if not model_metric_values:
            model_metric_failures = 1
        prediction_result = predictions[model]
        models[model] = {
            "compared_row_count": prediction_result["compared_row_count"],
            "compared_key_count": prediction_result["compared_key_count"],
            "max_absolute_prediction_difference": prediction_result["max_absolute_difference"],
            "max_relative_prediction_difference": prediction_result["max_relative_difference"],
            "outside_prediction_tolerance_count": prediction_result["outside_tolerance_count"],
            "prediction_nonfinite_count": prediction_result["nonfinite_prediction_count"],
            "prediction_column_details": prediction_result["column_differences"],
            "probability_bounds": prediction_result["probability_bounds"],
            "metric_differences": model_metric_values,
            "shared_metric_value_count": len(model_metric_values),
            "model_metric_comparison_missing": not bool(model_metric_values),
            "metric_outside_tolerance_count": model_metric_failures,
            "structural_pass": structure["structural_pass"],
            "numerical_pass": bool(
                prediction_result["numerical_pass"]
                and model_metric_failures == 0
                and metrics["missing_from_run"] == []
                and metrics["extra_in_run"] == []
            ),
        }
        models[model]["pass"] = models[model]["structural_pass"] and models[model]["numerical_pass"]

    runtime = runtime_metadata(run_metrics, ref_metrics, run_image_id, locked_environment)
    source_fingerprints = {
        "run_parquet": file_fingerprint(run_path),
        "reference_parquet": file_fingerprint(ref_path),
        "run_metrics": file_fingerprint(run_metrics_path),
        "reference_metrics": file_fingerprint(ref_metrics_path),
    }
    hashes_equal = {
        name: source_fingerprints["run_" + name]["sha256"]
        == source_fingerprints["reference_" + name]["sha256"]
        for name in ("parquet", "metrics")
    }
    return {
        "run_parquet": str(run_path),
        "reference_parquet": str(ref_path),
        "run_metrics": str(run_metrics_path),
        "reference_metrics": str(ref_metrics_path),
        "file_fingerprints": source_fingerprints,
        "byte_identity": {
            "parquet_sha256_equal": hashes_equal["parquet"],
            "metrics_sha256_equal": hashes_equal["metrics"],
            "note": "Byte identity is reported separately and is not required for semantic equivalence.",
        },
        "structure": structure,
        "prediction_tolerance": {"rtol": PREDICTION_RTOL, "atol": PREDICTION_ATOL},
        "predictions": predictions,
        "metric_tolerance": {"rtol": 0.0, "atol": METRIC_ATOL},
        "metrics": metrics,
        "runtime_and_model_metadata_differences": runtime,
        "models": models,
        "semantic_equivalence_pass": bool(
            structure["structural_pass"] and all(model["numerical_pass"] for model in models.values())
        ),
        "interpretation": (
            "Structural mismatches invalidate an overall equivalence claim. "
            "Per-key numeric comparison, if available, covers only keys actually shared and is not a pass "
            "when any row, schema, race, split, or missingness structure differs."
        ),
    }


def format_summary(report: dict[str, Any]) -> str:
    lines = [
        f"Checkpoint F comparison — {report['run_id']}",
        f"Generated UTC: {report['generated_utc']}",
        f"Starting commit: {report['git_evidence']['starting_commit_from_checkpoint_A']}",
        f"Current HEAD: {report['git_evidence']['current_head']}",
        "",
    ]
    for stage_name in ("prerace", "inrace"):
        stage = report["comparisons"][stage_name]
        lines.append(f"{stage_name.upper()}: {'PASS' if stage['semantic_equivalence_pass'] else 'FAIL'}")
        structure = stage["structure"]
        lines.append(
            f"  rows run/reference: {structure['run_rows']}/{structure['reference_rows']}; "
            f"keys compared: {structure['compared_key_count']}; "
            f"races run/reference: {structure['run_race_count']}/{structure['reference_race_count']}"
        )
        lines.append(
            f"  structural: {'PASS' if structure['structural_pass'] else 'FAIL'}; "
            f"columns missing/extra: {len(structure['missing_columns_from_run'])}/"
            f"{len(structure['extra_columns_in_run'])}; "
            f"keys missing/extra: {structure['missing_key_count']}/{structure['extra_key_count']}; "
            f"missing-pattern differences: {structure['missing_value_patterns']['pattern_mismatch_count']}"
        )
        for model_name, model in stage["models"].items():
            lines.append(
                f"  {model_name}: structural={'PASS' if model['structural_pass'] else 'FAIL'}, "
                f"numerical={'PASS' if model['numerical_pass'] else 'FAIL'}, "
                f"rows/keys={model['compared_row_count']}/{model['compared_key_count']}, "
                f"max_abs={model['max_absolute_prediction_difference']}, "
                f"max_rel={model['max_relative_prediction_difference']}, "
                f"prediction_values_outside_tol={model['outside_prediction_tolerance_count']}, "
                f"metric_values_outside_tol={model['metric_outside_tolerance_count']}"
            )
        lines.append(
            f"  Parquet byte-identical: {stage['byte_identity']['parquet_sha256_equal']}; "
            f"runtime comparison: {stage['runtime_and_model_metadata_differences']['runtime_comparison']}"
        )
        lines.append("")
    lines.append(f"OVERALL: {report['overall_status']}")
    if report["limitations"]:
        lines.append("Limitations / structural failures:")
        lines.extend(f"  - {item}" for item in report["limitations"])
    return "\n".join(lines) + "\n"


def run_comparison(args: argparse.Namespace) -> int:
    repo_root = args.repo_root.resolve()
    evidence_root = repo_root / "docs" / "evidence" / f"reproduction-{RUN_ID}"
    d_log, d_values = require_successful_stage(
        evidence_root / "checkpoint-D",
        "checkpoint-D-prerace-20261020T151551Z.txt",
        "checkpoint-D-prerace-20261020T151551Z.exit",
        {"training_exit_code": "0", "wrapper_exit_code": "0"},
        {"__raw__": "0"},
    )
    e_log, e_values = require_successful_stage(
        evidence_root / "checkpoint-E",
        "checkpoint-E-inrace-20261020T152601Z.txt",
        "checkpoint-E-inrace-20261020T152601Z.exit",
        {
            "docker_run_exit_code": "0",
            "checkpoint_E_exit_code": "0",
            "wrapper_exit_code": "0",
            "race_count_verification_exit_code": "0",
            "verified_train_races": "124",
            "verified_test_races": "46",
        },
        {
            "docker_run_exit_code": "0",
            "race_count_verification_exit_code": "0",
            "checkpoint_E_exit_code": "0",
        },
    )
    d_output = find_logged_output(d_values, "output_directory", d_log)
    e_model_output = find_inrace_model_output(e_values, e_log)

    pre_run_parquet = d_output / "features_and_predictions.parquet"
    pre_run_metrics = d_output / "metrics.json"
    pre_ref_parquet = repo_root / "data/artifacts/prerace-v02/features_and_predictions.parquet"
    pre_ref_metrics = repo_root / "data/artifacts/prerace-v02/metrics.json"
    race_run_parquet = e_model_output / "predictions.parquet"
    race_run_metrics = e_model_output / "metrics.json"
    race_ref_parquet = repo_root / "data/artifacts/inrace-logreg-v0.2/predictions.parquet"
    race_ref_metrics = repo_root / "data/artifacts/inrace-logreg-v0.2/metrics.json"
    for required_path in (
        pre_run_parquet,
        pre_run_metrics,
        pre_ref_parquet,
        pre_ref_metrics,
        race_run_parquet,
        race_run_metrics,
        race_ref_parquet,
        race_ref_metrics,
    ):
        if not required_path.is_file():
            raise FileNotFoundError(f"Required comparison input is missing: {required_path}")

    report_path = args.report.resolve()
    summary_path = args.summary.resolve()
    if report_path.exists() or summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite comparison evidence: {report_path}, {summary_path}")

    pre_result = comparison(
        "prerace",
        pre_run_parquet,
        pre_ref_parquet,
        pre_run_metrics,
        pre_ref_metrics,
        PRE_KEYS,
        PRE_REQUIRED,
        "Split",
        3435,
        172,
        {"train": 2038, "validation": 439, "test": 958},
        {"train": 102, "validation": 22, "test": 48},
        {
            "Original": ["original_Position", "original_WinProbability", "original_PodiumProbability"],
            "Expanded": ["expanded_Position", "expanded_WinProbability", "expanded_PodiumProbability"],
        },
        "metrics",
        d_values.get("image_id", "unknown"),
    )
    inrace_result = comparison(
        "inrace",
        race_run_parquet,
        race_ref_parquet,
        race_run_metrics,
        race_ref_metrics,
        INRACE_KEYS,
        INRACE_REQUIRED,
        "split",
        187139,
        170,
        {"train": 136033, "test": 51106},
        {"train": 124, "test": 46},
        {
            "Win": ["win_prob"],
            "Podium": ["podium_prob"],
        },
        "test",
        e_values.get("image_id", "unknown"),
        {
            "python": "3.12.0",
            "locked_dependencies": {
                "scikit-learn": "1.9.1",
                "pandas": "3.0.6",
                "numpy": "2.5.3",
                "scipy": "1.18.1",
                "joblib": "1.6.0",
                "fsspec": "2026.9.0",
                "pyarrow": "26.0.0",
            },
            "reference_runtime_status": "not recorded in preserved reference metrics",
        },
    )
    limitations = []
    for stage_name, stage in (("pre-race", pre_result), ("in-race", inrace_result)):
        structure = stage["structure"]
        if not structure["structural_pass"]:
            limitations.append(
                f"{stage_name} structural validation failed; see missing/extra columns, keys, races, "
                "split membership, dtype, and missing-value-pattern details in JSON."
            )
        for model_name, model in stage["models"].items():
            if not model["numerical_pass"]:
                limitations.append(
                    f"{stage_name} {model_name} numeric comparison failed; shared-key results are not an "
                    "overall pass."
                )
    overall_status = "PASS" if pre_result["semantic_equivalence_pass"] and inrace_result["semantic_equivalence_pass"] else "FAIL"
    report = {
        "run_id": RUN_ID,
        "evidence_timestamp": args.timestamp,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "starting_commit": STARTING_COMMIT,
        "checkpoint_logs": {
            "D": {"path": str(d_log), "sha256": sha256(d_log), "exit_record": str(d_log.with_suffix(".exit"))},
            "E": {"path": str(e_log), "sha256": sha256(e_log), "exit_record": str(e_log.with_suffix(".exit"))},
        },
        "tolerances": {
            "predictions": {"rtol": PREDICTION_RTOL, "atol": PREDICTION_ATOL},
            "metrics": {"rtol": 0.0, "atol": METRIC_ATOL},
            "identifiers_splits_counts": "exact",
        },
        "git_evidence": git_evidence(repo_root),
        "comparisons": {"prerace": pre_result, "inrace": inrace_result},
        "overall_status": overall_status,
        "limitations": limitations,
    }

    summary = format_summary(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    with summary_path.open("x", encoding="utf-8") as stream:
        stream.write(summary)
    print(summary, end="")
    print(f"Detailed report: {report_path}")
    print(f"Readable summary: {summary_path}")
    print("Exit code: 0 means all structure, predictions, metrics, and probability checks passed.")
    print("Exit code: 1 means a comparison failed; inspect the detailed report before conclusions.")
    return 0 if overall_status == "PASS" else 1


def write_failure_diagnostic(args: argparse.Namespace, error: Exception) -> None:
    report_path = args.report.resolve()
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite comparison report: {report_path}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostic = {
        "run_id": RUN_ID,
        "evidence_timestamp": args.timestamp,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": "ERROR",
        "exit_code": 1,
        "error": {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        },
        "requested_report_path": str(report_path),
        "requested_summary_path": str(args.summary.resolve()),
        "note": "Comparison terminated before a complete semantic report could be produced.",
    }
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(diagnostic, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--timestamp", required=True, help="UTC timestamp suffix supplied by the shell wrapper")
    parser.add_argument("--report", type=Path, required=True, help="New JSON report destination")
    parser.add_argument("--summary", type=Path, required=True, help="New concise text summary destination")
    args = parser.parse_args()
    try:
        return run_comparison(args)
    except Exception as error:
        print(f"Checkpoint F comparison error: {type(error).__name__}: {error}", file=sys.stderr)
        try:
            write_failure_diagnostic(args, error)
        except OSError as report_error:
            print(
                f"Could not save structured failure report: {report_error}",
                file=sys.stderr,
            )
        else:
            print(f"Structured failure report: {args.report.resolve()}", file=sys.stderr)
        raise


if __name__ == "__main__":
    sys.exit(main())
