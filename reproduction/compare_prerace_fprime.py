#!/usr/bin/env python3
"""Compare the successful D-prime pre-race outputs with preserved references."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reproduction.compare_results import (
    PRE_KEYS,
    PRE_REQUIRED,
    comparison,
    file_fingerprint,
    git_evidence,
    read_key_values,
    sha256,
)

EXECUTION_ID = "20261020T204008Z"
D_ATTEMPT = "attempt-20261020T205640Z-20531"
D_LOG_NAME = "D-prime-prerace-20261020T205640Z-20531.txt"
D_EXIT_NAME = "D-prime-prerace-20261020T205640Z-20531.exit"
EXPECTED_INPUT = Path(
    "/tmp/whylap-dvc-restore-20261020T204008Z/"
    "data/training-inputs/prerace-v02/prerace_v02_clean.parquet"
)
EXPECTED_INPUT_SHA256 = "2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba"
EXPECTED_IMAGE_ID = "sha256:39dd8edc831879aaafc3f31f188f781a270b5cc6f6e7ef0c8889c37b6b7028c9"
PREDICTION_COLUMNS = {
    "Original": [
        "original_Position",
        "original_WinProbability",
        "original_PodiumProbability",
    ],
    "Expanded": [
        "expanded_Position",
        "expanded_WinProbability",
        "expanded_PodiumProbability",
    ],
}


def require_successful_inputs(repo_root: Path) -> tuple[Path, dict[str, str], Path]:
    evidence_root = repo_root / "docs/evidence" / f"reproduction-{EXECUTION_ID}"
    b_evidence = evidence_root / "checkpoint-B-prime"
    b_exit_path = b_evidence / "B-prime-dvc-restore.exit"
    b_report_path = b_evidence / "B-prime-validation.json"
    if not b_exit_path.is_file() or not b_report_path.is_file():
        raise FileNotFoundError("Required successful B-prime evidence is missing.")
    b_exit = read_key_values(b_exit_path)
    b_report = json.loads(b_report_path.read_text(encoding="utf-8"))
    if any(
        b_exit.get(key) != "0"
        for key in ("dvc_pull_exit_code", "validation_exit_code", "b_prime_exit_code", "wrapper_exit_code")
    ):
        raise ValueError("B-prime exit record does not show all required zero exit codes.")
    if (
        b_report.get("status") != "passed"
        or b_report.get("input_path") != str(EXPECTED_INPUT)
        or b_report.get("size_bytes") != 114541
        or b_report.get("sha256") != EXPECTED_INPUT_SHA256
    ):
        raise ValueError("B-prime validation report does not match the expected restored input.")

    d_attempt_dir = evidence_root / "checkpoint-D-prime" / D_ATTEMPT
    d_log = d_attempt_dir / D_LOG_NAME
    d_exit_path = d_attempt_dir / D_EXIT_NAME
    if not d_log.is_file() or not d_exit_path.is_file():
        raise FileNotFoundError(f"Successful D-prime attempt evidence is missing: {d_attempt_dir}")
    d_values = read_key_values(d_log)
    d_exit = read_key_values(d_exit_path)
    for values, source in ((d_values, d_log), (d_exit, d_exit_path)):
        for key in ("execution_id", "stage"):
            expected = EXECUTION_ID if key == "execution_id" else "D-prime"
            if values.get(key) != expected:
                raise ValueError(f"{source}: expected {key}={expected}, got {values.get(key)!r}.")
    for key in ("training_exit_code", "output_validation_exit_code", "wrapper_exit_code", "log_tee_exit_code"):
        if d_values.get(key) != "0" or d_exit.get(key) != "0":
            raise ValueError(f"D-prime did not pass both log and exit record field {key}.")
    expected_container = f"status=exited exit_code=0 image_id={EXPECTED_IMAGE_ID}"
    if d_values.get("container_state") != expected_container:
        raise ValueError("D-prime log does not show the expected stopped container and image ID.")
    if d_values.get("input_provenance") != "restored_from_GCS_via_DVC_in_B-prime":
        raise ValueError("D-prime log does not identify the input as B-prime DVC-restored.")
    if d_values.get("input_path") != str(EXPECTED_INPUT):
        raise ValueError("D-prime log points to a different input path.")
    if d_values.get("input_sha256") != EXPECTED_INPUT_SHA256:
        raise ValueError("D-prime log input SHA-256 differs from the verified DVC input.")
    if d_values.get("image_id") != EXPECTED_IMAGE_ID:
        raise ValueError("D-prime log image ID differs from the approved immutable image.")

    output = (
        repo_root
        / "data/reproduction-runs"
        / EXECUTION_ID
        / "checkpoint-D-prime"
        / D_ATTEMPT
        / "prerace-output"
    )
    if d_values.get("output_directory") != str(output):
        raise ValueError("D-prime log output path does not match the specifically requested attempt.")
    for filename in ("features_and_predictions.parquet", "metrics.json", "models.joblib"):
        if not (output / filename).is_file():
            raise FileNotFoundError(f"Required successful D-prime output is missing: {output / filename}")
    return d_log, d_values, output


def maximum_metric_difference(model: dict[str, Any]) -> float | None:
    differences = [
        item["absolute_difference"]
        for item in model["metric_differences"].values()
        if item.get("absolute_difference") is not None
    ]
    return max(differences) if differences else None


def readable_summary(report: dict[str, Any]) -> str:
    stage = report["comparison"]
    structure = stage["structure"]
    lines = [
        f"F-prime pre-race comparison — execution {report['execution_id']}",
        f"Generated UTC: {report['generated_utc']}",
        f"D-prime attempt: {report['d_prime_attempt']}",
        f"Run predictions: {stage['run_parquet']}",
        f"Reference predictions: {stage['reference_parquet']}",
        "",
        f"Overall: {report['overall_status']}",
        (
            f"Structure: {'PASS' if structure['structural_pass'] else 'FAIL'}; "
            f"rows run/reference={structure['run_rows']}/{structure['reference_rows']}; "
            f"races run/reference={structure['run_race_count']}/{structure['reference_race_count']}; "
            f"keys compared={structure['compared_key_count']}; "
            f"missing/extra columns={len(structure['missing_columns_from_run'])}/"
            f"{len(structure['extra_columns_in_run'])}; "
            f"missing/extra keys={structure['missing_key_count']}/{structure['extra_key_count']}; "
            f"missingness mismatches={structure['missing_value_patterns']['pattern_mismatch_count']}; "
            f"split membership mismatches={structure['split_membership_mismatch_count']}"
        ),
    ]
    for name in ("Original", "Expanded"):
        model = stage["models"][name]
        bounds_pass = bool(model["probability_bounds"]) and all(
            item["pass"] for item in model["probability_bounds"].values()
        )
        lines.append(
            f"{name}: structural={'PASS' if model['structural_pass'] else 'FAIL'}, "
            f"numerical={'PASS' if model['numerical_pass'] else 'FAIL'}, "
            f"max_prediction_abs_diff={model['max_absolute_prediction_difference']}, "
            f"max_prediction_rel_diff={model['max_relative_prediction_difference']}, "
            f"prediction_values_outside_tolerance={model['outside_prediction_tolerance_count']}, "
            f"max_metric_abs_diff={maximum_metric_difference(model)}, "
            f"metric_values_outside_tolerance={model['metric_outside_tolerance_count']}, "
            f"probability_bounds={'PASS' if bounds_pass else 'FAIL'}"
        )
    lines.extend(
        [
            "",
            "Tolerances: predictions rtol=1e-5 atol=1e-6; metrics rtol=0 atol=1e-6.",
            "Counts, identifiers, and split membership: exact.",
            (
                "File hashes/byte identity are reported separately and are not a substitute "
                "for numerical equivalence."
            ),
            f"Detailed report: {report['report_path']}",
        ]
    )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    repo_root = args.repo_root.resolve()
    report_path = args.report.resolve()
    summary_path = args.summary.resolve()
    if report_path.exists() or summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite F-prime report or summary: {report_path}, {summary_path}")

    d_log, d_values, output = require_successful_inputs(repo_root)
    input_size = EXPECTED_INPUT.stat().st_size
    input_sha = sha256(EXPECTED_INPUT)
    if input_size != 114541 or input_sha != EXPECTED_INPUT_SHA256:
        raise ValueError("The exact B-prime restored input no longer matches its validated size/hash.")

    run_parquet = output / "features_and_predictions.parquet"
    run_metrics = output / "metrics.json"
    ref_parquet = repo_root / "data/artifacts/prerace-v02/features_and_predictions.parquet"
    ref_metrics = repo_root / "data/artifacts/prerace-v02/metrics.json"
    for path in (ref_parquet, ref_metrics):
        if not path.is_file():
            raise FileNotFoundError(f"Preserved pre-race reference is missing: {path}")

    result = comparison(
        "prerace",
        run_parquet,
        ref_parquet,
        run_metrics,
        ref_metrics,
        PRE_KEYS,
        PRE_REQUIRED,
        "Split",
        3435,
        172,
        {"train": 2038, "validation": 439, "test": 958},
        {"train": 102, "validation": 22, "test": 48},
        PREDICTION_COLUMNS,
        "metrics",
        EXPECTED_IMAGE_ID,
    )
    missing_metrics = result["metrics"]["missing_from_run"]
    extra_metrics = result["metrics"]["extra_in_run"]
    for model in result["models"].values():
        model["metric_max_absolute_difference"] = maximum_metric_difference(model)
        model["metric_missing_from_run"] = missing_metrics
        model["metric_extra_in_run"] = extra_metrics
        model["pass"] = model["structural_pass"] and model["numerical_pass"]

    run_git = git_evidence(repo_root)
    comparison_pass = bool(
        result["structure"]["structural_pass"]
        and all(model["pass"] for model in result["models"].values())
        and not missing_metrics
        and not extra_metrics
    )
    report: dict[str, Any] = {
        "execution_id": EXECUTION_ID,
        "stage": "F-prime",
        "d_prime_attempt": D_ATTEMPT,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "d_prime_log": {
            "path": str(d_log),
            "sha256": sha256(d_log),
            "exit_record": str(d_log.with_suffix(".exit")),
            "exit_record_sha256": sha256(d_log.with_suffix(".exit")),
        },
        "input_provenance": {
            "source": "restored from GCS via DVC in B-prime",
            "path": str(EXPECTED_INPUT),
            "bytes": input_size,
            "sha256": input_sha,
            "image_id": d_values["image_id"],
        },
        "git_evidence": run_git,
        "tolerances": {
            "predictions": {"rtol": 1e-5, "atol": 1e-6},
            "metrics": {"rtol": 0.0, "atol": 1e-6},
            "identifiers_counts_split_membership": "exact",
        },
        "comparison": {
            **result,
            "run_parquet_fingerprint": file_fingerprint(run_parquet),
            "reference_parquet_fingerprint": file_fingerprint(ref_parquet),
            "run_metrics_fingerprint": file_fingerprint(run_metrics),
            "reference_metrics_fingerprint": file_fingerprint(ref_metrics),
            "reference_artifact_scope": "preserved pre-race reference only; no in-race inputs",
        },
        "overall_status": "PASS" if comparison_pass else "FAIL",
        "interpretation": (
            "Parquet and metrics file hashes describe byte identity separately from "
            "key-aligned numerical equivalence."
        ),
        "report_path": str(report_path),
    }
    summary = readable_summary(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    with summary_path.open("x", encoding="utf-8") as stream:
        stream.write(summary)
    print(summary, end="")
    print(f"Readable summary: {summary_path}")
    return 0 if comparison_pass else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    try:
        return run(args)
    except Exception as error:
        print(f"F-prime comparison error: {type(error).__name__}: {error}", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        report_path = args.report.resolve()
        summary_path = args.summary.resolve()
        diagnostic = {
            "execution_id": EXECUTION_ID,
            "stage": "F-prime",
            "d_prime_attempt": D_ATTEMPT,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "overall_status": "ERROR",
            "error": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
            "report_path": str(report_path),
        }
        try:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with report_path.open("x", encoding="utf-8") as stream:
                json.dump(diagnostic, stream, indent=2, sort_keys=True)
                stream.write("\n")
            with summary_path.open("x", encoding="utf-8") as stream:
                stream.write(
                    f"F-prime pre-race comparison — execution {EXECUTION_ID}\n"
                    "OVERALL: ERROR\n"
                    f"{type(error).__name__}: {error}\n"
                )
        except OSError as write_error:
            print(f"Could not save failure report: {write_error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
