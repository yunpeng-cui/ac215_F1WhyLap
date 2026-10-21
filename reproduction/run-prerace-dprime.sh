#!/usr/bin/env bash

set -uo pipefail

EXECUTION_ID=20261020T204008Z
ORIGINAL_RUN_ID=20261020T040920Z
EXPECTED_IMAGE_ID=sha256:39dd8edc831879aaafc3f31f188f781a270b5cc6f6e7ef0c8889c37b6b7028c9
EXPECTED_INPUT_SHA256=2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba
EXPECTED_INPUT_SIZE=114541
INPUT=/tmp/whylap-dvc-restore-20261020T204008Z/data/training-inputs/prerace-v02/prerace_v02_clean.parquet

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
B_EVIDENCE="$REPO_ROOT/docs/evidence/reproduction-${EXECUTION_ID}/checkpoint-B-prime"
EVIDENCE_ROOT="$REPO_ROOT/docs/evidence/reproduction-${EXECUTION_ID}/checkpoint-D-prime"
OUTPUT_ROOT="$REPO_ROOT/data/reproduction-runs/${EXECUTION_ID}/checkpoint-D-prime"
IMAGE_TAG="whylap-repro-prerace:${ORIGINAL_RUN_ID}"
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ATTEMPT_DIR="attempt-${RUN_STAMP}"
ATTEMPT_EVIDENCE_DIR="$EVIDENCE_ROOT/$ATTEMPT_DIR"
ATTEMPT_OUTPUT_DIR="$OUTPUT_ROOT/$ATTEMPT_DIR"
RUN_LOG="$ATTEMPT_EVIDENCE_DIR/D-prime-prerace-${RUN_STAMP}.txt"
EXIT_FILE="$ATTEMPT_EVIDENCE_DIR/D-prime-prerace-${RUN_STAMP}.exit"
OUTPUT_DIR="$ATTEMPT_OUTPUT_DIR/prerace-output"

run_stage() {
  local actual_image input_size input_sha container docker_status container_state
  local container_exit output_check_status

  printf 'execution_id=%s\noriginal_run_id=%s\nstage=D-prime\n' "$EXECUTION_ID" "$ORIGINAL_RUN_ID"
  printf 'branch=%s\ncommit=%s\n' \
    "$(git -C "$REPO_ROOT" branch --show-current)" \
    "$(git -C "$REPO_ROOT" rev-parse HEAD)"
  printf 'preparation_status_snapshot:\n'
  git -C "$REPO_ROOT" status --short --branch
  printf 'tracked_diff_sha256='
  git -C "$REPO_ROOT" diff --binary HEAD -- | sha256sum | awk '{print $1}'
  printf 'source_hashes:\n'
  sha256sum \
    "$REPO_ROOT/prerace-v02-With dashboard/train_models.py" \
    "$REPO_ROOT/reproduction/run-prerace-dprime.sh" \
    "$REPO_ROOT/reproduction/validate_prerace_dvc.py" \
    "$REPO_ROOT/reproduction/compare_results.py"
  printf 'B-prime_exit_record=%s\nB-prime_validation_report=%s\n' \
    "$B_EVIDENCE/B-prime-dvc-restore.exit" "$B_EVIDENCE/B-prime-validation.json"

  if [[ "$(git -C "$REPO_ROOT" branch --show-current)" != "MS2" ]]; then
    printf 'Preflight failed: current branch is not MS2.\n' >&2
    return 1
  fi
  if ! python3 - "$B_EVIDENCE" "$INPUT" "$EXPECTED_INPUT_SIZE" "$EXPECTED_INPUT_SHA256" <<'PY'
import json
import sys
from pathlib import Path

evidence = Path(sys.argv[1])
input_path = Path(sys.argv[2])
expected_size = int(sys.argv[3])
expected_sha = sys.argv[4]
exit_record = {}
for line in (evidence / "B-prime-dvc-restore.exit").read_text().splitlines():
    if "=" in line:
        key, value = line.split("=", 1)
        exit_record[key] = value
report = json.loads((evidence / "B-prime-validation.json").read_text())
expected_splits = {
    "train": {"rows": 2038, "races": 102},
    "validation": {"rows": 439, "races": 22},
    "test": {"rows": 958, "races": 48},
}
if exit_record.get("dvc_pull_exit_code") != "0":
    raise SystemExit("B-prime DVC retrieval exit status is not zero.")
if exit_record.get("validation_exit_code") != "0" or exit_record.get("wrapper_exit_code") != "0":
    raise SystemExit("B-prime validation or wrapper did not pass.")
if report.get("status") != "passed":
    raise SystemExit("B-prime validation report status is not passed.")
if Path(report.get("input_path", "")).resolve() != input_path.resolve():
    raise SystemExit("B-prime report does not identify the required restored input.")
if report.get("size_bytes") != expected_size or report.get("sha256") != expected_sha:
    raise SystemExit("B-prime report size or SHA-256 differs from the required input.")
if report.get("split_counts") != expected_splits:
    raise SystemExit("B-prime split counts differ from the required counts.")
for check in (
    "required_columns_present",
    "unique_non_null_season_round_driverid_keys",
    "team_ids_non_null",
):
    if report.get(check) is not True:
        raise SystemExit(f"B-prime required validation failed: {check}.")
if not report.get("finish_position_labels", {}).get("non_null_finite_positive_integers"):
    raise SystemExit("B-prime FinishPosition label validation failed.")
print("B-prime report, exit statuses, restored path, and split validation: PASSED")
PY
  then
    return 1
  fi

  if [[ ! -f "$INPUT" ]]; then
    printf 'Preflight failed: verified DVC-restored input is missing: %s\n' "$INPUT" >&2
    return 1
  fi
  input_size="$(stat -c '%s' -- "$INPUT")" || return 1
  input_sha="$(sha256sum -- "$INPUT" | awk '{print $1}')" || return 1
  if [[ "$input_size" != "$EXPECTED_INPUT_SIZE" || "$input_sha" != "$EXPECTED_INPUT_SHA256" ]]; then
    printf 'Preflight failed: restored input size/hash mismatch; refusing any fallback input.\n' >&2
    return 1
  fi
  actual_image="$(docker image inspect --format '{{.Id}}' "$IMAGE_TAG")" || {
    printf 'Preflight failed: existing pre-race image not found; no build or pull attempted.\n' >&2
    return 1
  }
  if [[ "$actual_image" != "$EXPECTED_IMAGE_ID" ]]; then
    printf 'Preflight failed: image ID mismatch; expected %s, observed %s.\n' \
      "$EXPECTED_IMAGE_ID" "$actual_image" >&2
    return 1
  fi

  container="whylap-repro-prerace-${EXECUTION_ID}-${RUN_STAMP}"
  if [[ -e "$EXIT_FILE" || -e "$ATTEMPT_OUTPUT_DIR" ]]; then
    printf 'Refusing to overwrite D-prime log, status, exit, or output path.\n' >&2
    return 1
  fi
  if docker container inspect "$container" >/dev/null 2>&1; then
    printf 'Refusing to reuse existing container name: %s\n' "$container" >&2
    return 1
  fi
  mkdir -p -- "$ATTEMPT_OUTPUT_DIR" || return 1
  mkdir -- "$OUTPUT_DIR" || return 1

  input_size="$(stat -c '%s' -- "$INPUT")" || return 1
  input_sha="$(sha256sum -- "$INPUT" | awk '{print $1}')" || return 1
  printf 'input_provenance=restored_from_GCS_via_DVC_in_B-prime\n'
  printf 'input_path=%s\ninput_size_bytes=%s\ninput_sha256=%s\n' "$INPUT" "$input_size" "$input_sha"
  printf 'image_tag=%s\nimage_id=%s\n' "$IMAGE_TAG" "$actual_image"
  printf 'output_directory=%s\ncontainer_name=%s\n' "$OUTPUT_DIR" "$container"

  local -a train_cmd=(
    docker run
    --name "$container"
    --mount "type=bind,src=$INPUT,dst=/input/prerace_v02_clean.parquet,readonly"
    --mount "type=bind,src=$OUTPUT_DIR,dst=/output"
    --env PYTHONUNBUFFERED=1
    --entrypoint /opt/venv/bin/python
    "$actual_image"
    -u /app/train_models.py
    --input /input/prerace_v02_clean.parquet
    --out /output
  )
  printf 'training_command:'
  printf ' %q' "${train_cmd[@]}"
  printf '\n'
  printf 'training_started_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if "${train_cmd[@]}"; then
    docker_status=0
  else
    docker_status=$?
  fi
  printf 'training_ended_utc=%s\ntraining_exit_code=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$docker_status"

  if container_state="$(docker inspect --format 'status={{.State.Status}} exit_code={{.State.ExitCode}} image_id={{.Image}}' "$container" 2>&1)"; then
    printf 'container_state=%s\n' "$container_state"
  else
    printf 'container_state_inspect_error=%s\n' "$container_state"
  fi
  printf 'new_output_paths:\n'
  find "$OUTPUT_DIR" -type f -print | sort

  output_check_status=0
  if (( docker_status == 0 )); then
    if [[ ! -s "$OUTPUT_DIR/metrics.json" || ! -s "$OUTPUT_DIR/features_and_predictions.parquet" || ! -s "$OUTPUT_DIR/models.joblib" ]]; then
      printf 'Required training outputs are missing or empty.\n' >&2
      output_check_status=1
    else
      if python3 - "$OUTPUT_DIR/metrics.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
print("verified_metrics_file=" + sys.argv[1])
for model in ("original", "expanded"):
    metrics = report.get("metrics", {}).get("test", {}).get(model)
    if not isinstance(metrics, dict):
        raise SystemExit(f"Missing test metrics for {model}.")
    selected = {
        key: metrics[key]
        for key in (
            "rows", "races", "mae", "rmse", "r2", "winner_pick_accuracy",
            "podium_overlap", "podium_exact", "win_brier", "podium_brier",
            "win_auc", "podium_auc",
        )
        if key in metrics
    }
    print(f"test_metrics_{model}=" + json.dumps(selected, sort_keys=True))
print("training_checks=" + json.dumps(report.get("checks", {}), sort_keys=True))
PY
      then
        output_check_status=0
      else
        output_check_status=$?
      fi
    fi
  else
    output_check_status=not_run
  fi
  printf 'output_validation_exit_code=%s\n' "$output_check_status"

  if container_exit="$(docker inspect --format '{{.State.ExitCode}}' "$container" 2>/dev/null)"; then
    printf 'retained_container_exit_code=%s\n' "$container_exit"
  else
    container_exit=unavailable
    printf 'retained_container_exit_code=%s\n' "$container_exit"
  fi
  {
    printf 'execution_id=%s\nstage=D-prime\n' "$EXECUTION_ID"
    printf 'training_exit_code=%s\noutput_validation_exit_code=%s\n' "$docker_status" "$output_check_status"
    printf 'container_name=%s\ncontainer_state=%s\n' "$container" "${container_state:-unavailable}"
    printf 'container_exit_code=%s\n' "$container_exit"
  } > "$EXIT_FILE" || return 1
  if (( docker_status != 0 )); then
    return "$docker_status"
  fi
  if [[ "$output_check_status" != 0 ]]; then
    return 1
  fi
  return 0
}

if [[ ! -f "$B_EVIDENCE/B-prime-dvc-restore.exit" || ! -f "$B_EVIDENCE/B-prime-validation.json" ]]; then
  printf 'B-prime success records are missing; refusing to prepare training.\n' >&2
  exit 1
fi
mkdir -p -- "$EVIDENCE_ROOT" "$OUTPUT_ROOT" || exit 1
if [[ -e "$ATTEMPT_EVIDENCE_DIR" || -e "$ATTEMPT_OUTPUT_DIR" ]]; then
  printf 'Refusing to reuse existing D-prime attempt directory: %s\n' "$ATTEMPT_DIR" >&2
  exit 1
fi
mkdir -- "$ATTEMPT_EVIDENCE_DIR" || exit 1

run_stage 2>&1 | tee "$RUN_LOG"
pipeline_status=("${PIPESTATUS[@]}")
stage_status="${pipeline_status[0]}"
tee_status="${pipeline_status[1]}"
if (( tee_status != 0 )); then
  printf 'Log tee failed with exit code %s\n' "$tee_status" >&2
  if [[ ! -f "$EXIT_FILE" ]]; then
    printf 'training_exit_code=not_started\noutput_validation_exit_code=not_run\nwrapper_exit_code=1\nlog_tee_exit_code=%s\n' \
      "$tee_status" > "$EXIT_FILE"
  else
    printf 'wrapper_exit_code=1\nlog_tee_exit_code=%s\n' "$tee_status" >> "$EXIT_FILE"
  fi
  exit 1
fi
if [[ ! -f "$EXIT_FILE" ]]; then
  printf 'training_exit_code=not_started\noutput_validation_exit_code=not_run\n' > "$EXIT_FILE" || exit 1
fi
printf 'wrapper_exit_code=%s\nlog_tee_exit_code=%s\n' "$stage_status" "$tee_status" \
  | tee -a "$RUN_LOG"
status_tee="${PIPESTATUS[1]}"
if (( status_tee != 0 )); then
  printf 'Could not append wrapper status to %s\n' "$RUN_LOG" >&2
  exit 1
fi
printf 'wrapper_exit_code=%s\nlog_tee_exit_code=%s\n' "$stage_status" "$tee_status" >> "$EXIT_FILE" || exit 1
exit "$stage_status"
