#!/usr/bin/env bash

set -uo pipefail

RUN_ID=20261020T040920Z
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
INPUT="$REPO_ROOT/prerace-v02-With dashboard/prerace_v02_clean.parquet"
IMAGE_TAG="whylap-repro-prerace:${RUN_ID}"
EVIDENCE_DIR="$REPO_ROOT/docs/evidence/reproduction-${RUN_ID}/checkpoint-D"
OUTPUT_ROOT="$REPO_ROOT/data/reproduction-runs/${RUN_ID}/checkpoint-D"

if [[ ! -f "$INPUT" ]]; then
  printf 'Input file not found: %s\n' "$INPUT" >&2
  exit 1
fi

mkdir -p "$EVIDENCE_DIR" || exit 1
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$EVIDENCE_DIR/checkpoint-D-prerace-${STAMP}.txt"
EXIT_FILE="$EVIDENCE_DIR/checkpoint-D-prerace-${STAMP}.exit"
OUTPUT_DIR="$OUTPUT_ROOT/prerace-output-${STAMP}"
CONTAINER="whylap-repro-prerace-${RUN_ID}-${STAMP}"

if [[ -e "$LOG" || -e "$EXIT_FILE" || -e "$OUTPUT_DIR" ]]; then
  printf 'Refusing to overwrite checkpoint D evidence or output for %s\n' "$STAMP" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR" || exit 1
INPUT_HASH="$(sha256sum -- "$INPUT" | awk '{print $1}')" || exit 1
IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$IMAGE_TAG")" || {
  printf 'Required image is not available locally: %s\n' "$IMAGE_TAG" >&2
  exit 1
}

TRAIN_CMD=(
  docker run
  --name "$CONTAINER"
  --mount "type=bind,src=$INPUT,dst=/input/prerace_v02_clean.parquet,readonly"
  --mount "type=bind,src=$OUTPUT_DIR,dst=/output"
  --env PYTHONUNBUFFERED=1
  --entrypoint /opt/venv/bin/python
  "$IMAGE_ID"
  -u /app/train_models.py
  --input /input/prerace_v02_clean.parquet
  --out /output
)

{
  printf 'run_id=%s\n' "$RUN_ID"
  printf 'image_tag=%s\nimage_id=%s\n' "$IMAGE_TAG" "$IMAGE_ID"
  printf 'input_path=%s\ninput_sha256=%s\n' "$INPUT" "$INPUT_HASH"
  printf 'output_directory=%s\n' "$OUTPUT_DIR"
  printf 'log_path=%s\nexit_status_path=%s\ncontainer_name=%s\n' "$LOG" "$EXIT_FILE" "$CONTAINER"
  printf 'training_command:'
  printf ' %q' "${TRAIN_CMD[@]}"
  printf '\n'
  STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'training_started_utc=%s\n' "$STARTED_UTC"

  if "${TRAIN_CMD[@]}"; then
    TRAIN_STATUS=0
  else
    TRAIN_STATUS=$?
  fi

  ENDED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'training_ended_utc=%s\n' "$ENDED_UTC"
  printf 'training_exit_code=%s\n' "$TRAIN_STATUS"

  if CONTAINER_STATE="$(docker inspect --format 'status={{.State.Status}} exit_code={{.State.ExitCode}} image_id={{.Image}}' "$CONTAINER" 2>&1)"; then
    printf 'container_state=%s\n' "$CONTAINER_STATE"
  else
    printf 'container_state_inspect_error=%s\n' "$CONTAINER_STATE"
  fi

  printf 'new_output_paths:\n'
  find "$OUTPUT_DIR" -type f -print | sort

  if ! printf '%s\n' "$TRAIN_STATUS" > "$EXIT_FILE"; then
    printf 'Failed to write exit-status file: %s\n' "$EXIT_FILE" >&2
    exit 1
  fi
  exit "$TRAIN_STATUS"
} 2>&1 | tee "$LOG"

PIPELINE_STATUS=("${PIPESTATUS[@]}")
TRAIN_STATUS="${PIPELINE_STATUS[0]}"
TEE_STATUS="${PIPELINE_STATUS[1]}"

printf 'wrapper_exit_code=%s\nlog_tee_exit_code=%s\n' "$TRAIN_STATUS" "$TEE_STATUS" | tee -a "$LOG"
STATUS_TEE_STATUS="${PIPESTATUS[1]}"
if (( TEE_STATUS != 0 || STATUS_TEE_STATUS != 0 )); then
  printf 'Failed to write the complete checkpoint D log: %s\n' "$LOG" >&2
  exit 1
fi
exit "$TRAIN_STATUS"
