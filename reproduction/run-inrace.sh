#!/usr/bin/env bash

set -uo pipefail

RUN_ID=20261020T040920Z
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
INPUT_DIR="$REPO_ROOT/data/reproduction-runs/${RUN_ID}/attempt-05/inputs"
INRACE_INPUT="$INPUT_DIR/inrace.parquet"
META_INPUT="$INPUT_DIR/_meta_inrace.json"
EXPECTED_INRACE_SHA256=42c36c9940deae9f59574894ea8fda79d51c7c9bf2ad443956172e9f4f749729
EXPECTED_META_SHA256=c8595974ad91be2922fa6f809388f02b49dc3f7111fc5a25877ff13df2102174
INRACE_GENERATION=1791843299594119
META_GENERATION=1791843299128707
IMAGE_TAG="whylap-repro-inrace:${RUN_ID}"
EVIDENCE_DIR="$REPO_ROOT/docs/evidence/reproduction-${RUN_ID}/checkpoint-E"
OUTPUT_ROOT="$REPO_ROOT/data/reproduction-runs/${RUN_ID}/checkpoint-E"

for input in "$INRACE_INPUT" "$META_INPUT"; do
  if [[ ! -f "$input" ]]; then
    printf 'Required frozen input is missing: %s\n' "$input" >&2
    exit 1
  fi
done

INRACE_SHA256="$(sha256sum -- "$INRACE_INPUT" | awk '{print $1}')" || exit 1
META_SHA256="$(sha256sum -- "$META_INPUT" | awk '{print $1}')" || exit 1
if [[ "$INRACE_SHA256" != "$EXPECTED_INRACE_SHA256" || "$META_SHA256" != "$EXPECTED_META_SHA256" ]]; then
  printf 'Frozen input hash mismatch; refusing to train.\n' >&2
  printf 'inrace.parquet expected=%s actual=%s\n' "$EXPECTED_INRACE_SHA256" "$INRACE_SHA256" >&2
  printf '_meta_inrace.json expected=%s actual=%s\n' "$EXPECTED_META_SHA256" "$META_SHA256" >&2
  exit 1
fi

IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$IMAGE_TAG")" || {
  printf 'Required image is not available locally: %s\n' "$IMAGE_TAG" >&2
  exit 1
}

mkdir -p "$EVIDENCE_DIR" "$OUTPUT_ROOT" || exit 1
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$EVIDENCE_DIR/checkpoint-E-inrace-${STAMP}.txt"
EXIT_FILE="$EVIDENCE_DIR/checkpoint-E-inrace-${STAMP}.exit"
OUTPUT_DIR="$OUTPUT_ROOT/run-${STAMP}"
MODEL_VERSION="inrace-logreg-reproduction-${STAMP}"
MODEL_OUTPUT="$OUTPUT_DIR/$MODEL_VERSION"
CONTAINER="whylap-repro-inrace-${RUN_ID}-${STAMP}"

if [[ -e "$LOG" || -e "$EXIT_FILE" || -e "$OUTPUT_DIR" ]]; then
  printf 'Refusing to overwrite checkpoint E evidence or output for %s\n' "$STAMP" >&2
  exit 1
fi
if docker container inspect "$CONTAINER" >/dev/null 2>&1; then
  printf 'Refusing to reuse existing container name: %s\n' "$CONTAINER" >&2
  exit 1
fi
mkdir -p "$OUTPUT_DIR" || exit 1

TRAIN_CMD=(
  docker run
  --name "$CONTAINER"
  --mount "type=bind,src=$INPUT_DIR,dst=/data/processed/v0.2,readonly"
  --mount "type=bind,src=$OUTPUT_DIR,dst=/data/models"
  --env DATA_ROOT=/data
  --env DATA_VERSION=v0.2
  --env TEST_RACES=46
  --env INRACE_MODEL_VERSION="$MODEL_VERSION"
  --env PYTHONUNBUFFERED=1
  --entrypoint /opt/venv/bin/python
  "$IMAGE_ID"
  -u /app/train_inrace.py
)

{
  printf 'run_id=%s\n' "$RUN_ID"
  printf 'image_tag=%s\nimage_id=%s\n' "$IMAGE_TAG" "$IMAGE_ID"
  printf 'input_directory=%s\n' "$INPUT_DIR"
  printf 'inrace_input_generation=%s\ninrace_input_sha256=%s\n' "$INRACE_GENERATION" "$INRACE_SHA256"
  printf 'metadata_input_generation=%s\nmetadata_input_sha256=%s\n' "$META_GENERATION" "$META_SHA256"
  printf 'DATA_ROOT=/data\nDATA_VERSION=v0.2\nTEST_RACES=46\nINRACE_MODEL_VERSION=%s\n' "$MODEL_VERSION"
  printf 'expected_training_races=124\nexpected_test_races=46\n'
  printf 'host_output_directory=%s\ncontainer_model_output=/data/models/%s\n' "$OUTPUT_DIR" "$MODEL_VERSION"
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

  COUNT_STATUS=not_run
  if (( TRAIN_STATUS == 0 )) && [[ -f "$MODEL_OUTPUT/metrics.json" ]]; then
    if python3 -c 'import json,sys; m=json.load(open(sys.argv[1], encoding="utf-8")); train=m.get("train_races"); test=m.get("test_races"); print(f"verified_train_races={train}"); print(f"verified_test_races={test}"); sys.exit(0 if train == 124 and test == 46 else 1)' "$MODEL_OUTPUT/metrics.json"; then
      COUNT_STATUS=0
    else
      COUNT_STATUS=$?
    fi
  elif (( TRAIN_STATUS == 0 )); then
    printf 'Expected metrics file missing: %s\n' "$MODEL_OUTPUT/metrics.json"
    COUNT_STATUS=1
  fi

  ENDED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'training_ended_utc=%s\n' "$ENDED_UTC"
  printf 'docker_run_exit_code=%s\n' "$TRAIN_STATUS"
  printf 'race_count_verification_exit_code=%s\n' "$COUNT_STATUS"

  if CONTAINER_STATE="$(docker inspect --format 'status={{.State.Status}} exit_code={{.State.ExitCode}} image_id={{.Image}}' "$CONTAINER" 2>&1)"; then
    printf 'container_state=%s\n' "$CONTAINER_STATE"
  else
    printf 'container_state_inspect_error=%s\n' "$CONTAINER_STATE"
  fi

  printf 'new_output_paths:\n'
  find "$OUTPUT_DIR" -type f -print | sort

  STAGE_STATUS="$TRAIN_STATUS"
  if (( TRAIN_STATUS == 0 && COUNT_STATUS != 0 )); then
    STAGE_STATUS=1
  fi
  if ! {
    printf 'docker_run_exit_code=%s\n' "$TRAIN_STATUS"
    printf 'race_count_verification_exit_code=%s\n' "$COUNT_STATUS"
    printf 'checkpoint_E_exit_code=%s\n' "$STAGE_STATUS"
  } > "$EXIT_FILE"; then
    printf 'Failed to write exit-status file: %s\n' "$EXIT_FILE" >&2
    exit 1
  fi
  printf 'checkpoint_E_exit_code=%s\n' "$STAGE_STATUS"
  exit "$STAGE_STATUS"
} 2>&1 | tee "$LOG"

PIPELINE_STATUS=("${PIPESTATUS[@]}")
STAGE_STATUS="${PIPELINE_STATUS[0]}"
TEE_STATUS="${PIPELINE_STATUS[1]}"
printf 'wrapper_exit_code=%s\nlog_tee_exit_code=%s\n' "$STAGE_STATUS" "$TEE_STATUS" | tee -a "$LOG"
STATUS_TEE_STATUS="${PIPESTATUS[1]}"
if (( TEE_STATUS != 0 || STATUS_TEE_STATUS != 0 )); then
  printf 'Failed to write the complete checkpoint E log: %s\n' "$LOG" >&2
  exit 1
fi
exit "$STAGE_STATUS"
