#!/usr/bin/env bash

set -uo pipefail

EXECUTION_ID=20261020T202038Z
ORIGINAL_RUN_ID=20261020T040920Z
EXPECTED_IMAGE_ID=sha256:39dd8edc831879aaafc3f31f188f781a270b5cc6f6e7ef0c8889c37b6b7028c9
EXPECTED_REMOTE_URL=gs://ac215-f1whylap-data/dvc
POINTER_REL=data/training-inputs/prerace-v02/prerace_v02_clean.parquet.dvc
INPUT_REL=data/training-inputs/prerace-v02/prerace_v02_clean.parquet

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
DVC_WORKSPACE="/tmp/whylap-dvc-restore-${EXECUTION_ID}"
RESTORED_INPUT="${DVC_WORKSPACE}/${INPUT_REL}"
EVIDENCE_DIR="${REPO_ROOT}/docs/evidence/reproduction-${EXECUTION_ID}/checkpoint-B-prime"
OUTPUT_DIR="${REPO_ROOT}/data/reproduction-runs/${EXECUTION_ID}/checkpoint-D-prime"
LOG="${EVIDENCE_DIR}/B-prime-dvc-restore.txt"
EXIT_FILE="${EVIDENCE_DIR}/B-prime-dvc-restore.exit"
VALIDATION_REPORT="${EVIDENCE_DIR}/B-prime-validation.json"
SNAPSHOT="${EVIDENCE_DIR}/code-environment-snapshot.json"

run_stage() {
  local dvc_bin dvc_version remote_url remote_listing image_id pointer_path cache_dir cache_blob
  local cache_file_before pull_status validation_status init_status
  dvc_bin="$(command -v dvc)" || {
    printf 'DVC executable not found; no restoration attempted.\n' >&2
    return 1
  }
  dvc_version="$("$dvc_bin" --version)" || return 1
  pointer_path="${REPO_ROOT}/${POINTER_REL}"
  if [[ ! -f "$pointer_path" ]]; then
    printf 'Required DVC pointer is missing: %s\n' "$POINTER_REL" >&2
    return 1
  fi
  if [[ -e "$DVC_WORKSPACE" ]]; then
    printf 'Refusing to overwrite the isolated B-prime DVC workspace.\n' >&2
    return 1
  fi
  if [[ "$DVC_WORKSPACE/" == "${REPO_ROOT}/"* ]]; then
    printf 'Refusing to place the isolated DVC workspace inside the active repository.\n' >&2
    return 1
  fi

  image_id="$(docker image inspect --format '{{.Id}}' whylap-repro-prerace:20261020T040920Z)" || {
    printf 'Existing compatible pre-race image is unavailable; no image was built.\n' >&2
    return 1
  }
  if [[ "$image_id" != "$EXPECTED_IMAGE_ID" ]]; then
    printf 'Unexpected local pre-race image ID; expected %s, observed %s.\n' \
      "$EXPECTED_IMAGE_ID" "$image_id" >&2
    return 1
  fi

  remote_listing="$(cd -- "$REPO_ROOT" && "$dvc_bin" remote list)" || {
    printf 'Could not read the active repository GCS remote URL; no active config was changed.\n' >&2
    return 1
  }
  remote_url="$(printf '%s\n' "$remote_listing" | awk '$1 == "gcs" {print $2}')"
  if [[ "$remote_url" != "$EXPECTED_REMOTE_URL" ]]; then
    printf 'The active GCS remote URL did not match the previously verified remote; refusing to proceed.\n' >&2
    return 1
  fi

  mkdir -p -- "$EVIDENCE_DIR" "$OUTPUT_DIR" || return 1
  printf 'execution_id=%s\noriginal_run_id=%s\nstage=B-prime\n' "$EXECUTION_ID" "$ORIGINAL_RUN_ID"
  printf 'branch=%s\ncommit=%s\n' \
    "$(git -C "$REPO_ROOT" branch --show-current)" \
    "$(git -C "$REPO_ROOT" rev-parse HEAD)"
  printf 'dvc_version=%s\nisolated_workspace=%s\nisolated_cache=%s\n' \
    "$dvc_version" "$DVC_WORKSPACE" "$DVC_WORKSPACE/.dvc/cache"
  printf 'active_repository_dvc_config=read-only\nactive_repository_remote_url=%s\n' "$remote_url"
  printf 'pointer_path=%s\npointer_content_begin\n' "$pointer_path"
  cat -- "$pointer_path" || return 1
  printf 'pointer_content_end\npointer_sha256=%s\n' "$(sha256sum -- "$pointer_path" | awk '{print $1}')"
  printf 'restored_input_path=%s\npreserved_for_D-prime=true\n' "$RESTORED_INPUT"
  printf 'D-prime_output_directory=%s\n' "$OUTPUT_DIR"
  printf 'image_tag=whylap-repro-prerace:20261020T040920Z\nimage_id=%s\n' "$image_id"

  if "$dvc_bin" init --no-scm "$DVC_WORKSPACE"; then
    printf 'dvc_init_exit_code=0\n'
  else
    init_status=$?
    printf 'dvc_init_exit_code=%s\n' "$init_status"
    return "$init_status"
  fi
  mkdir -p -- "$DVC_WORKSPACE/$(dirname -- "$POINTER_REL")" || return 1
  cp -- "$pointer_path" "$DVC_WORKSPACE/$POINTER_REL" || return 1
  cache_dir="$DVC_WORKSPACE/.dvc/cache"
  mkdir -p -- "$cache_dir" || return 1
  cache_file_before="$(find "$cache_dir" -type f -print -quit)"
  if [[ -n "$cache_file_before" ]]; then
    printf 'Fresh DVC cache is not empty: %s\n' "$cache_file_before" >&2
    return 1
  fi
  if [[ -e "$RESTORED_INPUT" ]]; then
    printf 'Restored target already exists in the new workspace; refusing to use it.\n' >&2
    return 1
  fi

  (
    cd -- "$DVC_WORKSPACE" || exit 1
    "$dvc_bin" remote add --default gcs "$EXPECTED_REMOTE_URL"
  ) || return 1
  printf 'isolated_remote_name=gcs\nisolated_remote_url=%s\n' "$EXPECTED_REMOTE_URL"
  printf 'cache_file_count_before_pull=0\n'

  printf 'dvc_pull_command: cd -- %q && %q pull --remote gcs %q\n' \
    "$DVC_WORKSPACE" "$dvc_bin" "$POINTER_REL"
  if (cd -- "$DVC_WORKSPACE" && "$dvc_bin" pull --remote gcs "$POINTER_REL"); then
    pull_status=0
  else
    pull_status=$?
  fi
  printf 'dvc_pull_exit_code=%s\n' "$pull_status"
  if (( pull_status != 0 )); then
    printf 'B-prime stopped after failed DVC retrieval; no fallback source was used.\n' >&2
    printf 'dvc_pull_exit_code=%s\nvalidation_exit_code=not_run\nb_prime_exit_code=%s\n' \
      "$pull_status" "$pull_status" > "$EXIT_FILE"
    return "$pull_status"
  fi

  cache_blob="$cache_dir/files/md5/61/6f422b37f11ef7a538b9e02e979b60"
  if [[ ! -f "$RESTORED_INPUT" || ! -f "$cache_blob" ]]; then
    printf 'DVC did not materialize both the target and its fresh local cache object.\n' >&2
    printf 'dvc_pull_exit_code=0\nvalidation_exit_code=not_run\nb_prime_exit_code=1\n' > "$EXIT_FILE"
    return 1
  fi
  printf 'fresh_cache_object=%s\n' "$cache_blob"
  printf 'restored_size_bytes=%s\nrestored_sha256=%s\n' \
    "$(stat -c '%s' -- "$RESTORED_INPUT")" \
    "$(sha256sum -- "$RESTORED_INPUT" | awk '{print $1}')"

  if python3 "$SCRIPT_DIR/validate_prerace_dvc.py" \
    --input "$RESTORED_INPUT" \
    --report "$VALIDATION_REPORT" \
    --snapshot "$SNAPSHOT" \
    --repo-root "$REPO_ROOT" \
    --image-id "$image_id" \
    --dvc-version "$dvc_version" \
    --remote-url "$EXPECTED_REMOTE_URL"; then
    validation_status=0
  else
    validation_status=$?
  fi
  printf 'validation_exit_code=%s\n' "$validation_status"
  printf 'dvc_pull_exit_code=%s\nvalidation_exit_code=%s\nb_prime_exit_code=%s\n' \
    "$pull_status" "$validation_status" "$validation_status" > "$EXIT_FILE"
  return "$validation_status"
}

if [[ -e "$EVIDENCE_DIR" || -e "$DVC_WORKSPACE" || -e "$OUTPUT_DIR" ]]; then
  printf 'Refusing to overwrite B-prime evidence, workspace, or output directory.\n' >&2
  exit 1
fi
mkdir -p -- "$EVIDENCE_DIR" "$OUTPUT_DIR" || exit 1

run_stage 2>&1 | tee "$LOG"
pipeline_status=("${PIPESTATUS[@]}")
stage_status="${pipeline_status[0]}"
tee_status="${pipeline_status[1]}"
if (( tee_status != 0 )); then
  printf 'Log tee failed with exit code %s\n' "$tee_status" >&2
  exit 1
fi
if [[ ! -f "$EXIT_FILE" ]]; then
  printf 'dvc_pull_exit_code=not_started\nvalidation_exit_code=not_run\nb_prime_exit_code=%s\n' \
    "$stage_status" > "$EXIT_FILE" || exit 1
fi
printf 'wrapper_exit_code=%s\nlog_tee_exit_code=%s\n' "$stage_status" "$tee_status" \
  | tee -a "$LOG"
status_tee="${PIPESTATUS[1]}"
if (( status_tee != 0 )); then
  printf 'Failed to append the wrapper exit status to %s\n' "$LOG" >&2
  exit 1
fi
printf 'wrapper_exit_code=%s\n' "$stage_status" >> "$EXIT_FILE" || exit 1
exit "$stage_status"
