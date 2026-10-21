#!/usr/bin/env bash

set -uo pipefail

RUN_ID=20261020T040920Z
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
EVIDENCE_DIR="$REPO_ROOT/docs/evidence/reproduction-${RUN_ID}/checkpoint-C"

usage() {
  printf 'Usage: bash reproduction/build-images.sh {all|prerace|inrace}\n' >&2
}

run_stage() {
  local stage="$1"
  local source_context
  local locked_context
  local dockerfile
  local image
  local stamp
  local log
  local build_status
  local tee_status
  local status_line_tee_status
  local -a pipeline_status

  case "$stage" in
    prerace)
      source_context="$REPO_ROOT/prerace-v02-With dashboard"
      locked_context="$REPO_ROOT/reproduction/prerace"
      dockerfile="$REPO_ROOT/reproduction/docker/Dockerfile.prerace"
      image="whylap-repro-prerace:${RUN_ID}"
      ;;
    inrace)
      source_context="$REPO_ROOT/src/model-trainer"
      locked_context="$REPO_ROOT/reproduction/inrace"
      dockerfile="$REPO_ROOT/reproduction/docker/Dockerfile.inrace"
      image="whylap-repro-inrace:${RUN_ID}"
      ;;
    *)
      usage
      return 2
      ;;
  esac

  mkdir -p "$EVIDENCE_DIR" || return $?
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  log="$EVIDENCE_DIR/checkpoint-C-${stage}-build-${stamp}.txt"
  if [[ -e "$log" ]]; then
    printf 'Refusing to overwrite existing log: %s\n' "$log" >&2
    return 1
  fi

  printf 'Building %s; full log: %s\n' "$image" "$log"
  docker buildx build \
    --load \
    --progress=plain \
    --build-context "source=$source_context" \
    --build-context "locked=$locked_context" \
    --file "$dockerfile" \
    --tag "$image" \
    "$REPO_ROOT/reproduction/docker" 2>&1 | tee "$log"
  pipeline_status=("${PIPESTATUS[@]}")
  build_status="${pipeline_status[0]}"
  tee_status="${pipeline_status[1]}"

  printf '\ncheckpoint_C_%s_build_exit_code=%s\n' "$stage" "$build_status" | tee -a "$log"
  pipeline_status=("${PIPESTATUS[@]}")
  status_line_tee_status="${pipeline_status[1]}"
  if (( tee_status != 0 || status_line_tee_status != 0 )); then
    printf 'Failed to write build log: %s\n' "$log" >&2
    if (( build_status == 0 )); then
      return 1
    fi
  fi
  return "$build_status"
}

if (( $# != 1 )); then
  usage
  exit 2
fi

case "$1" in
  all)
    run_stage prerace && run_stage inrace
    ;;
  prerace|inrace)
    run_stage "$1"
    ;;
  *)
    usage
    exit 2
    ;;
esac
