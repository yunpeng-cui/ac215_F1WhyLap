#!/usr/bin/env bash

set -uo pipefail

RUN_ID=20261020T040920Z
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
EVIDENCE_DIR="$REPO_ROOT/docs/evidence/reproduction-${RUN_ID}/checkpoint-F"
PYTHON="${PYTHON:-python3}"

mkdir -p "$EVIDENCE_DIR" || exit 1
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
PREFIX="$EVIDENCE_DIR/checkpoint-F-comparison-${STAMP}"
LOG="${PREFIX}.txt"
REPORT="${PREFIX}.json"
SUMMARY="${PREFIX}-summary.txt"
if [[ -e "$LOG" || -e "$REPORT" || -e "$SUMMARY" ]]; then
  printf 'Refusing to overwrite existing checkpoint F evidence for %s\n' "$STAMP" >&2
  exit 1
fi

{
  printf 'run_id=%s\n' "$RUN_ID"
  printf 'comparison_started_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'log_path=%s\nreport_path=%s\nsummary_path=%s\n' "$LOG" "$REPORT" "$SUMMARY"
  printf 'comparison_command: %q %q --repo-root %q --timestamp %q --report %q --summary %q\n' \
    "$PYTHON" "$REPO_ROOT/reproduction/compare_results.py" "$REPO_ROOT" "$STAMP" "$REPORT" "$SUMMARY"

  if "$PYTHON" "$REPO_ROOT/reproduction/compare_results.py" \
    --repo-root "$REPO_ROOT" \
    --timestamp "$STAMP" \
    --report "$REPORT" \
    --summary "$SUMMARY"; then
    COMPARE_STATUS=0
  else
    COMPARE_STATUS=$?
  fi

  printf 'comparison_ended_utc=%s\ncomparison_exit_code=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$COMPARE_STATUS"
  exit "$COMPARE_STATUS"
} 2>&1 | tee "$LOG"

PIPELINE_STATUS=("${PIPESTATUS[@]}")
COMPARE_STATUS="${PIPELINE_STATUS[0]}"
TEE_STATUS="${PIPELINE_STATUS[1]}"
if (( TEE_STATUS != 0 )); then
  WRAPPER_STATUS=1
else
  WRAPPER_STATUS="$COMPARE_STATUS"
fi
printf 'wrapper_exit_code=%s\nlog_tee_exit_code=%s\n' "$WRAPPER_STATUS" "$TEE_STATUS" | tee -a "$LOG"
STATUS_TEE_STATUS="${PIPESTATUS[1]}"
if (( TEE_STATUS != 0 || STATUS_TEE_STATUS != 0 )); then
  printf 'Failed to write the complete checkpoint F log: %s\n' "$LOG" >&2
  exit 1
fi
exit "$WRAPPER_STATUS"
