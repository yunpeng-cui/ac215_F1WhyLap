#!/usr/bin/env bash

set -uo pipefail

EXECUTION_ID=20261020T204008Z
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
EVIDENCE_ROOT="$REPO_ROOT/docs/evidence/reproduction-${EXECUTION_ID}/checkpoint-F-prime"
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)-$$"
ATTEMPT_DIR="$EVIDENCE_ROOT/attempt-$RUN_STAMP"
LOG="$ATTEMPT_DIR/F-prime-prerace-$RUN_STAMP.txt"
EXIT_FILE="$ATTEMPT_DIR/F-prime-prerace-$RUN_STAMP.exit"
REPORT="$ATTEMPT_DIR/F-prime-prerace-$RUN_STAMP.json"
SUMMARY="$ATTEMPT_DIR/F-prime-prerace-$RUN_STAMP-summary.txt"
PYTHON="${PYTHON:-python3}"

if [[ -e "$ATTEMPT_DIR" ]]; then
  printf 'Refusing to overwrite existing F-prime attempt directory: %s\n' "$ATTEMPT_DIR" >&2
  exit 1
fi
mkdir -p -- "$EVIDENCE_ROOT" || exit 1
mkdir -- "$ATTEMPT_DIR" || exit 1

run_comparison() {
  local status started ended
  printf 'execution_id=%s\nstage=F-prime\n' "$EXECUTION_ID"
  printf 'branch=%s\ncommit=%s\n' \
    "$(git -C "$REPO_ROOT" branch --show-current)" \
    "$(git -C "$REPO_ROOT" rev-parse HEAD)"
  printf 'd_prime_attempt=attempt-20261020T205640Z-20531\n'
  printf 'evidence_directory=%s\nreport_path=%s\nsummary_path=%s\n' \
    "$ATTEMPT_DIR" "$REPORT" "$SUMMARY"
  printf 'comparison_command: %q %q --repo-root %q --report %q --summary %q\n' \
    "$PYTHON" "$REPO_ROOT/reproduction/compare_prerace_fprime.py" "$REPO_ROOT" "$REPORT" "$SUMMARY"
  started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'comparison_started_utc=%s\n' "$started"
  if "$PYTHON" "$REPO_ROOT/reproduction/compare_prerace_fprime.py" \
    --repo-root "$REPO_ROOT" \
    --report "$REPORT" \
    --summary "$SUMMARY"; then
    status=0
  else
    status=$?
  fi
  ended="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'comparison_ended_utc=%s\ncomparison_exit_code=%s\n' "$ended" "$status"
  printf 'report_path=%s\nsummary_path=%s\n' "$REPORT" "$SUMMARY"
  printf 'comparison_exit_code=%s\n' "$status" > "$EXIT_FILE" || return 1
  return "$status"
}

run_comparison 2>&1 | tee "$LOG"
pipeline_status=("${PIPESTATUS[@]}")
comparison_status="${pipeline_status[0]}"
tee_status="${pipeline_status[1]}"
if (( tee_status != 0 )); then
  if [[ -f "$EXIT_FILE" ]]; then
    if ! printf 'wrapper_exit_code=1\nlog_tee_exit_code=%s\n' "$tee_status" >> "$EXIT_FILE"; then
      printf 'Failed to record F-prime wrapper status in %s\n' "$EXIT_FILE" >&2
    fi
  else
    if ! printf 'comparison_exit_code=%s\nwrapper_exit_code=1\nlog_tee_exit_code=%s\n' \
      "$comparison_status" "$tee_status" > "$EXIT_FILE"; then
      printf 'Failed to create F-prime exit record %s\n' "$EXIT_FILE" >&2
    fi
  fi
  printf 'Failed to write the complete F-prime log: %s\n' "$LOG" >&2
  exit 1
fi
if [[ ! -f "$EXIT_FILE" ]]; then
  printf 'comparison_exit_code=%s\n' "$comparison_status" > "$EXIT_FILE" || exit 1
fi
printf 'wrapper_exit_code=%s\nlog_tee_exit_code=%s\n' "$comparison_status" "$tee_status" \
  | tee -a "$LOG"
status_tee="${PIPESTATUS[1]}"
if (( status_tee != 0 )); then
  printf 'Failed to append wrapper status to %s\n' "$LOG" >&2
  exit 1
fi
printf 'wrapper_exit_code=%s\nlog_tee_exit_code=%s\n' "$comparison_status" "$tee_status" \
  >> "$EXIT_FILE" || exit 1
exit "$comparison_status"
