"""Monitoring for a pipeline step: one JSON line per event on stdout.

Locally the lines end up in logs/<target>_<time>.log (Makefile tee); on GCP, Cloud Logging parses each line into
jsonPayload (severity, message, event, ...). Same file in data-processor and model-trainer: keep them identical.

    with monitored_step("process-prerace", data_version=DATA_VERSION) as summary:
        ...
        summary["rows"] = len(df)          # whatever belongs in the step_done line

Events: step_start, step_done (with the summary fields and duration_s), step_failed (ERROR, with the traceback).
"""

import contextlib
import json
import time
import traceback
from collections.abc import Iterator

import pandas as pd


def log_event(event: str, message: str, severity: str = "INFO", **fields) -> None:
    """Print one JSON line. `message` is the readable summary, the rest are searchable fields."""
    # same line format as src/api-service/monitoring.py, so one Logs Explorer filter covers API and pipeline
    record = {"severity": severity, "message": message, "event": event, **fields}
    print(json.dumps(record, default=str, ensure_ascii=False), flush=True)


@contextlib.contextmanager
def monitored_step(step: str, **fields) -> Iterator[dict]:
    """Log start / done / failed around a pipeline step; the yielded dict is added to the done line."""
    started = time.perf_counter()
    log_event("step_start", f"[{step}] start", step=step, **fields)
    summary: dict = {}  # the caller fills this inside the `with` block (rows, races, metrics, ...)
    try:
        yield summary  # the body of the `with` block runs here
    except Exception as exc:
        # the step raised: log one ERROR line with the traceback (this is what the errors alert counts)
        duration = round(time.perf_counter() - started, 1)
        log_event(
            "step_failed", f"[{step}] FAILED after {duration}s: {exc!r}"[:500], severity="ERROR", step=step,
            duration_s=duration, error=repr(exc)[:300], traceback=traceback.format_exc()[-3000:], **fields,
        )  # fmt: skip
        raise  # re-raise so the container exits non-zero and the next step does not start
    duration = round(time.perf_counter() - started, 1)
    # success: one INFO line carrying the duration and whatever the step put in `summary`
    log_event("step_done", f"[{step}] done in {duration}s", step=step, duration_s=duration, **fields, **summary)


def null_share(df: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """Share of missing values per column (data quality signal); columns absent from df are skipped."""
    return {c: round(float(df[c].isna().mean()), 4) for c in columns if c in df.columns}
