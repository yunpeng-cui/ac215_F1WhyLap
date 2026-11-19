"""Monitoring for the API: structured logs, request / error tracking and in-process metrics.

Everything is one JSON line per event on stdout. Cloud Run ships stdout to Cloud Logging, which parses the line
into jsonPayload (severity, message, event, ...). Locally the lines show up in `docker compose logs api` and in
logs/<target>_<time>.log. No agent, no extra package.

Events (filter in Cloud Logging with jsonPayload.event="..."):
  http_request      every API call: method, path, status, duration_ms, query (system health)
  http_error        unhandled exception: ERROR with traceback (error tracking)
  artifact_loaded   a prediction file was read: rows, races, null share of key columns (data quality)
  prediction        a forecast or lap snapshot was served: race, model, split, lap, top driver (model performance)
  agent_query       written by agent.py: outcome, tools, tokens, duration
GET /api/metrics returns the counters kept in memory since the process started (per instance, reset on restart).
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from collections import Counter, deque
from collections.abc import Callable

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

# Paths not worth a log line: the compose healthcheck polls /api/health every 5 s, static files are not API calls
QUIET_PATHS = {"/api/health", "/api/metrics", "/favicon.ico"}
LATENCY_WINDOW = 2000  # last N request durations kept for the percentiles


def log_event(event: str, message: str, severity: str = "INFO", **fields) -> None:
    """Print one JSON line. `message` is the readable summary, the other fields are searchable."""
    # Cloud Logging reads these three keys specially: "severity" sets the log level, "message" is the
    # summary line shown in Logs Explorer, and everything else lands under jsonPayload.<name>.
    # "event" is our own key: every filter, metric and alert selects on jsonPayload.event.
    record = {"severity": severity, "message": message, "event": event, **fields}
    # JSON escapes preserve the original text while remaining safe on Windows
    # consoles whose active code page cannot encode every race or driver name.
    # stdout is the whole transport: Cloud Run forwards it to Cloud Logging, Docker to `docker compose logs`.
    # default=str turns Paths / Timestamps into text instead of raising; flush=True so a crash loses nothing.
    print(json.dumps(record, default=str, ensure_ascii=True), flush=True)


class Metrics:
    """Counters since process start. Thread safe because uvicorn may serve requests from a thread pool."""

    def __init__(self) -> None:
        self.started = time.time()  # for uptime_s in the snapshot
        self.lock = threading.Lock()  # guards the counters when two requests finish at the same time
        self.requests = Counter()  # (method, route) -> count
        self.status = Counter()  # "2xx" / "4xx" / "5xx" -> count
        self.errors = Counter()  # route -> unhandled exceptions
        self.predictions = Counter()  # "preRace:original" / "inRace:<model>" -> count
        self.agent = Counter()  # outcome -> count
        self.latency_ms: deque[float] = deque(maxlen=LATENCY_WINDOW)
        self.artifacts: dict[str, dict] = {}  # name -> what was loaded
        self.extras: dict[str, Callable[[], dict]] = {}  # name -> provider merged into the snapshot (checks)

    def record_request(self, method: str, route: str, status: int, duration_ms: float) -> None:
        """Count one finished request. Called by the middleware below for every /api/* call."""
        with self.lock:
            self.requests[f"{method} {route}"] += 1
            self.status[f"{status // 100}xx"] += 1  # 200 -> "2xx", 404 -> "4xx", 500 -> "5xx"
            self.latency_ms.append(duration_ms)  # deque(maxlen=2000): the oldest duration falls off

    def snapshot(self) -> dict:
        """What GET /api/metrics returns. In memory, per instance: it resets when Cloud Run scales to zero."""
        with self.lock:
            latencies = sorted(self.latency_ms)  # copy under the lock, compute the percentiles outside it

        def pct(p: float) -> float | None:
            # p-th percentile of the last 2000 durations: the value at position p * n in the sorted list
            return round(latencies[min(len(latencies) - 1, int(p * len(latencies)))], 1) if latencies else None

        return {
            "uptime_s": round(time.time() - self.started),
            "requests_total": sum(self.status.values()),
            "requests_by_status": dict(self.status),
            "requests_by_route": dict(self.requests),
            "errors_by_route": dict(self.errors),
            "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "p99": pct(0.99), "window": len(latencies)},
            "predictions_served": dict(self.predictions),
            "agent_queries": dict(self.agent),
            "artifacts": self.artifacts,
            # extras: other modules plug in here. main.py registers "checks" -> checks.summary,
            # so the data and model check status shows up in /api/metrics too.
            **{name: provider() for name, provider in self.extras.items()},
        }


# One shared instance for the whole process; main.py, agent.py and checks.py all use this object
metrics = Metrics()


def log_artifact(name: str, df: pd.DataFrame, key_columns: list[str], path: str) -> None:
    """Data quality line when a prediction file is read (once per process, the loaders are cached)."""
    info = {
        "path": path,
        "rows": len(df),
        "races": int(df[["Season", "Round"]].drop_duplicates().shape[0]),
        "null_share": {c: round(float(df[c].isna().mean()), 4) for c in key_columns if c in df.columns},
    }
    metrics.artifacts[name] = info  # shown under "artifacts" in /api/metrics
    worst = max(info["null_share"].values(), default=0.0)  # the most incomplete key column
    log_event(
        "artifact_loaded", f"[artifact] {name}: {info['rows']} rows, {info['races']} races, max null share {worst}",
        # more than 5% missing in a key column is worth a WARNING; the hard failure is in checks.data_check
        severity="WARNING" if worst > 0.05 else "INFO", artifact=name, **info,
    )  # fmt: skip


def log_prediction(
    task: str, model_id: str, race_id: str, split: str | None, drivers: list[dict], lap: int | None = None
) -> None:
    """Model performance line for every forecast or lap snapshot served: who is on top and how confident."""
    metrics.predictions[f"{task}:{model_id}"] += 1  # e.g. "preRace:original", counted in /api/metrics
    top = drivers[0] if drivers else {}  # drivers arrive sorted by win probability, so [0] is the favourite
    prob = top.get("winProbability")
    message = f"[prediction] {task} {race_id} {model_id}" + (f" lap {lap}" if lap else "")
    if prob is not None:
        message += f": {top.get('code')} {round(100 * prob)}% win"
    log_event(
        "prediction", message, task=task, model_id=model_id, race_id=race_id, split=split, lap=lap,
        drivers=len(drivers), top_driver=top.get("driverId"), top_win_probability=prob,
    )  # fmt: skip


def install(app: FastAPI) -> None:
    """Request logging middleware, unhandled error logging and GET /api/metrics."""

    # A middleware wraps every request: code before call_next runs first, code after it runs when
    # the endpoint has answered. That is how one function can time and log all routes.
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        path = request.url.path
        started = time.perf_counter()  # monotonic clock, for measuring a duration
        try:
            response = await call_next(request)  # run the actual endpoint
        except Exception as exc:
            # Starlette would answer 500 without a trace in the log; write it, count it, then answer 500 ourselves
            duration_ms = round((time.perf_counter() - started) * 1000, 1)
            metrics.errors[path] += 1  # "errors_by_route" in /api/metrics
            metrics.record_request(request.method, path, 500, duration_ms)
            # severity ERROR: this line is what the "WhyLap errors" alert counts (metric whylap_errors).
            # The traceback is kept (last 3000 chars) so the cause can be read in Logs Explorer.
            log_event(
                "http_error", f"[api] {request.method} {path} 500 {duration_ms}ms {exc!r}"[:500], severity="ERROR",
                method=request.method, path=path, status=500, duration_ms=duration_ms,
                error=repr(exc)[:300], traceback=traceback.format_exc()[-3000:],
            )  # fmt: skip
            # the client gets a plain 500 with no internals; the detail stays in the log
            return JSONResponse({"detail": "internal server error"}, status_code=500)
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        # health checks, /api/metrics itself and static frontend files are not logged (too noisy)
        if path in QUIET_PATHS or not path.startswith("/api/"):
            return response
        metrics.record_request(request.method, path, response.status_code, duration_ms)
        # 5xx is our fault (ERROR, alerts), 4xx is a bad request from the client (WARNING), the rest is INFO
        severity = "ERROR" if response.status_code >= 500 else "WARNING" if response.status_code >= 400 else "INFO"
        log_event(
            "http_request", f"[api] {request.method} {path} {response.status_code} {duration_ms}ms", severity=severity,
            method=request.method, path=path, query=str(request.url.query), status=response.status_code,
            duration_ms=duration_ms,
        )  # fmt: skip
        return response

    @app.get("/api/metrics")
    def api_metrics():
        """Counters since this instance started: requests, errors, latency percentiles, predictions, agent calls."""
        return metrics.snapshot()
