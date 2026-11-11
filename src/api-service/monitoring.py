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
    record = {"severity": severity, "message": message, "event": event, **fields}
    # JSON escapes preserve the original text while remaining safe on Windows
    # consoles whose active code page cannot encode every race or driver name.
    print(json.dumps(record, default=str, ensure_ascii=True), flush=True)


class Metrics:
    """Counters since process start. Thread safe because uvicorn may serve requests from a thread pool."""

    def __init__(self) -> None:
        self.started = time.time()
        self.lock = threading.Lock()
        self.requests = Counter()  # (method, route) -> count
        self.status = Counter()  # "2xx" / "4xx" / "5xx" -> count
        self.errors = Counter()  # route -> unhandled exceptions
        self.predictions = Counter()  # "preRace:original" / "inRace:<model>" -> count
        self.agent = Counter()  # outcome -> count
        self.latency_ms: deque[float] = deque(maxlen=LATENCY_WINDOW)
        self.artifacts: dict[str, dict] = {}  # name -> what was loaded
        self.extras: dict[str, Callable[[], dict]] = {}  # name -> provider merged into the snapshot (checks)

    def record_request(self, method: str, route: str, status: int, duration_ms: float) -> None:
        with self.lock:
            self.requests[f"{method} {route}"] += 1
            self.status[f"{status // 100}xx"] += 1
            self.latency_ms.append(duration_ms)

    def snapshot(self) -> dict:
        with self.lock:
            latencies = sorted(self.latency_ms)

        def pct(p: float) -> float | None:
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
            **{name: provider() for name, provider in self.extras.items()},
        }


metrics = Metrics()


def log_artifact(name: str, df: pd.DataFrame, key_columns: list[str], path: str) -> None:
    """Data quality line when a prediction file is read (once per process, the loaders are cached)."""
    info = {
        "path": path,
        "rows": len(df),
        "races": int(df[["Season", "Round"]].drop_duplicates().shape[0]),
        "null_share": {c: round(float(df[c].isna().mean()), 4) for c in key_columns if c in df.columns},
    }
    metrics.artifacts[name] = info
    worst = max(info["null_share"].values(), default=0.0)
    log_event(
        "artifact_loaded", f"[artifact] {name}: {info['rows']} rows, {info['races']} races, max null share {worst}",
        severity="WARNING" if worst > 0.05 else "INFO", artifact=name, **info,
    )  # fmt: skip


def log_prediction(
    task: str, model_id: str, race_id: str, split: str | None, drivers: list[dict], lap: int | None = None
) -> None:
    """Model performance line for every forecast or lap snapshot served: who is on top and how confident."""
    metrics.predictions[f"{task}:{model_id}"] += 1
    top = drivers[0] if drivers else {}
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

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        path = request.url.path
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            # Starlette would answer 500 without a trace in the log; write it, count it, then answer 500 ourselves
            duration_ms = round((time.perf_counter() - started) * 1000, 1)
            metrics.errors[path] += 1
            metrics.record_request(request.method, path, 500, duration_ms)
            log_event(
                "http_error", f"[api] {request.method} {path} 500 {duration_ms}ms {exc!r}"[:500], severity="ERROR",
                method=request.method, path=path, status=500, duration_ms=duration_ms,
                error=repr(exc)[:300], traceback=traceback.format_exc()[-3000:],
            )  # fmt: skip
            return JSONResponse({"detail": "internal server error"}, status_code=500)
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        if path in QUIET_PATHS or not path.startswith("/api/"):
            return response
        metrics.record_request(request.method, path, response.status_code, duration_ms)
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
