"""Data and model checks on the artifacts the API serves (the two layers lecture 17 adds to system health).

Every check writes one JSON line (`data_check` or `model_check`, ERROR when it fails) and the results are
kept in memory for GET /api/checks and GET /api/metrics. They run in a background thread when the API
starts, again on GET /api/checks?refresh=1, and from the command line:

    cd src/api-service && uv run python checks.py        # exit code 1 when any check fails

Data quality (per artifact): the file exists, rows and races match manifest.json, SHA-256 matches the
manifest when it records one, no key column has more than 5% missing values, probabilities are within
[0, 1] with podium >= win, and in-race win probabilities add up to about 1 per lap.

Model performance (per artifact, prediction against outcome on the held-out split): win Brier and winner
top pick recomputed from the served predictions and the real result. The model must beat its naive
baseline (grid order before the race, the current leader during it) and the recomputed Brier must match
the published metrics.json within a tolerance, so a wrong or corrupted file is caught before a viewer is.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import monitoring
import pandas as pd

NULL_SHARE_LIMIT = 0.05  # a key column missing more than this is a data problem
LAP_SUM_TOLERANCE = 0.15  # per-lap sum of win probabilities must be within 1 +- this
BRIER_TOLERANCE = 0.002  # recomputed vs published Brier (absolute)
# P(win) can never exceed P(podium). Gaps up to WIN_ABOVE_PODIUM_NOISE are sampling / rounding noise (the
# conditional logit derives podium from 400 Monte Carlo draws). The LightGBM and EBM exports model the two
# targets separately and disagree on 1 to 2% of rows (max gap 0.77); that is logged as a WARNING, and only a
# share above WIN_ABOVE_PODIUM_LIMIT (a broken export) fails the check.
WIN_ABOVE_PODIUM_NOISE = 0.01
WIN_ABOVE_PODIUM_LIMIT = 0.05

# The checked artifacts: name -> how to load it (set by main.py through `configure`)
_sources: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()  # the startup thread writes _last while a request may be reading it
# The most recent results, kept in memory for GET /api/checks and the summary in GET /api/metrics
_last: dict[str, Any] = {"ranAt": None, "status": "not run", "data": [], "model": []}


def configure(sources: dict[str, dict[str, Any]]) -> None:
    """sources[name] = {"task": "preRace"|"inRace", "dir": Path, "file": str, "load": callable, "model_id": str}."""
    _sources.clear()
    _sources.update(sources)


def last_results() -> dict:
    with _lock:
        return dict(_last)


# ---------- helpers ----------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        # read 1 MB at a time so a large Parquet file is never held in memory whole
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()  # 64 hex characters: the file's fingerprint


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}  # a missing or broken manifest / metrics file means "nothing to compare with", not a crash


def manifest_counts(manifest: dict) -> tuple[int | None, int | None, str | None]:
    """rows, races, sha256 of the prediction file from either manifest layout we have."""
    pred = manifest.get("predictionFile") or {}  # layout written by the in-race v0.4 release
    files = manifest.get("files") or {}  # layout written by scripts/publish_artifacts.py
    sha = pred.get("sha256") or next((v.get("sha256") for k, v in files.items() if k.endswith(".parquet")), None)
    rows = pred.get("rows", manifest.get("rows"))
    races = pred.get("races", manifest.get("races"))
    return rows, races, (sha.lower() if sha else None)


def find_metric(tree: Any, key: str, model_id: str | None = None) -> dict | None:
    """First dict holding `key` under a held-out split in metrics.json, whichever layout wrote it.

    prerace-v0.2:  metrics.test.<model_id>.win_brier (float) and metrics.test.grid.win_brier
    inrace-v0.2:   test.all.win_brier.{model, leader_baseline}
    inrace-v0.4:   metrics.validation.<model_id>.all.win_brier.{model, baseline}
    """
    # walk down: split -> model id (if present) -> "all" (if present) until a dict holds `key`
    for split in ("test", "validation"):
        node = tree.get(split) if isinstance(tree, dict) else None
        if node is None and isinstance(tree.get("metrics"), dict):
            node = tree["metrics"].get(split)
        if node is None:
            continue
        if model_id and isinstance(node.get(model_id), dict):
            node = node[model_id]
        if isinstance(node.get("all"), dict):
            node = node["all"]
        if key in node:
            return node
    return None


def published_brier(task: str, metrics: dict, model_id: str) -> tuple[float | None, float | None]:
    """(model win Brier, baseline win Brier) as metrics.json states them, or None when absent."""
    if task == "preRace":
        node = find_metric(metrics, "win_brier", model_id)
        base = find_metric(metrics, "win_brier", "grid")
        return (node or {}).get("win_brier"), (base or {}).get("win_brier")
    node = find_metric(metrics, "win_brier", model_id)
    if not node:
        return None, None
    brier = node["win_brier"]  # in-race files store {"model": x, "baseline": y} under win_brier
    return brier.get("model"), brier.get("baseline", brier.get("leader_baseline"))


# ---------- data checks ----------


def data_check(name: str, source: dict, df: pd.DataFrame) -> dict:
    task, directory, file = source["task"], Path(source["dir"]), source["file"]
    path = directory / file
    # manifest.json was written when the file was published; it says what the file should be
    manifest = read_json(directory / "manifest.json")
    m_rows, m_races, m_sha = manifest_counts(manifest)
    problems: list[str] = []  # anything added here makes the check fail (ERROR line, alert)

    # 1. Shape: same number of rows and races as the manifest says (catches a truncated or stale file)

    rows, races = len(df), int(df[["Season", "Round"]].drop_duplicates().shape[0])
    if m_rows is not None and m_rows != rows:
        problems.append(f"rows {rows} != manifest {m_rows}")
    if m_races is not None and m_races != races:
        problems.append(f"races {races} != manifest {m_races}")
    # 2. Fingerprint: SHA-256 of the file equals the manifest's (only when the manifest records one)
    sha_ok = None
    if m_sha:
        sha_ok = sha256_file(path) == m_sha
        if not sha_ok:
            problems.append("sha256 differs from manifest")

    # 3. Missing values: the columns the page cannot work without, per task
    if task == "preRace":
        key_columns = ["GridPosition", "FinishPosition", "original_WinProbability", "expanded_WinProbability"]
        prob_pairs = [("original_WinProbability", "original_PodiumProbability"),
                      ("expanded_WinProbability", "expanded_PodiumProbability")]  # fmt: skip
    else:
        key_columns = ["Position", "win_prob", "podium_prob", "LapNumber"]
        prob_pairs = [("win_prob", "podium_prob")]
    # isna().mean() is the share of missing values in a column (0.02 = 2%)
    null_share = {c: round(float(df[c].isna().mean()), 4) for c in key_columns if c in df.columns}
    for column, share in null_share.items():
        if share > NULL_SHARE_LIMIT:
            problems.append(f"{column} missing {share:.1%}")

    # 4. Probability sanity: inside [0, 1], and P(win) should not exceed P(podium)
    warnings: list[str] = []  # logged as WARNING, do not fail the check
    for win, podium in prob_pairs:
        if not df[win].dropna().between(0, 1).all() or not df[podium].dropna().between(0, 1).all():
            problems.append(f"{win} / {podium} outside [0, 1]")
        gap = df[win] - df[podium]
        above = float((gap > WIN_ABOVE_PODIUM_NOISE).mean())  # share of rows where win beats podium by > 0.01
        if above > WIN_ABOVE_PODIUM_LIMIT:
            problems.append(f"{win} above {podium} by more than {WIN_ABOVE_PODIUM_NOISE} on {above:.1%} of rows "
                            f"(max gap {float(gap.max()):.3f})")  # fmt: skip
        elif above > 0:
            warnings.append(f"{win} above {podium} by more than {WIN_ABOVE_PODIUM_NOISE} on {above:.2%} of rows")

    # 5. In-race only: exactly one car wins, so the win probabilities on a lap must add up to about 1
    lap_sum = None
    if task == "inRace":
        sums = df.groupby(["Season", "Round", "LapNumber"])["win_prob"].sum()
        lap_sum = {"min": round(float(sums.min()), 3), "max": round(float(sums.max()), 3)}
        if (sums - 1).abs().max() > LAP_SUM_TOLERANCE:
            problems.append(f"win probabilities per lap sum to {lap_sum['min']} .. {lap_sum['max']}")

    result = {
        "artifact": name,
        "task": task,
        "path": str(path),
        "rows": rows,
        "races": races,
        "manifest_rows": m_rows,
        "manifest_races": m_races,
        "sha256_ok": sha_ok,
        "null_share": null_share,
        "lap_win_sum": lap_sum,
        "status": "failed" if problems else "ok",
        "problems": problems,
        "warnings": warnings,
    }
    if problems:
        message, severity = "FAILED: " + "; ".join(problems), "ERROR"
    elif warnings:
        message, severity = f"ok with warnings ({rows} rows, {races} races): " + "; ".join(warnings), "WARNING"
    else:
        message, severity = f"ok ({rows} rows, {races} races)", "INFO"
    # One JSON line per artifact. status="failed" is what the "WhyLap data check failed" alert counts.
    monitoring.log_event("data_check", f"[data_check] {name}: {message}", severity=severity, **result)
    return result


# ---------- model checks ----------


def model_check(name: str, source: dict, df: pd.DataFrame) -> list[dict]:
    """Prediction vs outcome on the held-out rows; one result per model column in the artifact."""
    task, directory = source["task"], Path(source["dir"])
    metrics = read_json(directory / "metrics.json")  # the numbers published when the model was trained
    results = []

    # Pick the rows the model was NOT trained on, the real outcome, and the naive baseline to beat

    if task == "preRace":
        held = df[df["Split"].astype(str).str.lower() == "test"]
        won = (held["FinishPosition"] == 1).astype(float)  # 1.0 for the race winner, 0.0 for everyone else
        variants = [("original", "original_WinProbability"), ("expanded", "expanded_WinProbability")]
        baseline_prob = (held["GridPosition"] == 1).astype(float)  # pole position wins
    else:
        split = df["split"].astype(str).str.lower()
        # every non-training row: validation and test together (67 races for the v0.4 models)
        held = df[split != "train"] if (split != "train").any() else df
        won = held["won"].astype(float)
        variants = [(source.get("model_id", name), "win_prob")]
        baseline_prob = (held["Position"] == 1).astype(float)  # the current leader wins

    # Brier score = mean of (predicted probability - outcome)^2. 0 is perfect, lower is better.
    baseline_brier = float(((baseline_prob - won) ** 2).mean())
    for model_id, column in variants:
        prob = held[column].astype(float)
        brier = float(((prob - won) ** 2).mean())  # the model's win Brier, recomputed from the served file
        # top pick: per race, the row with the highest win probability; was that driver the winner?
        picks = held.loc[held.groupby(["Season", "Round"])[column].idxmax()]
        top_pick = float((picks["FinishPosition"] == 1).mean()) if "FinishPosition" in held else None
        pub_model, pub_base = published_brier(task, metrics, model_id)
        problems = []
        # Rule 1: the model must beat the naive baseline, otherwise it has no skill worth showing
        if brier >= baseline_brier:
            problems.append(f"win Brier {brier:.4f} does not beat the baseline {baseline_brier:.4f}")
        # Rule 2: the recomputed score must match metrics.json within 0.002, otherwise the served file is
        # not the one the published metrics describe (wrong version, stale or corrupted)
        if pub_model is not None and abs(brier - pub_model) > BRIER_TOLERANCE:
            problems.append(f"win Brier {brier:.4f} differs from published {pub_model:.4f}")
        result = {
            "artifact": name,
            "task": task,
            "model_id": model_id,
            "rows": int(len(held)),
            "races": int(held[["Season", "Round"]].drop_duplicates().shape[0]),
            "win_brier": round(brier, 5),
            "baseline_brier": round(baseline_brier, 5),
            "published_brier": pub_model,
            "published_baseline_brier": pub_base,
            "winner_top_pick": round(top_pick, 4) if top_pick is not None else None,
            "status": "failed" if problems else "ok",
            "problems": problems,
        }
        # One JSON line per model. status="failed" is what the "WhyLap model check failed" alert counts,
        # and win_brier is the value charted on the dashboard (metric whylap_model_win_brier).
        monitoring.log_event(
            "model_check",
            f"[model_check] {model_id}: "
            + (
                "FAILED: " + "; ".join(problems)
                if problems
                else f"ok (win Brier {brier:.4f} vs baseline {baseline_brier:.4f}, top pick {top_pick:.1%})"
            ),  # fmt: skip
            severity="ERROR" if problems else "INFO",
            **result,
        )
        results.append(result)
    return results


# ---------- runner ----------


def run_all(log_skipped: bool = True) -> dict:
    """Run every configured check, remember and return the results."""
    started = time.perf_counter()
    data, model = [], []
    for name, source in _sources.items():  # one entry per served artifact, registered by main.py
        path = Path(source["dir"]) / source["file"]
        # a file that is not installed (no `make data-pull`) is "skipped" with a WARNING, not a failure
        if not path.exists():
            if log_skipped:
                monitoring.log_event("data_check", f"[data_check] {name}: skipped, {path.name} not installed",
                                     severity="WARNING", artifact=name, task=source["task"], status="skipped",
                                     path=str(path))  # fmt: skip
            data.append({"artifact": name, "task": source["task"], "status": "skipped", "path": str(path)})
            continue
        try:
            df = source["load"]()  # the same cached loader the endpoints use, so we check what is served
            data.append(data_check(name, source, df))
            model.extend(model_check(name, source, df))
        except Exception as exc:  # a check must never take the API down; the failure is the finding
            error = repr(exc)[:300]
            monitoring.log_event("data_check", f"[data_check] {name}: FAILED: {error}", severity="ERROR",
                                 artifact=name, task=source["task"], status="failed", error=error)  # fmt: skip
            data.append({"artifact": name, "task": source["task"], "status": "failed", "problems": [repr(exc)[:300]]})
    failed = [r for r in data + model if r["status"] == "failed"]
    result = {
        "ranAt": pd.Timestamp.now(tz="UTC").isoformat(),
        "durationMs": round((time.perf_counter() - started) * 1000),
        "status": "failed" if failed else "ok",
        "failed": len(failed),
        "data": data,
        "model": model,
    }
    with _lock:
        _last.clear()
        _last.update(result)
    # Summary line for the whole run: ERROR when anything failed (counted by the "WhyLap errors" alert)
    monitoring.log_event(
        "checks_done",
        f"[checks] {result['status']}: {len(data)} data checks, {len(model)} model checks, {len(failed)} failed",
        severity="ERROR" if failed else "INFO",
        status=result["status"], failed=len(failed), durationMs=result["durationMs"],
    )  # fmt: skip
    return result


def run_in_background(delay_s: float = 1.0) -> threading.Thread:
    """Startup hook: run the checks after the server is up so a cold start answers requests first."""

    def target() -> None:
        time.sleep(delay_s)  # let uvicorn start accepting requests first
        try:
            run_all()
        except Exception as exc:  # pragma: no cover
            monitoring.log_event("checks_done", f"[checks] crashed: {exc!r}", severity="ERROR", status="failed")

    # daemon=True: the thread never blocks the process from exiting
    thread = threading.Thread(target=target, name="whylap-checks", daemon=True)
    thread.start()
    return thread


def summary(results: dict | None = None) -> dict:
    """Compact view for /api/metrics: status per artifact and model."""
    results = results or last_results()
    return {
        "ranAt": results.get("ranAt"),
        "status": results.get("status"),
        "data": {r["artifact"]: r["status"] for r in results.get("data", [])},
        "model": {
            r["model_id"]: {
                "status": r["status"],
                "win_brier": r.get("win_brier"),
                "baseline_brier": r.get("baseline_brier"),
            }
            for r in results.get("model", [])
        },  # fmt: skip
    }


def main(argv: list[str] | None = None) -> int:
    """Command line: run the checks on the installed artifacts and print the results."""
    import checks as configured  # the instance main.py configures (this file runs as __main__)
    import main as api  # registers the artifacts with checks.configure

    del api
    result = configured.run_all()
    print(json.dumps(configured.summary(result), indent=2))
    # exit code 1 on failure, so `make checks` (or a CI step) fails when a check does
    return 1 if result["status"] != "ok" else 0


if __name__ == "__main__":
    sys.exit(main())
