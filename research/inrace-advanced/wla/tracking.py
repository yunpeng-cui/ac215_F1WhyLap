"""W&B tracking: one W&B run per finished job, built from the job's saved log JSON.

The JSON on disk is the source of truth; W&B mirrors it (config, per-epoch curves, metrics,
timing). Online is tried first; on any failure the run is written offline under
`wandb/offline-run-*` with a sync command recorded in `<run_dir>/wandb_runs.jsonl` — it is never
reported as synced unless the online init succeeded. Re-publishing a job is skipped.

  .venv\\Scripts\\python.exe -m wla.tracking results\\A-dev2023-won   # backfill finished jobs
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

from . import config as C

PROJECT = os.getenv("WLA_WANDB_PROJECT", "whylap-inrace-advanced")
MODE = os.getenv("WLA_WANDB_MODE", "online")  # online | offline | disabled


def _flat(prefix, v, out):
    if isinstance(v, dict):
        for k, x in v.items():
            _flat(f"{prefix}/{k}" if prefix else str(k), x, out)
    elif isinstance(v, bool):
        out[prefix] = int(v)
    elif isinstance(v, (int, float)) and v is not None and math.isfinite(float(v)):
        out[prefix] = float(v)
    return out


def publish(log_path: Path, run_dir: Path) -> dict | None:
    if MODE == "disabled":
        return None
    log_path, run_dir = Path(log_path), Path(run_dir)
    ledger = run_dir / "wandb_runs.jsonl"
    done = set()
    if ledger.exists():
        done = {json.loads(l)["job"] for l in ledger.read_text().splitlines() if l.strip()}
    job = log_path.stem
    if job in done:
        return None
    import wandb

    info = json.loads(log_path.read_text())
    man = json.loads((run_dir / "manifest.json").read_text())
    model = info.get("model") or info.get("family")
    cfg = dict(info.get("config", {}), model=model, fold=info.get("fold"), seed=info.get("seed"),
               horizon=info.get("horizon"), track=man.get("track"), task=man.get("task"), scheme=man.get("scheme"),
               code_sha256=man.get("code_sha256"), data_sha256=man.get("data", {}).get("dev_table_sha256"),
               test_seasons_opened=man.get("test_seasons_opened"), snapshot_semantics=man.get("snapshot_semantics"))  # fmt: skip
    kw = dict(project=PROJECT, name=job, group=run_dir.name, job_type=f"track{man.get('track')}",
              tags=[f"track{man.get('track')}", str(man.get("scheme")), str(model), "lap-aligned", "exploratory-2026-12"],
              config=cfg, dir=str(C.PROJECT), reinit="create_new")  # fmt: skip
    mode, reason = MODE, None
    try:
        run = wandb.init(mode=MODE, settings=wandb.Settings(init_timeout=90, silent=True), **kw)
    except Exception as exc:  # noqa: BLE001
        mode, reason = "offline", f"{type(exc).__name__}: {exc}"
        run = wandb.init(mode="offline", **kw)
    for c in info.get("curves", []) or []:
        run.log({"epoch": c["epoch"], "train_loss": c["train_loss"], "val_loss": c["val_loss"], "seconds": c.get("seconds")})
    summ = _flat("", {k: v for k, v in info.items() if k not in ("curves", "config", "excluded_snapshots")}, {})
    for k, v in summ.items():
        run.summary[k] = v
    rec = {"job": job, "mode": mode, "fallback_reason": reason, "id": run.id, "project": PROJECT, "group": run_dir.name}
    if mode == "online":
        rec["url"] = run.url
    else:
        rec["sync_command"] = f'wandb sync "{Path(run.dir).parent}"'
    run.finish()
    with open(ledger, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def backfill(run_dir: str) -> None:
    run = Path(run_dir)
    for p in sorted((run / "logs").glob("*.json")):
        r = publish(p, run)
        if r:
            print(r.get("url") or r.get("sync_command"), flush=True)


if __name__ == "__main__":
    backfill(sys.argv[1])
