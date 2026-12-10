"""Run manifests: code/data hashes, dependency versions, splits, read seasons."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import config as C


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=C.REPO, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as exc:  # noqa: BLE001
            return f"unavailable: {exc}"

    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_files": len(run("status", "--porcelain").splitlines())}  # fmt: skip


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted((C.PROJECT / "wla").glob("*.py")) + sorted(C.PROJECT.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def deps() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for m in ["numpy", "pandas", "torch", "lightgbm", "sklearn", "pyarrow"]:
        try:
            out[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            out[m] = None
    return out


def manifest(run_dir: Path, extra: dict) -> dict:
    dev = json.loads(C.DEV_MANIFEST.read_text())
    m = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git": git_state(), "code_sha256": code_hash(), "deps": deps(),
        "data": {"dev_table": dev["dev_table"], "dev_table_sha256": dev["dev_table_sha256"],
                 "source_sha256": dev["source_sha256"], "seasons_read": dev["seasons"]},
        "test_seasons_opened": [],
        "snapshot_semantics": "retrospective lap-aligned (end of lap N for every running car); NOT wall-clock as-of",
        "features_numeric": C.NUMERIC, "categorical": C.CATEGORICAL, "compounds": C.COMPOUNDS,
        "forbidden_inputs": sorted(C.FORBIDDEN),
    }  # fmt: skip
    m.update(extra)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps(m, indent=2, default=str))
    return m
