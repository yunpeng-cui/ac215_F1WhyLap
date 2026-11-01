"""Hashes and code state recorded with every research run.

The research directory is not committed, so a git commit alone does not identify the code that
produced a number. Each research source file is hashed as well, together with the repository
modules the baseline exporter imports.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
IMPORTED_REPO_FILES = [
    "src/model-trainer/backtest.py",
    "src/model-trainer/features.py",
    "src/model-trainer/ebm.py",
    "src/model-trainer/gbm.py",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def code_state() -> dict:
    research_files = sorted(
        p for p in HERE.rglob("*.py") if not {"__pycache__", "wandb", "results"} & set(p.relative_to(HERE).parts)
    )
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "research_dir_tracked": bool(_git("ls-files", "--", str(HERE.relative_to(REPO)))),
        "research_file_sha256": {str(p.relative_to(HERE)).replace("\\", "/"): sha256(p) for p in research_files},
        "imported_repo_file_status": {
            name: _git("status", "--porcelain", "--", name) or "clean" for name in IMPORTED_REPO_FILES
        },
        "imported_repo_file_sha256": {name: sha256(REPO / name) for name in IMPORTED_REPO_FILES if (REPO / name).exists()},
    }
