"""Publish trained models: copy models/<version>/ from DATA_ROOT into data/artifacts/<version>/ and track with DVC.

Run from the repo root after `make pipeline`:  make publish   (= uv run python scripts/publish_artifacts.py)
Options: --task prerace|inrace|all (default all), --no-dvc (copy only)

What it does for each task:
  1. reads DATA_ROOT and the model version from .env (falls back to .env.example)
  2. copies the files the API serves into data/artifacts/<version>/ (local or gs:// source)
  3. writes manifest.json with the SHA-256 and size of every file
  4. runs `dvc add` on the Parquet and joblib files, so git only stores the small .dvc pointers
Then: git add data/artifacts/<version>, `make data-push` (uploads the file contents to the bucket), commit.
Publishing to an existing version replaces its files: bump the version in .env instead of overwriting a shared one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import fsspec

REPO = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO / "data" / "artifacts"
# Files copied per task: (source folder under DATA_ROOT, file name). "{v}" is the model version.
FILES = {
    "prerace": [
        ("models/{v}", "features_and_predictions.parquet"),
        ("models/{v}", "model.joblib"),
        ("models/{v}", "metrics.json"),
        ("models/{v}", "historical_grid_rates.csv"),
        ("processed/{d}", "_meta_prerace.json"),
        ("processed/{d}", "prerace_excluded.json"),
    ],
    "inrace": [
        ("models/{v}", "predictions.parquet"),
        ("models/{v}", "model.joblib"),
        ("models/{v}", "metrics.json"),
        ("processed/{d}", "_meta_inrace.json"),
        ("processed/{d}", "race_quality.parquet"),
    ],
}
VERSION_VAR = {"prerace": "PRERACE_MODEL_VERSION", "inrace": "INRACE_MODEL_VERSION"}
DVC_TRACKED = {".parquet", ".joblib"}


def load_env() -> dict[str, str]:
    """KEY=value lines from .env.example, overridden by .env, overridden by the real environment."""
    values = {}
    for name in [".env.example", ".env"]:
        path = REPO / name
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip()
    values.update({k: v for k, v in os.environ.items() if k in values or k == "DATA_ROOT"})
    return values


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def log_event(event: str, message: str, severity: str = "INFO", **fields) -> None:
    """One JSON line, same shape as the containers' logs (see docs/monitoring.md)."""
    print(json.dumps({"severity": severity, "message": message, "event": event, **fields}, default=str), flush=True)


def publish(task: str, env: dict[str, str], use_dvc: bool) -> None:
    data_root = env["DATA_ROOT"].rstrip("/")
    version, data_version = env[VERSION_VAR[task]], env["DATA_VERSION"]
    target = ARTIFACTS / version
    target.mkdir(parents=True, exist_ok=True)
    manifest = {"artifactVersion": version, "dataVersion": data_version, "source": data_root, "files": {}}
    log_event("step_start", f"[publish-{task}] {data_root}/models/{version} -> {target.relative_to(REPO)}",
              step=f"publish-{task}", model_version=version, data_version=data_version)  # fmt: skip

    for folder, name in FILES[task]:
        source = f"{data_root}/{folder.format(v=version, d=data_version)}/{name}"
        fs, source_path = fsspec.core.url_to_fs(source)
        if not fs.exists(source_path):
            log_event("step_failed", f"[publish-{task}] missing {source}: run `make pipeline` first", severity="ERROR",
                      step=f"publish-{task}", missing=source)  # fmt: skip
            sys.exit(1)
        destination = target / name
        fs.get(source_path, str(destination))
        manifest["files"][name] = {"sha256": sha256(destination), "bytes": destination.stat().st_size}
        print(f"copied {source} -> {destination.relative_to(REPO)}")

    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if use_dvc:
        tracked = [str(target / name) for _, name in FILES[task] if Path(name).suffix in DVC_TRACKED]
        subprocess.run(["dvc", "add", *tracked], cwd=REPO, check=True)
    log_event("step_done", f"[publish-{task}] {len(manifest['files'])} files published to {target.relative_to(REPO)}",
              step=f"publish-{task}", model_version=version, files=manifest["files"], dvc=use_dvc)  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["prerace", "inrace", "all"], default="all")
    parser.add_argument("--no-dvc", action="store_true", help="copy the files but do not run dvc add")
    args = parser.parse_args()
    env = load_env()
    for task in ["prerace", "inrace"] if args.task == "all" else [args.task]:
        publish(task, env, use_dvc=not args.no_dvc)
    print("next: git add data/artifacts, make data-push, then commit the .dvc pointers and manifests")


if __name__ == "__main__":
    main()
