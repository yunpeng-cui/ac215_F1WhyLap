"""Publish trained models or trusted pre-race experiment outputs.

Run from the repo root after `make pipeline`:  make publish   (= uv run python scripts/publish_artifacts.py)
Options: --task prerace|inrace|all (default all), --no-dvc (copy only), or
--experiment-source/--artifact-version for a trusted pre-race experiment package.

What it does for each task:
  1. reads DATA_ROOT and the model version from .env (falls back to .env.example)
  2. copies the files the API serves into data/artifacts/<version>/ (local or gs:// source)
  3. writes manifest.json with the SHA-256 and size of every file
  4. runs `dvc add` on the Parquet and joblib files, so git only stores the small .dvc pointers
Then: git add data/artifacts/<version>, `make data-push` (uploads the file contents to the bucket), commit.
Publishing to an existing version is refused: bump the version in .env instead of overwriting a shared one.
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
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO / "data" / "artifacts"
# Files copied per task: (source folder under DATA_ROOT, file name). "{v}" is the model version.
FILES = {
    "prerace": [
        ("models/{v}", "features_and_predictions.parquet"),
        ("models/{v}", "model.joblib"),
        ("models/{v}", "features.json"),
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
EXPERIMENT_REQUIRED = {
    "Season",
    "Round",
    "DriverId",
    "Split",
    "FinishPosition",
    "original_Position",
    "original_WinProbability",
    "original_PodiumProbability",
    "expanded_Position",
    "expanded_WinProbability",
    "expanded_PodiumProbability",
}
DISPLAY_COLUMNS = ["Driver", "Team"]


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
    """One JSON line, same shape as the containers' logs (see docs/guides/monitoring.md)."""
    print(json.dumps({"severity": severity, "message": message, "event": event, **fields}, default=str), flush=True)


def _record_manifest(manifest: dict, target: Path) -> None:
    for path in sorted(target.iterdir()):
        if path.name != "manifest.json":
            manifest["files"][path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size}


def _copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(source.read_bytes())


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def _enriched_predictions(source: Path, input_path: Path, destination: Path) -> None:
    predictions = pd.read_parquet(source)
    missing = sorted(EXPERIMENT_REQUIRED - set(predictions.columns))
    if missing:
        raise ValueError(f"{source} is missing required prediction columns: {missing}")
    keys = ["Season", "Round", "DriverId"]
    if predictions.duplicated(keys).any():
        raise ValueError(f"{source} contains duplicate prediction keys: {keys}")
    raw = pd.read_parquet(input_path)
    required_input = set(keys + DISPLAY_COLUMNS)
    missing_input = sorted(required_input - set(raw.columns))
    if missing_input:
        raise ValueError(f"{input_path} is missing display columns: {missing_input}")
    if raw.duplicated(keys).any():
        raise ValueError(f"{input_path} contains duplicate input keys: {keys}")
    display = raw[keys + DISPLAY_COLUMNS].copy()
    enriched = predictions.merge(display, on=keys, how="left", validate="one_to_one", indicator=True)
    if not enriched["_merge"].eq("both").all():
        missing_keys = enriched.loc[enriched["_merge"].ne("both"), keys].to_dict("records")
        raise ValueError(f"{source} has prediction keys missing from verified input: {missing_keys[:5]}")
    enriched = enriched.drop(columns="_merge")
    ordered = keys + DISPLAY_COLUMNS + [c for c in enriched.columns if c not in keys + DISPLAY_COLUMNS]
    enriched[ordered].to_parquet(destination, index=False)


def publish_experiment(
    source: Path,
    version: str,
    input_path: Path,
    metadata_source: Path,
    use_dvc: bool,
) -> None:
    """Package one trusted experiment using the normal pre-race artifact contract."""
    target = ARTIFACTS / version
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing release: {target}")
    target.mkdir(parents=True)
    is_lgbm = (source / "baseline_bundles.joblib").exists()
    mappings = {
        "model.joblib": source / "model_bundle.joblib",
        "features.json": source / "feature_list.json",
        "metrics.json": source / "metrics.json",
        "provenance.json": source / "provenance.json",
        "selected_settings.json": source / "selected_settings.json",
    }
    if is_lgbm:
        mappings["baseline_bundles.joblib"] = source / "baseline_bundles.joblib"
    else:
        mappings["config.json"] = source / "config.json"
    for name, path in mappings.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing experiment artifact: {path}")
        _copy_file(path, target / name)
    _enriched_predictions(source / "predictions.parquet", input_path, target / "features_and_predictions.parquet")
    for name in ("historical_grid_rates.csv", "cleaning_report.json", "excluded_entries.json"):
        path = metadata_source / name
        if not path.is_file():
            raise FileNotFoundError(f"missing verified pre-race metadata: {path}")
        _copy_file(path, target / name)
    manifest = {
        "artifactVersion": version,
        "dataVersion": "v0.2",
        "sourceExperiment": str(source),
        "trainingInputSha256": sha256(input_path),
        "modelFamily": "lightgbm" if is_lgbm else "random_forest",
        "files": {},
    }
    _record_manifest(manifest, target)
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if use_dvc:
        tracked = [str(target / path.name) for path in target.iterdir() if path.suffix in DVC_TRACKED]
        subprocess.run(["dvc", "add", *tracked], cwd=REPO, check=True)
    log_event(
        "step_done",
        f"[publish-experiment] {source} -> {_display_path(target)}",
        step="publish-experiment",
        model_version=version,
        files=manifest["files"],
        dvc=use_dvc,
    )


def publish(task: str, env: dict[str, str], use_dvc: bool) -> None:
    data_root = env["DATA_ROOT"].rstrip("/")
    version, data_version = env[VERSION_VAR[task]], env["DATA_VERSION"]
    target = ARTIFACTS / version
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing release: {target}")
    target.mkdir(parents=True)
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
    parser.add_argument("--experiment-source", type=Path, help="trusted pre-race experiment directory")
    parser.add_argument("--artifact-version", help="new destination version for --experiment-source")
    parser.add_argument("--experiment-input", type=Path, default=REPO / "data/processed/prerace_v02_clean.parquet")
    parser.add_argument("--metadata-source", type=Path, default=REPO / "data/artifacts/prerace-v0.2")
    args = parser.parse_args()
    if bool(args.experiment_source) != bool(args.artifact_version):
        parser.error("--experiment-source and --artifact-version must be supplied together")
    if args.experiment_source:
        publish_experiment(
            args.experiment_source, args.artifact_version, args.experiment_input, args.metadata_source, not args.no_dvc
        )
        return
    env = load_env()
    for task in ["prerace", "inrace"] if args.task == "all" else [args.task]:
        publish(task, env, use_dvc=not args.no_dvc)
    print("next: git add data/artifacts, make data-push, then commit the .dvc pointers and manifests")


if __name__ == "__main__":
    main()
