"""Repository-compatible pre-race training entry point.

MODEL_VERSION takes precedence over the legacy PRERACE_MODEL_VERSION variable.

PRERACE_TRAINER picks the protocol:
  expanding (default)  train_prerace_expanding.py: every model refitted before every race on all
                       earlier races; five models; per-race scores, calibration (prerace-v0.4 onwards)
  frozen               train_prerace.py: fit once on seasons through 2022 (prerace-v0.2)
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import fsspec
import pandas as pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(command: list[str]) -> str:
    return subprocess.check_output(["git", *command], text=True).strip()


def _trainer() -> str:
    value = os.getenv("PRERACE_TRAINER", "expanding")
    if value not in {"expanding", "frozen"}:
        raise ValueError(f"PRERACE_TRAINER must be 'expanding' or 'frozen', not {value!r}")
    return value


def _train_expanding(input_path: str, output: str, model_version: str) -> None:
    """Run the expanding-window trainer locally, then copy its outputs to `output` (which may be gs://)."""
    import tempfile

    import train_prerace_expanding

    with tempfile.TemporaryDirectory() as tmp:
        local_input = Path(tmp) / "prerace.parquet"
        with fsspec.open(input_path, "rb") as source:
            local_input.write_bytes(source.read())
        local_output = Path(tmp) / "out"
        train_prerace_expanding.main(
            ["--data", str(local_input), "--out", str(local_output), "--version", model_version]
        )
        output_fs, output_ref = fsspec.core.url_to_fs(output)
        output_fs.makedirs(output_ref, exist_ok=True)
        for path in sorted(local_output.iterdir()):
            output_fs.put(str(path), f"{output_ref.rstrip('/')}/{path.name}")


def _version() -> str:
    return os.getenv("MODEL_VERSION") or os.getenv("PRERACE_MODEL_VERSION", "prerace-v0.5")


def _dvc_identity(repo: Path) -> dict:
    pointer = repo / "data/processed.dvc"
    if not pointer.exists():
        return {"status": "missing", "pointer": str(pointer)}
    text = pointer.read_text()
    identity = {"status": "pointer_present", "pointer": str(pointer), "pointer_sha256": _sha256(pointer)}
    for line in text.splitlines():
        if "md5:" in line:
            identity["dvc_md5"] = line.split("md5:", 1)[1].strip()
    identity["exact_input_match"] = False
    identity["note"] = "The cleaned prerace parquet is not individually represented by this directory pointer."
    return identity


def _provenance(repo: Path, input_path: str, output: str, data_version: str, model_version: str) -> dict:
    sources = [Path(__file__), Path(__file__).with_name("train_prerace.py"),
               Path(__file__).with_name("train_prerace_expanding.py")]  # fmt: skip
    git_status = _git(["status", "--short"])
    input_local = Path(input_path) if not input_path.startswith("gs://") else None
    return {
        "status": "captured_at_training_start",
        "input": {
            "path": input_path,
            "sha256": _sha256(input_local) if input_local and input_local.is_file() else None,
        },
        "data_root": os.getenv("DATA_ROOT", "/data"),
        "data_version": data_version,
        "model_version": model_version,
        "dvc": _dvc_identity(repo),
        "git": {
            "commit": _git(["rev-parse", "HEAD"]),
            "branch": _git(["branch", "--show-current"]),
            "dirty": bool(git_status),
            "status": git_status,
        },
        "source_hashes": {str(path): _sha256(path) for path in sources},
        "runtime": {"python": platform.python_version()},
        "output": output,
    }


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    data_root = os.getenv("DATA_ROOT", "/data").rstrip("/")
    data_version = os.getenv("DATA_VERSION", "v0.2")
    model_version = _version()
    input_path = f"{data_root}/processed/{data_version}/prerace.parquet"
    output = f"{data_root}/models/{model_version}"
    input_fs, input_ref = fsspec.core.url_to_fs(input_path)
    output_fs, output_ref = fsspec.core.url_to_fs(output)
    if output_fs.exists(output_ref):
        raise FileExistsError(f"refusing to overwrite existing pre-race release: {output}")
    if not input_fs.exists(input_ref) and os.getenv("PRERACE_INPUT"):
        input_path = os.environ["PRERACE_INPUT"]
        input_fs, input_ref = fsspec.core.url_to_fs(input_path)
    if not input_fs.exists(input_ref):
        raise FileNotFoundError(f"pre-race input not found: {input_path}")

    os.environ["PRERACE_MODEL_VERSION"] = model_version
    if _trainer() == "expanding":
        _train_expanding(input_path, output, model_version)
        provenance = _provenance(repo, input_path, output, data_version, model_version)
        provenance["trainer"] = "train_prerace_expanding.py"
        with fsspec.open(f"{output.rstrip('/')}/provenance.json", "w") as stream:
            stream.write(json.dumps(provenance, indent=2) + "\n")
        print(f"done: pre-race release saved to {output}")
        return

    from train_prerace import FEATURES, train

    raw = pd.read_parquet(input_path)
    report = train(raw, output)
    with fsspec.open(f"{output.rstrip('/')}/features.json", "w") as stream:
        stream.write(
            json.dumps(
                {"features": FEATURES, "baseline_features": ["GridPosition", "QualiPosition", "DriverForm3"]}, indent=2
            )
            + "\n"
        )
    provenance = _provenance(repo, input_path, output, data_version, model_version)
    with fsspec.open(f"{output.rstrip('/')}/provenance.json", "w") as stream:
        stream.write(json.dumps(provenance, indent=2) + "\n")
    config = {
        "data_root": data_root,
        "data_version": data_version,
        "model_version": model_version,
        "wandb_mode": os.getenv("PRERACE_WANDB_MODE", "disabled"),
    }
    from prerace_tracking import log_run

    log_run(report, output, config, provenance)
    print(f"done: pre-race release saved to {output}")


if __name__ == "__main__":
    main()
