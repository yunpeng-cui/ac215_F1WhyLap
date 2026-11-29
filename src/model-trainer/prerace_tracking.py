"""Explicit W&B tracking modes for the pre-race trainer."""

from __future__ import annotations

import os

VALID_MODES = {"disabled", "offline", "online"}


def mode() -> str:
    value = os.getenv("PRERACE_WANDB_MODE", "disabled").strip().lower()
    if value not in VALID_MODES:
        raise ValueError(f"PRERACE_WANDB_MODE must be one of {sorted(VALID_MODES)}, got {value!r}")
    return value


def log_run(report: dict, output: str, config: dict, provenance: dict) -> None:
    tracking_mode = mode()
    if tracking_mode == "disabled":
        return

    project = os.getenv("WANDB_PROJECT", "whylap-prerace")
    entity = os.getenv("WANDB_ENTITY") or None
    api_key_present = bool(os.getenv("WANDB_API_KEY"))
    if tracking_mode == "online" and not api_key_present:
        raise RuntimeError("PRERACE_WANDB_MODE=online requires WANDB_API_KEY")

    import wandb

    init_kwargs = {
        "project": project,
        "entity": entity,
        "config": {**config, "provenance": provenance, "tracking_mode": tracking_mode},
        "mode": "offline" if tracking_mode == "offline" else None,
        "reinit": "create_new",
    }
    init_kwargs = {key: value for key, value in init_kwargs.items() if value is not None}
    run = wandb.init(**init_kwargs)
    if run is None:
        raise RuntimeError("W&B returned no run handle")
    try:
        metrics = {}
        for split, methods in report["metrics"].items():
            for name, values in methods.items():
                for key in (
                    "mae",
                    "rmse",
                    "win_brier",
                    "podium_brier",
                    "winner_pick_accuracy",
                    "podium_overlap",
                    "podium_exact",
                ):
                    metrics[f"{split}/{name}/{key}"] = values[key]
        run.log(metrics)
        calibration = report["metrics"]["validation"]["original"]["calibration"]["win"]
        run.log(
            {
                "calibration_metrics": wandb.Table(
                    data=[[row["bin"], row["count"], row["predicted"], row["observed"]] for row in calibration],
                    columns=["bin", "count", "predicted", "observed"],
                )
            }
        )
        artifact = wandb.Artifact(f"prerace-{report['model_version']}", type="model")
        for name in ("model.joblib", "features.json", "metrics.json", "provenance.json"):
            source = f"{output.rstrip('/')}/{name}"
            if source.startswith("gs://"):
                artifact.add_reference(source)
            else:
                artifact.add_file(source)
        run.log_artifact(artifact)
    finally:
        run.finish()
