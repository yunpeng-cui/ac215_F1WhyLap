"""Weights & Biases logging for the sequence study, with an offline fallback that never drops a run.

`online` tries the hosted service and falls back to `offline` if initialisation fails (no network,
no credentials, timeout). An offline run is written under `<dir>/wandb/offline-run-*` and can be
uploaded later with `wandb sync <that directory>`. `disabled` is for unit tests only.
"""

from __future__ import annotations

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def flatten(prefix: str, value, out: dict | None = None) -> dict:
    """Nested dict -> {'a/b/c': number}; lists and strings are skipped (they go in tables/config)."""
    out = {} if out is None else out
    if isinstance(value, dict):
        for key, child in value.items():
            flatten(f"{prefix}/{key}" if prefix else str(key), child, out)
    elif isinstance(value, bool):
        out[prefix] = int(value)
    elif isinstance(value, (int, float)) and value is not None:
        cleaned = _clean(float(value))
        if cleaned is not None:
            out[prefix] = cleaned
    return out


class Tracker:
    """Thin wrapper so the experiment code is identical with or without W&B."""

    def __init__(self, run, requested_mode: str, mode: str, fallback_reason: str | None):
        self.run, self.requested_mode, self.mode, self.fallback_reason = run, requested_mode, mode, fallback_reason

    @classmethod
    def start(cls, mode: str, project: str, name: str, group: str, job_type: str, tags: list[str], config: dict):
        if mode == "disabled":
            return cls(None, mode, "disabled", None)
        import wandb

        kwargs = dict(
            project=project,
            name=name,
            group=group,
            job_type=job_type,
            tags=tags,
            config=config,
            dir=str(HERE),
            reinit="create_new",
        )
        if mode == "online":
            try:
                run = wandb.init(mode="online", settings=wandb.Settings(init_timeout=90), **kwargs)
                return cls(run, mode, "online", None)
            except Exception as exc:  # noqa: BLE001 - any failure must fall back, not lose the run
                reason = f"{type(exc).__name__}: {exc}"
                print(f"W&B online init failed ({reason}); falling back to offline", flush=True)
                run = wandb.init(mode="offline", **kwargs)
                return cls(run, mode, "offline", reason)
        run = wandb.init(mode="offline", **kwargs)
        return cls(run, mode, "offline", None)

    def log(self, values: dict, step: int | None = None) -> None:
        if self.run is not None and values:
            self.run.log(values, step=step)

    def summary(self, values: dict) -> None:
        if self.run is not None:
            for key, value in values.items():
                self.run.summary[key] = value

    def table(self, key: str, frame) -> None:
        if self.run is None or frame is None or len(frame) == 0:
            return
        import wandb

        self.run.log({key: wandb.Table(dataframe=frame.reset_index(drop=True))})

    def artifact(self, name: str, kind: str, files: dict[str, Path], metadata: dict) -> None:
        if self.run is None:
            return
        import wandb

        artifact = wandb.Artifact(name=name, type=kind, metadata=metadata)
        for logical, path in files.items():
            if Path(path).exists():
                artifact.add_file(str(path), name=logical)
        self.run.log_artifact(artifact)

    def info(self) -> dict:
        if self.run is None:
            return {"mode": "disabled"}
        info = {
            "requested_mode": self.requested_mode,
            "mode": self.mode,
            "fallback_reason": self.fallback_reason,
            "project": self.run.project,
            "id": self.run.id,
            "name": self.run.name,
            "group": self.run.group,
        }
        if self.mode == "online":
            info["url"] = self.run.url
        else:
            info["sync_dir"] = str(Path(self.run.dir).parent)
            info["sync_command"] = f'wandb sync "{Path(self.run.dir).parent}"'
        return info

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
