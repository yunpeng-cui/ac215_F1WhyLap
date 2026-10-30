"""Weights & Biases logging for backtest runs.

What W&B is, in one paragraph. It stores one record per training run. Your code calls
`wandb.init(config=...)` to open a run, `wandb.log({...})` repeatedly to append rows of numbers to
it, and `finish()` to close it. Anything in `config` is a *setting you chose* and is fixed for the
whole run; anything passed to `log` is a *measurement* and carries a step number, which is what
the charts plot against. Nothing here is required to get results: every run also writes a local
`run.json` holding the same information, and W&B is the comparison view on top of it.

Two things this version fixes.

**It streams.** A backtest over 24 races is several minutes of silence if the only thing logged
is the final number. Now every race appends a row, so the charts fill in as the run goes and you
can watch whether the model is beating the baseline long before it finishes.

**The names survive truncation.** A table column is about ten characters wide, so
`all/win_brier/model` and `all/win_brier/baseline` both render as "ALL/WIN_BR" and cannot be told
apart. Every name below is distinct in its first few characters, and each carries the period it
was measured on, because a validation number and a test number must never be mistaken for one
another.

    WANDB_MODE=offline ...   # records locally, no account needed; upload later with `wandb sync`
    uv run python tracking.py --backfill <root>/backtests     # after `wandb login`
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

PROJECT = os.getenv("WANDB_PROJECT", "whylap-inrace")
PERIOD_TAG = {"validation": "val", "test": "test"}


def _wandb():
    try:
        import wandb
    except ImportError:
        return None
    return wandb


def summary_metrics(results: dict, period: str = "validation") -> dict[str, float]:
    """The numbers worth comparing between runs, named to stay distinct when truncated."""
    tag = PERIOD_TAG.get(period, period)
    overall = results.get("all", {})
    late = results.get("by_stage", {}).get("75-100%", {})
    flat: dict[str, float] = {}

    def put(key: str, block: dict, field: str = "model"):
        value = block.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[key] = float(value)

    put(f"{tag}/brier_win", overall.get("win_brier", {}))
    put(f"{tag}/base_brier_win", overall.get("win_brier", {}), "baseline")
    put(f"{tag}/brier_podium", overall.get("podium_brier", {}))
    put(f"{tag}/ece_win", overall.get("win_ece", {}))
    put(f"{tag}/logloss_win", overall.get("win_logloss", {}))
    put(f"{tag}/toppick", overall.get("winner_top_pick", {}))
    put(f"{tag}/base_toppick", overall.get("winner_top_pick", {}), "baseline")
    put(f"{tag}/late_brier_win", late.get("win_brier", {}))
    put(f"{tag}/late_base_brier", late.get("win_brier", {}), "baseline")
    put(f"{tag}/late_toppick", late.get("winner_top_pick", {}))
    # Race-equal-weighted, beside the row-pooled figures above. A long race or a race that keeps
    # its whole field cannot carry more weight than a short or attrition-hit one.
    put(f"{tag}/rw_brier_win", overall.get("win_brier_race_weighted", {}))
    put(f"{tag}/rw_base_win", overall.get("win_brier_race_weighted", {}), "baseline")
    put(f"{tag}/rw_late_brier", late.get("win_brier_race_weighted", {}))
    put(f"{tag}/rw_late_base", late.get("win_brier_race_weighted", {}), "baseline")

    # Skill: above zero means the model beats "the leader wins", below means it does not. This is
    # the column to sort by, because a Brier score alone is dominated by race difficulty.
    for name, block in (
        ("skill_win", overall.get("win_brier", {})),
        ("late_skill", late.get("win_brier", {})),
        ("rw_skill_win", overall.get("win_brier_race_weighted", {})),
        ("rw_late_skill", late.get("win_brier_race_weighted", {})),
    ):
        model, baseline = block.get("model"), block.get("baseline")
        if isinstance(model, (int, float)) and baseline:
            flat[f"{tag}/{name}"] = 1.0 - model / baseline

    # The season goes first: "season_2025_brier" and "season_2026_brier" both truncate to
    # "season_202" in a table header, which is exactly the collision this naming avoids.
    for season, block in (results.get("by_season") or {}).items():
        put(f"{tag}/s{season}_brier", block.get("win_brier", {}))
    flat[f"{tag}/rows"] = float(overall.get("rows", 0))
    flat[f"{tag}/races"] = float(overall.get("races", 0))
    return flat


class Run:
    """A live W&B run, or a no-op when W&B is unavailable or unconfigured."""

    def __init__(self, handle):
        self.handle = handle

    @property
    def url(self) -> str | None:
        return getattr(self.handle, "url", None) if self.handle is not None else None

    def log(self, payload: dict) -> None:
        if self.handle is not None:
            self.handle.log(payload)

    def finish(self, summary: dict | None = None) -> None:
        if self.handle is None:
            return
        if summary:
            self.handle.summary.update({k: v for k, v in summary.items() if v is not None})
        self.handle.finish()


def start_run(
    name: str, config: dict, project: str = PROJECT, tags: list[str] | None = None, group: str | None = None
) -> Run:
    """Open a run. Returns a no-op handle rather than failing when W&B is not set up."""
    wandb = _wandb()
    if wandb is None:
        return Run(None)
    try:
        return Run(wandb.init(project=project, name=name, config=config, tags=tags or [], group=group, reinit=True))
    except Exception as exc:
        print(f"  [wandb] could not start a run: {type(exc).__name__}: {exc}", flush=True)
        return Run(None)


def log_run(
    manifest: dict, name: str | None = None, project: str = PROJECT, tags: list[str] | None = None
) -> str | None:
    """Send a finished run's manifest in one call. Used by --backfill."""
    config = dict(manifest.get("config", {}))
    period = manifest.get("period", "validation")
    config.update(
        {
            "period": period,
            "data_version": manifest.get("data_version"),
            "data_rows": manifest.get("data_rows"),
            "n_features": len(manifest.get("features", [])),
            "code_commit": manifest.get("code_commit"),
            "retrains": manifest.get("fits"),
        }
    )
    run = start_run(name or "backfill", config, project, tags)
    run.finish({**summary_metrics(manifest.get("metrics", {}), period), "seconds": manifest.get("seconds")})
    return run.url


def backfill(folder: Path, project: str = PROJECT) -> int:
    manifests = sorted(folder.glob("*/run.json"))
    if not manifests:
        print(f"no run.json found under {folder.resolve()}")
        if folder.exists():
            print(f"  that folder exists and holds: {sorted(p.name for p in folder.iterdir())[:10]}")
        else:
            print("  that folder does not exist")
        return 1
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        url = log_run(manifest, name=path.parent.name, project=project, tags=["backfill"])
        print(f"  {path.parent.name:<20} {url or 'logged locally'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backfill", type=Path, required=True)
    parser.add_argument("--project", default=PROJECT)
    args = parser.parse_args()
    return backfill(args.backfill, args.project)


if __name__ == "__main__":
    raise SystemExit(main())
