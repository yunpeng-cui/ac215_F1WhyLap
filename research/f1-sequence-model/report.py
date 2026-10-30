"""Render the markdown tables of RESULTS.md from a run.json, so no number is copied by hand."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = [
    "leader_rule",
    "condlogit",
    "lightgbm",
    "ebm",
    "lightgbm_f2",
    "history1_lightgbm",
    "history_lightgbm",
    "scratch_winner",
    "pretrain_finetune",
    "pretrain_smalllr",
    "pretrain_frozen",
    "joint_multitask",
]


def fmt(value, digits=5):
    return "—" if value is None else f"{value:.{digits}f}"


def winner_table(run: dict) -> str:
    rows = ["| Model | Race-weighted Brier | Row Brier | Early (rw) | Middle (rw) | Late (rw) | Late (row) | Top pick |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model in ORDER:
        m = run["metrics"].get(model)
        if m is None:
            continue
        rows.append(
            f"| `{model}` | {fmt(m['race_weighted_brier'])} | {fmt(m['row_brier'])} | {fmt(m['early_race_weighted_brier'])} "
            f"| {fmt(m['middle_race_weighted_brier'])} | {fmt(m['late_race_weighted_brier'])} | {fmt(m['late_row_brier'])} "
            f"| {fmt(m['top_pick'], 3)} |"
        )
    return "\n".join(rows)


def paired_table(run: dict, candidate: str, kind: str) -> str:
    rows = [f"| `{candidate}` minus | Mean Δ ({kind}) | 95% CI | Candidate better in |",
            "|---|---:|---|---:|"]
    for key, c in run["paired_race_bootstrap"][kind].items():
        if not key.startswith(f"{candidate}_vs_"):
            continue
        lo, hi = c["ci95"]
        rows.append(
            f"| `{key.split('_vs_')[1]}` | {c['mean_candidate_minus_baseline']:+.5f} | [{lo:+.5f}, {hi:+.5f}] "
            f"| {c['candidate_wins']}/{c['races']} |"
        )
    return "\n".join(rows)


def forecast_table(run: dict) -> str:
    pooled = run["forecast_pooled"]
    base = pooled["baselines"]
    names = ["pretrain_only", "pretrain_finetune", "pretrain_smalllr", "pretrain_frozen", "joint_multitask"]
    rows = ["| Target | Metric | Persistence | Other baseline | " + " | ".join(f"`{n}`" for n in names) + " |",
            "|---|---|---:|---:|" + "---:|" * len(names)]
    other = {"GapToLeader": "trend", "PaceRel3": "trend", "TyreLife": "ageing"}
    for target, digits in (("Position", 3), ("GapToLeader", 3), ("PaceRel3", 5), ("TyreLife", 3)):
        for metric in ("mae", "rmse"):
            label = other.get(target)
            extra = f"{label}: {fmt(base[target].get(f'{label}_{metric}'), digits)}" if label else "—"
            cells = [fmt(pooled[n][target].get(f"model_{metric}"), digits) for n in names]
            rows.append(f"| {target} | {metric.upper()} | {fmt(base[target][f'persistence_{metric}'], digits)} | {extra} | "
                        + " | ".join(cells) + " |")
    for target, ref in (("StopIncrement", "pit_flag_rule"), ("PitEntry", None)):
        for metric in ("precision", "recall", "average_precision"):
            ref_cell = fmt(base[target].get(f"{ref}_{metric}"), 3) if ref else (
                f"base rate {fmt(base[target]['event_rate'], 3)}" if metric == "average_precision" else "—")
            cells = [fmt(pooled[n][target].get(f"model_{metric}"), 3) for n in names]
            rows.append(f"| {target} | {metric} | — | {ref_cell} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def forecast_wins_table(run: dict) -> str:
    wins = run["forecast_race_wins"]
    names = list(wins)
    rows = ["| Races beating persistence | " + " | ".join(f"`{n}`" for n in names) + " |", "|---|" + "---:|" * len(names)]
    for target in ("Position", "GapToLeader", "PaceRel3", "TyreLife"):
        for metric in ("mae", "rmse"):
            cells = [f"{wins[n][f'{target}_{metric}_races_beating_persistence']}/{wins[n][f'{target}_races']}" for n in names]
            rows.append(f"| {target} {metric.upper()} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def lambda_table(run: dict) -> str:
    counts = {}
    for fold in run["folds"]:
        counts[fold["lambda_selected"]] = counts.get(fold["lambda_selected"], 0) + 1
    return ", ".join(f"λ={k:g}: {v} folds" for k, v in sorted(counts.items()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--candidates", default="joint_multitask,scratch_winner,history_lightgbm")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run = json.loads(args.run.read_text(encoding="utf-8"))
    parts = []
    parts.append("## Winner\n\n" + winner_table(run) + "\n")
    for candidate in args.candidates.split(","):
        for kind in ("race_weighted", "row"):
            parts.append(f"### {candidate} paired ({kind})\n\n" + paired_table(run, candidate, kind) + "\n")
    parts.append("## Forecast (pooled)\n\n" + forecast_table(run) + "\n")
    parts.append("## Forecast race wins\n\n" + forecast_wins_table(run) + "\n")
    parts.append("## λ selected\n\n" + lambda_table(run) + "\n")
    args.out.write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
