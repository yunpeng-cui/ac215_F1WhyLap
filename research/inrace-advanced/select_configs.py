"""Pick one config per neural family from a dev2023 run (dev data only) -> configs/*_selected.json.

  .venv\\Scripts\\python.exe select_configs.py A results\\A-dev2023-won
  .venv\\Scripts\\python.exe select_configs.py B results\\B-dev2023
A criterion: dev race-weighted Brier. B criterion: mean over targets of MAE / persistence MAE (h=1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

KEEP = ["lookback", "hidden", "dropout", "layers", "lr", "wd", "tree", "use_ids"]


def main(track: str, run: str):
    """Mean score over every (fold, seed) job of a config; only configs with the full set of jobs compete."""
    groups = {}
    for p in Path(run, "logs").glob("*.json"):
        d = json.loads(p.read_text())
        fam = d.get("model") or d.get("family")
        if track == "A":
            score = d["metrics"]["brier_race_weighted"]
        else:
            skills = [v["mae"] / v["persistence_mae"] for v in d["metrics"].values() if isinstance(v, dict) and "mae" in v]
            score = float(np.mean(skills))
        g = groups.setdefault((fam, d["config"]["cfg"]), {"scores": [], "cfg": {k: d["config"][k] for k in KEEP if k in d["config"]}})
        g["scores"].append(score)
    full = {}
    for (fam, _), g in groups.items():
        full[fam] = max(full.get(fam, 0), len(g["scores"]))
    sel, table = {}, {}
    for (fam, name), g in sorted(groups.items()):
        row = {"cfg": name, "mean": float(np.mean(g["scores"])), "sd": float(np.std(g["scores"])), "n_jobs": len(g["scores"]),
               "complete": len(g["scores"]) == full[fam]}
        table.setdefault(fam, []).append(row)
        if row["complete"] and (fam not in sel or row["mean"] < sel[fam][0]):
            sel[fam] = (row["mean"], g["cfg"])
    for fam in table:
        table[fam].sort(key=lambda r: r["mean"])
    sel = {f: c for f, (_, c) in sel.items()}
    out = Path(__file__).parent / "configs"
    out.mkdir(exist_ok=True)
    name = "outcome_selected.json" if track == "A" else "dynamics_selected.json"
    if len(sys.argv) > 3:
        name = name.replace(".json", f"_{sys.argv[3]}.json")
    (out / name).write_text(json.dumps(sel, indent=1))
    (out / name.replace(".json", "_screen.json")).write_text(json.dumps({"source_run": run, "criterion": "lower is better", "table": table}, indent=1))
    print(json.dumps(table, indent=1))
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
