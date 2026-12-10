"""Aggregate a run directory into summary.json + summary.md (all numbers computed from saved predictions).

  .venv\\Scripts\\python.exe report.py results/A-val2024-won
  .venv\\Scripts\\python.exe report.py results/B-val2024-h1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from wla import config as C
from wla import metrics as M

A_BASELINES = ["leader", "condlogit", "lgbm_current", "lgbm_lag", "mlp_current", "mlp_flat"]
PRODUCTION = {"prod_ebm_f0f1": "inrace-ebm-f0f1-v0.4", "prod_lightgbm_f0f1": "inrace-lightgbm-f0f1-v0.4",
              "prod_condlogit_f0f1": "inrace-condlogit-f0f1-v0.4", "prod_logreg_f0f1": "inrace-logreg-f0f1-v0.4"}


def fmt(x, nd=5):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def load_preds(run: Path) -> pd.DataFrame:
    files = sorted((run / "predictions").glob("*.parquet"))
    parts = []
    for f in files:
        d = pd.read_parquet(f)
        if "family" not in d and "model" not in d:  # event predictions carry no family column
            d["family"] = f.stem.split("__")[0]
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- Track A


def production_reference(task: str, keys: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    col = "win_prob" if task == "won" else "podium_prob"
    for name, art in PRODUCTION.items():
        p = C.REPO / "data" / "artifacts" / art / "predictions.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, filters=[("Season", "==", 2024)])  # never read sealed seasons
        if col not in d:
            continue
        d = d[["Season", "Round", "LapNumber", "DriverId", col]].rename(columns={col: "prob_prod"})
        m = keys.merge(d, on=["Season", "Round", "LapNumber", "DriverId"], how="inner")
        out[name] = m
    return out


def report_a(run: Path) -> dict:
    man = json.loads((run / "manifest.json").read_text())
    task = man["task"]
    P = load_preds(run)
    P, dropped = complete_only(P, ["model", "cfg", "seed"])
    P["model_cfg"] = P["model"] + ":" + P["cfg"]
    lab = task
    res = {"task": task, "scheme": man["scheme"], "models": {}, "paired": {}, "notes": list(dropped)}
    per_race = {}
    keys_ref = None
    for mc, g in P.groupby("model_cfg"):
        seeds = {}
        races = []
        for s, gs in g.groupby("seed"):
            met = M.outcome_metrics(gs.rename(columns={"label": lab, "prob": "p"}), "p", lab)
            seeds[int(s)] = met
            races.append(M.per_race_brier(gs.rename(columns={"label": lab}), "prob", lab).rename(s))
        mean = {k: float(np.mean([m[k] for m in seeds.values()])) for k in seeds[next(iter(seeds))] if isinstance(seeds[next(iter(seeds))][k], float)}
        sd = {k: float(np.std([m[k] for m in seeds.values()])) for k in mean}
        res["models"][mc] = {"seeds": seeds, "mean": mean, "sd": sd, "n_seeds": len(seeds)}
        per_race[mc] = pd.concat(races, axis=1).mean(1)
        gs0 = g[g.seed == g.seed.min()]
        if keys_ref is None:
            keys_ref = gs0[["Season", "Round", "LapNumber", "DriverId", "label", "race_id", "snap_id", "phase"]]
        elif mc.startswith("leader"):
            pass
    # identical test keys across models (fail loudly otherwise)
    nkeys = P.groupby(["model_cfg", "seed"]).size()
    res["rows_per_model_seed"] = {f"{a}|{b}": int(v) for (a, b), v in nkeys.items()}
    if nkeys.nunique() != 1:
        res["notes"].append("WARNING: models were scored on different numbers of rows")
    # calibration of seed-17 predictions
    res["calibration"] = {mc: M.calibration_table(g[g.seed == g.seed.min()]["prob"].to_numpy(), g[g.seed == g.seed.min()]["label"].to_numpy())
                          for mc, g in P.groupby("model_cfg")}  # fmt: skip
    # production references on the intersection of keys (different training protocol: fixed fit, not expanding)
    for name, m in production_reference(task, keys_ref).items():
        m = m.rename(columns={"label": lab})
        met = M.outcome_metrics(m.rename(columns={"prob_prod": "p"}), "p", lab)
        res["models"][name] = {"mean": met, "n_seeds": 1, "note": "production artifact predictions, its own training protocol; key intersection only",
                               "rows_matched": int(len(m)), "rows_ours": int(len(keys_ref))}  # fmt: skip
        per_race[name] = M.per_race_brier(m, "prob_prod", lab)
    # paired comparisons: every model vs each baseline
    bases = [b for b in per_race if b.split(":")[0] in A_BASELINES or b in PRODUCTION]
    for mc in per_race:
        for b in bases:
            if mc != b:
                res["paired"][f"{mc} vs {b}"] = M.paired_race_bootstrap(per_race[mc], per_race[b])
    pd.DataFrame(per_race).to_csv(run / "per_race_brier.csv")
    return res


def md_a(res: dict) -> str:
    lines = [f"# Track A — {res['task']} ({res['scheme']})", "", "Race-weighted Brier (mean ± sd over seeds; lower is better).", "",
             "| model:config | seeds | RW Brier | row Brier | cat. logloss | top pick | early | middle | late | ECE | params |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    order = sorted(res["models"], key=lambda k: res["models"][k]["mean"]["brier_race_weighted"])
    for k in order:
        m, sd = res["models"][k]["mean"], res["models"][k].get("sd", {})
        lines.append(f"| {k} | {res['models'][k]['n_seeds']} | {fmt(m['brier_race_weighted'])} ± {fmt(sd.get('brier_race_weighted'), 5)} | "
                     f"{fmt(m['brier_row_pooled'])} | {fmt(m.get('categorical_logloss_race_weighted'), 4)} | {fmt(m.get('top_pick_accuracy_race_weighted'), 3)} | "
                     f"{fmt(m.get('brier_race_weighted_early'))} | {fmt(m.get('brier_race_weighted_middle'))} | {fmt(m.get('brier_race_weighted_late'))} | "
                     f"{fmt(m.get('ece_10bin'), 4)} | |")  # fmt: skip
    lines += ["", "## Paired per-race differences (model − baseline, seed-averaged per race; 5,000 race bootstrap)", "",
              "| comparison | races | mean diff | median | 95% CI | model better in |", "|---|---|---|---|---|---|"]  # fmt: skip
    for k, v in sorted(res["paired"].items()):
        lines.append(f"| {k} | {v['races']} | {v['mean_diff']:+.5f} | {v['median_diff']:+.5f} | [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}] | {v['model_better_races']}/{v['races']} |")
    lines += ["", *[f"- {n}" for n in res["notes"]]]
    return "\n".join(lines)


# ---------------------------------------------------------------- Track B


def complete_only(P: pd.DataFrame, keys: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Keep (model, cfg, seed) groups that cover every fold of the run; list the ones dropped."""
    n_folds = P["fold"].nunique()
    cov = P.groupby(keys)["fold"].nunique()
    bad = cov[cov < n_folds]
    keep = P.set_index(keys).index.isin(cov[cov == n_folds].index)
    return P[keep], [f"{'|'.join(map(str, k))}: {v}/{n_folds} folds (excluded, pending)" for k, v in bad.items()]


def report_b(run: Path) -> dict:
    P = load_preds(run)
    P, dropped = complete_only(P, ["family", "cfg", "seed", "horizon"])
    res = {"continuous": {}, "events": {}, "paired": {}, "by_regime": {}, "incomplete": dropped}
    cont = P[P.get("event").isna()] if "event" in P else P
    ev = P[P["event"].notna()] if "event" in P else P.iloc[:0].assign(event=pd.Series(dtype=object))
    from wla.dynamics import TARGETS

    per_race = {}
    for (fam, cfg, h), g in cont.groupby(["family", "cfg", "horizon"]):
        key = f"{fam}:{cfg}:h{h}"
        res["continuous"][key] = {}
        for t in TARGETS:
            seeds = []
            prs = []
            for s, gs in g.groupby("seed"):
                m = gs[f"y_{t}"].notna() & gs[f"now_{t}"].notna()
                seeds.append(M.regression_metrics(gs[m], f"y_{t}", f"pred_{t}", f"now_{t}", f"trend_{t}"))
                prs.append(M.per_race_mae(gs[m], f"y_{t}", f"pred_{t}"))
            agg = {k: float(np.mean([s_[k] for s_ in seeds])) for k in seeds[0] if isinstance(seeds[0][k], (int, float)) and seeds[0][k] is not None}
            agg["mae_sd_over_seeds"] = float(np.std([s_["mae"] for s_ in seeds]))
            agg["n_seeds"] = len(seeds)
            res["continuous"][key][t] = agg
            per_race[(key, t)] = pd.concat(prs, axis=1).mean(1)
            gs = g[g.seed == g.seed.min()]
            m = gs[f"y_{t}"].notna() & gs[f"now_{t}"].notna()
            per_race[(f"persistence:-:h{h}", t)] = M.per_race_mae(gs[m], f"y_{t}", f"now_{t}")
            per_race[(f"trend:-:h{h}", t)] = M.per_race_mae(gs[m], f"y_{t}", f"trend_{t}")
            res["by_regime"].setdefault(key, {})[t] = {
                r: {"rows": int(len(x)), "mae": float((x[f"pred_{t}"] - x[f"y_{t}"]).abs().mean()),
                    "persistence_mae": float((x[f"now_{t}"] - x[f"y_{t}"]).abs().mean())}
                for r, x in gs[m].groupby("regime")}  # fmt: skip
    for (key, t), s in per_race.items():
        fam, cfg, h = key.split(":")
        if fam in ("persistence", "trend"):
            continue
        for base in (f"persistence:-:{h}", f"trend:-:{h}", f"arx:common:{h}", f"lgbm:common:{h}", f"lgbm:selected:{h}"):
            if (base, t) in per_race and base != key:
                res["paired"][f"{key} vs {base} | {t}"] = M.paired_race_bootstrap(s, per_race[(base, t)])
    for (fam, cfg, e), g in ev.groupby(["family", "cfg", "event"]):
        seeds = []
        for s, gs in g.groupby("seed"):
            if e == "pit_entry":
                seeds.append(M.event_metrics(gs["y"].to_numpy(), gs["p"].to_numpy()))
            else:
                seeds.append(M.multiclass_metrics(gs["y"].to_numpy(), gs[["p0", "p1", "p2"]].to_numpy()))
        res["events"][f"{fam}:{cfg}:{e}"] = {k: float(np.mean([s_[k] for s_ in seeds])) for k in seeds[0] if isinstance(seeds[0][k], (int, float))}
        res["events"][f"{fam}:{cfg}:{e}"]["n_seeds"] = len(seeds)
    return res


def md_b(res: dict) -> str:
    from wla.dynamics import TARGETS

    lines = ["# Track B — race dynamics", "", "MAE skill = 1 − MAE/MAE(persistence) on identical rows (positive = better than persistence).", ""]
    hs = sorted({k.split(":")[2] for k in res["continuous"]})
    for h in hs:
        lines += [f"## Horizon {h}", "", "| family:config | " + " | ".join(TARGETS) + " |", "|---|" + "---|" * len(TARGETS)]
        keys = [k for k in res["continuous"] if k.endswith(h)]
        any_t = res["continuous"][keys[0]]
        lines.append("| persistence MAE | " + " | ".join(fmt(any_t[t]["persistence_mae"], 4) for t in TARGETS) + " |")
        lines.append("| trend skill | " + " | ".join(fmt(1 - any_t[t].get("trend_mae", np.nan) / any_t[t]["persistence_mae"], 3) for t in TARGETS) + " |")
        for k in sorted(keys):
            r = res["continuous"][k]
            lines.append(f"| {k.rsplit(':', 1)[0]} (n={r[TARGETS[0]]['n_seeds']}) | " + " | ".join(
                f"{fmt(r[t]['mae'], 4)} ({fmt(r[t]['mae_skill_vs_persistence'], 3)})" for t in TARGETS) + " |")  # fmt: skip
        lines.append("")
    lines += ["## Events (h=1)", "", "| family:event | rows | prevalence | Brier | Brier(prevalence/prior) | PR-AUC | logloss | logloss(prior) |", "|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(res["events"].items()):
        lines.append(f"| {k} | {int(v['rows'])} | {fmt(v.get('prevalence'), 4)} | {fmt(v['brier'], 4)} | "
                     f"{fmt(v.get('brier_prevalence_baseline', v.get('brier_prior_baseline')), 4)} | "
                     f"{fmt(v.get('pr_auc', v.get('pr_auc_gain')), 4)} | {fmt(v.get('logloss'), 4)} | {fmt(v.get('logloss_prior_baseline'), 4)} |")  # fmt: skip
    lines += ["", "## Paired per-race MAE differences (model − baseline; 5,000 race bootstrap)", "",
              "| comparison | races | mean diff | 95% CI | model better in |", "|---|---|---|---|---|"]  # fmt: skip
    for k, v in sorted(res["paired"].items()):
        lines.append(f"| {k} | {v['races']} | {v['mean_diff']:+.5f} | [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}] | {v['model_better_races']}/{v['races']} |")
    return "\n".join(lines)


def main(run_dir: str):
    run = Path(run_dir)
    man = json.loads((run / "manifest.json").read_text())
    if man["track"] == "A":
        res, md = (r := report_a(run)), md_a(r)
    else:
        res, md = (r := report_b(run)), md_b(r)
    (run / "summary.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (run / "summary.md").write_text(md, encoding="utf-8")
    print(md[:6000])


if __name__ == "__main__":
    main(sys.argv[1])
