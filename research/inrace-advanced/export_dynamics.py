"""Export next-lap forecasts for the website replay (stored predictions; the API does no inference).

Every season is forecast by a model trained only on earlier seasons, so every number shown is
out of sample:  2024 races <- model fitted on 2018-2023;  2025 races <- the confirmed 2018-2024 model
(artifacts/dyn-lgbm-h1-le2024);  2026 races <- a model fitted on 2018-2025 (product inference only:
no 2026 metric is computed or printed, and 2026 intervals are not shown because they are unvalidated).

Input is the same processed data the production in-race models use (repo data/processed v0.2 +
v0.3, 214,825 rows, 194 races), with raw FastF1 lap seconds joined per race.

One row per (race, source lap t, driver). Forecasts target lap t+1. Realised values of lap t+1 are
stored too, but the API only returns them once the requested lap is >= t+1 ("forecast vs actual").

  .venv\\Scripts\\python.exe export_dynamics.py
Output: data/artifacts/dynamics-lgbm-v0.1/{predictions.parquet, manifest.json, metrics.json}
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from wla import config as C
from wla import data as D
from wla import dynamics as Y
from wla import runlog
from wla.inference import DynamicsForecaster

HERE = Path(__file__).parent
FREEZE = HERE / "configs" / "trackB_2025_freeze.json"
OUT = C.REPO / "data" / "artifacts" / "dynamics-lgbm-v0.1"
SHOWN = {"LapTimeSec": "lapTime", "GapToLeader": "gapToLeader", "GapPairFixed": "gapToCarAhead"}
SEASONS = {2024: HERE / "artifacts" / "dyn-lgbm-h1-le2023", 2025: HERE / "artifacts" / "dyn-lgbm-h1-le2024",
           2026: HERE / "artifacts" / "dyn-lgbm-h1-le2025"}
EVALUATED = {2024, 2025}  # 2026: inference only, never scored here
PROCESSED = [C.REPO / "data" / "processed" / "v0.2" / "inrace.parquet", C.REPO / "data" / "processed" / "v0.3" / "inrace.parquet"]
RAW = {"v0.2": C.DATA_ROOT / "raw" / "v0.2", "v0.3": C.REPO / "data" / "raw" / "v0.3"}


def raw_seconds(season: int, rnd: int) -> pd.DataFrame:
    """Raw lap seconds for one race (same row rules as the processor: no generated rows, last duplicate)."""
    root = RAW["v0.3"] if season >= 2026 else RAW["v0.2"]
    name = f"{season}_{rnd:02d}.parquet"
    laps = pd.read_parquet(root / "laps" / name)
    res = pd.read_parquet(root / "results" / name, columns=["DriverNumber", "DriverId"])
    laps = laps[~laps["FastF1Generated"].fillna(False).astype(bool)].dropna(subset=["LapNumber", "Time"])
    laps["DriverNumber"] = laps["DriverNumber"].astype("string").str.strip()
    res["DriverNumber"] = res["DriverNumber"].astype("string").str.strip()
    laps = laps.drop_duplicates(["DriverNumber", "LapNumber"], keep="last")
    out = laps.merge(res.drop_duplicates("DriverNumber"), on="DriverNumber", how="inner")
    out = out.assign(Season=season, Round=rnd, LapNumber=out["LapNumber"].astype(int),
                     LapTimeSec=pd.to_numeric(out["LapTime"], errors="coerce"),
                     RawIsAccurate=out["IsAccurate"] if "IsAccurate" in out else np.nan)  # fmt: skip
    return out[["Season", "Round", "DriverId", "LapNumber", "LapTimeSec", "RawIsAccurate"]]


def load_product_frame() -> pd.DataFrame:
    frame = pd.concat([pd.read_parquet(p) for p in PROCESSED], ignore_index=True)
    if frame.duplicated(C.KEYS).any():
        raise ValueError("duplicate driver-lap keys across processed v0.2 / v0.3")
    raw = pd.concat([raw_seconds(int(s), int(r)) for s, r in frame[C.RACE].drop_duplicates().itertuples(index=False)],
                    ignore_index=True)  # fmt: skip
    frame = frame.merge(raw, on=C.KEYS, how="left", validate="one_to_one")
    return D.prepare(frame)


def forecaster_for(frame: pd.DataFrame, season: int) -> DynamicsForecaster:
    art = SEASONS[season]
    if (art / "meta.json").exists():
        return DynamicsForecaster.load(art)
    train = frame[frame["Season"] < season].reset_index(drop=True)
    fc = DynamicsForecaster(horizon=1).fit(train, threads=8, train_through=season - 1)
    fc.save(art)
    return fc


def pit_probability(frame: pd.DataFrame, season: int) -> pd.Series:
    """LightGBM pit-entry classifier trained on earlier seasons (same split as the forecaster)."""
    races = D.race_list(frame)
    train = [r for r in races if r // 100 < season]
    test = [r for r in races if r // 100 == season]
    dd = Y.DynData(frame, D.Fold(f"export{season}", test, train, train[:-8], train[-8:]), 10, 1)
    res, _ = Y.run_events("lgbm", dd, {"threads": 8}, 17)
    rows, p = res["pit_entry"]
    return pd.Series(p, index=rows)


def main():
    frame = load_product_frame()
    parts, metrics, intervals = [], {}, {}
    for season in SEASONS:
        fc = forecaster_for(frame, season)
        sub_idx = np.flatnonzero(frame["Season"].to_numpy() == season)
        sub = frame.iloc[sub_idx].reset_index(drop=True)
        feats, now = fc._features(sub)
        tg = D.dynamics_targets(sub, 1)
        out = sub[["Season", "Round", "LapNumber", "DriverId", "Driver", "Position", "is_sc", "is_vsc", "is_red"]].copy()
        out["neutralNow"] = (sub[["is_sc", "is_vsc", "is_red"]].sum(1) > 0).to_numpy()
        # the car directly ahead at lap t (the fixed pair the gap forecast refers to)
        ahead = sub[["Season", "Round", "LapNumber", "Position", "DriverId"]].rename(columns={"DriverId": "aheadDriverId"})
        ahead["Position"] = ahead["Position"] + 1
        out = out.merge(ahead, on=["Season", "Round", "LapNumber", "Position"], how="left")
        metrics[season], intervals[season] = {}, {}
        for t, name in SHOWN.items():
            j = Y.TARGETS.index(t)
            cur = now[:, j]
            delta = fc.models[t].predict(feats[t])
            lo = fc.qmodels[t][min(fc.quantiles)].predict(feats[t])
            hi = fc.qmodels[t][max(fc.quantiles)].predict(feats[t])
            ok = ~np.isnan(cur)
            out[f"{name}Now"] = cur
            out[f"{name}Pred"] = np.where(ok, cur + delta, np.nan)
            out[f"{name}Low"] = np.where(ok, cur + lo, np.nan)
            out[f"{name}High"] = np.where(ok, cur + hi, np.nan)
            out[f"{name}DeltaLow"] = np.where(ok, lo, np.nan)
            out[f"{name}DeltaHigh"] = np.where(ok, hi, np.nan)
            out[f"{name}Actual"] = tg[f"y_{t}"].to_numpy()
            y = tg[f"d_{t}"].to_numpy()
            m = ok & ~np.isnan(y)
            if season not in EVALUATED:
                intervals[season][name] = {"coverage_80": None, "shown": False, "note": "inference only; unvalidated"}
                continue
            cov = float(((y[m] >= lo[m]) & (y[m] <= hi[m])).mean())
            intervals[season][name] = {"coverage_80": cov, "shown": abs(cov - 0.8) <= 0.05}
            metrics[season][name] = {"rows": int(m.sum()), "mae": float(np.abs(delta[m] - y[m]).mean()),
                                     "persistence_mae": float(np.abs(y[m]).mean()),
                                     "skill": float(1 - np.abs(delta[m] - y[m]).mean() / np.abs(y[m]).mean())}  # fmt: skip
        pit = pit_probability(frame, season)
        out["pitNextLap"] = pit.reindex(sub_idx).to_numpy()
        pe = tg["pit_entry"].to_numpy()
        mp = ~np.isnan(pe) & ~np.isnan(out["pitNextLap"].to_numpy())
        if season in EVALUATED:
            metrics[season]["pitNextLap"] = {"rows": int(mp.sum()), "prevalence": float(pe[mp].mean()),
                                             "brier": float(((out["pitNextLap"].to_numpy()[mp] - pe[mp]) ** 2).mean())}  # fmt: skip
        out["pitActual"] = pe
        # confident gap-to-car-ahead trend: the 80% interval of the change excludes zero, never under SC/VSC/red
        lo_d, hi_d = out["gapToCarAheadDeltaLow"], out["gapToCarAheadDeltaHigh"]
        trend = np.where(hi_d < 0, "closing", np.where(lo_d > 0, "opening", None))
        out["gapToCarAheadTrend"] = np.where(out["neutralNow"] | out["aheadDriverId"].isna(), None, trend)
        out["modelTrainedThrough"] = season - 1
        parts.append(out.drop(columns=["is_sc", "is_vsc", "is_red"]))
    table = pd.concat(parts, ignore_index=True)
    if table.duplicated(["Season", "Round", "LapNumber", "DriverId"]).any():
        raise ValueError("duplicate race-lap-driver keys")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "predictions.parquet"
    table.to_parquet(path, index=False)
    manifest = {
        "modelId": "dynamics-lgbm-v0.1", "builtAt": datetime.now(timezone.utc).isoformat(),
        "task": "raceDynamics", "horizonLaps": 1, "status": "retrospective-lap-aligned",
        "model": "LightGBM per target (L1 point + q0.1/q0.9), LightGBM pit-entry classifier",
        "trainedThrough": {str(s): s - 1 for s in SEASONS}, "seasons": sorted(SEASONS),
        "evaluatedSeasons": sorted(EVALUATED), "inferenceOnlySeasons": sorted(set(SEASONS) - EVALUATED),
        "dataSource": [str(p.relative_to(C.REPO)) for p in PROCESSED],
        "targets": {name: C.DYN_TARGETS[t]["units"] for t, name in SHOWN.items()} | {"pitNextLap": "probability"},
        "intervals": {str(s): v for s, v in intervals.items()},
        "trendRule": "gapToCarAheadTrend set only when the 80% interval of the change excludes 0 and no SC/VSC/red is active",
        "rows": int(len(table)), "races": int(table[["Season", "Round"]].drop_duplicates().shape[0]),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source": {"research": "research/inrace-advanced", "code_sha256": runlog.code_hash(),
                   "confirmatory_2025": "research/inrace-advanced/results/B-test2025-frozen"},
    }  # fmt: skip
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (OUT / "metrics.json").write_text(json.dumps({str(s): v for s, v in metrics.items()}, indent=1))
    print(json.dumps({"rows": manifest["rows"], "races": manifest["races"], "metrics": metrics, "intervals": intervals}, indent=1, default=str))


if __name__ == "__main__":
    main()
