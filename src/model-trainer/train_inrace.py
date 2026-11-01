"""Step 3b: train the in-race model: win and podium probability for every driver after every lap.

Input:  {DATA_ROOT}/processed/{DATA_VERSION}/inrace.parquet and _meta_inrace.json (feature list)
Output: {DATA_ROOT}/models/{INRACE_MODEL_VERSION}/ model.joblib, metrics.json, predictions.parquet

Model: logistic regression (one per target), compared with "the current leader wins".
"""

import json
import os

import fsspec
import joblib
import numpy as np
import pandas as pd
from pipeline_log import log_event, monitored_step
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
DATA_VERSION = os.getenv("DATA_VERSION", "v0.2")
MODEL_VERSION = os.getenv("INRACE_MODEL_VERSION", "inrace-logreg-v0.2")
TEST_RACES = int(os.getenv("TEST_RACES", "46"))

TARGETS = {"won": 1, "podium": 3}  # label -> how many drivers have it in every race
SNAPSHOT = ["Season", "Round", "LapNumber"]  # one moment of one race
STAGES = {"0-25%": 0.25, "25-50%": 0.5, "50-75%": 0.75, "75-100%": 1.0}


def make_model(numeric: list[str], categorical: list[str]):
    """Fill missing values with the median, scale numbers, one-hot the tyre compound, then logistic regression."""
    prepare = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return make_pipeline(prepare, LogisticRegression(max_iter=2000))


def normalize(df: pd.DataFrame, prob: pd.Series, total: int) -> pd.Series:
    """In each lap the probabilities add up to 1 (win) or 3 (podium); no driver above 100%."""
    lap_sum = prob.groupby([df[c] for c in SNAPSHOT]).transform("sum")
    return (prob / lap_sum * total).clip(upper=1.0)


def top_pick_accuracy(df: pd.DataFrame, score: str) -> float:
    """Share of laps where the driver with the highest win probability is the real winner."""
    picks = df.loc[df.groupby(SNAPSHOT)[score].idxmax()]
    return float(picks["won"].mean())


def evaluate(df: pd.DataFrame) -> dict:
    """Model vs the leader baseline, overall and by race stage (later laps are much easier)."""

    def scores(part: pd.DataFrame) -> dict:
        return {
            "rows": len(part),
            "win_brier": {
                "model": brier_score_loss(part["won"], part["win_prob"]),
                "leader_baseline": brier_score_loss(part["won"], part["leader_win"]),
            },
            "podium_brier": {
                "model": brier_score_loss(part["podium"], part["podium_prob"]),
                "top3_baseline": brier_score_loss(part["podium"], part["top3_podium"]),
            },
            "winner_top_pick": {
                "model": top_pick_accuracy(part, "win_prob"),
                "leader_baseline": top_pick_accuracy(part, "leader_win"),
            },
        }

    stage = pd.cut(df["RaceProgress"], [0, *STAGES.values()], labels=list(STAGES), include_lowest=True)
    return {"all": scores(df), "by_stage": {s: scores(df[stage == s]) for s in STAGES if (stage == s).any()}}


def main() -> None:
    out = f"{DATA_ROOT}/models/{MODEL_VERSION}"
    with monitored_step("train-inrace", data_version=DATA_VERSION, model_version=MODEL_VERSION, output=out) as summary:
        metrics = train(f"{DATA_ROOT}/processed/{DATA_VERSION}", out)
        summary.update(
            train_races=metrics["train_races"], test_races=metrics["test_races"], test_metrics=metrics["test"]["all"]
        )


def train(src: str, out: str) -> dict:
    df = pd.read_parquet(f"{src}/inrace.parquet")
    with fsspec.open(f"{src}/_meta_inrace.json") as f:
        meta = json.load(f)
    log_event("input_loaded", f"[train-inrace] {len(df)} rows from {src}/inrace.parquet", step="train-inrace",
              rows=len(df), races=int(df[["Season", "Round"]].drop_duplicates().shape[0]))  # fmt: skip
    categorical = meta["categorical"]
    numeric = [c for c in meta["features"] if c not in categorical]
    df[categorical] = df[categorical].astype(str)

    # Time split: the last TEST_RACES races are the test set (never train on the future)
    race_key = df["Season"] * 100 + df["Round"]  # 2024 round 3 -> 202403
    first_test_race = sorted(race_key.unique())[-TEST_RACES]
    is_test = race_key >= first_test_race
    train = df[~is_test]

    models = {}
    for target, total in TARGETS.items():
        model = make_model(numeric, categorical).fit(train[numeric + categorical], train[target])
        raw = pd.Series(model.predict_proba(df[numeric + categorical])[:, 1], index=df.index)
        prob_col = "win_prob" if target == "won" else "podium_prob"
        df[prob_col] = normalize(df, raw, total)
        models[target] = model

    # Baselines: the current leader wins, the current top 3 finish on the podium
    df["leader_win"] = (df["Position"] == 1).astype(float)
    df["top3_podium"] = (df["Position"] <= 3).astype(float)
    df["split"] = np.where(is_test, "test", "train")

    metrics = {
        "test": evaluate(df[is_test]),
        "train": evaluate(df[~is_test])["all"],
        "train_races": int(race_key[~is_test].nunique()),
        "test_races": int(race_key[is_test].nunique()),
        "data_version": DATA_VERSION,
        "model": "logistic regression",
        "features": numeric + categorical,
    }
    if not out.startswith("gs://"):
        os.makedirs(out, exist_ok=True)
    with fsspec.open(f"{out}/model.joblib", "wb") as f:
        joblib.dump(models, f)
    with fsspec.open(f"{out}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    keep = SNAPSHOT + ["DriverId", "Driver", "TeamName", "Position", "GapToLeader", "Compound", "TyreLife", "Stops"]
    keep += ["RaceProgress", "win_prob", "podium_prob", "won", "podium", "FinishPosition", "split"]
    df[keep].to_parquet(f"{out}/predictions.parquet", index=False)
    print(f"done: model saved to {out}")
    return metrics


if __name__ == "__main__":
    main()
