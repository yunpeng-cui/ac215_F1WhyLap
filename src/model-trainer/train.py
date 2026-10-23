"""Step 3: train a baseline pre race model and compare it with "grid order".

Input:  {DATA_ROOT}/processed/{DATA_VERSION}/prerace.parquet
Output: {DATA_ROOT}/models/{MODEL_VERSION}/ model.joblib, metrics.json, predictions.parquet
"""

import json
import os

import fsspec
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
DATA_VERSION = os.getenv("DATA_VERSION", "v0.1")
MODEL_VERSION = os.getenv("MODEL_VERSION", "baseline-v0.1")
TEST_RACES = int(os.getenv("TEST_RACES", "2"))
FEATURES = ["GridPosition", "QualiPosition", "DriverForm3"]


def winner_accuracy(df: pd.DataFrame, score: str) -> float:
    """Share of test races where the driver we rank first actually won."""
    # Per race, the row with the lowest score is our predicted winner
    picks = df.loc[df.groupby(["Season", "Round"])[score].idxmin()]
    return float((picks["FinishPosition"] == 1).mean())


def main() -> None:
    df = pd.read_parquet(f"{DATA_ROOT}/processed/{DATA_VERSION}/prerace.parquet")
    # Drop entries without an official finish (no target to learn from)
    df = df.dropna(subset=["FinishPosition"]).reset_index(drop=True)

    # Time split: the last TEST_RACES races are the test set (never train on the future)
    race_key = df["Season"] * 100 + df["Round"]  # 2024 round 3 -> 202403
    first_test_race = sorted(race_key.unique())[-TEST_RACES]
    is_test = race_key >= first_test_race
    train = df[~is_test]

    # Baseline model: linear regression from the 3 features to finishing position
    model = LinearRegression().fit(train[FEATURES], train["FinishPosition"])
    # Predict every row (train + test) so any race can be shown; metrics below use test rows only
    df["PredictedPosition"] = model.predict(df[FEATURES])
    test = df[is_test]

    # Compare with the simplest rule: finish = grid position
    metrics = {
        "grid_baseline": {
            "mae": mean_absolute_error(test["FinishPosition"], test["GridPosition"]),
            "winner_acc": winner_accuracy(test, "GridPosition"),
        },
        "linear_regression": {
            "mae": mean_absolute_error(test["FinishPosition"], test["PredictedPosition"]),
            "winner_acc": winner_accuracy(test, "PredictedPosition"),
        },
        "train_rows": len(train),
        "test_rows": len(test),
        "data_version": DATA_VERSION,
        "features": FEATURES,
    }
    print(json.dumps(metrics, indent=2))

    # Save model, metrics and predictions under the model version (local or gs://)
    out = f"{DATA_ROOT}/models/{MODEL_VERSION}"
    if not out.startswith("gs://"):
        os.makedirs(out, exist_ok=True)
    with fsspec.open(f"{out}/model.joblib", "wb") as f:
        joblib.dump(model, f)
    with fsspec.open(f"{out}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    df.to_parquet(f"{out}/predictions.parquet", index=False)
    print(f"done: model saved to {out}")


if __name__ == "__main__":
    main()
