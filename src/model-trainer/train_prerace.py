"""Step 3a: train the pre-race models: finishing position and win / podium probability before the lights go out.

Input:  {DATA_ROOT}/processed/{DATA_VERSION}/prerace.parquet
Output: {DATA_ROOT}/models/{PRERACE_MODEL_VERSION}/
          model.joblib                      original + expanded pipelines ({position, events, features})
          metrics.json                      metrics by split and season, calibration bins, checks
          features_and_predictions.parquet  every row with features, split label and both models' predictions
          historical_grid_rates.csv         training-only finish / win / podium rate per grid slot (baseline)
          shap.parquet                      exact SHAP values of every row's win probability, per input (points)

Two models, each a median-imputation + scaling + linear (position) / 3-class logistic (win, podium, rest) pipeline:
  original  grid, qualifying rank, driver form
  expanded  original + 7 more pre-race inputs (experimental: better on validation, not reliably on test)
Baselines: grid order, and historical rates per grid slot (Beta(1,1) smoothed, training seasons only).

Split by season (never train on the future): PRERACE_TRAIN_THROUGH is the last training season,
PRERACE_VALIDATION_SEASON the validation season, everything after is the test split.
Driver and team histories look back 3 races, reset every season, and never see the current race's result.
"""

import json
import os
import platform

import fsspec
import joblib
import numpy as np
import pandas as pd
import prerace_shap
import scipy
import sklearn
from pipeline_log import log_event, monitored_step
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
DATA_VERSION = os.getenv("DATA_VERSION", "v0.2")
MODEL_VERSION = os.getenv("PRERACE_MODEL_VERSION", "prerace-v0.2")
TRAIN_THROUGH = int(os.getenv("PRERACE_TRAIN_THROUGH", "2022"))
VALIDATION_SEASON = int(os.getenv("PRERACE_VALIDATION_SEASON", "2023"))

BASE = ["GridPosition", "QualiPosition", "DriverForm3"]
FEATURES = BASE + [
    "QualiGapPct", "DriverPodiumRate3", "TeamForm3", "PitLaneStart",
    "PriorRaceCount", "QualiPositionMissing", "Q1Missing",
]  # fmt: skip
MODELS = {"original": BASE, "expanded": FEATURES}
KEY = ["Season", "Round", "DriverId"]
HISTORY = 3  # races of driver / team history behind each feature


def engineer(raw: pd.DataFrame) -> pd.DataFrame:
    """Add history features as they were known at race start; reset each season; never use the current result."""
    df = raw.sort_values(KEY).reset_index(drop=True).copy()
    assert not df.duplicated(KEY).any()
    df["DriverForm3"] = np.nan
    df["DriverPodiumRate3"] = np.nan
    df["TeamForm3"] = np.nan
    df["PriorRaceCount"] = 0
    driver_hist, team_hist = {}, {}  # (season, id) -> finishing positions of earlier races this season
    for (season, _), race in df.groupby(["Season", "Round"], sort=True):
        for i, row in race.iterrows():
            history = driver_hist.get((season, row.DriverId), [])[-HISTORY:]
            team = team_hist.get((season, row.TeamId), [])[-HISTORY:]
            df.loc[i, "PriorRaceCount"] = len(history)
            # First race of a season: the grid slot stands in for the driver's form
            df.loc[i, "DriverForm3"] = np.mean(history) if history else row.GridPosition
            df.loc[i, "DriverPodiumRate3"] = np.mean(np.array(history) <= 3) if history else 0.0
            df.loc[i, "TeamForm3"] = np.mean(team) if team else np.nan
        # Only after the whole race is featurized does its result enter the histories
        for row in race.itertuples():
            driver_hist.setdefault((season, row.DriverId), []).append(row.FinishPosition)
        for team, mean in race.groupby("TeamId")["FinishPosition"].mean().items():
            team_hist.setdefault((season, team), []).append(mean)
    df["Split"] = np.where(
        df["Season"] <= TRAIN_THROUGH, "train", np.where(df["Season"] == VALIDATION_SEASON, "validation", "test")
    )
    return df


# 3-class target: 0 winner, 1 other podium, 2 outside the podium
def labels(df: pd.DataFrame) -> np.ndarray:
    return np.where(df["FinishPosition"] == 1, 0, np.where(df["FinishPosition"] <= 3, 1, 2))


def calibration(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """Predicted vs observed rate in 10 probability bins."""
    rows = []
    bins = np.minimum((p * 10).astype(int), 9)
    for b in range(10):
        use = bins == b
        if use.any():
            rows.append(
                {"bin": b, "count": int(use.sum()), "predicted": float(p[use].mean()), "observed": float(y[use].mean())}
            )
    return rows


def evaluate(df: pd.DataFrame, pos: np.ndarray, win: np.ndarray, podium: np.ndarray) -> dict:
    """Position errors, per-race winner / podium picks, Brier and AUC for one set of predictions."""
    x = df.copy()
    x["pred"], x["win"], x["pod"] = pos, win, podium
    winner_pick, overlap, exact = [], [], []
    for _, race in x.groupby(["Season", "Round"]):
        winner_pick.append(race.loc[race["win"].idxmax(), "FinishPosition"] == 1)
        chosen = set(race.nlargest(3, "pod", keep="first")["DriverId"])
        actual = set(race.loc[race["FinishPosition"] <= 3, "DriverId"])
        overlap.append(len(actual & chosen) / 3)
        exact.append(actual == chosen)
    y_win = (x["FinishPosition"] == 1).to_numpy()
    y_pod = (x["FinishPosition"] <= 3).to_numpy()
    return {
        "rows": len(x),
        "races": len(winner_pick),
        "mae": float(mean_absolute_error(x["FinishPosition"], pos)),
        "rmse": float(np.sqrt(mean_squared_error(x["FinishPosition"], pos))),
        "r2": float(r2_score(x["FinishPosition"], pos)),
        "winner_pick_accuracy": float(np.mean(winner_pick)),
        "podium_overlap": float(np.mean(overlap)),
        "podium_exact": float(np.mean(exact)),
        "win_brier": float(brier_score_loss(y_win, win)),
        "podium_brier": float(brier_score_loss(y_pod, podium)),
        "win_auc": float(roc_auc_score(y_win, win)),
        "podium_auc": float(roc_auc_score(y_pod, podium)),
        "calibration": {"win": calibration(y_win, win), "podium": calibration(y_pod, podium)},
    }


def grid_rate_baseline(df: pd.DataFrame, train: pd.DataFrame) -> tuple[pd.DataFrame, tuple]:
    """Training-only mean finish and smoothed win / podium rate per grid slot; unseen slots use the overall rate."""
    rates = train.groupby("GridPosition").agg(
        n=("DriverId", "size"),
        finish=("FinishPosition", "mean"),
        wins=("FinishPosition", lambda s: (s == 1).sum()),
        podiums=("FinishPosition", lambda s: (s <= 3).sum()),
    )
    rates["win"] = (rates["wins"] + 1) / (rates["n"] + 2)
    rates["podium"] = (rates["podiums"] + 1) / (rates["n"] + 2)
    overall_win = ((train["FinishPosition"] == 1).sum() + 1) / (len(train) + 2)
    overall_pod = ((train["FinishPosition"] <= 3).sum() + 1) / (len(train) + 2)
    grid = df["GridPosition"]
    predictions = (
        grid.map(rates["finish"]).fillna(train["FinishPosition"].mean()).to_numpy(),
        grid.map(rates["win"]).fillna(overall_win).to_numpy(),
        grid.map(rates["podium"]).fillna(overall_pod).to_numpy(),
    )
    return rates, predictions


def run_checks(raw: pd.DataFrame, df: pd.DataFrame, train: pd.DataFrame, artifacts: dict) -> dict:
    """Leakage and sanity checks; an AssertionError here means the artifacts must not be published."""
    # Changing late-2024 results must not move features of the same or earlier races
    changed = raw.copy()
    changed.loc[(changed["Season"] == 2024) & (changed["Round"] >= 5), "FinishPosition"] = 20
    alternate = engineer(changed)
    mask = (df["Season"] < 2024) | ((df["Season"] == 2024) & (df["Round"] <= 5))
    np.testing.assert_allclose(df.loc[mask, FEATURES], alternate.loc[mask, FEATURES], equal_nan=True)
    first = df.groupby(["Season", "DriverId"]).head(1)
    assert (first["PriorRaceCount"] == 0).all()
    assert not df.duplicated(KEY).any()
    for name in MODELS:
        assert df[f"{name}_WinProbability"].between(0, 1).all()
        assert df[f"{name}_PodiumProbability"].between(0, 1).all()
        assert (df[f"{name}_WinProbability"] <= df[f"{name}_PodiumProbability"] + 1e-12).all()
    # Imputation medians come from training rows only
    np.testing.assert_allclose(artifacts["expanded"]["events"][0].statistics_, train[FEATURES].median().to_numpy())
    return {
        "past_only_history": True,
        "season_resets": True,
        "unique_keys": True,
        "probability_bounds_and_order": True,
        "training_only_imputation": True,
    }


def main() -> None:
    out = f"{DATA_ROOT}/models/{MODEL_VERSION}"
    with monitored_step("train-prerace", data_version=DATA_VERSION, model_version=MODEL_VERSION, output=out) as summary:
        raw = pd.read_parquet(f"{DATA_ROOT}/processed/{DATA_VERSION}/prerace.parquet")
        races = int(raw[["Season", "Round"]].drop_duplicates().shape[0])
        log_event("input_loaded", f"[train-prerace] {len(raw)} rows, {races} races from processed/{DATA_VERSION}",
                  step="train-prerace", rows=len(raw), races=races)  # fmt: skip
        report = train(raw, out)
        # Model performance: what reached the log is enough to compare versions without opening metrics.json
        test = {n: {k: v for k, v in m.items() if k != "calibration"} for n, m in report["metrics"]["test"].items()}
        summary.update(split_counts=report["split_counts"], test_metrics=test, checks=report["checks"])


def train(raw: pd.DataFrame, out: str) -> dict:
    df = engineer(raw)
    train = df[df["Split"] == "train"]
    assert not train.empty and (train["Season"] <= TRAIN_THROUGH).all()

    artifacts, predictions = {}, {}
    for name, features in MODELS.items():
        position = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
        position.fit(train[features], train["FinishPosition"])
        events = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)
        )
        events.fit(train[features], labels(train))
        assert list(events.classes_) == [0, 1, 2]
        proba = events.predict_proba(df[features])
        # win = P(class 0), podium = P(class 0) + P(class 1); marginals, not normalized per race
        predictions[name] = (position.predict(df[features]), proba[:, 0], proba[:, :2].sum(axis=1))
        artifacts[name] = {"position": position, "events": events, "features": features}
        for suffix, values in zip(["Position", "WinProbability", "PodiumProbability"], predictions[name], strict=True):
            df[f"{name}_{suffix}"] = values

    grid = df["GridPosition"]
    predictions["grid"] = (grid.to_numpy(), (grid == 1).astype(float).to_numpy(), (grid <= 3).astype(float).to_numpy())
    rates, predictions["historical_grid"] = grid_rate_baseline(df, train)

    report = {
        "model_version": MODEL_VERSION,
        "data_version": DATA_VERSION,
        "features": FEATURES,
        "baseline_features": BASE,
        "protocol": (
            f"Fit only seasons through {TRAIN_THROUGH}. Validate on {VALIDATION_SEASON}. Frozen estimators tested on "
            "later seasons. Histories update from earlier completed races and reset each season. "
            "No test-based model selection."
        ),
        "runtime": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
        "split_counts": {},
        "metrics": {},
        "per_season": {},
    }
    for split in ["train", "validation", "test"]:
        mask = (df["Split"] == split).to_numpy()
        report["split_counts"][split] = {
            "rows": int(mask.sum()),
            "races": int(df.loc[mask, ["Season", "Round"]].drop_duplicates().shape[0]),
        }
        report["metrics"][split] = {n: evaluate(df[mask], *[a[mask] for a in v]) for n, v in predictions.items()}
    for season in sorted(df.loc[df["Split"] != "train", "Season"].unique()):
        mask = (df["Season"] == season).to_numpy()
        report["per_season"][str(int(season))] = {
            n: evaluate(df[mask], *[a[mask] for a in v]) for n, v in predictions.items()
        }
    report["checks"] = run_checks(raw, df, train, artifacts)

    # SHAP: why each driver's win probability is what it is, input by input, against an average entry
    shap = prerace_shap.shap_frame(artifacts, df)
    for name in MODELS:
        rows = shap[shap["model"] == name]
        rebuilt = rows["referenceProbability"] + rows.filter(like="shap_").sum(axis=1)
        np.testing.assert_allclose(rebuilt.to_numpy(), df[f"{name}_WinProbability"].to_numpy(), atol=1e-9)
    report["checks"]["shap_adds_up_to_win_probability"] = True
    report["shap"] = {
        "method": "exact Shapley values over every coalition of inputs; reference = average training entry",
        "unit": "win probability (fraction); reference + sum of values = the model's win probability",
        "reference": {n: float(shap.loc[shap["model"] == n, "referenceProbability"].iloc[0]) for n in MODELS},
        "importance": prerace_shap.importance(shap),
    }
    log_event("shap_computed", f"[train-prerace] SHAP for {len(shap)} rows, sums verified",
              step="train-prerace", rows=len(shap), importance=report["shap"]["importance"])  # fmt: skip
    report["correlations"] = train[FEATURES].corr().round(3).fillna(0).to_dict()

    if not out.startswith("gs://"):
        os.makedirs(out, exist_ok=True)
    df.to_parquet(f"{out}/features_and_predictions.parquet", index=False)
    with fsspec.open(f"{out}/model.joblib", "wb") as f:
        joblib.dump(artifacts, f)
    shap.to_parquet(f"{out}/shap.parquet", index=False)
    with fsspec.open(f"{out}/historical_grid_rates.csv", "w") as f:
        rates.to_csv(f)
    with fsspec.open(f"{out}/metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"done: model saved to {out}")
    return report


if __name__ == "__main__":
    main()
