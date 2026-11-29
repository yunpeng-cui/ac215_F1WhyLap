"""Run the isolated pre-race LightGBM experiment on the cleaned parquet dataset."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from gbm import LightGBMModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train_prerace import (
    BASE,
    FEATURES,
    MODELS,
    engineer,
    evaluate,
    grid_rate_baseline,
    labels,
    run_checks,
)

TRAIN_SEASONS = tuple(range(2018, 2023))
VALIDATION_SEASON = 2023
TEST_SEASONS = (2024, 2025)
CANDIDATES = [
    {"num_leaves": 7, "min_child_samples": 20},
    {"num_leaves": 7, "min_child_samples": 50},
    {"num_leaves": 15, "min_child_samples": 20},
    {"num_leaves": 15, "min_child_samples": 50},
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fit_lightgbm(df: pd.DataFrame, settings: dict) -> tuple[LightGBMModel, lgb.LGBMRegressor]:
    train = df[df["Season"].isin(TRAIN_SEASONS)]
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "n_estimators": 200,
        "learning_rate": 0.05,
        "reg_lambda": 1.0,
        "num_leaves": settings["num_leaves"],
        "min_child_samples": settings["min_child_samples"],
        "verbosity": -1,
    }
    events = LightGBMModel(FEATURES, [], params=params, monotone=False, seed=0)
    events.fit(train[FEATURES], labels(train))
    assert list(events.model.classes_) == [0, 1, 2]

    position = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        num_leaves=params["num_leaves"],
        min_child_samples=params["min_child_samples"],
        reg_lambda=params["reg_lambda"],
        verbosity=-1,
        random_state=0,
    )
    position.fit(train[FEATURES], train["FinishPosition"])
    return events, position


def _predict(events: LightGBMModel, position: lgb.LGBMRegressor, df: pd.DataFrame) -> tuple[np.ndarray, ...]:
    proba = events.predict_proba(df[FEATURES])
    assert proba.shape == (len(df), 3)
    assert np.isfinite(proba).all() and (proba >= 0).all() and (proba <= 1).all()
    assert np.allclose(proba.sum(axis=1), 1.0)
    return position.predict(df[FEATURES]), proba[:, 0], proba[:, :2].sum(axis=1)


def _fit_baselines(df: pd.DataFrame) -> tuple[dict, dict[str, tuple[np.ndarray, ...]]]:
    train = df[df["Season"].isin(TRAIN_SEASONS)]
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
        predictions[name] = (
            position.predict(df[features]),
            proba[:, 0],
            proba[:, :2].sum(axis=1),
        )
        artifacts[name] = {"position": position, "events": events, "features": features}

    grid = df["GridPosition"]
    predictions["grid"] = (
        grid.to_numpy(),
        (grid == 1).astype(float).to_numpy(),
        (grid <= 3).astype(float).to_numpy(),
    )
    _, predictions["historical_grid"] = grid_rate_baseline(df, train)
    return artifacts, predictions


def _split_mask(df: pd.DataFrame, split: str) -> np.ndarray:
    if split == "train":
        seasons = TRAIN_SEASONS
    elif split == "validation":
        seasons = (VALIDATION_SEASON,)
    else:
        seasons = TEST_SEASONS
    return df["Season"].isin(seasons).to_numpy()


def _score_predictions(df: pd.DataFrame, predictions: dict[str, tuple[np.ndarray, ...]]) -> dict:
    return {
        split: {
            name: evaluate(df[mask], *[values[mask] for values in prediction])
            for name, prediction in predictions.items()
        }
        for split, mask in ((split, _split_mask(df, split)) for split in ("train", "validation", "test"))
    }


def _selection_key(metrics: dict) -> tuple[float, float, float]:
    score = metrics["validation"]["lightgbm"]
    return score["podium_brier"], score["win_brier"], score["mae"]


def run(input_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing experiment directory: {output_path}")
    raw = pd.read_parquet(input_path)
    df = engineer(raw)
    train = df[df["Season"].isin(TRAIN_SEASONS)]
    assert set(df["Season"]) == set(TRAIN_SEASONS + (VALIDATION_SEASON,) + TEST_SEASONS)

    baseline_artifacts, baseline_predictions = _fit_baselines(df)
    check_df = df.copy()
    for name, values in baseline_predictions.items():
        for suffix, value in zip(("Position", "WinProbability", "PodiumProbability"), values, strict=True):
            check_df[f"{name}_{suffix}"] = value
    checks = run_checks(raw, check_df, train, baseline_artifacts)

    candidates = []
    selected = None
    for settings in CANDIDATES:
        events, position = _fit_lightgbm(df, settings)
        prediction = _predict(events, position, df)
        candidate_metrics = _score_predictions(df, {"lightgbm": prediction})
        record = {
            "settings": settings,
            "validation_sort_key": _selection_key(candidate_metrics),
            "metrics": candidate_metrics["validation"]["lightgbm"],
        }
        candidates.append(record)
        if selected is None or record["validation_sort_key"] < selected["record"]["validation_sort_key"]:
            selected = {"events": events, "position": position, "settings": settings, "record": record}
    assert selected is not None

    selected_prediction = _predict(selected["events"], selected["position"], df)
    predictions = {"lightgbm": selected_prediction, **baseline_predictions}
    metrics = _score_predictions(df, predictions)

    output_path.mkdir(parents=True)
    bundle = {
        "events": selected["events"],
        "position": selected["position"],
        "features": FEATURES,
        "settings": selected["settings"],
        "train_seasons": TRAIN_SEASONS,
        "validation_season": VALIDATION_SEASON,
        "test_seasons": TEST_SEASONS,
    }
    joblib.dump(bundle, output_path / "model_bundle.joblib")
    joblib.dump(baseline_artifacts, output_path / "baseline_bundles.joblib")

    prediction_frame = df[["Season", "Round", "DriverId", "FinishPosition", "Split", *FEATURES]].copy()
    for name, values in predictions.items():
        for suffix, value in zip(("Position", "WinProbability", "PodiumProbability"), values, strict=True):
            prediction_frame[f"{name}_{suffix}"] = value
    prediction_frame.to_parquet(output_path / "predictions.parquet", index=False)
    (output_path / "feature_list.json").write_text(
        json.dumps({"features": FEATURES, "baseline_features": BASE}, indent=2)
    )
    (output_path / "selected_settings.json").write_text(json.dumps(selected["settings"], indent=2))

    report = {
        "experiment": "prerace-lgbm-v01",
        "input": {"path": str(input_path), "sha256": _sha256(input_path), "rows": len(raw)},
        "protocol": {
            "train_seasons": TRAIN_SEASONS,
            "validation_season": VALIDATION_SEASON,
            "test_seasons": TEST_SEASONS,
            "selection": "validation podium Brier, then win Brier, then position MAE",
            "evaluation_previously_examined": True,
            "excluded_predictors": [
                "FinishPosition",
                "DriverId",
                "Round",
                "Season",
                "Split",
                *[c for c in raw.columns if c in {"Driver", "Team", "TeamId", "DriverNumber"}],
            ],
        },
        "features": FEATURES,
        "candidates": candidates,
        "selected_settings": selected["settings"],
        "metrics": metrics,
        "checks": checks,
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "lightgbm": lgb.__version__,
        },
        "reproduction": "cd src/model-trainer && .venv/bin/python run_prerace_lgbm_experiment.py",
    }
    (output_path / "metrics.json").write_text(json.dumps(report, indent=2))
    provenance = {
        "script": str(Path(__file__).resolve()),
        "argv": sys.argv,
        "input_sha256": report["input"]["sha256"],
        "output": str(output_path.resolve()),
        "evaluation_previously_examined": True,
    }
    (output_path / "provenance.json").write_text(json.dumps(provenance, indent=2))

    reloaded = joblib.load(output_path / "model_bundle.joblib")
    reload_prediction = _predict(reloaded["events"], reloaded["position"], df)
    for expected, actual in zip(selected_prediction, reload_prediction, strict=True):
        np.testing.assert_allclose(expected, actual)
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    input_path = Path(os.getenv("PRERACE_INPUT", root / "data/processed/prerace_v02_clean.parquet"))
    output_path = Path(os.getenv("PRERACE_EXPERIMENT_OUTPUT", root / "data/experiments/prerace-lgbm-v01"))
    report = run(input_path, output_path)
    print(
        json.dumps(
            {
                "output": str(output_path),
                "selected_settings": report["selected_settings"],
                "test": report["metrics"]["test"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
