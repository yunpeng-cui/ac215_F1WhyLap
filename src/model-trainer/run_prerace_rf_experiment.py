"""Run the isolated pre-race Random Forest experiment."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train_prerace import (
    BASE,
    FEATURES,
    engineer,
    evaluate,
    labels,
    run_checks,
)

TRAIN_SEASONS = tuple(range(2018, 2023))
VALIDATION_SEASON = 2023
TEST_SEASONS = (2024, 2025)
SEED = 0
N_JOBS = 4
CANDIDATES = [
    {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 1, "max_features": "sqrt"},
    {"n_estimators": 600, "max_depth": None, "min_samples_leaf": 2, "max_features": 1.0},
    {"n_estimators": 600, "max_depth": 12, "min_samples_leaf": 2, "max_features": "sqrt"},
]
COMMON_SETTINGS = {"random_state": SEED, "n_jobs": N_JOBS, "bootstrap": True, "class_weight": None}
PREDICTION_SUFFIXES = ("Position", "WinProbability", "PodiumProbability")
KEY = ["Season", "Round", "DriverId"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(command: list[str]) -> str:
    return subprocess.check_output(["git", *command], text=True).strip()


def _git_state() -> dict:
    return {
        "commit": _git(["rev-parse", "HEAD"]),
        "branch": _git(["branch", "--show-current"]),
        "status": _git(["status", "--short"]),
        "dirty": bool(_git(["status", "--porcelain"])),
    }


def _resolved_settings(candidate: dict, model_kind: str) -> dict:
    return {
        "model": model_kind,
        **candidate,
        **COMMON_SETTINGS,
        "criterion": "squared_error" if model_kind == "regressor" else "gini",
        "max_leaf_nodes": None,
        "min_samples_split": 2,
        "min_weight_fraction_leaf": 0.0,
        "max_samples": None,
        "warm_start": False,
        "ccp_alpha": 0.0,
        "monotonic_cst": None,
    }


def _make_model(model_kind: str, candidate: dict):
    settings = {**candidate, "random_state": SEED, "n_jobs": N_JOBS, "bootstrap": True}
    if model_kind == "regressor":
        return make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(**settings))
    settings["class_weight"] = None
    return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(**settings))


def _predict(model, df: pd.DataFrame) -> tuple[np.ndarray, ...]:
    position_or_proba = model.predict(df[FEATURES])
    if position_or_proba.ndim == 1:
        return position_or_proba, None, None
    proba = position_or_proba
    assert proba.shape == (len(df), 3)
    assert np.isfinite(proba).all() and (proba >= 0).all() and (proba <= 1).all()
    assert np.allclose(proba.sum(axis=1), 1.0)
    return None, proba[:, 0], proba[:, :2].sum(axis=1)


def _fit_pair(df: pd.DataFrame, candidate: dict) -> tuple[object, object]:
    train = df[df["Season"].isin(TRAIN_SEASONS)]
    regressor = _make_model("regressor", candidate)
    classifier = _make_model("classifier", candidate)
    regressor.fit(train[FEATURES], train["FinishPosition"])
    classifier.fit(train[FEATURES], labels(train))
    assert list(classifier[-1].classes_) == [0, 1, 2]
    return regressor, classifier


def _predictions(regressor, classifier, df: pd.DataFrame) -> tuple[np.ndarray, ...]:
    position = regressor.predict(df[FEATURES])
    proba = classifier.predict_proba(df[FEATURES])
    assert proba.shape == (len(df), 3)
    assert np.isfinite(proba).all() and (proba >= 0).all() and (proba <= 1).all()
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.all(proba[:, 0] <= proba[:, :2].sum(axis=1) + 1e-12)
    return position, proba[:, 0], proba[:, :2].sum(axis=1)


def _split_mask(df: pd.DataFrame, split: str) -> np.ndarray:
    seasons = {"train": TRAIN_SEASONS, "validation": (VALIDATION_SEASON,), "test": TEST_SEASONS}[split]
    return df["Season"].isin(seasons).to_numpy()


def _score(df: pd.DataFrame, predictions: dict[str, tuple[np.ndarray, ...]]) -> dict:
    return {
        split: {
            name: evaluate(df[mask], *[values[mask] for values in values_tuple])
            for name, values_tuple in predictions.items()
        }
        for split, mask in ((split, _split_mask(df, split)) for split in ("train", "validation", "test"))
    }


def _select_regression(df: pd.DataFrame) -> tuple[dict, list[dict]]:
    records = []
    mask = _split_mask(df, "validation")
    for order, candidate in enumerate(CANDIDATES):
        regressor = _make_model("regressor", candidate)
        train = df[df["Season"].isin(TRAIN_SEASONS)]
        regressor.fit(train[FEATURES], train["FinishPosition"])
        prediction = regressor.predict(df[FEATURES])
        metrics = evaluate(df[mask], prediction[mask], np.zeros(mask.sum()), np.zeros(mask.sum()))
        records.append({"order": order, "settings": _resolved_settings(candidate, "regressor"), "metrics": metrics})
    selected = min(records, key=lambda record: (record["metrics"]["mae"], record["order"]))
    return selected, records


def _select_classification(df: pd.DataFrame) -> tuple[dict, list[dict]]:
    records = []
    mask = _split_mask(df, "validation")
    train = df[df["Season"].isin(TRAIN_SEASONS)]
    for order, candidate in enumerate(CANDIDATES):
        classifier = _make_model("classifier", candidate)
        classifier.fit(train[FEATURES], labels(train))
        proba = classifier.predict_proba(df[FEATURES])
        metrics = evaluate(
            df[mask],
            np.zeros(mask.sum()),
            proba[mask, 0],
            proba[mask, :2].sum(axis=1),
        )
        records.append({"order": order, "settings": _resolved_settings(candidate, "classifier"), "metrics": metrics})
    selected = min(
        records,
        key=lambda record: (
            record["metrics"]["podium_brier"],
            record["metrics"]["win_brier"],
            record["order"],
        ),
    )
    return selected, records


def _align_reference(df: pd.DataFrame, reference_path: Path) -> pd.DataFrame:
    reference = pd.read_parquet(reference_path)
    required = [*KEY, "Split", "FinishPosition"]
    missing = sorted(set(required) - set(reference.columns))
    if missing:
        raise ValueError(f"reference predictions missing required columns: {missing}")
    if reference.duplicated(KEY).any() or df.duplicated(KEY).any():
        raise ValueError("prediction alignment requires unique driver-race keys")
    left = df[required].sort_values(KEY).reset_index(drop=True)
    right = reference[required].sort_values(KEY).reset_index(drop=True)
    if not left[KEY].equals(right[KEY]):
        raise ValueError("reference and RF key sets differ")
    if not left["Split"].equals(right["Split"]):
        raise ValueError("reference and RF split labels differ")
    if not np.array_equal(left["FinishPosition"].to_numpy(), right["FinishPosition"].to_numpy(), equal_nan=True):
        raise ValueError("reference and RF actual outcomes differ")
    return reference.sort_values(KEY).reset_index(drop=True)


def _reserve_output(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=False)


@contextlib.contextmanager
def _console(path: Path):
    with path.open("x", encoding="utf-8") as stream:

        class Tee:
            def write(self, text):
                sys.__stdout__.write(text)
                stream.write(text)
                stream.flush()

            def flush(self):
                sys.__stdout__.flush()
                stream.flush()

        with contextlib.redirect_stdout(Tee()), contextlib.redirect_stderr(Tee()):
            yield


def run(input_path: Path, output_path: Path, reference_path: Path) -> dict:
    _reserve_output(output_path)
    with _console(output_path / "console.log"):
        return _run_reserved(input_path, output_path, reference_path)


def _run_reserved(input_path: Path, output_path: Path, reference_path: Path) -> dict:
    source_files = [
        Path(__file__),
        Path(__file__).with_name("train_prerace.py"),
        Path(__file__).parent / "tests/test_train_prerace.py",
        Path(__file__).parent / "tests/test_features.py",
    ]
    git_state = _git_state()
    raw = pd.read_parquet(input_path)
    df = engineer(raw)
    reference = _align_reference(df, reference_path)
    train = df[df["Season"].isin(TRAIN_SEASONS)]

    selected_regression, regression_candidates = _select_regression(df)
    selected_classification, classification_candidates = _select_classification(df)
    selected_candidate = CANDIDATES[selected_regression["order"]]
    classifier_candidate = CANDIDATES[selected_classification["order"]]
    regressor = _make_model("regressor", selected_candidate)
    classifier = _make_model("classifier", classifier_candidate)
    regressor.fit(train[FEATURES], train["FinishPosition"])
    classifier.fit(train[FEATURES], labels(train))
    assert list(classifier[-1].classes_) == [0, 1, 2]
    prediction = _predictions(regressor, classifier, df)

    baseline_predictions = {}
    for name in ("lightgbm", "original", "expanded", "grid", "historical_grid"):
        baseline_predictions[name] = tuple(reference[f"{name}_{suffix}"].to_numpy() for suffix in PREDICTION_SUFFIXES)
    predictions = {"random_forest": prediction, **baseline_predictions}

    check_df = df.copy()
    for name, values in baseline_predictions.items():
        for suffix, value in zip(PREDICTION_SUFFIXES, values, strict=True):
            check_df[f"{name}_{suffix}"] = value
    expanded_position = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    expanded_events = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)
    )
    expanded_position.fit(train[FEATURES], train["FinishPosition"])
    expanded_events.fit(train[FEATURES], labels(train))
    checks = run_checks(raw, check_df, train, {"expanded": {"position": expanded_position, "events": expanded_events}})
    metrics = _score(df, predictions)

    prediction_frame = df[KEY + ["FinishPosition", "Split", *FEATURES]].copy()
    for name, values in predictions.items():
        for suffix, value in zip(PREDICTION_SUFFIXES, values, strict=True):
            prediction_frame[f"{name}_{suffix}"] = value
    prediction_frame.to_parquet(output_path / "predictions.parquet", index=False)
    joblib.dump(
        {
            "regressor": regressor,
            "classifier": classifier,
            "features": FEATURES,
            "regression_settings": selected_regression["settings"],
            "classification_settings": selected_classification["settings"],
        },
        output_path / "model_bundle.joblib",
    )

    config = {
        "candidates": CANDIDATES,
        "common_settings": COMMON_SETTINGS,
        "train_seasons": TRAIN_SEASONS,
        "validation_season": VALIDATION_SEASON,
        "test_seasons": TEST_SEASONS,
        "regression_selection": "validation position MAE, then candidate order",
        "classification_selection": "validation podium Brier, then win Brier, then candidate order",
    }
    (output_path / "config.json").write_text(json.dumps(config, indent=2))
    (output_path / "selected_settings.json").write_text(
        json.dumps(
            {"regression": selected_regression["settings"], "classification": selected_classification["settings"]},
            indent=2,
        )
    )
    (output_path / "feature_list.json").write_text(
        json.dumps({"features": FEATURES, "baseline_features": BASE}, indent=2)
    )
    (output_path / "baseline_reference.json").write_text(
        json.dumps({"path": str(reference_path), "sha256": _sha256(reference_path), "keys": KEY}, indent=2)
    )
    (output_path / "metrics.json").write_text(
        json.dumps(
            {
                "experiment": "prerace-rf-v01",
                "input": {"path": str(input_path), "sha256": _sha256(input_path), "rows": len(raw)},
                "candidates": {"regression": regression_candidates, "classification": classification_candidates},
                "selected_settings": {
                    "regression": selected_regression["settings"],
                    "classification": selected_classification["settings"],
                },
                "metrics": metrics,
                "checks": checks,
                "exploratory_comparison": True,
            },
            indent=2,
        )
    )
    provenance = {
        "status": "completed",
        "git": git_state,
        "source_hashes": {str(path): _sha256(path) for path in source_files},
        "input": {"path": str(input_path), "sha256": _sha256(input_path), "rows": len(raw)},
        "reference": {"path": str(reference_path), "sha256": _sha256(reference_path)},
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "command": "cd src/model-trainer && .venv/bin/python run_prerace_rf_experiment.py",
        "output": str(output_path.resolve()),
        "exploratory_comparison": True,
    }
    (output_path / "provenance.json").write_text(json.dumps(provenance, indent=2))

    reloaded = joblib.load(output_path / "model_bundle.joblib")
    reloaded_prediction = _predictions(reloaded["regressor"], reloaded["classifier"], df)
    for expected, actual in zip(prediction, reloaded_prediction, strict=True):
        np.testing.assert_allclose(expected, actual)
    (output_path / "reload_check.json").write_text(json.dumps({"passed": True, "rows": len(df)}, indent=2))
    print(
        json.dumps(
            {
                "output": str(output_path),
                "selected_settings": {
                    "regression": selected_regression["settings"],
                    "classification": selected_classification["settings"],
                },
            },
            indent=2,
        )
    )
    return {
        "metrics": metrics,
        "selected_settings": {
            "regression": selected_regression["settings"],
            "classification": selected_classification["settings"],
        },
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    input_path = Path(os.getenv("PRERACE_INPUT", root / "data/processed/prerace_v02_clean.parquet"))
    output_path = Path(os.getenv("PRERACE_RF_OUTPUT", root / "data/experiments/prerace-rf-v01"))
    reference_path = Path(
        os.getenv("PRERACE_REFERENCE", root / "data/experiments/prerace-lgbm-v01/predictions.parquet")
    )
    run(input_path, output_path, reference_path)


if __name__ == "__main__":
    main()
