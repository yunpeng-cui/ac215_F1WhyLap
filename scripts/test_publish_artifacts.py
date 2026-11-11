import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("publish_artifacts", ROOT / "scripts/publish_artifacts.py")
publisher = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(publisher)


@pytest.mark.parametrize(
    ("source_name", "version", "model_family"),
    [
        ("prerace-lgbm-v01", "prerace-lgbm-ms3-v01", "lightgbm"),
        ("prerace-rf-v01", "prerace-rf-ms3-v01", "random_forest"),
    ],
)
def test_experiment_package_contract_and_hashes(tmp_path, monkeypatch, source_name, version, model_family):
    monkeypatch.setattr(publisher, "ARTIFACTS", tmp_path)
    source = ROOT / "data" / "experiments" / source_name
    publisher.publish_experiment(
        source,
        version,
        ROOT / "data" / "processed" / "prerace_v02_clean.parquet",
        ROOT / "data" / "artifacts" / "prerace-v0.2",
        use_dvc=False,
    )

    target = tmp_path / version
    required = {
        "model.joblib",
        "features.json",
        "metrics.json",
        "features_and_predictions.parquet",
        "provenance.json",
        "selected_settings.json",
        "historical_grid_rates.csv",
        "cleaning_report.json",
        "excluded_entries.json",
        "manifest.json",
    }
    if model_family == "lightgbm":
        required.add("baseline_bundles.joblib")
    else:
        required.add("config.json")
    assert {path.name for path in target.iterdir()} == required
    expected_source = {
        "model.joblib": source / "model_bundle.joblib",
        "features.json": source / "feature_list.json",
        "metrics.json": source / "metrics.json",
        "provenance.json": source / "provenance.json",
        "selected_settings.json": source / "selected_settings.json",
    }
    if model_family == "lightgbm":
        expected_source["baseline_bundles.joblib"] = source / "baseline_bundles.joblib"
    else:
        expected_source["config.json"] = source / "config.json"
    for destination_name, source_path in expected_source.items():
        assert hashlib.sha256((target / destination_name).read_bytes()).hexdigest() == hashlib.sha256(
            source_path.read_bytes()
        ).hexdigest()

    predictions = pd.read_parquet(target / "features_and_predictions.parquet")
    required_columns = {
        "Season", "Round", "DriverId", "Driver", "Team", "Split", "FinishPosition",
        "original_Position", "original_WinProbability", "original_PodiumProbability",
        "expanded_Position", "expanded_WinProbability", "expanded_PodiumProbability",
    }
    assert required_columns <= set(predictions.columns)
    assert predictions.shape[0] == 3435
    assert not predictions[["Season", "Round", "DriverId"]].duplicated().any()

    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["modelFamily"] == model_family
    assert manifest["trainingInputSha256"] == "2790318d7a71482752bf50c56d3b9bd9b78c759b9dd6c673c4603ef9b0974bba"
    for name, record in manifest["files"].items():
        path = target / name
        assert record == {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def test_experiment_package_refuses_existing_destination(tmp_path, monkeypatch):
    monkeypatch.setattr(publisher, "ARTIFACTS", tmp_path)
    target = tmp_path / "prerace-lgbm-ms3-v01"
    target.mkdir()
    sentinel = target / "sentinel.txt"
    sentinel.write_text("preserve")

    with pytest.raises(FileExistsError):
        publisher.publish_experiment(
            ROOT / "data" / "experiments" / "prerace-lgbm-v01",
            target.name,
            ROOT / "data" / "processed" / "prerace_v02_clean.parquet",
            ROOT / "data" / "artifacts" / "prerace-v0.2",
            use_dvc=False,
        )
    assert sentinel.read_text() == "preserve"
