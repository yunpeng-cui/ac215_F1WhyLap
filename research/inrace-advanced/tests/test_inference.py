"""Inference contract: save/load identity, no labels needed, no future rows, fallback and staleness."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_contract import synth  # noqa: E402

from wla.inference import TARGETS, DynamicsForecaster  # noqa: E402

DERIVED = ["race_id", "snap_id", "group_id", "CleanNow", "LapTimeRel_ff", "LapTimeSec_ff", "FieldSize"]


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    f = synth(n_races=12, drivers=6, laps=15, seed=1)
    fc = DynamicsForecaster(horizon=1).fit(f, inner_val_races=3, threads=1)
    path = tmp_path_factory.mktemp("art")
    fc.save(path)
    return fc, path


def _race(seed=5):
    f = synth(n_races=1, drivers=6, laps=15, seed=seed, season=2024)
    return f.drop(columns=DERIVED)


def test_save_load_identical(fitted):
    fc, path = fitted
    fc2 = DynamicsForecaster.load(path)
    race = _race()
    a = fc.predict(race[race.LapNumber <= 9], as_of_lap=9)
    b = fc2.predict(race[race.LapNumber <= 9], as_of_lap=9)
    np.testing.assert_allclose(a.point_forecast.astype(float), b.point_forecast.astype(float))
    assert set(a.target) == set(TARGETS)


def test_artifact_tamper_detected(fitted, tmp_path):
    import shutil

    _, path = fitted
    shutil.copytree(path, tmp_path / "x")
    (tmp_path / "x" / "GapToLeader__point.txt").write_text("tampered")
    with pytest.raises(ValueError):
        DynamicsForecaster.load(tmp_path / "x")


def test_no_labels_needed_and_future_rows_rejected(fitted):
    fc, _ = fitted
    race = _race().drop(columns=["won", "podium", "FinishPosition", "Status"])
    out = fc.predict(race[race.LapNumber <= 9], as_of_lap=9)
    assert out.point_forecast.notna().any()
    assert (out.status == "retrospective-lap-aligned").all()
    with pytest.raises(ValueError):
        fc.predict(race, as_of_lap=9)


def test_future_rows_do_not_change_forecast(fitted):
    fc, _ = fitted
    race = _race()
    a = fc.predict(race[race.LapNumber <= 9], as_of_lap=9)
    race2 = race.copy()
    race2.loc[race2.LapNumber > 9, "GapToLeader"] = 999.0
    b = fc.predict(race2[race2.LapNumber <= 9], as_of_lap=9)
    np.testing.assert_allclose(a.point_forecast.astype(float), b.point_forecast.astype(float))


def test_stale_driver_and_missing_column_fallback(fitted):
    fc, _ = fitted
    race = _race()
    seen = race[(race.LapNumber <= 9) & ~((race.DriverId == "d3") & (race.LapNumber > 7))]  # d3 stopped at lap 7
    out = fc.predict(seen, as_of_lap=9)
    d3 = out[out.driver_id == "d3"]
    assert d3.point_forecast.isna().all() and d3.quality_flags.map(lambda f: "stale_driver_state" in f).all()
    broken = race[race.LapNumber <= 9].drop(columns=["TyreLife"])
    out2 = fc.predict(broken, as_of_lap=9)
    assert out2.quality_flags.map(lambda f: "missing_column:TyreLife" in f).all()


def test_model_failure_falls_back_to_persistence(fitted):
    fc, path = fitted
    bad = DynamicsForecaster.load(path)
    bad.lags = -1  # forces a feature-building failure
    race = _race()
    out = bad.predict(race[race.LapNumber <= 9], as_of_lap=9)
    ok = out.current_value.notna() & (out.data_age_laps == 0)
    assert out.loc[ok, "fallback"].all()
    np.testing.assert_allclose(out.loc[ok, "point_forecast"].astype(float), out.loc[ok, "current_value"].astype(float))
