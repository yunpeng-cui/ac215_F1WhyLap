"""collect_ergast_prerace: the car number raced that weekend, not the driver's current one (no network)."""

import collect_ergast_prerace as job
import pandas as pd


def test_uses_the_car_number_raced_that_season(tmp_path, monkeypatch):
    # Ergast 2017: Verstappen's driverNumber is 3 today, which was Ricciardo's car that season
    race = pd.DataFrame({
        "number": [33, 3], "driverNumber": [3, 3], "driverCode": ["VER", "RIC"],
        "driverId": ["max_verstappen", "ricciardo"],
        "constructorId": ["red_bull"] * 2, "constructorName": ["Red Bull"] * 2, "position": [1, 2], "grid": [2, 1],
        "status": ["Finished"] * 2, "laps": [57, 57],
    })  # fmt: skip
    quali = pd.DataFrame({
        "number": [33, 3], "driverNumber": [3, 3], "driverCode": ["VER", "RIC"], "position": [2, 1],
        "Q1": [pd.Timedelta(seconds=82), pd.Timedelta(seconds=81)], "Q2": [None, None], "Q3": [None, None],
    })  # fmt: skip
    monkeypatch.setattr(job, "ergast_round", lambda season, rnd: (race.copy(), quali.copy(), "Test GP", "2017-03-26"))
    assert "2 results" in job.collect(2017, 1, tmp_path)
    results = pd.read_parquet(tmp_path / "results" / "2017_01.parquet")
    assert results["DriverNumber"].tolist() == ["33", "3"]
    assert not pd.read_parquet(tmp_path / "quali" / "2017_01.parquet")["DriverNumber"].duplicated().any()
    assert job.collect(2017, 1, tmp_path) == "exists"


def test_parse_single_race():
    assert job.parse("2018-14") == [(2018, 14)]
