"""process_prerace: merging raw versions and reading OpenF1-era tables (no DriverId in quali, no Points)."""

import pandas as pd
import pytest
from process_prerace import clean, read_sources


def results(season, rnd, cars, points=True):
    frame = pd.DataFrame({
        "DriverNumber": [str(c) for c in cars], "Abbreviation": [f"C{c}" for c in cars],
        "DriverId": [f"driver{c}" for c in cars], "TeamId": "team", "TeamName": "Team",
        "Position": [float(i + 1) for i in range(len(cars))], "GridPosition": [float(i + 1) for i in range(len(cars))],
        "Status": "Finished", "Laps": 50.0, "Season": season, "Round": rnd,
    })  # fmt: skip
    if points:
        frame["Points"] = 0.0
    return frame


def quali(season, rnd, cars, driver_id=True):
    frame = pd.DataFrame({
        "DriverNumber": [str(c) for c in cars], "Abbreviation": [f"C{c}" for c in cars],
        "Position": [float(i + 1) for i in range(len(cars))], "Q1": [80.0 + i for i in range(len(cars))],
        "Q2": None, "Q3": None, "Season": season, "Round": rnd,
    })  # fmt: skip
    if driver_id:
        frame["DriverId"] = [f"driver{c}" for c in cars]
    return frame


def write(root, version, table, frame):
    folder = root / version / table
    folder.mkdir(parents=True, exist_ok=True)
    season, rnd = int(frame["Season"].iloc[0]), int(frame["Round"].iloc[0])
    frame.to_parquet(folder / f"{season}_{rnd:02d}.parquet", index=False)


def test_openf1_tables_without_driver_id_or_points():
    df, excluded, report = clean(results(2026, 1, [1, 2, 3], points=False), quali(2026, 1, [1, 2, 3], driver_id=False))
    assert len(df) == 3 and excluded.empty
    assert df["Points"].isna().all()
    assert df["QualiGapPct"].tolist() == pytest.approx([0.0, 100 / 80, 200 / 80])


def test_read_sources_takes_each_race_from_the_first_source_listing_it(tmp_path):
    write(tmp_path, "a", "results", results(2018, 1, [1, 2]))
    write(tmp_path, "b", "results", results(2018, 1, [7, 8, 9]))  # same race again: ignored
    write(tmp_path, "b", "results", results(2018, 2, [7, 8]))
    merged = read_sources([str(tmp_path / "a"), str(tmp_path / "b")], "results")
    assert sorted(merged.groupby("Round").size().to_dict().items()) == [(1, 2), (2, 2)]
