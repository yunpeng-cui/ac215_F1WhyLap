"""The processor's entry points, run end to end on small hand-made inputs.

The existing tests check one race at a time (`process_race`, `clean`). These run what the
containers actually execute - `process_inrace.main`, `process_prerace.main`,
`build_replay_track.build`, `export_inrace_artifact.build` and `export_race_catalog.main` - and
check the files they leave behind, so wiring between the steps is tested as well as each step.

No network and no DVC data: raw tables are written to `tmp_path` by the helpers below, and the
replay track is built from a synthetic car going round a circle.
"""

from __future__ import annotations

import json
import math
import sys
import types
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

# `build_replay_track` imports the collector's HTTP client at module scope (httpx is not in this
# package's environment). Nothing here touches the network, so a stand-in is enough - the same
# approach as test_build_replay_track_errors.py.
_stub = types.ModuleType("openf1_client")
_stub.OpenF1Client = object
sys.modules.setdefault("openf1_client", _stub)

import build_replay_track  # noqa: E402
import export_inrace_artifact  # noqa: E402
import export_race_catalog  # noqa: E402
import pipeline_log  # noqa: E402
import process_inrace  # noqa: E402
import process_prerace  # noqa: E402
from test_process_inrace import make_race  # noqa: E402
from test_process_prerace import quali, results, write  # noqa: E402

# ---------- pipeline_log: the JSON lines Cloud Logging parses ----------


def test_monitored_step_logs_start_and_done_with_the_summary(capsys):
    with pipeline_log.monitored_step("unit", data_version="v9") as summary:
        summary["rows"] = 3
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["event"] for line in lines] == ["step_start", "step_done"]
    assert lines[1]["rows"] == 3 and lines[1]["data_version"] == "v9"


def test_monitored_step_logs_a_failure_and_reraises(capsys):
    with pytest.raises(ValueError), pipeline_log.monitored_step("unit"):
        raise ValueError("boom")
    failed = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert failed["event"] == "step_failed" and failed["severity"] == "ERROR"
    assert "ValueError" in failed["traceback"]


def test_null_share_skips_absent_columns():
    frame = pd.DataFrame({"a": [1, None, 3, None]})
    assert pipeline_log.null_share(frame, ["a", "missing"]) == {"a": 0.5}


# ---------- process_inrace.main: raw tables on disk -> processed table + quality report ----------


def write_raw_race(raw, season, rnd, laps, race_results, event=True):
    for name, frame in (("laps", laps), ("results", race_results)):
        folder = raw / name
        folder.mkdir(parents=True, exist_ok=True)
        frame.assign(Season=season, Round=rnd).to_parquet(folder / f"{season}_{rnd:02d}.parquet", index=False)
    if event:
        folder = raw / "event"
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"EventName": f"Race {rnd}", "TotalLaps": 10, "Season": season, "Round": rnd}]).to_parquet(
            folder / f"{season}_{rnd:02d}.parquet", index=False
        )


def test_process_inrace_main_writes_table_quality_and_meta(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw" / "vT"
    laps, race_results = make_race()
    write_raw_race(raw, 2024, 1, laps, race_results)
    write_raw_race(raw, 2024, 2, laps, race_results)
    # A third race whose results have no winner: excluded, and the run carries on
    no_winner = race_results.assign(Position=race_results["Position"] + 1)
    write_raw_race(raw, 2024, 3, laps, no_winner)
    monkeypatch.setattr(process_inrace, "DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(process_inrace, "DATA_VERSION", "vT")

    process_inrace.main()

    out = tmp_path / "processed" / "vT"
    table = pd.read_parquet(out / "inrace.parquet")
    assert sorted(table["Round"].unique()) == [1, 2]
    assert "TeamForm3" in table.columns
    assert table.loc[table["Round"] == 2, "TeamForm3"].notna().all()  # round 1's result feeds round 2
    quality = pd.read_parquet(out / "race_quality.parquet")
    assert quality["excluded"].tolist() == [False, False, True]
    meta = json.loads((out / "_meta_inrace.json").read_text())
    assert meta["races_used"] == 2 and meta["features"] == process_inrace.FEATURES
    assert "EXCLUDED" in capsys.readouterr().out


def test_read_table_is_none_for_a_table_this_version_lacks(tmp_path):
    assert process_inrace.read_table(str(tmp_path), "weather") is None
    assert process_inrace.one_race(None, 2024, 1) is None


def test_team_form_uses_only_earlier_rounds():
    frame = pd.DataFrame({"Season": 2024, "Round": [1, 1, 2, 2, 3, 3], "TeamId": ["a", "b"] * 3,
                          "Position": [1, 2, 3, 4, 5, 6]})  # fmt: skip
    form = process_inrace.team_form(frame).set_index(["Round", "TeamId"])["TeamForm3"]
    assert pd.isna(form[(1, "a")])
    assert form[(2, "a")] == 1 and form[(3, "a")] == 2


def test_check_output_refuses_a_race_with_two_winners():
    laps, race_results = make_race()
    df, _ = process_inrace.process_race(2024, 1, laps, race_results)
    df = df.copy()
    df.loc[df["Driver"] == "BBB", "won"] = 1
    with pytest.raises(AssertionError, match="exactly one winner"):
        process_inrace.check_output(df)


# ---------- process_prerace.main ----------


def test_process_prerace_main_merges_sources_and_writes_three_files(tmp_path, monkeypatch):
    for version, rnd in (("raw/vA", 1), ("raw/vB", 2)):
        write(tmp_path, version, "results", results(2024, rnd, [1, 2, 3]))
        write(tmp_path, version, "quali", quali(2024, rnd, [1, 2, 3]))
    monkeypatch.setattr(process_prerace, "DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(process_prerace, "DATA_VERSION", "vT")
    monkeypatch.setenv("PRERACE_RAW_SOURCES", "raw/vA, raw/vB")

    process_prerace.main()

    out = tmp_path / "processed" / "vT"
    frame = pd.read_parquet(out / "prerace.parquet")
    assert sorted(frame["Round"].unique()) == [1, 2] and len(frame) == 6
    assert json.loads((out / "prerace_excluded.json").read_text()) == []
    assert json.loads((out / "_meta_prerace.json").read_text())["races"] == 2


# ---------- build_replay_track.build: positions -> centre line, progress.bin, manifest ----------

T0 = datetime(2025, 3, 16, 4, 0, tzinfo=timezone.utc)
RADIUS_DM = 3000  # a 300 m radius circle, in OpenF1's decimetres
LAP_S, HZ, N_LAPS = 40.0, 4.0, 3


def _circle_session(cars=(1, 4), missing=16) -> dict:
    """Two cars lapping a circle half a second apart, and one car with no position at all."""
    location, laps = {}, []
    for order, number in enumerate(cars):
        offset = order * 0.5
        rows = []
        for i in range(int(LAP_S * N_LAPS * HZ)):
            t = i / HZ
            angle = 2 * math.pi * max(0.0, t - offset) / LAP_S
            stamp = (T0 + timedelta(seconds=t)).isoformat()
            rows.append([stamp, RADIUS_DM * math.cos(angle) + 1, RADIUS_DM * math.sin(angle) + 1])
        location[str(number)] = rows
        for lap in range(1, N_LAPS + 1):
            laps.append({
                "driver_number": number, "lap_number": lap, "lap_duration": LAP_S + offset * (lap == 1),
                "date_start": (T0 + timedelta(seconds=(lap - 1) * LAP_S + offset)).isoformat(),
                "is_pit_out_lap": False,
            })  # fmt: skip
    location[str(missing)] = []
    drivers = [{"driver_number": n, "name_acronym": f"C{n}", "team_name": "T", "team_colour": "FF0000"}
               for n in (*cars, missing)]  # fmt: skip
    pits = [{"driver_number": 4, "lap_number": 2, "date": (T0 + timedelta(seconds=60)).isoformat(), "pit_duration": 21}]
    return {"drivers": drivers, "laps": laps, "pit": pits, "location": location,
            "session": {"circuit_short_name": "Circle", "country_name": "Nowhere"}}  # fmt: skip


class _NoClient:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, *args, **kwargs):
        raise AssertionError("the cache should have answered")


def test_build_replay_track_from_a_cached_session(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "session_77.json").write_text(json.dumps(_circle_session()), encoding="utf-8")
    monkeypatch.setattr(build_replay_track, "OpenF1Client", _NoClient)

    out_dir = build_replay_track.build(77, 2025, 1, str(tmp_path / "out"), str(cache))

    manifest = json.loads((tmp_path / "out" / "replay-tracks" / "2025_01" / "manifest.json").read_text())
    assert out_dir.endswith("2025_01")
    assert manifest["cars"] == 2 and manifest["strideBytes"] == 4
    assert [d["code"] for d in manifest["drivers"]] == ["C1", "C4"]
    assert manifest["missingDrivers"][0]["reason"] == "no position data at all"
    assert manifest["trackLengthM"] == pytest.approx(2 * math.pi * 300, rel=0.05)
    assert manifest["events"][0]["driverNumber"] == 4 and manifest["events"][0]["atS"] == pytest.approx(60.0)
    assert manifest["circuit"] == "Circle"
    blob = (tmp_path / "out" / "replay-tracks" / "2025_01" / "progress.bin").read_bytes()
    assert len(blob) == manifest["samples"] * manifest["strideBytes"]


def test_a_cache_without_pits_or_session_is_topped_up(tmp_path):
    cached = _circle_session()
    del cached["pit"], cached["session"]
    (tmp_path / "session_5.json").write_text(json.dumps(cached), encoding="utf-8")

    class Client:
        def get(self, name, allow_missing=False, **params):
            return [{"circuit_short_name": "Topped"}] if name == "sessions" else [{"driver_number": 1}]

    data = build_replay_track.fetch(Client(), 5, str(tmp_path))
    assert data["session"]["circuit_short_name"] == "Topped" and data["pit"] == [{"driver_number": 1}]
    assert "pit" in json.loads((tmp_path / "session_5.json").read_text())


def test_fetch_without_a_cache_asks_for_every_car(tmp_path):
    asked = []

    class Client:
        def get(self, name, allow_missing=False, **params):
            asked.append((name, params.get("driver_number")))
            if name == "drivers":
                return [{"driver_number": 1}, {"driver_number": 4}]
            if name == "location":
                return [{"date": "t", "x": 0, "y": 0}, {"date": "t", "x": 5, "y": 6}]
            return []

    data = build_replay_track.fetch(Client(), 9, str(tmp_path))
    assert ("location", 1) in asked and ("location", 4) in asked
    assert data["location"]["1"] == [["t", 5, 6]]  # (0, 0) is the feed's null and is dropped
    assert (tmp_path / "session_9.json").exists()


def test_build_refuses_a_session_without_lap_1(tmp_path, monkeypatch):
    session = _circle_session()
    session["laps"] = [lap for lap in session["laps"] if lap["lap_number"] != 1]
    (tmp_path / "session_3.json").write_text(json.dumps(session), encoding="utf-8")
    monkeypatch.setattr(build_replay_track, "OpenF1Client", _NoClient)
    with pytest.raises(build_replay_track.UnbuildableSession, match="no lap 1"):
        build_replay_track.build(3, 2025, 1, str(tmp_path), str(tmp_path))


def test_centre_line_falls_back_to_a_slower_lap_with_samples():
    session = _circle_session()
    fastest = {"driver_number": 99, "lap_number": 1, "lap_duration": 1.0,
               "date_start": T0.isoformat(), "is_pit_out_lap": False}  # fmt: skip
    line = build_replay_track.build_centreline(session["location"], [fastest, *session["laps"]], 5.0)
    assert len(line) > 100
    with pytest.raises(build_replay_track.UnbuildableSession, match="50 position samples"):
        build_replay_track.build_centreline({}, session["laps"], 5.0)
    with pytest.raises(build_replay_track.UnbuildableSession, match="no usable lap"):
        build_replay_track.build_centreline({}, [], 5.0)


def test_a_field_standing_still_for_minutes_is_a_stoppage():
    import numpy as np

    moving = np.arange(0, 1000, 20.0)
    parked = np.full(int(5 * 60 * build_replay_track.SAMPLE_HZ), moving[-1])
    series = np.concatenate([moving, parked, moving + moving[-1]])
    stops = build_replay_track.find_stoppages([series])
    assert len(stops) == 1 and (stops[0][1] - stops[0][0]) / build_replay_track.SAMPLE_HZ >= 4 * 60
    assert build_replay_track.find_stoppages([]) == []


def test_small_geometry_helpers():
    import numpy as np

    point = np.array([[1.0, 1.0]])
    assert build_replay_track.resample_by_arc_length(np.vstack([point, point]), 5.0).shape == (2, 2)
    assert build_replay_track.smooth_closed(point, 9) is point
    assert build_replay_track.parse_time("not a time") is None


def test_cli_turns_a_refusal_into_a_non_zero_exit(tmp_path, monkeypatch):
    def refuse(*args):
        raise build_replay_track.UnbuildableSession("no lap 1")

    monkeypatch.setattr(build_replay_track, "build", refuse)
    monkeypatch.setattr(sys, "argv", ["x", "--session-key", "1", "--season", "2025", "--round", "1",
                                      "--out", str(tmp_path)])  # fmt: skip
    with pytest.raises(SystemExit, match="no lap 1"):
        build_replay_track.main()


# ---------- export_inrace_artifact: backtest run -> servable artifact ----------


def _backtest(tmp_path):
    keys = pd.DataFrame({"Season": 2024, "Round": 1, "LapNumber": [1, 1, 2, 2], "DriverId": ["a", "b"] * 2})
    run_dir = tmp_path / "bt"
    run_dir.mkdir()
    keys.assign(win_prob=[0.6, 0.4, 0.7, 0.3], podium_prob=0.9).to_parquet(run_dir / "predictions.parquet")
    (run_dir / "run.json").write_text(json.dumps({"period": "validation", "metrics": {"all": {"rows": 4}},
                                                  "config": {"C": 1}, "features": ["Position"],
                                                  "data_version": "v0.4"}))  # fmt: skip
    processed = tmp_path / "processed"
    processed.mkdir()
    extra = {c: "x" for c in export_inrace_artifact.DISPLAY} | {"won": 0, "podium": 1, "FinishPosition": 2,
                                                                "Position": 1}  # fmt: skip
    # One more row than the backtest scored (another driver): not carried into the artifact
    table = pd.concat([keys, pd.DataFrame([{"Season": 2024, "Round": 1, "LapNumber": 1, "DriverId": "c"}])])
    table.assign(**extra).to_parquet(processed / "inrace.parquet")
    return run_dir, processed


def test_export_joins_display_columns_and_writes_three_files(tmp_path):
    run_dir, processed = _backtest(tmp_path)
    out = export_inrace_artifact.build(str(run_dir), str(processed), "inrace-test-v0", str(tmp_path / "art"))
    frame = pd.read_parquet(f"{out}/predictions.parquet")
    assert len(frame) == 4 and set(export_inrace_artifact.DISPLAY) <= set(frame.columns)
    assert set(frame["split"]) == {"validation"}
    metrics = json.loads(open(f"{out}/metrics.json").read())
    assert metrics["metrics"]["validation"]["inrace-test-v0"] == {"all": {"rows": 4}}
    manifest = json.loads(open(f"{out}/manifest.json").read())
    assert manifest["rows"] == 4 and manifest["races"] == 1 and manifest["dataVersion"] == "v0.4"


def test_export_refuses_a_processed_table_missing_columns(tmp_path):
    run_dir, processed = _backtest(tmp_path)
    pd.read_parquet(processed / "inrace.parquet").drop(columns=["Compound"]).to_parquet(processed / "inrace.parquet")
    with pytest.raises(SystemExit, match="Compound"):
        export_inrace_artifact.build(str(run_dir), str(processed), "m", str(tmp_path / "art"))


def test_export_cli(tmp_path, monkeypatch):
    run_dir, processed = _backtest(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--backtest", str(run_dir), "--processed", str(processed),
                                      "--model-id", "m", "--out", str(tmp_path / "art")])  # fmt: skip
    export_inrace_artifact.main()
    assert (tmp_path / "art" / "m" / "predictions.parquet").exists()


# ---------- export_race_catalog ----------


def test_race_catalog_is_sorted_and_accepts_additions(tmp_path, monkeypatch):
    source = tmp_path / "inrace.parquet"
    pd.DataFrame({"Season": [2025, 2024, 2024], "Round": [1, 2, 2], "EventName": ["C", "B", "B"]}).to_parquet(source)
    out = tmp_path / "nested" / "race_catalog.json"
    monkeypatch.setattr(sys, "argv", ["x", str(source), str(out), "--add", "2018_14=Belgian Grand Prix"])
    export_race_catalog.main()
    catalog = json.loads(out.read_text(encoding="utf-8"))
    assert list(catalog) == ["2018_14", "2024_02", "2025_01"]
    assert catalog["2018_14"] == "Belgian Grand Prix"


def test_race_catalog_rejects_a_malformed_addition(tmp_path, monkeypatch):
    source = tmp_path / "inrace.parquet"
    pd.DataFrame({"Season": [2025], "Round": [1], "EventName": ["C"]}).to_parquet(source)
    monkeypatch.setattr(sys, "argv", ["x", str(source), str(tmp_path / "c.json"), "--add", "no-equals-sign"])
    with pytest.raises(SystemExit):
        export_race_catalog.main()
