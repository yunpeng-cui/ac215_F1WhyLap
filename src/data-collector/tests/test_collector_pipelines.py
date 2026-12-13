"""Whole collector runs against a fake OpenF1 and a fake Ergast (tests/fake_sources.py).

The existing tests check each table builder on its own. These run the entry points the containers
actually execute - `collect_openf1.main`, `collect_sessions.main`, `entry_list.main`,
`collect_ergast_prerace.collect` and `collect.main` - and check what lands on disk, so a builder
that works alone but is wired up wrongly in `main` is caught. No network: the HTTP client and the
Ergast lookup are replaced, everything else is the real code.
"""

from __future__ import annotations

import json
import sys

import collect
import collect_ergast_prerace
import collect_openf1
import collect_sessions
import entry_list
import fake_sources as fake
import pandas as pd
import pytest
from openf1_client import OpenF1Error

# ---------- collect_openf1: one race, all seven tables ----------


@pytest.fixture
def openf1_run(tmp_path, monkeypatch):
    monkeypatch.setattr(collect_openf1, "DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(collect_openf1, "SEASONS", str(fake.SEASON))
    monkeypatch.setattr(collect_openf1, "ROUNDS", "all")
    monkeypatch.setattr(collect_openf1, "ergast_round", fake.ergast_round)
    monkeypatch.setattr(collect_openf1, "ergast_rounds", lambda season: {fake.START.strftime("%Y-%m-%d"): fake.ROUND})
    return tmp_path / "raw" / collect_openf1.DATA_VERSION


def test_collect_race_builds_every_table_the_processor_reads(monkeypatch):
    monkeypatch.setattr(collect_openf1, "ergast_round", fake.ergast_round)
    tables = collect_openf1.collect_race(fake.FakeClient(), fake.SEASON, fake.ROUND, fake.session())
    assert set(collect_openf1.TABLES) | {collect_openf1.QUALITY_TABLE} == set(tables)
    assert len(tables["laps"]) == len(fake.CARS) * fake.LAPS
    assert tables["results"]["DriverId"].tolist() == [c[3] for c in fake.CARS]
    assert tables["quali"]["Q1"].iloc[0] == pytest.approx(80.0)
    assert set(tables["track_status"]["Status"]) >= {collect_openf1.SAFETY_CAR}
    assert tables["collection_quality"].iloc[0]["wet_tyres"] in (0, False)


def test_collect_race_refuses_two_sources_describing_different_races(monkeypatch):
    def other_date(season, rnd):
        results, quali, name, _ = fake.ergast_round(season, rnd)
        return results, quali, name, "2026-04-01"

    monkeypatch.setattr(collect_openf1, "ergast_round", other_date)
    with pytest.raises(OpenF1Error, match="mismatch"):
        collect_openf1.collect_race(fake.FakeClient(), fake.SEASON, fake.ROUND, fake.session())


def test_collect_race_refuses_a_race_ergast_has_not_classified(monkeypatch):
    monkeypatch.setattr(collect_openf1, "ergast_round", lambda s, r: (pd.DataFrame(), pd.DataFrame(), "", ""))
    with pytest.raises(OpenF1Error, match="no classification"):
        collect_openf1.collect_race(fake.FakeClient(), fake.SEASON, fake.ROUND, fake.session())


def test_main_writes_each_table_and_a_meta_record(openf1_run, monkeypatch):
    monkeypatch.setattr(collect_openf1, "OpenF1Client", fake.FakeClient)
    collect_openf1.main()
    key = f"{fake.SEASON}_{fake.ROUND:02d}"
    for table in collect_openf1.TABLES:
        assert (openf1_run / table / f"{key}.parquet").exists(), table
    meta = json.loads((openf1_run / "_meta.json").read_text())
    assert meta["races"] == [key] and meta["failed"] == []
    # A second run finds the race already saved and leaves it alone
    collect_openf1.main()
    assert json.loads((openf1_run / "_meta.json").read_text())["races"] == [key]


def test_main_skips_events_that_are_not_championship_rounds(openf1_run, monkeypatch, capsys):
    monkeypatch.setattr(collect_openf1, "ergast_rounds", lambda season: {})
    monkeypatch.setattr(collect_openf1, "OpenF1Client", fake.FakeClient)
    collect_openf1.main()
    assert "not a championship round" in capsys.readouterr().out
    assert json.loads((openf1_run / "_meta.json").read_text())["races"] == []


def test_main_records_a_failed_race_and_carries_on(openf1_run, monkeypatch):
    class Broken(fake.FakeClient):
        def get(self, endpoint, allow_missing=False, **params):
            if endpoint == "laps":
                return []
            return super().get(endpoint, allow_missing, **params)

    monkeypatch.setattr(collect_openf1, "OpenF1Client", Broken)
    collect_openf1.main()
    meta = json.loads((openf1_run / "_meta.json").read_text())
    assert meta["races"] == [] and "laps table is empty" in meta["failed"][0]["error"]


def test_main_honours_a_rounds_filter(openf1_run, monkeypatch):
    monkeypatch.setattr(collect_openf1, "ROUNDS", "5-6")
    monkeypatch.setattr(collect_openf1, "OpenF1Client", fake.FakeClient)
    collect_openf1.main()
    assert json.loads((openf1_run / "_meta.json").read_text())["races"] == []


@pytest.mark.parametrize("text, expected", [("all", None), ("3-5", {3, 4, 5}), ("1,7", {1, 7})])
def test_wanted_rounds(text, expected):
    assert collect_openf1.wanted_rounds(text) == expected


def test_finished_races_are_oldest_first_and_exclude_the_future():
    later = fake.session(key=2, start=fake.START + pd.Timedelta(days=7))
    future = fake.session(key=3, start=pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=30))
    client = fake.FakeClient(sessions=[later, future, fake.session()])
    assert [s["session_key"] for s in collect_openf1.finished_races(client, fake.SEASON)] == [fake.SESSION_KEY, 2]


def test_round_for_start_accepts_a_utc_start_on_the_next_day():
    by_date = {"2026-03-08": 1}
    assert collect_openf1.round_for_start(by_date, "2026-03-08") == 1
    assert collect_openf1.round_for_start(by_date, "2026-03-09") == 1  # late evening local = next UTC day
    assert collect_openf1.round_for_start(by_date, "2026-03-07") is None
    assert collect_openf1.round_for_start(by_date, "garbage") is None


# ---------- collect_sessions: every session of the weekend ----------


def test_lap_state_has_flags_pits_tyres_weather_and_session_type():
    tables = {name: pd.DataFrame(rows) for name, rows in fake.openf1_tables().items()}
    state = collect_sessions.build_lap_state(fake.session("Practice 1"), tables, fake.SEASON, fake.ROUND)
    assert len(state) == len(fake.CARS) * fake.LAPS
    assert set(state["SessionType"]) == {"practice"}
    nor = state[state["Driver"] == "NOR"].set_index("LapNumber")
    assert nor.loc[2, "PitThisLap"] == 1 and nor.loc[3, "OutLap"] == 1
    assert state.loc[state["LapNumber"] == 2, "is_sc"].max() == 1
    assert state["TrackTemp"].notna().any()


def test_lap_state_of_a_race_is_competitive_and_survives_missing_tables():
    tables = {name: pd.DataFrame(rows) for name, rows in fake.openf1_tables().items()}
    for name in ("pit", "drivers", "weather", "race_control"):
        tables[name] = pd.DataFrame()
    state = collect_sessions.build_lap_state(fake.session("Race"), tables, fake.SEASON, fake.ROUND)
    assert set(state["SessionType"]) == {"competitive"}
    assert state["PitThisLap"].sum() == 0
    assert state[["is_sc", "is_vsc", "is_red", "is_yellow"]].to_numpy().sum() == 0


def test_lap_state_with_no_usable_laps_is_empty():
    tables = {name: pd.DataFrame(rows) for name, rows in fake.openf1_tables().items()}
    tables["laps"] = pd.DataFrame([{"driver_number": None, "lap_number": None}])
    assert collect_sessions.build_lap_state(fake.session(), tables, fake.SEASON, fake.ROUND).empty


def test_sessions_main_saves_each_finished_session_once(tmp_path, monkeypatch):
    sessions = [fake.session("Practice 1", key=1), fake.session("Qualifying", key=2),
                fake.session("Race", key=3), fake.session("Sprint Shootout", key=4)]  # fmt: skip
    monkeypatch.setattr(collect_sessions, "DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(collect_sessions, "SEASONS", str(fake.SEASON))
    monkeypatch.setattr(collect_sessions, "OpenF1Client", lambda **kw: fake.FakeClient(sessions=sessions))
    collect_sessions.main()
    out = tmp_path / "raw" / collect_sessions.SESSIONS_VERSION
    meta = json.loads((out / "_meta.json").read_text())
    assert sorted(meta["sessions"]) == ["2026_01_practice1", "2026_01_qualifying", "2026_01_race"]
    assert (out / "lap_state" / "2026_01_race.parquet").exists()
    collect_sessions.main()  # already there: skipped, still listed
    assert len(json.loads((out / "_meta.json").read_text())["sessions"]) == 3


def test_sessions_main_records_a_session_with_no_laps_as_failed(tmp_path, monkeypatch):
    tables = fake.openf1_tables()
    tables["laps"] = []
    monkeypatch.setattr(collect_sessions, "DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(collect_sessions, "SEASONS", str(fake.SEASON))
    monkeypatch.setattr(collect_sessions, "OpenF1Client", lambda **kw: fake.FakeClient(tables=tables))
    collect_sessions.main()
    meta = json.loads((tmp_path / "raw" / collect_sessions.SESSIONS_VERSION / "_meta.json").read_text())
    assert meta["sessions"] == [] and "no lap data" in meta["failed"][0]["error"]


# ---------- entry_list: the pre-race facts the live model needs ----------


@pytest.fixture
def ergast(monkeypatch):
    monkeypatch.setattr(entry_list, "ergast_round", fake.ergast_round)


def test_entry_list_build_joins_identity_grid_quali_and_form(ergast):
    payload = entry_list.build(fake.FakeClient(), fake.SESSION_KEY, fake.SEASON, 4, 58,
                               {"VER": 1, "NOR": 0}, "Fixture GP")  # fmt: skip
    rows = {r["Driver"]: r for r in payload["entries"]}
    assert payload["totalLaps"] == 58 and payload["eventName"] == "Fixture GP"
    assert rows["VER"]["DriverId"] == "max_verstappen" and rows["VER"]["TeamId"] == "red_bull"
    assert rows["NOR"]["PitLaneStart"] == 1  # grid 0 means the pit lane
    assert rows["NOR"]["GridPosition"] == 2  # ... and the car starts at the back of the starters
    assert rows["VER"]["QualiGapPct"] == pytest.approx(0.0)
    assert rows["LEC"]["QualiGapPct"] == pytest.approx(1.0)
    assert rows["VER"]["TeamForm3"] == pytest.approx(1.0)
    assert payload["warnings"]["noGridPosition"] == ["LEC"]
    assert payload["warnings"]["noErgastIdentity"] == []


def test_entry_list_needs_a_driver_list():
    with pytest.raises(OpenF1Error, match="no driver list"):
        entry_list.driver_rows(fake.FakeClient(tables={"drivers": []}), fake.SESSION_KEY)


def test_identity_falls_back_to_an_earlier_round_and_gives_up_loudly(monkeypatch):
    raw = pd.DataFrame(fake.openf1_tables()["drivers"])
    calls = []

    def first_round_only(season, rnd):
        calls.append(rnd)
        if rnd == 1:
            return fake.ergast_round(season, rnd)
        if rnd == 2:
            raise RuntimeError("Jolpica 429")
        return pd.DataFrame(), pd.DataFrame(), "", ""

    monkeypatch.setattr(entry_list, "ergast_round", first_round_only)
    assert len(entry_list.ergast_identity(fake.SEASON, 4, raw)) == len(fake.CARS)
    assert calls == [3, 2, 1]
    with pytest.raises(OpenF1Error, match="no earlier round"):
        entry_list.ergast_identity(fake.SEASON, 1, raw)


def test_team_form_and_quali_gaps_degrade_to_empty_frames(monkeypatch):
    raw = pd.DataFrame(fake.openf1_tables()["drivers"])

    def failing(season, rnd):
        raise RuntimeError("offline")

    monkeypatch.setattr(entry_list, "ergast_round", failing)
    assert entry_list.team_form(fake.SEASON, 4, raw).empty
    assert entry_list.quali_gaps(fake.SEASON, 4, raw).empty
    monkeypatch.setattr(entry_list, "ergast_round", lambda s, r: (pd.DataFrame(), pd.DataFrame(), "", ""))
    assert entry_list.quali_gaps(fake.SEASON, 4, raw).empty
    no_times = fake.ergast_quali().assign(Q1=pd.NaT)
    monkeypatch.setattr(entry_list, "ergast_round", lambda s, r: (pd.DataFrame(), no_times, "", ""))
    assert entry_list.quali_gaps(fake.SEASON, 4, raw).empty


def test_grid_from_session_is_the_first_running_order():
    tables = fake.openf1_tables()
    tables["position"] += [{"driver_number": 1, "position": 3, "date": fake.at(500)}]  # later change ignored
    grid = entry_list.grid_from_session(fake.FakeClient(tables=tables), fake.SESSION_KEY)
    assert grid == {"VER": 1, "NOR": 2, "LEC": 3}
    with pytest.raises(OpenF1Error, match="not started"):
        entry_list.grid_from_session(fake.FakeClient(tables={"position": []}), fake.SESSION_KEY)


def test_entry_list_main_writes_a_file_that_load_reads_back(tmp_path, monkeypatch, ergast, capsys):
    out = tmp_path / "entry.json"
    monkeypatch.setattr(entry_list, "OpenF1Client", fake.FakeClient)
    monkeypatch.setattr(sys, "argv", ["entry_list", "--session-key", str(fake.SESSION_KEY), "--season", "2026",
                                      "--round", "4", "--total-laps", "58", "--grid", "VER=1,NOR=2",
                                      "--out", str(out)])  # fmt: skip
    entry_list.main()
    assert "WARNING noGridPosition: LEC" in capsys.readouterr().out
    frame, payload = entry_list.load(str(out))
    assert list(frame.columns) == entry_list.COLUMNS
    assert payload["sessionKey"] == fake.SESSION_KEY and len(frame) == 3


def test_entry_list_main_grid_from_session(tmp_path, monkeypatch, ergast):
    out = tmp_path / "entry.json"
    monkeypatch.setattr(entry_list, "OpenF1Client", fake.FakeClient)
    monkeypatch.setattr(sys, "argv", ["entry_list", "--session-key", "1", "--season", "2026", "--round", "4",
                                      "--total-laps", "58", "--grid-from-session", "--out", str(out)])  # fmt: skip
    entry_list.main()
    assert json.loads(out.read_text())["warnings"]["noGridPosition"] == []


def test_entry_list_main_refuses_to_guess_a_grid(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["entry_list", "--session-key", "1", "--season", "2026", "--round", "4",
                                      "--total-laps", "58"])  # fmt: skip
    with pytest.raises(SystemExit, match="cannot be guessed"):
        entry_list.main()


# ---------- collect_ergast_prerace: results and qualifying for the pre-race model ----------


def test_ergast_prerace_writes_results_and_quali_then_skips(tmp_path, monkeypatch):
    monkeypatch.setattr(collect_ergast_prerace, "ergast_round", fake.ergast_round)
    said = collect_ergast_prerace.collect(2017, 3, tmp_path)
    assert said == "Australian Grand Prix: 3 results, 3 quali"
    assert pd.read_parquet(tmp_path / "results" / "2017_03.parquet")["DriverNumber"].tolist() == ["1", "4", "16"]
    assert collect_ergast_prerace.collect(2017, 3, tmp_path) == "exists"


def test_ergast_prerace_without_results_or_quali(tmp_path, monkeypatch):
    monkeypatch.setattr(collect_ergast_prerace, "ergast_round", lambda s, r: (pd.DataFrame(), pd.DataFrame(), "", ""))
    assert collect_ergast_prerace.collect(2017, 3, tmp_path) == "no results"
    monkeypatch.setattr(collect_ergast_prerace, "ergast_round",
                        lambda s, r: (fake.ergast_results(), pd.DataFrame(), "GP", ""))  # fmt: skip
    assert collect_ergast_prerace.collect(2017, 4, tmp_path).endswith("0 quali")


def test_ergast_prerace_parse_and_main(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(collect_ergast_prerace, "rounds_of", lambda season: [1, 2])
    assert collect_ergast_prerace.parse("2018-14") == [(2018, 14)]
    assert collect_ergast_prerace.parse("2017") == [(2017, 1), (2017, 2)]
    monkeypatch.setattr(collect_ergast_prerace, "ergast_round", fake.ergast_round)
    monkeypatch.setattr(collect_ergast_prerace.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["x", "--race", "2018-14", "--out", str(tmp_path)])
    collect_ergast_prerace.main()
    assert "2018 R14: Australian Grand Prix" in capsys.readouterr().out


def test_ergast_prerace_backs_off_on_429_only(tmp_path, monkeypatch):
    attempts = []

    def busy(season, rnd):
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("429 Too Many Requests")
        return fake.ergast_round(season, rnd)

    monkeypatch.setattr(collect_ergast_prerace, "ergast_round", busy)
    monkeypatch.setattr(collect_ergast_prerace.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["x", "--race", "2018-14", "--out", str(tmp_path)])
    collect_ergast_prerace.main()
    assert len(attempts) == 3
    monkeypatch.setattr(collect_ergast_prerace, "ergast_round", lambda s, r: (_ for _ in ()).throw(ValueError("x")))
    monkeypatch.setattr(sys, "argv", ["x", "--race", "2018-15", "--out", str(tmp_path)])
    with pytest.raises(ValueError):
        collect_ergast_prerace.main()


# ---------- collect.py: the FastF1 batch collector ----------


class FakeFastF1Session:
    def __init__(self, season, rnd, kind):
        self.season, self.rnd, self.kind = season, rnd, kind
        self.event = {"EventName": "Fixture GP", "Country": "X", "Location": "Y", "EventFormat": "conventional",
                      "EventDate": pd.Timestamp("2024-03-02")}  # fmt: skip
        self.total_laps = 57
        self.results = pd.DataFrame({"Abbreviation": ["VER"], "Position": [1.0]})
        self.laps = pd.DataFrame({"LapNumber": [1], "LapTime": [pd.Timedelta(seconds=90)], "Note": [object()]})
        self.weather_data = pd.DataFrame({"AirTemp": [20.0]})
        self.track_status = pd.DataFrame({"Status": ["1"]})
        self.race_control_messages = pd.DataFrame({"Message": ["GREEN"]})

    def load(self, **kwargs):
        return None


@pytest.fixture
def fastf1_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(collect, "SEASONS", "2024")
    monkeypatch.setattr(collect, "ROUNDS", "all")
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    monkeypatch.setattr(collect.fastf1, "get_session", FakeFastF1Session)
    monkeypatch.setattr(collect.fastf1.Cache, "enable_cache", lambda path: None)
    monkeypatch.setenv("FASTF1_CACHE", str(tmp_path / "cache"))
    schedule = pd.DataFrame({"RoundNumber": [1, 2, 30], "EventDate": [pd.Timestamp("2024-03-02"),
                             pd.Timestamp("2024-03-09"), pd.Timestamp.now() + pd.Timedelta(days=30)]})  # fmt: skip
    monkeypatch.setattr(collect.fastf1, "get_event_schedule", lambda season, include_testing: schedule)
    return tmp_path / "raw" / collect.DATA_VERSION


def test_rounds_for_keeps_only_finished_races_and_the_filter(fastf1_offline, monkeypatch):
    assert collect.rounds_for(2024) == [1, 2]
    monkeypatch.setattr(collect, "ROUNDS", "2-5")
    assert collect.rounds_for(2024) == [2]


def test_download_race_writes_seven_tagged_tables(fastf1_offline):
    assert collect.download_race(2024, 1, str(fastf1_offline)) == "Fixture GP"
    laps = pd.read_parquet(fastf1_offline / "laps" / "2024_01.parquet")
    assert laps["LapTime"].tolist() == [90.0]  # Timedelta became seconds
    assert (laps["Season"].iloc[0], laps["Round"].iloc[0]) == (2024, 1)
    assert pd.read_parquet(fastf1_offline / "event" / "2024_01.parquet")["TotalLaps"].iloc[0] == 57


def test_collect_main_writes_meta_and_does_not_redownload(fastf1_offline, capsys):
    collect.main()
    meta = json.loads((fastf1_offline / "_meta.json").read_text())
    assert meta["races"] == ["2024_01", "2024_02"] and meta["failed"] == []
    collect.main()
    assert "already exists" in capsys.readouterr().out


def test_collect_main_isolates_a_failing_race(fastf1_offline, monkeypatch):
    def broken(season, rnd, out):
        if rnd == 2:
            raise RuntimeError("no data")
        return "ok"

    monkeypatch.setattr(collect, "download_race", broken)
    collect.main()
    meta = json.loads((fastf1_offline / "_meta.json").read_text())
    assert meta["races"] == ["2024_01"] and meta["failed"][0]["race"] == "2024_02"
