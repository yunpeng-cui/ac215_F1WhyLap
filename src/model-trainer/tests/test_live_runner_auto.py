"""`live_runner.py auto`: the unattended race day, end to end with every outside service faked.

What is checked is the order of things and what happens on each way out, because that is where an
unattended job goes wrong quietly: a runner that stops without taking the cluster down costs money
all night, and one that takes the cluster down while another runner is still following the race
blanks the page mid-race. Neither shows up as a failed test anywhere else.

Also checked: `run` without a stop rule is unchanged (a laptop run still loops until stopped),
and with one it ends on the replayed chequered flag rather than at the end of the data.
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import live_runner  # noqa: E402

UTC = timezone.utc
START = datetime(2026, 12, 6, 13, 0, tzinfo=UTC)
RACE = {"session_key": 11412, "session_name": "Race", "date_start": "2026-12-06T13:00:00+00:00",
        "circuit_short_name": "Yas Marina Circuit", "year": 2026, "meeting_key": 1276}  # fmt: skip


class FakeClient:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def close(self):
        pass

    def get(self, endpoint, allow_missing=False, **params):
        if endpoint == "sessions" and "session_key" in params:
            return [RACE]
        if endpoint == "sessions":
            return [RACE, {"session_key": 11411, "session_name": "Qualifying", "date_start": "2026-12-05T14:00:00"}]
        if endpoint == "meetings":
            return [{"meeting_name": "Abu Dhabi Grand Prix"}]
        return []


class FakeGcp:
    def __init__(self, settings, **k):
        self.settings = settings
        self.k8s: list[str] = []

    def run_k8s(self, action):
        self.k8s.append(action)

    def delete_task(self, name):
        self.k8s.append(f"cancel {name}")
        return True


class FakeLock:
    instances: list["FakeLock"] = []
    free = True

    def __init__(self, *a, **k):
        self.released = False
        self.beats = 0
        FakeLock.instances.append(self)

    def acquire(self, now):
        return FakeLock.free

    def heartbeat(self, now):
        self.beats += 1

    def release(self):
        self.released = True


@pytest.fixture
def wired(monkeypatch, tmp_path):
    """Every outside dependency of `auto` replaced; returns what each one was asked to do."""
    seen = {"gcp": None, "run": None, "scheduled": []}
    FakeLock.instances, FakeLock.free = [], True
    monkeypatch.setenv("WHYLAP_GCP_PROJECT", "proj")
    monkeypatch.setenv("WHYLAP_K8S_TRIGGER", "whylap-k8s")
    monkeypatch.setattr(live_runner, "OpenF1Client", FakeClient)
    monkeypatch.setattr(live_runner.live_auto, "RunnerLock", FakeLock)

    def make_gcp(settings, **k):
        seen["gcp"] = FakeGcp(settings)
        return seen["gcp"]

    monkeypatch.setattr(live_runner.gcp_rest, "Gcp", make_gcp)
    monkeypatch.setattr(
        live_runner.live_planner, "schedule_race", lambda gcp, s, now: seen["scheduled"].append(s) or []
    )
    monkeypatch.setattr(live_runner, "ensure_entry", lambda client, session: str(tmp_path / "entry.json"))

    def fake_run(entry_path, interval, replay, speed, max_ticks, db, no_track, stop_rule=None, on_tick=None):
        seen["run"] = {"entry": entry_path, "replay": replay, "rule": stop_rule, "on_tick": on_tick}

    monkeypatch.setattr(live_runner, "run", fake_run)
    return seen


def at(monkeypatch, moment):
    monkeypatch.setattr(live_runner.live_auto, "utc_now", lambda: moment)


def test_on_time_it_runs_with_a_stop_rule_then_releases_and_takes_the_cluster_down(wired, monkeypatch):
    at(monkeypatch, START - timedelta(minutes=45))
    live_runner.auto(11412)
    assert wired["run"]["replay"] is False
    assert wired["run"]["rule"].deadline == START + timedelta(hours=4)
    assert wired["run"]["on_tick"] == FakeLock.instances[0].heartbeat
    assert FakeLock.instances[0].released
    assert wired["gcp"].k8s == ["down"]


def test_a_race_moved_later_re_arms_its_timers_and_takes_down_the_early_cluster(wired, monkeypatch):
    at(monkeypatch, START - timedelta(hours=3))
    live_runner.auto(11412)
    assert wired["scheduled"] == [RACE]
    assert wired["run"] is None
    assert wired["gcp"].k8s == ["down"]


def test_a_moved_race_cancels_the_cluster_timers_of_its_old_start(wired, monkeypatch):
    # The timer was set for 10:00; OpenF1 now says 13:00.
    monkeypatch.setenv("WHYLAP_SCHEDULED_START", "202612061000")
    at(monkeypatch, START - timedelta(hours=3))
    live_runner.auto(11412)
    assert wired["gcp"].k8s == [
        "cancel k8s-up-11412-202612061000",
        "cancel k8s-down-11412-202612061000",
        "down",
    ]


def test_started_early_by_hand_for_the_same_start_cancels_nothing(wired, monkeypatch):
    monkeypatch.setenv("WHYLAP_SCHEDULED_START", "202612061300")
    at(monkeypatch, START - timedelta(hours=3))
    live_runner.auto(11412)
    assert wired["gcp"].k8s == ["down"]


def test_a_second_runner_exits_without_touching_the_cluster(wired, monkeypatch):
    at(monkeypatch, START - timedelta(minutes=45))
    FakeLock.free = False
    live_runner.auto(11412)
    assert wired["run"] is None
    assert wired["gcp"].k8s == []  # the runner holding the lock is still using it


def test_a_crash_mid_race_still_releases_and_takes_the_cluster_down(wired, monkeypatch):
    at(monkeypatch, START - timedelta(minutes=45))

    def boom(*a, **k):
        raise RuntimeError("tick exploded")

    monkeypatch.setattr(live_runner, "run", boom)
    with pytest.raises(RuntimeError):
        live_runner.auto(11412)
    assert FakeLock.instances[0].released and wired["gcp"].k8s == ["down"]


def test_no_entry_list_releases_and_takes_the_cluster_down(wired, monkeypatch):
    at(monkeypatch, START - timedelta(minutes=45))

    def refuse(client, session):
        raise SystemExit("no lap count")

    monkeypatch.setattr(live_runner, "ensure_entry", refuse)
    with pytest.raises(SystemExit):
        live_runner.auto(11412)
    assert wired["run"] is None
    assert FakeLock.instances[0].released and wired["gcp"].k8s == ["down"]


def test_on_a_laptop_nothing_in_google_cloud_is_called(wired, monkeypatch):
    monkeypatch.delenv("WHYLAP_GCP_PROJECT")
    at(monkeypatch, START - timedelta(minutes=45))
    live_runner.auto(11412)
    assert wired["gcp"] is None and wired["run"] is not None


# ---------- the entry list ----------


@pytest.fixture
def entry_inputs(monkeypatch):
    built = {}
    monkeypatch.setattr(live_runner, "official_round", lambda season, date: 24)
    monkeypatch.setattr(live_runner, "qualifying_rows", lambda client, key: [{"code": "NOR"}, {"code": "VER"}])
    monkeypatch.setattr(live_runner.pipeline_log, "log_event", lambda *a, **k: None)

    def build(client, key, season, rnd, laps, grid, name):
        built.update(key=key, season=season, round=rnd, laps=laps, grid=grid, name=name)
        return {"sessionKey": key, "totalLaps": laps, "entries": [{}, {}], "warnings": {"noErgastIdentity": []}}

    monkeypatch.setattr(live_runner.entry_list, "build", build)
    return built


def test_entry_list_is_built_from_qualifying_laps_table_and_official_round(entry_inputs, tmp_path):
    path = live_runner.ensure_entry(FakeClient(), RACE, config_root=str(tmp_path))
    assert path == str(tmp_path / "11412_entry.json") and Path(path).exists()
    assert entry_inputs == {"key": 11412, "season": 2026, "round": 24, "laps": 58,
                            "grid": {"NOR": 1, "VER": 2}, "name": "Abu Dhabi Grand Prix"}  # fmt: skip


def test_a_hand_written_grid_file_wins_over_qualifying(entry_inputs, tmp_path):
    (tmp_path / "11412_grid.txt").write_text("VER=1,NOR=2,LAW=0\n")
    live_runner.ensure_entry(FakeClient(), RACE, config_root=str(tmp_path))
    assert entry_inputs["grid"] == {"VER": 1, "NOR": 2, "LAW": 0}


def test_a_hand_built_entry_list_is_used_as_it_is(entry_inputs, tmp_path):
    (tmp_path / "11412_entry.json").write_text("{}")
    assert live_runner.ensure_entry(FakeClient(), RACE, config_root=str(tmp_path)).endswith("11412_entry.json")
    assert entry_inputs == {}


def test_entry_list_waits_for_the_driver_list(entry_inputs, monkeypatch, tmp_path):
    calls = {"n": 0}
    real = live_runner.entry_list.build

    def not_yet(*args):
        calls["n"] += 1
        if calls["n"] < 3:
            raise live_runner.OpenF1Error("session 11412 has no driver list yet")
        return real(*args)

    monkeypatch.setattr(live_runner.entry_list, "build", not_yet)
    monkeypatch.setattr(live_runner.live_auto, "utc_now", lambda: START - timedelta(minutes=40))
    sleeps = []
    live_runner.ensure_entry(FakeClient(), RACE, config_root=str(tmp_path), sleep=sleeps.append)
    assert calls["n"] == 3 and sleeps == [60, 60]


def test_entry_list_gives_up_thirty_minutes_after_the_start(entry_inputs, monkeypatch, tmp_path):
    def never(*args):
        raise live_runner.OpenF1Error("no driver list")

    monkeypatch.setattr(live_runner.entry_list, "build", never)
    monkeypatch.setattr(live_runner.live_auto, "utc_now", lambda: START + timedelta(minutes=31))
    with pytest.raises(SystemExit, match="could not build the entry list"):
        live_runner.ensure_entry(FakeClient(), RACE, config_root=str(tmp_path), sleep=lambda s: None)


# ---------- the run loop's new stop, and that it is opt-in ----------


class FakeStore:
    def __init__(self, *a, **k):
        self.race_control = []

    def rows(self, name):
        return list(self.race_control) if name == "race_control" else []

    def count(self, name):
        return 0

    def close(self):
        pass


class FakeReplay:
    """Five-minute steps from 13:00. The chequered flag is shown at 14:30; data runs to 16:00."""

    def __init__(self, client, key, store, speed=60.0):
        self.store, self.now, self.finished, self.polls = store, START, False, 0

    def poll(self):
        self.polls += 1
        self.now += timedelta(minutes=5)
        if self.now >= START + timedelta(hours=1, minutes=30):
            self.store.race_control = [{"date": "2026-12-06T14:30:00+00:00", "flag": "CHEQUERED"}]
        self.finished = self.now >= START + timedelta(hours=3)


@pytest.fixture
def loop(monkeypatch):
    polls = []

    def replay(*a, **k):
        polls.append(FakeReplay(*a, **k))
        return polls[-1]

    monkeypatch.setattr(live_runner.entry_list, "load", lambda path: (None, {"sessionKey": 11412}))
    monkeypatch.setattr(live_runner, "load_model", lambda: {"modelIds": ["logreg"]})
    monkeypatch.setattr(live_runner, "SessionStore", FakeStore)
    monkeypatch.setattr(live_runner, "OpenF1Client", FakeClient)
    monkeypatch.setattr(live_runner, "ReplayPoller", replay)
    monkeypatch.setattr(live_runner, "tick", lambda *a, **k: None)
    monkeypatch.setattr(live_runner.pipeline_log, "log_event", lambda *a, **k: None)
    return polls


def test_without_a_stop_rule_the_loop_runs_to_the_end_of_the_data(loop):
    live_runner.run("entry.json", 15, True, 60.0, None, None, no_track=True)
    assert loop[0].now == START + timedelta(hours=3)


def test_with_a_stop_rule_the_loop_ends_ten_minutes_after_the_flag(loop):
    beats = []
    rule = live_runner.live_auto.StopRule(deadline=START + timedelta(hours=4))
    live_runner.run("entry.json", 15, True, 60.0, None, None, no_track=True, stop_rule=rule, on_tick=beats.append)
    assert loop[0].now == datetime(2026, 12, 6, 14, 40, tzinfo=UTC)
    assert len(beats) == loop[0].polls
