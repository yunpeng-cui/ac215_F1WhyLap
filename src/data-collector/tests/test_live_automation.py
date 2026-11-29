"""The race-day automation's own decisions: which races get timers, when the runner stops, the lock.

Nothing here touches a network. Google Cloud is an `httpx.MockTransport` that records what would
have been sent, and Cloud Storage is a dict that keeps generations the way the real one does - so
the one property the lock exists for, that two runners racing for it cannot both win, is checked
against the same conditional-write rule production relies on.
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gcp_rest  # noqa: E402
import live_auto  # noqa: E402
import live_planner  # noqa: E402

UTC = timezone.utc
MONDAY = datetime(2026, 11, 30, 10, 0, tzinfo=UTC)


def session(key, name, start, circuit="Yas Marina Circuit"):
    return {"session_key": key, "session_name": name, "session_type": "Race", "date_start": start,
            "circuit_short_name": circuit, "year": 2026, "meeting_key": 1}  # fmt: skip


# ---------- the planner ----------


def test_only_grands_prix_inside_the_horizon_get_planned():
    sessions = [
        session(1, "Race", "2026-12-06T13:00:00+00:00"),  # Abu Dhabi GP, six days out
        session(2, "Sprint", "2026-12-05T14:00:00+00:00"),  # a Sprint is not a Grand Prix
        session(3, "Race", "2026-11-29T16:00:00+00:00"),  # already started
        session(4, "Race", "2027-03-14T04:00:00+00:00"),  # next season
    ]
    assert [s["session_key"] for s in live_planner.upcoming_races(sessions, MONDAY)] == [1]


def test_timers_bracket_the_race_and_carry_its_start_in_their_names():
    timers = live_planner.timers_for(session(11412, "Race", "2026-12-06T13:00:00Z"), with_cluster=True)
    assert [(t.kind, t.name, t.fire_at.strftime("%H:%M")) for t in timers] == [
        ("race", "race-11412-202612061300", "12:15"),
        ("k8s-up", "k8s-up-11412-202612061300", "12:20"),
        ("k8s-down", "k8s-down-11412-202612061300", "18:00"),
    ]


def test_without_a_k8s_trigger_only_the_runner_timer_is_set():
    timers = live_planner.timers_for(session(1, "Race", "2026-12-06T13:00:00Z"), with_cluster=False)
    assert [t.kind for t in timers] == ["race"]


class FakeCloud:
    """Cloud Tasks and Cloud Storage behind one MockTransport, with the real conflict rules."""

    def __init__(self):
        self.tasks: dict[str, dict] = {}
        self.objects: dict[str, tuple[bytes, int]] = {}
        self.calls: list[tuple[str, str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.calls.append((request.method, url.split("?")[0]))
        if "cloudtasks" in url and request.method == "DELETE":
            name = url.split("/v2/", 1)[1]
            return httpx.Response(200 if self.tasks.pop(name, None) else 404, json={})
        if "cloudtasks" in url:
            task = json.loads(request.content)["task"]
            if task["name"] in self.tasks:
                return httpx.Response(409, json={"error": "ALREADY_EXISTS"})
            self.tasks[task["name"]] = task
            return httpx.Response(200, json=task)
        if "cloudbuild" in url or "run.googleapis" in url:
            return httpx.Response(200, json={"name": "operation"})
        if "/upload/storage/" in url:
            name = request.url.params["name"]
            expected = int(request.url.params["ifGenerationMatch"])
            current = self.objects.get(name, (b"", 0))[1]
            if current != expected:
                return httpx.Response(412, json={"error": "conditionNotMet"})
            self.objects[name] = (request.content, current + 1)
            return httpx.Response(200, json={"generation": str(current + 1)})
        if "/storage/v1/b/" in url:
            name = httpx.URL(url).path.split("/o/", 1)[1].replace("%2F", "/")
            if name not in self.objects:
                return httpx.Response(404)
            body, generation = self.objects[name]
            if request.method == "DELETE":
                if int(request.url.params["ifGenerationMatch"]) != generation:
                    return httpx.Response(412)
                del self.objects[name]
                return httpx.Response(204)
            if request.url.params.get("alt") == "media":
                return httpx.Response(200, content=body)
            return httpx.Response(200, json={"generation": str(generation)})
        return httpx.Response(500)

    def client(self, k8s_trigger="whylap-k8s") -> gcp_rest.Gcp:
        settings = gcp_rest.Settings(project="proj", automation_sa="auto@proj.iam", k8s_trigger=k8s_trigger)
        return gcp_rest.Gcp(settings, http=httpx.Client(transport=httpx.MockTransport(self.handler)), token="t")


def test_planning_twice_creates_each_timer_once():
    cloud = FakeCloud()
    gcp = cloud.client()
    race = session(11412, "Race", "2026-12-06T13:00:00Z")
    first = [outcome for _, outcome in live_planner.schedule_race(gcp, race, MONDAY)]
    second = [outcome for _, outcome in live_planner.schedule_race(gcp, race, MONDAY)]
    assert first == ["created"] * 3
    assert second == ["exists"] * 3
    assert len(cloud.tasks) == 3


def test_the_runner_timer_starts_the_job_with_the_session_key():
    cloud = FakeCloud()
    live_planner.schedule_race(cloud.client(), session(11412, "Race", "2026-12-06T13:00:00Z"), MONDAY)
    task = next(t for name, t in cloud.tasks.items() if "/tasks/race-" in name)
    request = task["httpRequest"]
    assert request["url"].endswith("/locations/us-east1/jobs/whylap-live-runner:run")
    assert request["oauthToken"]["serviceAccountEmail"] == "auto@proj.iam"
    assert task["scheduleTime"] == "2026-12-06T12:15:00Z"
    body = json.loads(__import__("base64").b64decode(request["body"]))
    env = body["overrides"]["containerOverrides"][0]["env"]
    assert env == [
        {"name": "WHYLAP_SESSION_KEY", "value": "11412"},
        {"name": "WHYLAP_SCHEDULED_START", "value": "202612061300"},
    ]


def test_a_moved_race_can_cancel_the_cluster_timers_of_its_old_start():
    cloud = FakeCloud()
    gcp = cloud.client()
    live_planner.schedule_race(gcp, session(11412, "Race", "2026-12-06T13:00:00Z"), MONDAY)
    cancelled = live_planner.cancel_cluster_timers(gcp, 11412, "202612061300")
    assert cancelled == ["k8s-up-11412-202612061300", "k8s-down-11412-202612061300"]
    assert [n.rsplit("/", 1)[1] for n in cloud.tasks] == ["race-11412-202612061300"]
    assert live_planner.cancel_cluster_timers(gcp, 11412, "202612061300") == []  # already gone


def test_the_cluster_timers_run_the_build_trigger_up_and_down():
    cloud = FakeCloud()
    live_planner.schedule_race(cloud.client(), session(11412, "Race", "2026-12-06T13:00:00Z"), MONDAY)
    actions = {
        name.rsplit("/", 1)[1].split("-11412")[0]: json.loads(__import__("base64").b64decode(t["httpRequest"]["body"]))[
            "source"
        ]["substitutions"]["_ACTION"]
        for name, t in cloud.tasks.items()
        if "/tasks/k8s-" in name
    }
    assert actions == {"k8s-up": "up", "k8s-down": "down"}


def test_a_timer_already_due_fires_now_rather_than_being_lost():
    cloud = FakeCloud()
    half_an_hour_before = datetime(2026, 12, 6, 12, 30, tzinfo=UTC)
    live_planner.schedule_race(cloud.client(), session(1, "Race", "2026-12-06T13:00:00Z"), half_an_hour_before)
    up = next(t for name, t in cloud.tasks.items() if "/tasks/k8s-up-" in name)
    assert up["scheduleTime"] == "2026-12-06T12:30:00Z"


def test_every_circuit_has_a_plausible_lap_count_and_a_missing_one_is_reported():
    laps = live_planner.load_race_laps()
    assert laps["yas marina circuit"] == 58 and laps["mexico city"] == 71
    assert all(40 <= n <= 80 for n in laps.values())
    assert live_planner.input_warnings(session(1, "Race", "x", "Yas Marina Circuit"), laps) == []
    assert "no lap count" in live_planner.input_warnings(session(1, "Race", "x", "Madring"), laps)[0]


def test_build_trigger_refuses_an_unknown_action():
    with pytest.raises(ValueError):
        gcp_rest.build_trigger_body("sideways")


def test_settings_are_off_without_a_project(monkeypatch):
    monkeypatch.delenv("WHYLAP_GCP_PROJECT", raising=False)
    assert not gcp_rest.Settings.from_env().enabled
    monkeypatch.setenv("WHYLAP_GCP_PROJECT", "proj")
    settings = gcp_rest.Settings.from_env()
    assert settings.enabled and settings.automation_sa == "whylap-live-auto@proj.iam.gserviceaccount.com"


# ---------- when the runner stops ----------

FLAG = {"date": "2026-12-06T14:31:05+00:00", "category": "Flag", "flag": "CHEQUERED", "message": "CHEQUERED FLAG"}


def test_no_stop_before_the_flag_and_its_grace():
    rule = live_auto.StopRule(deadline=datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    green = {"date": "2026-12-06T13:03:00+00:00", "flag": "GREEN", "message": "GREEN LIGHT - PIT EXIT OPEN"}
    assert rule.reason(datetime(2026, 12, 6, 14, 0, tzinfo=UTC), [green]) is None
    assert rule.reason(datetime(2026, 12, 6, 14, 40, tzinfo=UTC), [green, FLAG]) is None  # 9 min after


def test_stop_ten_minutes_after_the_first_chequered_flag():
    later_flag = {**FLAG, "date": "2026-12-06T14:33:00+00:00"}  # the rest of the field
    rule = live_auto.StopRule(deadline=datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    reason = rule.reason(datetime(2026, 12, 6, 14, 41, 10, tzinfo=UTC), [later_flag, FLAG])
    assert reason and "14:31:05" in reason


def test_hard_cap_stops_a_race_whose_flag_never_arrives():
    rule = live_auto.StopRule(deadline=datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    assert "hard cap" in rule.reason(datetime(2026, 12, 6, 17, 0, tzinfo=UTC), [])


def test_a_race_moved_later_is_early_and_one_on_time_runs():
    race = session(1, "Race", "2026-12-06T13:00:00Z")
    assert live_auto.start_check(race, datetime(2026, 12, 6, 12, 15, tzinfo=UTC)) == "run"
    assert live_auto.start_check(race, datetime(2026, 12, 6, 10, 0, tzinfo=UTC)) == "early"


# ---------- the pre-race facts ----------


def test_grid_is_classified_order_with_unclassified_cars_behind_not_at_zero():
    rows = [{"code": "HAM", "position": 1}, {"code": "rus", "position": 2}, {"code": "LAW", "position": None}]
    assert live_auto.grid_from_classification(rows) == {"HAM": 1, "RUS": 2, "LAW": 3}


def test_a_circuit_with_no_lap_count_refuses_to_start():
    with pytest.raises(SystemExit, match="no scheduled lap count"):
        live_auto.total_laps("Madring", {"lusail": 57})
    assert live_auto.total_laps(" Lusail ", {"lusail": 57}) == 57


# ---------- one runner per session ----------

NOW = datetime(2026, 12, 6, 12, 15, tzinfo=UTC)


def test_of_two_runners_racing_for_the_bucket_lock_exactly_one_wins():
    cloud = FakeCloud()
    first = live_auto.RunnerLock(11412, cloud.client())
    second = live_auto.RunnerLock(11412, cloud.client())
    assert first.acquire(NOW) is True
    assert second.acquire(NOW + timedelta(seconds=30)) is False


def test_a_lock_left_by_a_dead_runner_is_taken_over_after_five_minutes():
    cloud = FakeCloud()
    dead = live_auto.RunnerLock(11412, cloud.client())
    assert dead.acquire(NOW)
    fresh = live_auto.RunnerLock(11412, cloud.client())
    assert fresh.acquire(NOW + timedelta(minutes=4)) is False
    assert fresh.acquire(NOW + timedelta(minutes=6)) is True


def test_heartbeat_keeps_a_lock_alive_and_release_frees_it():
    cloud = FakeCloud()
    holder = live_auto.RunnerLock(11412, cloud.client())
    holder.acquire(NOW)
    holder.heartbeat(NOW + timedelta(minutes=4))
    other = live_auto.RunnerLock(11412, cloud.client())
    assert other.acquire(NOW + timedelta(minutes=6)) is False  # beat at +4, so only 2 min old
    holder.release()
    assert other.acquire(NOW + timedelta(minutes=6)) is True


def test_file_lock_on_a_laptop(tmp_path):
    first = live_auto.RunnerLock(9636, local_dir=str(tmp_path))
    second = live_auto.RunnerLock(9636, local_dir=str(tmp_path))
    assert first.acquire(NOW) and not second.acquire(NOW)
    first.release()
    assert second.acquire(NOW)
