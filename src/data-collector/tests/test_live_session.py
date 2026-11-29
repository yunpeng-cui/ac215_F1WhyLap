"""Live accumulator behaviour. No real network: the pollers are fed canned rows."""

from datetime import datetime, timedelta, timezone

import httpx
import openf1_client
import pytest
from live_session import (
    BY_NAME,
    CURSOR_OVERLAP_S,
    LAP_REVISION_S,
    Endpoint,
    ReplayPoller,
    RestPoller,
    SessionStore,
    api_time,
    live_session,
)
from openf1_client import OpenF1Client, OpenF1Error, RateLimiter

RACE_START = datetime(2025, 5, 25, 13, 0, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path) -> SessionStore:
    opened = SessionStore(str(tmp_path / "s.db"), session_key=1)
    yield opened
    opened.close()


def lap_row(driver: int, lap: int, duration: float | None = 90.0, offset_s: float = 0.0) -> dict:
    return {
        "driver_number": driver,
        "lap_number": lap,
        "lap_duration": duration,
        "date_start": (RACE_START + timedelta(seconds=offset_s)).isoformat(),
    }


def client_with(handler) -> OpenF1Client:
    client = OpenF1Client(username="", password="")
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    # A poll is eight requests and the anonymous limiter allows 27 a minute, so the real limiter
    # would put these tests to sleep for a minute at a time. Nothing here touches the network.
    client.limiter = RateLimiter(per_second=10_000, per_minute=1_000_000)
    return client


# ---------- keys and deduplication ----------


def test_a_resent_lap_replaces_the_old_version_rather_than_duplicating(store):
    laps = BY_NAME["laps"]
    store.upsert(laps, [lap_row(1, 5, duration=None)])  # sectors in, lap still running
    store.upsert(laps, [lap_row(1, 5, duration=91.2)])  # completed, same key
    assert store.count("laps") == 1
    assert store.rows("laps")[0]["lap_duration"] == 91.2


def test_rows_for_different_drivers_on_the_same_lap_are_kept_apart(store):
    store.upsert(BY_NAME["laps"], [lap_row(1, 5), lap_row(44, 5)])
    assert store.count("laps") == 2


def test_row_key_treats_a_missing_field_as_empty_rather_than_crashing():
    control = BY_NAME["race_control"]
    assert control.row_key({"date": "x", "category": "Flag"}) == "x|Flag|"


def test_rows_differing_only_in_a_key_field_are_separate_rows():
    endpoint = Endpoint("t", "date", ("a", "b"))
    assert endpoint.row_key({"a": 1, "b": 2}) != endpoint.row_key({"a": 1, "b": 3})


# ---------- what counts as a completed lap ----------


def test_a_lap_without_a_duration_is_still_in_progress(store):
    store.upsert(BY_NAME["laps"], [lap_row(1, 7, duration=None)])
    assert store.completed_laps() == {}
    assert store.leader_lap() == 0


def test_leader_lap_is_the_furthest_any_car_has_finished(store):
    store.upsert(BY_NAME["laps"], [lap_row(1, 40), lap_row(44, 38), lap_row(16, 39)])
    assert store.leader_lap() == 40
    assert store.completed_laps() == {1: 40, 44: 38, 16: 39}


def test_a_lapped_car_does_not_drag_the_leader_lap_back(store):
    """The snapshot is keyed on the leader, precisely because the field spreads out (ADR-012)."""
    store.upsert(BY_NAME["laps"], [lap_row(1, 50), lap_row(44, 48)])
    store.upsert(BY_NAME["laps"], [lap_row(44, 49)])
    assert store.leader_lap() == 50


# ---------- cursors ----------


def test_cursor_advances_to_the_newest_row_seen(store):
    laps = BY_NAME["laps"]
    store.advance_cursor(laps, [lap_row(1, 1, offset_s=0), lap_row(1, 2, offset_s=90)])
    assert store.get_cursor("laps") == RACE_START + timedelta(seconds=90)


def test_an_untimed_table_never_gets_a_cursor(store):
    store.advance_cursor(BY_NAME["stints"], [{"driver_number": 1, "stint_number": 1}])
    assert store.get_cursor("stints") is None


def test_the_next_request_rewinds_by_the_overlap_so_a_late_row_is_not_skipped(store):
    store.set_cursor("weather", RACE_START)
    poller = RestPoller(client_with(lambda r: httpx.Response(200, json=[])), 1, store)
    expected = api_time(RACE_START - timedelta(seconds=CURSOR_OVERLAP_S))
    assert poller._filters(BY_NAME["weather"]) == [f"date>={expected}"]


def test_laps_rewind_far_enough_to_pick_up_a_duration_written_after_the_lap_began(store):
    """A lap row is filtered on when the lap *started* and completed when the car crosses the line.

    With only the generic rewind the cursor passes a lap's `date_start` while the car is still on
    that lap, so the version holding `lap_duration` is never requested and the null version is
    kept for ever. Measured live at Mexico FP1 on 2026-10-30: OpenF1 held 78 laps with durations
    and our store held none, because every one had been fetched too early and never revisited.

    No rehearsal catches this - replaying a finished session returns rows that were completed
    long ago, so each one arrives final on the first read.
    """
    store.set_cursor("laps", RACE_START)
    poller = RestPoller(client_with(lambda r: httpx.Response(200, json=[])), 1, store)
    expected = api_time(RACE_START - timedelta(seconds=LAP_REVISION_S))
    assert poller._filters(BY_NAME["laps"]) == [f"date_start>={expected}"]
    # The point is not the exact number but that it outlasts any lap anyone might run.
    assert BY_NAME["laps"].overlap_s > 150, "must cover a pit lap or a safety car lap"


def test_the_first_request_asks_for_everything(store):
    poller = RestPoller(client_with(lambda r: httpx.Response(200, json=[])), 1, store)
    assert poller._filters(BY_NAME["laps"]) == []


def test_laps_are_filtered_on_date_start_and_most_tables_on_date():
    assert BY_NAME["laps"].time_field == "date_start"
    assert BY_NAME["position"].time_field == "date"
    # These carry no timestamp at all, so they are refetched whole.
    assert BY_NAME["stints"].time_field is None
    assert BY_NAME["drivers"].time_field is None


# ---------- polling ----------


@pytest.fixture
def no_backoff(monkeypatch):
    """The client backs off 2s, 4s then 8s on a 5xx. Nothing here needs to wait for that."""
    monkeypatch.setattr(openf1_client.time, "sleep", lambda _seconds: None)


def test_one_endpoint_failing_does_not_stop_the_others(store, no_backoff):
    def handler(request: httpx.Request) -> httpx.Response:
        if "laps" in str(request.url):
            return httpx.Response(500)
        return httpx.Response(200, json=[{"driver_number": 1, "stint_number": 1}])

    poller = RestPoller(client_with(handler), 1, store)
    written = poller.poll()
    assert written["laps"] == 0
    assert written["stints"] == 1


def test_a_failed_endpoint_keeps_its_cursor_so_the_next_poll_refetches_the_gap(store, no_backoff):
    store.set_cursor("laps", RACE_START)
    poller = RestPoller(client_with(lambda r: httpx.Response(500)), 1, store)
    poller.poll()
    assert store.get_cursor("laps") == RACE_START


# ---------- replay ----------


def canned(rows_by_endpoint: dict[str, list[dict]]):
    def handler(request: httpx.Request) -> httpx.Response:
        name = str(request.url).split("/v1/")[1].split("?")[0]
        return httpx.Response(200, json=rows_by_endpoint.get(name, []))

    return handler


def test_replay_releases_a_lap_only_once_it_would_have_finished(store):
    rows = {"laps": [lap_row(1, 1, duration=90.0, offset_s=0), lap_row(1, 2, duration=90.0, offset_s=90)]}
    poller = ReplayPoller(client_with(canned(rows)), 1, store, speed=1.0)
    # A lap row cannot exist before the lap is over, so the clock opens on lap 1 *finishing*
    # (13:00 + 90s), not on it starting. Lap 2 does not land for another 90 seconds.
    assert poller.start == RACE_START + timedelta(seconds=90)
    poller.now = poller.start + timedelta(seconds=1)
    poller.poll()
    assert store.leader_lap() == 1


def test_replay_hands_each_row_out_once(store):
    rows = {"laps": [lap_row(1, n, offset_s=90 * (n - 1)) for n in range(1, 6)]}
    poller = ReplayPoller(client_with(canned(rows)), 1, store, speed=1000.0)
    first = poller.poll()["laps"]
    second = poller.poll()["laps"]
    assert first == 5
    assert second == 0  # nothing left to release, not the same five again


def test_replay_starts_when_cars_start_running_not_when_the_feed_opens(store):
    """Position and weather open about an hour before the race; the clock must skip that."""
    rows = {
        "laps": [lap_row(1, 1, offset_s=0)],
        "weather": [{"date": (RACE_START - timedelta(hours=1)).isoformat()}],
    }
    poller = ReplayPoller(client_with(canned(rows)), 1, store, speed=1.0)
    # An hour of weather before the race is skipped: the clock opens on the first lap row.
    assert poller.start == RACE_START + timedelta(seconds=90)


def test_replay_reports_finished_once_the_clock_passes_the_last_row(store):
    rows = {"laps": [lap_row(1, 1, offset_s=0)]}
    poller = ReplayPoller(client_with(canned(rows)), 1, store, speed=10000.0)
    poller.poll()
    assert poller.finished


def test_replay_refuses_a_session_with_nothing_to_replay(store):
    with pytest.raises(OpenF1Error):
        ReplayPoller(client_with(canned({})), 1, store)


# ---------- session discovery ----------


def test_a_session_is_live_from_thirty_minutes_before_until_thirty_after():
    session = {
        "session_key": 7,
        "date_start": RACE_START.isoformat(),
        "date_end": (RACE_START + timedelta(hours=2)).isoformat(),
    }
    client = client_with(lambda r: httpx.Response(200, json=[session]))
    assert live_session(client, RACE_START - timedelta(minutes=20))["session_key"] == 7
    assert live_session(client, RACE_START + timedelta(hours=2, minutes=20))["session_key"] == 7
    assert live_session(client, RACE_START - timedelta(minutes=40)) is None
    assert live_session(client, RACE_START + timedelta(hours=3)) is None


# ---------- persistence ----------


def test_the_store_survives_being_reopened(tmp_path):
    path = str(tmp_path / "s.db")
    first = SessionStore(path, session_key=1)
    first.upsert(BY_NAME["laps"], [lap_row(1, 12)])
    first.set_cursor("laps", RACE_START)
    first.close()

    second = SessionStore(path, session_key=1)
    assert second.leader_lap() == 12
    assert second.get_cursor("laps") == RACE_START
    second.close()
