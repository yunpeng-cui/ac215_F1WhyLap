"""Client behaviour tests. No real network: httpx.MockTransport answers every request."""

import time

import httpx
import pytest
from openf1_client import OpenF1Client, OpenF1Error, RateLimiter


def client_with(handler, **kwargs) -> OpenF1Client:
    client = OpenF1Client(username="", password="", **kwargs)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    return client


# ---------- rate limiting ----------


def test_per_second_limit_is_respected():
    limiter = RateLimiter(per_second=3, per_minute=60)
    started = time.monotonic()
    for _ in range(7):
        limiter.acquire()
    assert time.monotonic() - started >= 1.0


def test_calls_inside_the_limit_are_not_delayed():
    limiter = RateLimiter(per_second=10, per_minute=60)
    started = time.monotonic()
    for _ in range(5):
        limiter.acquire()
    assert time.monotonic() - started < 0.5


def test_sponsor_credentials_raise_the_limits():
    anonymous = OpenF1Client(username="", password="")
    sponsor = OpenF1Client(username="u", password="p")
    assert sponsor.limiter.per_minute > anonymous.limiter.per_minute
    assert sponsor.authenticated and not anonymous.authenticated


# ---------- missing data vs real errors ----------


def test_a_session_without_weather_yields_no_rows_instead_of_failing():
    """OpenF1 answers 404 for a session that simply has no weather data. Treating that as an
    error would throw away an otherwise complete race."""
    with client_with(lambda request: httpx.Response(404, json={"detail": "not found"})) as client:
        assert client.get("weather", allow_missing=True, session_key=1) == []


def test_a_mistyped_endpoint_still_raises():
    with client_with(lambda request: httpx.Response(404, json={"detail": "not found"})) as client:
        with pytest.raises(OpenF1Error):
            client.get("wether", session_key=1)


def test_rows_are_returned_unchanged():
    rows = [{"lap_number": 1}, {"lap_number": 2}]
    with client_with(lambda request: httpx.Response(200, json=rows)) as client:
        assert client.get("laps", session_key=1) == rows


def test_a_single_object_is_wrapped_in_a_list():
    with client_with(lambda request: httpx.Response(200, json={"session_key": 7})) as client:
        assert client.get("sessions", year=2026) == [{"session_key": 7}]


def test_server_errors_are_retried_then_reported():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(503)

    with client_with(handler) as client:
        client._sleep_before_retry = lambda *a, **k: None  # keep the test fast
        with pytest.raises(OpenF1Error):
            client.get("laps", session_key=1)
    assert len(calls) > 1  # it retried rather than giving up on the first failure


def test_a_transient_error_recovers_without_raising():
    seen = {"n": 0}

    def handler(request):
        seen["n"] += 1
        return httpx.Response(500) if seen["n"] == 1 else httpx.Response(200, json=[{"ok": True}])

    with client_with(handler) as client:
        client._sleep_before_retry = lambda *a, **k: None
        assert client.get("laps", session_key=1) == [{"ok": True}]


def test_none_valued_parameters_are_dropped():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json=[])

    with client_with(handler) as client:
        client.get("sessions", year=2026, country_name=None)
    assert "country_name" not in seen["url"] and "year=2026" in seen["url"]
