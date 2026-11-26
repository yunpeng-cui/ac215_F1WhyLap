"""System tests: whole journeys a person actually takes through the app.

The unit tests in `test_api.py` check one endpoint at a time against known inputs. These do what
a page does - call the endpoints in the order the UI calls them, carrying each answer into the
next request - so that a break in the *sequence* is caught even when every endpoint passes on its
own. A race id that the catalog offers but the lap endpoint rejects is the shape of bug that only
this level sees.

They run against the real restored artifacts, not fixtures: `dvc pull` is a prerequisite, exactly
as it is for the deploy. A missing artifact fails these loudly rather than being mocked away,
because "the page works if the data is there" is the claim worth testing.

Marked `system` so they can be selected or skipped: `pytest -m system`.
"""

import pytest
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)
pytestmark = pytest.mark.system

RELEASE_MODEL = "inrace-lightgbm-f0f1-v0.4"


def first_replayable_race() -> dict:
    """The newest race the catalog says can be replayed, chosen the way the page chooses it."""
    rows = client.get(f"/api/races?task=inRace&model_id={RELEASE_MODEL}").json()
    playable = [row for row in rows if row["capabilities"]["replay"]]
    assert playable, "no race is replayable; run dvc pull"
    return playable[0]


# ---------- the Race Replay journey ----------


def test_a_viewer_can_go_from_the_race_list_to_a_lap_and_its_reasons():
    """Catalog -> lap manifest -> one lap -> the Why panel, each step fed by the one before.

    This is the whole of what the Replay page does before a viewer touches anything, and every
    hop uses an identifier the previous response produced rather than one hard-coded here.
    """
    race = first_replayable_race()
    race_id = race["raceId"]

    manifest = client.get(f"/api/races/{race_id}/laps?model_id={RELEASE_MODEL}").json()
    first, last = manifest["firstAvailableLap"], manifest["lastAvailableLap"]
    assert 1 <= first <= last, manifest

    # A lap the manifest says exists must be served. The page asks for exactly these.
    lap = client.get(f"/api/races/{race_id}/laps/{first}?model_id={RELEASE_MODEL}")
    assert lap.status_code == 200, lap.text
    drivers = lap.json()["drivers"]
    assert drivers, "a lap the manifest offers came back with no cars on track"

    # Probabilities are a distribution over the cars running, not independent guesses.
    total = sum(d["winProbability"] for d in drivers if d.get("winProbability") is not None)
    assert total == pytest.approx(1.0, abs=0.02), total

    # The Why panel, for the car the page would show: the one this model rates highest.
    favourite = max(drivers, key=lambda d: d.get("winProbability") or 0)
    reasons = client.get(
        f"/api/races/{race_id}/explanation"
        f"?lap={first}&driver_id={favourite['driverId']}&model_id={RELEASE_MODEL}"
    )
    # 503 is a legitimate answer - a race whose pack was never published - and the page renders
    # it as "no explanation installed". What must not happen is a 500 or an empty 200.
    assert reasons.status_code in (200, 404, 503), reasons.text
    if reasons.status_code == 200:
        assert reasons.json()["lines"], "a 200 explanation with nothing in it is worse than a 503"


def test_the_probability_history_a_chart_draws_stops_at_the_lap_asked_for():
    """The Replay chart asks for one driver's history through the lap on screen. Serving a later
    lap would draw the future on a page whose whole claim is that it cannot see it."""
    race = first_replayable_race()
    race_id = race["raceId"]
    manifest = client.get(f"/api/races/{race_id}/laps?model_id={RELEASE_MODEL}").json()
    through = min(manifest["firstAvailableLap"] + 3, manifest["lastAvailableLap"])

    drivers = client.get(f"/api/races/{race_id}/laps/{through}?model_id={RELEASE_MODEL}").json()["drivers"]
    history = client.get(
        f"/api/races/{race_id}/drivers/{drivers[0]['driverId']}/probs"
        f"?through_lap={through}&model_id={RELEASE_MODEL}"
    ).json()

    assert history["history"], history
    assert max(point["lap"] for point in history["history"]) <= through


def test_a_race_the_catalog_does_not_offer_is_refused_rather_than_half_served():
    missing = client.get(f"/api/races/1999_01/laps?model_id={RELEASE_MODEL}")
    assert missing.status_code in (404, 422), missing.text


# ---------- the Live journey, with no session running ----------


def test_the_live_page_can_be_opened_when_nothing_is_running():
    """Every endpoint the Live page calls on load must answer something a page can render. The
    failure this guards is the one that shipped once: an exception swallowed into an empty list,
    so the page said "no upcoming sessions" and nothing anywhere said why."""
    status = client.get("/api/live/status")
    assert status.status_code == 200, status.text
    body = status.json()
    assert "live" in body or "session" in body or "calendar" in body, body


def test_the_agent_reports_whether_it_is_configured_rather_than_failing_when_asked():
    """The page shows an agent panel whether or not a key is installed; it must be able to tell
    which, without a request that raises."""
    body = client.get("/api/agent/status").json()
    assert isinstance(body.get("configured"), bool)
    if not body["configured"]:
        assert body.get("problem"), "an unconfigured agent must say what is missing"


# ---------- the operator's journey ----------


def test_an_operator_can_ask_the_service_whether_its_own_artifacts_are_sound():
    """`/api/checks` is what a person looks at after a deploy. It must report per-artifact rather
    than one opaque verdict, because the useful answer is *which* artifact disagrees with its
    manifest - that is how the row-count drift after the 2025-2026 publish was found."""
    body = client.get("/api/checks?refresh=1").json()
    assert body["status"] in {"ok", "failed"}
    assert body["ranAt"]
    assert body["data"], "no data checks ran at all"
    for row in body["data"]:
        assert row["status"] in {"ok", "failed", "skipped"}, row
        if row["status"] == "failed":
            assert row["problems"], "a failed check that does not say what failed is unusable"


def test_every_model_the_release_names_is_one_the_api_can_actually_serve():
    """`release.json` is generated from the artifacts on disk; `/api/models` is what the page
    offers. A name in the first with nothing behind it in the second is a model a viewer can
    select and then be shown nothing - the exact failure `release.json` was introduced to stop,
    when EBM was registered without a replay artifact.

    The two spell a model differently - the release says `condlogit`, the registry says
    `inrace-condlogit-f0f1-v0.4` - so the check is containment, not equality.
    """
    release = client.get("/api/release").json()
    named = release.get("models") or []
    assert all(isinstance(entry, str) for entry in named), named

    models = client.get("/api/models?task=inRace").json()
    servable = {m["id"] for m in models if m.get("available")}

    for short in named:
        matching = [model_id for model_id in servable if f"-{short}-" in model_id]
        assert matching, f"release.json names {short!r} but no available model id contains it: {sorted(servable)}"
