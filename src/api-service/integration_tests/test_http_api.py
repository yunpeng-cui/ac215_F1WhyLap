"""Every route the API exposes, called over HTTP against a running uvicorn (see conftest.py).

Grouped the way the frontend uses them: health, catalog and models, pre-race, replay, explanations,
live, evaluation, the Race Agent, and the errors a client must be able to tell apart. Every
expected value comes from `fixture_data.py`, so a failure names a real change in behaviour, not a
change in the data.
"""

from __future__ import annotations

import base64
import json

import fixture_data as fx
import main
import pytest

pytestmark = pytest.mark.integration

PRE = "2025_01"  # the held-out race: has a forecast, a replay, a track and an explanation pack
TRAIN = "2024_01"


# ---------- health and probes ----------


def test_health_reports_both_artifacts_installed(api):
    response = api.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "artifacts": {"preRace": True, "inRace": True}}


def test_kubernetes_probe_is_ok_when_artifacts_are_there(api):
    assert api.get("/healthz").json() == {"status": "ok"}


def test_demo_password_protects_everything_but_the_probe(api, monkeypatch):
    monkeypatch.setenv("WHYLAP_DEMO_PASSWORD", "fixture-secret")
    assert api.get("/api/health").status_code == 401
    assert api.get("/api/health").headers["www-authenticate"].startswith("Basic")
    assert api.get("/healthz").status_code == 200
    good = base64.b64encode(b"whylap:fixture-secret").decode()
    bad = base64.b64encode(b"whylap:wrong").decode()
    assert api.get("/api/health", headers={"Authorization": f"Basic {good}"}).status_code == 200
    assert api.get("/api/health", headers={"Authorization": f"Basic {bad}"}).status_code == 401
    assert api.get("/api/health", headers={"Authorization": "Basic not-base64!"}).status_code == 401


def test_metrics_count_the_requests_made(api):
    api.get("/api/races")  # /api/health and /api/metrics are deliberately not counted
    body = api.get("/api/metrics").json()
    assert body["requests_total"] >= 1
    assert body["requests_by_status"]["2xx"] >= 1


def test_cors_allows_the_dev_server_origin(api):
    response = api.options(
        "/api/races",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


# ---------- catalog and models ----------


def test_catalog_lists_both_races_newest_first_with_capabilities(api):
    body = api.get("/api/races").json()
    assert [row["raceId"] for row in body] == [PRE, TRAIN]
    newest = body[0]
    assert newest["name"] == "Australian Grand Prix"
    caps = newest["capabilities"]
    assert caps["preRace"] and caps["replay"] and caps["track"] and caps["dynamics"]
    assert caps["explanations"] is True and caps["explainedModels"] == ["condlogit"]
    assert body[1]["capabilities"]["track"] is False
    assert body[1]["capabilities"]["explanations"] is False


@pytest.mark.parametrize(
    "query, expected",
    [("season=2024", [TRAIN]), ("task=preRace", [PRE, TRAIN]), ("task=inRace", [PRE, TRAIN]),
     ("model_id=inrace-condlogit-f0f1-v0.4", [PRE, TRAIN]), ("season=1999", [])],
)  # fmt: skip
def test_catalog_filters(api, query, expected):
    assert [row["raceId"] for row in api.get(f"/api/races?{query}").json()] == expected


def test_catalog_refuses_an_unknown_model(api):
    assert api.get("/api/races?model_id=nope").status_code == 422


def test_prerace_models_come_from_the_artifact_manifest(api):
    body = api.get("/api/models?task=preRace").json()
    assert [m["id"] for m in body] == fx.PRERACE_MODELS
    assert [m["id"] for m in body if m["default"]] == ["ensemble"]
    ensemble = next(m for m in body if m["id"] == "ensemble")
    assert ensemble["features"] == ["DriverForm3", "GridPosition", "QualiPosition"]


def test_inrace_models_say_which_are_installed(api):
    body = {m["id"]: m for m in api.get("/api/models?task=inRace").json()}
    assert set(body) == set(main.INRACE_MODELS)
    assert body["inrace-logreg-v0.2"]["available"] is True
    assert body["inrace-condlogit-f0f1-v0.4"]["available"] is True
    assert body["inrace-ebm-f0f1-v0.4"]["available"] is False
    assert body["inrace-condlogit-f0f1-v0.4"]["release"] is True  # named in release.json
    assert body["inrace-condlogit-f0f1-v0.4"]["builtAt"] == "2025-12-01T00:00:00Z"
    assert body["inrace-condlogit-f0f1-v0.4"]["verification"] == {"checked": 24, "maxAbsDiff": 0.0}


def test_release_manifest_is_served(api):
    assert "detail" in api.get("/api/release").json()


# ---------- pre-race ----------


def test_prerace_forecast_is_ordered_and_never_carries_the_result(api):
    body = api.get(f"/api/races/{PRE}/prerace?model_id=condlogit").json()
    assert body["split"] == "test" and body["driverCount"] == 4
    assert [d["driverId"] for d in body["drivers"]] == [d[0] for d in fx.DRIVERS]
    first = body["drivers"][0]
    assert first["winProbability"] == pytest.approx(fx.WIN[0])
    assert not {"finishPosition", "FinishPosition", "actual"} & set(first)
    # SHAP explanation attached, in plain words
    assert first["shap"]["referenceProbability"] == pytest.approx(0.25)
    assert first["shap"]["factors"][0]["feature"] == "GridPosition"
    assert first["shap"]["plain"]


def test_prerace_default_model_and_unknowns(api):
    assert api.get(f"/api/races/{PRE}/prerace").json()["model"]["id"] == "ensemble"
    assert api.get(f"/api/races/{PRE}/prerace?model_id=nope").status_code == 422
    assert api.get("/api/races/2030_05/prerace").status_code == 404
    assert api.get("/api/races/not-a-race/prerace").status_code == 422


def test_results_need_the_historical_context(api):
    assert api.get(f"/api/races/{PRE}/results").status_code == 422
    body = api.get(f"/api/races/{PRE}/results?context=historical-analysis").json()
    assert [r["code"] for r in body["results"]] == ["VER", "NOR", "HAM", "LEC"]


def test_prerace_scores_with_season_and_period_averages(api):
    assert api.get(f"/api/races/{PRE}/prerace/scores").status_code == 422
    body = api.get(f"/api/races/{PRE}/prerace/scores?context=historical-analysis").json()
    assert body["split"] == "test" and body["trainRaces"] == 10
    assert set(body["models"]) == set(fx.PRERACE_MODELS)
    assert set(body["baselines"]) == {"grid", "historical_grid"}
    assert body["seasonAverage"]["ensemble"]["races"] == 1
    assert api.get("/api/races/2030_01/prerace/scores?context=historical-analysis").status_code == 404


# ---------- replay ----------


def test_laps_manifest_drives_the_slider(api):
    body = api.get(f"/api/races/{PRE}/laps").json()
    assert body["availableLaps"] == list(range(1, fx.LAPS + 1))
    assert (body["firstAvailableLap"], body["lastAvailableLap"]) == (1, fx.LAPS)


def test_lap_snapshot_has_the_allowlisted_fields_only(api):
    body = api.get(f"/api/races/{PRE}/laps/3?model_id=condlogit").json()
    assert body["modelId"] == "condlogit"  # the short family name resolves
    driver = body["drivers"][0]
    assert driver["position"] == 1 and driver["compound"] == "MEDIUM" and driver["tyreLife"] == 3
    assert driver["grid"] == 1
    assert "won" not in driver and "split" not in driver
    assert api.get(f"/api/races/{PRE}/laps/99").status_code == 404


def test_probability_history_stops_at_the_lap_asked_for(api):
    body = api.get(f"/api/races/{PRE}/drivers/norris/probs?through_lap=4").json()
    assert [h["lap"] for h in body["history"]] == [1, 2, 3, 4]
    assert api.get(f"/api/races/{PRE}/drivers/norris/probs").status_code == 422
    assert api.get(f"/api/races/{PRE}/drivers/nobody/probs?through_lap=4").status_code == 404


def test_dynamics_hide_the_outcome_until_the_lap_is_reached(api):
    body = api.get(f"/api/races/{PRE}/laps/2/dynamics").json()
    assert body["trainedThrough"] == 2024
    current = body["drivers"][0]
    assert current["forLap"] == 3 and "actual" not in current["lapTime"]
    assert "low" in current["lapTime"]  # validated interval for 2025
    assert "low" not in current["gapToLeader"]  # not validated
    assert body["checked"][0]["lapTime"]["actual"] == pytest.approx(90.2)
    assert api.get(f"/api/races/{PRE}/laps/1/dynamics").json()["checked"] == []
    assert api.get(f"/api/races/{PRE}/laps/50/dynamics").status_code == 404


def test_replay_track_drops_finishing_order_and_future_events(api):
    manifest = api.get(f"/api/races/{PRE}/track").json()
    assert "lapStarts" not in manifest and "events" not in manifest
    events = api.get(f"/api/races/{PRE}/track/events?to_s=20").json()["events"]
    assert [e["driver"] for e in events] == ["NOR"]
    assert api.get(f"/api/races/{TRAIN}/track").status_code == 404
    assert api.get(f"/api/races/{TRAIN}/track/events?to_s=1").status_code == 404


def test_replay_track_progress_is_sliced_by_time(api):
    response = api.get(f"/api/races/{PRE}/track/progress?from_s=1&to_s=2")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.headers["x-first-sample"] == "2" and response.headers["x-sample-count"] == "3"
    assert len(response.content) == 3 * 16
    assert "max-age" in response.headers["cache-control"]
    assert api.get(f"/api/races/{TRAIN}/track/progress?to_s=2").status_code == 404
    assert api.get(f"/api/races/{PRE}/track/progress?to_s=0").status_code == 422


# ---------- explanations ----------


def test_explanation_is_rendered_from_the_pack(api):
    response = api.get(
        f"/api/races/{PRE}/explanation",
        params={"lap": 3, "driver_id": "max_verstappen", "model_id": "inrace-condlogit-f0f1-v0.4"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["describesChange"] is True
    assert body["lines"] and body["plain"] and body["factors"]
    assert body["pack"] is None
    assert body["provenance"]["sameFittedObject"] is False
    assert body["provenance"]["verification"]["checked"] == 24


def test_explanation_with_pack_and_the_errors_around_it(api):
    base = f"/api/races/{PRE}/explanation"
    model = "inrace-condlogit-f0f1-v0.4"
    with_pack = api.get(base, params={"lap": 3, "driver_id": "norris", "model_id": model, "with_pack": True})
    assert with_pack.json()["pack"]["lap"] == 3
    # The reference model has no explanations, by design
    assert api.get(base, params={"lap": 3, "driver_id": "norris"}).status_code == 422
    assert api.get(base, params={"lap": 3, "driver_id": "nobody", "model_id": model}).status_code == 404
    assert api.get(base, params={"lap": 1, "driver_id": "norris", "model_id": model}).status_code == 404
    other = api.get(f"/api/races/{TRAIN}/explanation", params={"lap": 3, "driver_id": "norris", "model_id": model})
    assert other.status_code == 503
    assert (
        api.get("/api/races/bad/explanation", params={"lap": 3, "driver_id": "x", "model_id": model}).status_code == 422
    )


def test_driver_profile_uses_only_earlier_races(api):
    body = api.get("/api/drivers/norris/profile?season=2025&round=1").json()
    assert body["isModelInput"] is False
    assert body["seasons"] == [2024]


# ---------- live ----------


def test_live_snapshot_is_fresh_and_explained(api):
    body = api.get("/api/live/snapshot").json()
    assert body["sessionKey"] == fx.LIVE_SESSION and body["fresh"] is True
    explained = body["explanations"]["max_verstappen"]
    assert explained["plain"] and "factors" in explained and "bars" in explained


def test_live_history_qualifying_and_track(api):
    assert [lap["lap"] for lap in api.get("/api/live/history").json()["laps"]] == [1, 2]
    assert api.get("/api/live/qualifying").json()["raceSessionKey"] == fx.LIVE_SESSION
    assert api.get(f"/api/live/qualifying?session_key={fx.LIVE_SESSION}").status_code == 200
    assert api.get("/api/live/qualifying?session_key=1").status_code == 404
    assert api.get("/api/live/track").json()["live"] is True
    head = api.get("/api/live/track/head")
    assert head.headers["cache-control"] == "no-store"
    assert head.json()["samples"] == 120
    progress = api.get("/api/live/track/progress?to_s=1")
    assert progress.headers["cache-control"] == "no-store"


def test_live_status_reports_calendar_and_collector(api):
    body = api.get("/api/live/status").json()
    assert body["live"]["name"] == "Practice 1"
    assert [s["name"] for s in body["next"]] == ["Qualifying", "Race"]
    assert body["collector"]["connected"] is True
    assert body["collector"]["collecting"]["state"] == "running"
    assert body["collector"]["note"] == "collecting"


def test_a_half_written_live_file_is_a_503_not_a_500(api, fixture_root):
    path = fixture_root / "live" / str(fx.LIVE_SESSION) / "history.json"
    original = path.read_text(encoding="utf-8")
    try:
        path.write_text('{"laps": [', encoding="utf-8")
        assert api.get("/api/live/history").status_code == 503
    finally:
        path.write_text(original, encoding="utf-8")


# ---------- evaluation ----------


def test_prerace_evaluation(api):
    body = api.get("/api/evaluation?task=preRace&model_id=ensemble").json()
    assert body["metrics"]["win_brier"] == 0.05
    assert body["baselines"]["grid"]["win_brier"] == 0.05
    assert api.get("/api/evaluation?task=preRace&model_id=nope").status_code == 422
    assert api.get("/api/evaluation?task=preRace&model_id=ensemble&split=validation").status_code == 404
    assert api.get("/api/evaluation?task=preRace&model_id=ensemble&split=bogus").status_code == 422


def test_inrace_evaluation_reads_both_metric_layouts(api):
    v02 = api.get("/api/evaluation?task=inRace&model_id=inrace-logreg-v0.2").json()
    assert v02["counts"] == {"rows": 24, "races": 1} and v02["trainRaces"] == 1
    v04 = api.get("/api/evaluation?task=inRace&model_id=inrace-condlogit-f0f1-v0.4&split=validation").json()
    assert v04["counts"] == {"rows": 48, "races": 2}
    assert v04["features"] == ["Position", "GapToLeader"]
    assert "Expanding-window" in v04["protocol"]
    assert api.get("/api/evaluation?task=inRace&model_id=inrace-ebm-f0f1-v0.4").status_code == 503
    assert api.get("/api/evaluation?task=inRace&model_id=inrace-logreg-v0.2&split=train").status_code == 404


# ---------- data and model checks ----------


def test_checks_run_against_every_artifact(api):
    body = api.get("/api/checks?refresh=true").json()
    statuses = {row["artifact"]: row["status"] for row in body["data"]}
    assert statuses["preRace"] == "ok"
    assert statuses["inrace-logreg-v0.2"] == "ok"
    assert statuses["inrace-ebm-f0f1-v0.4"] == "skipped"
    assert api.get("/api/checks").json()["ranAt"] == body["ranAt"]  # cached until refreshed


# ---------- Race Agent ----------


def test_agent_status_without_a_key(api):
    body = api.get("/api/agent/status").json()
    assert body["configured"] is False
    assert "get_lap_snapshot" in body["tools"]


def test_agent_without_a_key_is_a_clear_503(api):
    response = api.post("/api/agent/query", json={"question": "Who leads?"})
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]


def test_agent_question_is_validated(api):
    assert api.post("/api/agent/query", json={"question": ""}).status_code == 422
    assert api.post("/api/agent/query", json={"question": "x" * 1001}).status_code == 422


def _reply(content=None, calls=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"message": message}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def _call(name, args, call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def scripted_agent(monkeypatch):
    """Replace the language model with scripted replies; everything else in the agent is real."""
    import agent

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fixture-key-0123456789")
    monkeypatch.setattr(main.race_agent, "limiter", agent.RateLimiter(1000))

    def install(*replies):
        sent = []

        def chat(messages, tools, api_key):
            sent.append([dict(m) for m in messages])
            return replies[min(len(sent), len(replies)) - 1]

        monkeypatch.setattr(main.race_agent, "chat", chat)
        return sent

    return install


def test_agent_answers_through_the_real_endpoints(api, scripted_agent):
    sent = scripted_agent(
        _reply(calls=[_call("get_lap_snapshot", {"race_id": PRE, "lap": 3})]),
        _reply("Verstappen leads on lap 3."),
    )
    response = api.post(
        "/api/agent/query",
        json={"question": "Who leads?", "context": {"raceId": PRE, "lap": 3, "mode": "replay"}},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == "Verstappen leads on lap 3."
    assert len(sent) == 2
    # The tool result handed back to the model is the real endpoint's answer
    tool_message = next(m for m in sent[1] if m.get("role") == "tool")
    assert "max_verstappen" in tool_message["content"]


def test_agent_tools_cover_forecast_history_and_explanation(api, scripted_agent):
    scripted_agent(
        _reply(calls=[
            _call("get_prerace_forecast", {"race_id": PRE}, "c1"),
            _call("get_driver_probability_history", {"race_id": PRE, "driver_id": "norris", "through_lap": 3}, "c2"),
            _call("get_driver_explanation", {"race_id": PRE, "lap": 3, "driver_id": "max_verstappen"}, "c3"),
            _call("list_races", {}, "c4"),
        ]),
        _reply("Done."),
    )  # fmt: skip
    response = api.post(
        "/api/agent/query",
        json={
            "question": "Explain",
            "context": {"raceId": PRE, "lap": 3, "mode": "analysis", "inRaceModelId": "inrace-condlogit-f0f1-v0.4"},
            "history": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["answer"] == "Done."


# ---------- errors a client must be able to tell apart ----------


def test_unknown_api_path_is_json_404_not_the_spa(api):
    response = api.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")


def test_frontend_route_without_a_bundle_is_404(api):
    assert api.get("/replay/2025_01").status_code == 404


def test_frontend_bundle_is_served_with_spa_fallback(api, fixture_root, monkeypatch):
    dist = fixture_root / "dist"
    (dist / "assets").mkdir(parents=True, exist_ok=True)
    (dist / "index.html").write_text("<html>whylap</html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    monkeypatch.setattr(main, "FRONTEND_DIST", dist)
    assert api.get("/assets/app.js").text == "console.log(1)"
    assert "whylap" in api.get("/replay/2025_01").text  # deep link -> index.html
    assert api.get("/../../etc/passwd").status_code in (200, 404)  # never outside the bundle
    assert "root:" not in api.get("/../../etc/passwd").text


def test_openapi_lists_every_public_route(api):
    paths = api.get("/openapi.json").json()["paths"]
    for route in ("/api/races", "/api/live/status", "/api/agent/query", "/api/evaluation"):
        assert route in paths
