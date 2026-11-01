import base64
import json

import main
import pandas as pd
from fastapi.testclient import TestClient

# These tests call the real FastAPI app in memory and read the real artifacts in data/artifacts (dvc pull first)
client = TestClient(main.app)


# Demo password on: no credentials -> 401, right Basic auth -> 200
def test_optional_demo_password(monkeypatch):
    monkeypatch.setenv("WHYLAP_DEMO_PASSWORD", "test-secret")
    assert client.get("/api/health").status_code == 401
    token = base64.b64encode(b"whylap:test-secret").decode()
    response = client.get("/api/health", headers={"Authorization": f"Basic {token}"})
    assert response.status_code == 200


# Same, with only the SHA-256 hash of the password configured
def test_optional_demo_password_hash(monkeypatch):
    monkeypatch.delenv("WHYLAP_DEMO_PASSWORD", raising=False)
    monkeypatch.setenv(
        "WHYLAP_DEMO_PASSWORD_SHA256",
        "9caf06bb4436cdbfa20af9121a626bc1093c4f54b31c0fa937957856135345b6",
    )
    wrong = base64.b64encode(b"whylap:wrong").decode()
    correct = base64.b64encode(b"whylap:test-secret").decode()
    assert client.get("/api/health", headers={"Authorization": f"Basic {wrong}"}).status_code == 401
    assert client.get("/api/health", headers={"Authorization": f"Basic {correct}"}).status_code == 200


# Race list: 172 races, newest first, with both capabilities
def test_catalog_uses_real_prerace_artifact():
    response = client.get("/api/races")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 172
    assert body[0]["raceId"] == "2025_24"
    assert body[0]["name"] == "Abu Dhabi Grand Prix"
    # `track` says whether an animated replay artifact is installed for that race.
    assert body[0]["capabilities"] == {"preRace": True, "replay": True, "track": False}


# Forecast never contains the outcome; results only via the separate endpoint
def test_prerace_and_results_are_separate():
    prediction = client.get("/api/races/2025_01/prerace?model_id=original")
    assert prediction.status_code == 200
    assert prediction.json()["split"] == "test"
    assert prediction.json()["driverCount"] == 20
    assert not {"actual", "finishPosition", "FinishPosition"} & set(prediction.json()["drivers"][0])

    results = client.get("/api/races/2025_01/results?context=historical-analysis")
    assert results.status_code == 200
    assert len(results.json()["results"]) == 20
    assert "finishPosition" in results.json()["results"][0]


# Unknown model -> 422; pre-race test split has 958 rows / 48 races
def test_prerace_model_allowlist_and_evaluation():
    assert client.get("/api/races/2025_01/prerace?model_id=unknown").status_code == 422
    response = client.get("/api/evaluation?task=preRace&model_id=original&split=test")
    assert response.status_code == 200
    assert response.json()["counts"] == {"rows": 958, "races": 48}


# Probability history needs through_lap (prevents asking for the full race)
def test_replay_requires_through_lap():
    response = client.get("/api/races/2025_01/drivers/aaa/probs?model_id=inrace-logreg-v0.2")
    assert response.status_code == 422


# Replay laps, lap snapshot without labels, in-race model beats the leader baseline
def test_real_replay_artifact_and_evaluation():
    manifest = client.get("/api/races/2025_24/laps")
    assert manifest.status_code == 200
    laps = manifest.json()["availableLaps"]
    assert laps and laps == sorted(laps)

    snapshot = client.get(f"/api/races/2025_24/laps/{laps[0]}")
    assert snapshot.status_code == 200
    assert snapshot.json()["drivers"]
    assert not {"won", "podium", "FinishPosition"} & set(snapshot.json()["drivers"][0])

    evaluation = client.get("/api/evaluation?task=inRace&model_id=inrace-logreg-v0.2&split=test")
    assert evaluation.status_code == 200
    body = evaluation.json()
    assert body["counts"] == {"rows": 51106}
    assert body["metrics"]["all"]["win_brier"]["model"] < body["metrics"]["all"]["win_brier"]["leader_baseline"]


# With fake data: snapshot hides label columns, history stops at through_lap
def test_replay_allowlist_and_history_truncation(monkeypatch):
    fake = pd.DataFrame(
        [
            {
                "Season": 2025,
                "Round": 1,
                "LapNumber": 1,
                "DriverId": "aaa",
                "Driver": "AAA",
                "TeamName": "Team A",
                "Position": 1,
                "GapToLeader": 0.0,
                "Compound": "SOFT",
                "TyreLife": 1,
                "Stops": 0,
                "RaceProgress": 0.1,
                "win_prob": 0.6,
                "podium_prob": 0.9,
                "split": "test",
                "won": 0,
                "podium": 1,
                "FinishPosition": 2,
            },
            {
                "Season": 2025,
                "Round": 1,
                "LapNumber": 2,
                "DriverId": "aaa",
                "Driver": "AAA",
                "TeamName": "Team A",
                "Position": 2,
                "GapToLeader": 1.2,
                "Compound": "SOFT",
                "TyreLife": 2,
                "Stops": 0,
                "RaceProgress": 0.2,
                "win_prob": 0.4,
                "podium_prob": 0.8,
                "split": "test",
                "won": 0,
                "podium": 1,
                "FinishPosition": 2,
            },
        ]
    )
    monkeypatch.setattr(main, "load_inrace", lambda model_id=main.DEFAULT_INRACE_MODEL: fake)
    snapshot = client.get("/api/races/2025_01/laps/1").json()
    driver = snapshot["drivers"][0]
    assert not {"won", "podium", "FinishPosition", "actual", "finalPosition"} & set(driver)

    history = client.get("/api/races/2025_01/drivers/aaa/probs?through_lap=1").json()
    assert history["throughLap"] == 1
    assert [row["lap"] for row in history["history"]] == [1]
    assert "FinishPosition" not in str(history)


# ---------- monitoring (from main) ----------


def test_requests_are_logged_and_counted(capsys):
    before = main.monitoring.metrics.snapshot()["requests_total"]
    assert client.get("/api/models?task=preRace").status_code == 200
    line = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if '"http_request"' in ln][-1]
    assert line["severity"] == "INFO" and line["status"] == 200 and line["path"] == "/api/models"
    assert line["query"] == "task=preRace" and line["duration_ms"] >= 0

    snapshot = client.get("/api/metrics").json()
    assert snapshot["requests_total"] == before + 1
    assert snapshot["requests_by_route"]["GET /api/models"] >= 1
    assert snapshot["latency_ms"]["p50"] is not None
    assert "uptime_s" in snapshot and "artifacts" in snapshot


def test_client_errors_are_logged_as_warnings(capsys):
    assert client.get("/api/evaluation?task=preRace&model_id=unknown").status_code == 422
    line = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if '"http_request"' in ln][-1]
    assert line["severity"] == "WARNING" and line["status"] == 422


def test_unhandled_errors_are_logged_with_traceback(capsys, monkeypatch):
    def boom():
        raise RuntimeError("kaboom")

    monkeypatch.setattr(main.race_agent, "status", boom)
    broken = TestClient(main.app, raise_server_exceptions=False)
    assert broken.get("/api/agent/status").status_code == 500
    line = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if '"http_error"' in ln][-1]
    assert line["severity"] == "ERROR" and "kaboom" in line["error"] and "RuntimeError" in line["traceback"]
    assert client.get("/api/metrics").json()["errors_by_route"]["/api/agent/status"] == 1
