import base64
import json

import main
import pandas as pd
import pytest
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
# The Kubernetes probe route answers without credentials even when the demo password is on
def test_probe_route_skips_demo_password(monkeypatch):
    monkeypatch.setenv("WHYLAP_DEMO_PASSWORD", "test-secret")
    assert client.get("/healthz").status_code == 200
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/api/health").status_code == 401  # everything else still needs the password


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


# Race list: every race the artifacts cover, newest first, with the capabilities kept apart
def test_catalog_uses_real_prerace_artifact():
    response = client.get("/api/races")
    assert response.status_code == 200
    body = response.json()
    # Not a count. This read `== 172` and broke the day 2026 was added to the catalog, which says
    # nothing about whether the endpoint works - the same inventory-pinning that
    # `test_explanations_capability_is_separate_from_replay` had.
    assert body, "the catalog is empty; the pre-race artifact is probably not restored"
    order = [(row["season"], row["round"]) for row in body]
    assert order == sorted(order, reverse=True), "the list must be newest first"
    # Named from the catalog rather than falling back to the round number, which is what a race
    # missing from `race_catalog.json` looks like.
    assert not body[0]["name"].startswith("Round "), body[0]
    # `track` says whether an animated replay artifact is installed for that race, and
    # `explanations` whether a per-lap explanation pack is. Both are about files on disk rather
    # than about the scored artifact, and both are false for far more races than are scored - the
    # page needs them separate so it can offer a race it can replay but cannot explain.
    assert set(body[0]["capabilities"]) == {
        "preRace", "replay", "track", "explanations", "explainedModels", "dynamics",
    }  # fmt: skip
    # The pre-race artifact is genuinely merged in, which is what this test is named for. Asserted
    # of the list and not of the newest race: the in-race models now reach further than the
    # pre-race one does, so the top of the list is a race with `preRace` false - correctly.
    assert any(row["capabilities"]["preRace"] for row in body)
    assert any(row["capabilities"]["replay"] for row in body)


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


# Unknown model -> 422; the pre-race test period (2025-2026) is every race of both seasons
def test_prerace_model_allowlist_and_evaluation():
    assert client.get("/api/races/2025_01/prerace?model_id=unknown").status_code == 422
    response = client.get("/api/evaluation?task=preRace&model_id=original&split=test")
    assert response.status_code == 200
    assert response.json()["counts"]["races"] == 47
    assert response.json()["modelVersion"] == "prerace-v0.5"


# The registry comes from the artifact: every model in its manifest, one default
def test_prerace_models_come_from_the_artifact():
    rows = client.get("/api/models?task=preRace").json()
    ids = [row["id"] for row in rows]
    assert {"original", "expanded", "condlogit", "lightgbm", "ensemble"} <= set(ids)
    assert sum(row["default"] for row in rows) == 1
    default = next(row["id"] for row in rows if row["default"])
    # no model named: the forecast is the default model's
    assert client.get("/api/races/2026_23/prerace").json()["model"]["id"] == default
    assert all(row["features"] for row in rows)


# Every 2026 race has a pre-race forecast, and every one of the normalised models sums to one winner
def test_every_2026_race_has_a_prerace_forecast():
    races = [r for r in client.get("/api/races?season=2026").json() if r["capabilities"]["preRace"]]
    assert len(races) == 23
    drivers = client.get("/api/races/2026_23/prerace?model_id=ensemble").json()["drivers"]
    assert sum(d["winProbability"] for d in drivers) == pytest.approx(1.0)
    assert sum(d["podiumProbability"] for d in drivers) == pytest.approx(3.0)


# Per-race scores reveal the outcome, so they need the same context as /results
def test_prerace_scores_per_race():
    assert client.get("/api/races/2026_23/prerace/scores").status_code == 422
    body = client.get("/api/races/2026_23/prerace/scores?context=historical-analysis").json()
    assert body["split"] == "test" and body["trainRaces"] > 200
    assert {"ensemble", "original"} <= set(body["models"]) and set(body["baselines"]) == {"grid", "historical_grid"}
    row = body["models"]["ensemble"]
    assert 0 <= row["win_brier"] <= 1 and row["podium_hits"] in {0, 1, 2, 3} and row["winner_rank"] >= 1
    assert body["seasonAverage"]["ensemble"]["races"] == 23
    assert body["periodAverage"]["ensemble"]["races"] == 47
    assert client.get("/api/races/2017_01/prerace/scores?context=historical-analysis").status_code == 404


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


# A live-path short name reaches the model registry and must resolve. `live_runner.py` names its
# models by family - the bundle it refits before a session is not any one published artifact - and
# the live page passes that name straight to the agent, which has no fuller id to send. Before
# this resolved, every in-race tool answered 422 and the viewer got "internal server error".
def test_short_model_names_resolve_to_the_f0f1_artifact():
    assert main.inrace_model("ebm")["id"] == "inrace-ebm-f0f1-v0.4"
    assert main.inrace_model("condlogit")["id"] == "inrace-condlogit-f0f1-v0.4"
    # `logreg` names two registered models. It resolves to the F0+F1 one and not the MS2 v0.2 one
    # because the live `logreg` is the F0+F1 refit, which is the whole reason the short name is
    # being asked about - resolving it to v0.2 would answer about a different model in silence.
    assert main.inrace_model("logreg")["id"] == "inrace-logreg-f0f1-v0.4"
    # A name that is not a family at all is still refused, rather than falling back to a default.
    assert client.get("/api/races/2024_20/laps/5?model_id=not-a-model").status_code == 422


def test_release_models_expose_artifact_configuration_and_validation_metrics():
    models = client.get("/api/models?task=inRace").json()
    release = [model for model in models if model["release"]]
    assert {model["config"]["model"] for model in release} == {"condlogit", "lightgbm", "ebm"}
    assert all(model["features"] and model["dataVersion"] == "v0.4" for model in release)
    response = client.get("/api/evaluation?task=inRace&model_id=inrace-condlogit-f0f1-v0.4&split=validation")
    assert response.status_code == 200
    body = response.json()
    assert body["metrics"]["all"]["races"] == 24
    assert body["config"]["params"]["l2"] == 1e-5


# A key that cannot go in an HTTP header is a 503 naming the variable, not a 500. It used to
# escape as a UnicodeEncodeError from inside httpx, long after the .env line that caused it.
def test_unusable_api_key_is_reported_rather_than_crashing(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-\u5249-not-latin1")
    status = client.get("/api/agent/status").json()
    assert status["configured"] is False
    assert "DEEPSEEK_API_KEY" in status["problem"]
    response = client.post("/api/agent/query", json={"question": "who wins?"})
    assert response.status_code == 503
    assert "DEEPSEEK_API_KEY" in response.json()["detail"]
    # No part of the key itself is ever in what the server says about it.
    assert "\u5249" not in response.json()["detail"]


# Scored and explained are different coverage. The page offers every race a model can replay and
# must be able to say which of them also has an explanation pack, rather than showing an empty
# reasons panel under an invented reason.
def test_explanations_capability_is_separate_from_replay():
    rows = client.get("/api/races?task=inRace&model_id=inrace-ebm-f0f1-v0.4").json()
    assert len(rows) > 1
    assert all(row["capabilities"]["replay"] for row in rows)
    explained = {row["raceId"] for row in rows if row["capabilities"]["explanations"]}
    # Compared against what is installed, not against a fixed list. This assertion used to read
    # `== ["2024_20"]` - the one race that had a pack the day it was written - so publishing more
    # of the backfill broke it, which says nothing about whether the capability is wired up. What
    # must hold is that the flag follows the directory: every listed race with a pack reports
    # true and every listed race without one reports false. That still fails if the flag is
    # hard-wired either way, which is the bug worth catching.
    installed = {f"{path.name[:4]}_{path.name[5:7]}" for path in main.installed_explanations()}
    assert explained == installed & {row["raceId"] for row in rows}
    assert explained, "no explanation packs are installed, so this proves nothing"


def test_qualifying_is_served_from_disk_and_is_not_called_a_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "LIVE_ROOT", tmp_path)
    assert client.get("/api/live/qualifying").status_code == 404
    session = tmp_path / "11404"
    session.mkdir()
    (session / "qualifying.json").write_text(
        json.dumps({"raceSessionKey": 11404, "isStartingGrid": False, "rows": []}), encoding="utf-8"
    )
    body = client.get("/api/live/qualifying?session_key=11404").json()
    assert body["raceSessionKey"] == 11404 and body["isStartingGrid"] is False
    # Asked for by the race's key, so a caller cannot be handed another weekend's order by accident
    assert client.get("/api/live/qualifying?session_key=99999").status_code == 404


# The Why panel's plain version: SHAP factors in points, sentences without jargon, from the same pack
def test_explanation_has_plain_shap_lines_and_factors():
    # Whichever way the pack is stored; `load_explanations` below is given the race, not the path.
    path = next((q for q in sorted(main.installed_explanations()) if "-lightgbm." in q.name), None)
    assert path is not None, "no explanation packs are installed (dvc pull)"
    body = main.load_explanations(int(path.name[:4]), int(path.name[5:7]), "lightgbm")
    driver, packs = next(iter(body["drivers"].items()))
    lap = next(p["lap"] for p in packs if "blocks" in p)
    race = f"{path.name[:4]}_{path.name[5:7]}"
    data = client.get(
        f"/api/races/{race}/explanation?lap={lap}&driver_id={driver}&model_id=inrace-lightgbm-f0f1-v0.4"
    ).json()
    assert data["lines"] and data["plain"]
    assert "chance to win" in data["plain"][0]
    assert sum(b["points"] for b in data["bars"]) == pytest.approx(data["shap"]["change"], abs=1e-9)
    text = " ".join(data["plain"])
    assert driver not in text, "ids are for machines; the plain lines use the name"
    for jargon in ("logit", "margin", "SHAP", "coefficient"):
        assert jargon not in text
    factors = data["factors"]
    assert all({"factor", "label", "points"} <= set(row) for row in factors)
    if not data["shap"]["driver"]["cancelled"]:
        assert sum(row["points"] for row in factors) == pytest.approx(data["shap"]["driver"]["points"], abs=1e-9)


def test_prerace_shap_is_attached_when_installed(tmp_path, monkeypatch):
    rows = main.race_rows(main.load_prerace(), "2024_20")
    shap = rows[["Season", "Round", "DriverId"]].copy()
    shap["model"] = "original"
    shap["referenceProbability"] = 0.05
    shap["winProbability"] = rows["original_WinProbability"].to_numpy()
    shap["shap_GridPosition"] = shap["winProbability"] - 0.05
    shap["shap_QualiPosition"] = 0.0
    shap["shap_DriverForm3"] = 0.0
    shap.to_parquet(tmp_path / "shap.parquet")
    monkeypatch.setattr(main, "PRERACE_DIR", tmp_path)
    main.load_prerace_shap.cache_clear()
    try:
        drivers = client.get("/api/races/2024_20/prerace?model_id=original").json()["drivers"]
    finally:
        main.load_prerace_shap.cache_clear()
    top = drivers[0]["shap"]
    assert top["factors"][0]["label"] == "grid slot"
    assert top["referenceProbability"] + sum(f["points"] for f in top["factors"]) == pytest.approx(
        drivers[0]["winProbability"]
    )
    assert "chance to win. Helped by grid slot" in top["plain"]
    assert "model" not in top["plain"].lower()


def test_prerace_factor_labels_are_never_raw_column_names(tmp_path, monkeypatch):
    # prerace-v0.5 added features before they had labels, and the page showed
    # "Held back by shap_DriverDNFRateLong" to every viewer. A feature without a label is now shown
    # as words, and the features the served models use all have one.
    rows = main.race_rows(main.load_prerace(), "2024_20")
    shap = rows[["Season", "Round", "DriverId"]].copy()
    shap["model"] = "original"
    shap["referenceProbability"] = 0.05
    shap["winProbability"] = rows["original_WinProbability"].to_numpy()
    shap["shap_DriverDNFRateLong"] = -0.02
    shap["shap_TeamQualiGap3"] = 0.01
    shap["shap_SomeFutureFeature"] = 0.004
    shap["shap_GridPosition"] = shap["winProbability"] - 0.05 + 0.006
    shap.to_parquet(tmp_path / "shap.parquet")
    monkeypatch.setattr(main, "PRERACE_DIR", tmp_path)
    main.load_prerace_shap.cache_clear()
    try:
        drivers = client.get("/api/races/2024_20/prerace?model_id=original").json()["drivers"]
    finally:
        main.load_prerace_shap.cache_clear()
    labels = {f["feature"]: f["label"] for f in drivers[0]["shap"]["factors"]}
    assert labels["DriverDNFRateLong"] == "retirement record"
    assert labels["TeamQualiGap3"] == "team's recent qualifying pace"
    assert labels["SomeFutureFeature"] == "some future feature"
    assert not any(
        "shap_" in d["shap"]["plain"] or any("shap_" in f["label"] for f in d["shap"]["factors"]) for d in drivers
    )


def test_every_served_prerace_feature_has_a_written_label():
    # The fallback keeps a raw name off the page; this keeps the wording deliberate.
    table = main.load_prerace_shap()
    if table is None:
        pytest.skip("no pre-race SHAP table installed")
    labels = main._shap_view().PRERACE_LABELS
    features = {c.removeprefix("shap_") for c in table.columns if c.startswith("shap_")}
    missing = sorted(features - set(labels))
    assert not missing, f"add these to PRERACE_LABELS in explain/shap_view.py: {missing}"


def test_catalog_lists_which_models_explain_each_race(tmp_path, monkeypatch):
    # One of each spelling on purpose: packs published before gzip are still valid, and a race
    # must not be reported as unexplained because of how its file happens to be stored.
    for name in ("2024-08-lightgbm.json.gz", "2024-20-condlogit.json", "2024-20-lightgbm.json.gz"):
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(main, "EXPLANATION_ROOT", tmp_path)
    assert main.explained_models() == {"2024_08": ["lightgbm"], "2024_20": ["condlogit", "lightgbm"]}


# --- Data and model checks (checks.py): the served artifacts against their manifests and their outcomes ---
def test_checks_endpoint_runs_data_and_model_checks():
    body = client.get("/api/checks?refresh=1").json()
    assert body["status"] in {"ok", "failed"} and body["ranAt"]  # a real artifact may fail; that is the point
    data = {r["artifact"]: r for r in body["data"]}
    assert data["preRace"]["status"] == "ok" and data["preRace"]["sha256_ok"] is True
    assert data["preRace"]["rows"] == data["preRace"]["manifest_rows"] == 3960
    model = {r["model_id"]: r for r in body["model"]}
    for model_id in ("original", "expanded", "condlogit", "lightgbm", "ensemble", "inrace-logreg-v0.2"):
        assert model[model_id]["status"] == "ok"
        assert model[model_id]["win_brier"] < model[model_id]["baseline_brier"]  # beats the naive baseline
        assert abs(model[model_id]["win_brier"] - model[model_id]["published_brier"]) < 0.002
    # the summary is also part of /api/metrics
    assert client.get("/api/metrics").json()["checks"]["status"] == body["status"]


def test_data_check_flags_missing_values_and_manifest_mismatch(capsys):
    import checks

    df = main.load_prerace().copy()
    df.loc[df.index[: len(df) // 2], "GridPosition"] = None  # half the grid slots missing
    df = df.iloc[:-10]  # and fewer rows than the manifest says
    source = {"task": "preRace", "dir": main.PRERACE_DIR, "file": "features_and_predictions.parquet"}
    result = checks.data_check("preRace", source, df)
    assert result["status"] == "failed"
    assert any("GridPosition missing" in p for p in result["problems"])
    assert any("rows" in p and "manifest" in p for p in result["problems"])
    line = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if '"data_check"' in ln][-1]
    assert line["severity"] == "ERROR" and line["status"] == "failed"


def test_model_check_flags_a_model_that_lost_its_skill(capsys):
    import checks

    df = main.load_prerace().copy()
    rng = pd.Series(range(len(df)), index=df.index)
    df["original_WinProbability"] = (rng % 7) / 7.0  # predictions unrelated to the outcome
    source = {"task": "preRace", "dir": main.PRERACE_DIR, "file": "features_and_predictions.parquet"}
    results = {r["model_id"]: r for r in checks.model_check("preRace", source, df)}
    assert results["original"]["status"] == "failed"
    assert any("baseline" in p for p in results["original"]["problems"])
    assert results["expanded"]["status"] == "ok"  # the untouched variants still pass
    lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if '"model_check"' in ln]
    severity = {ln["model_id"]: ln["severity"] for ln in lines}
    assert severity.pop("original") == "ERROR"
    assert set(severity.values()) == {"INFO"} and "ensemble" in severity


# Race dynamics (next-lap forecasts): a forecast never carries its own outcome; the previous lap's
# forecasts come back with what happened, and only once the requested lap has reached it.
def test_dynamics_forecast_hides_outcome_until_reached():
    if not main.dynamics_races():
        pytest.skip("race-dynamics artifact not installed")
    race = sorted(main.dynamics_races())[0]
    body = client.get(f"/api/races/{race}/laps/10/dynamics")
    assert body.status_code == 200
    data = body.json()
    assert data["status"] == "retrospective-lap-aligned"
    assert data["trainedThrough"] == int(race[:4]) - 1  # out of sample: earlier seasons only
    for driver in data["drivers"]:
        assert driver["fromLap"] == 10 and driver["forLap"] == 11
        assert "pitActual" not in driver
        for target in ("lapTime", "gapToLeader", "gapToCarAhead"):
            assert "actual" not in driver[target]
    for driver in data["checked"]:
        assert driver["fromLap"] == 9 and driver["forLap"] == 10
        assert "actual" in driver["gapToLeader"]
    assert {d["gapToCarAheadTrend"] for d in data["drivers"]} <= {None, "closing", "opening"}


def test_dynamics_unknown_lap_and_unvalidated_intervals():
    if not main.dynamics_races():
        pytest.skip("race-dynamics artifact not installed")
    race = sorted(main.dynamics_races())[0]
    assert client.get(f"/api/races/{race}/laps/999/dynamics").status_code == 404
    # Every replayable race is covered, but a season whose intervals were never validated (2026,
    # inference only) must not send a range: no "low"/"high" and the interval label is null.
    unvalidated = [r for r in main.dynamics_races() if r.startswith("2026_")]
    if unvalidated:
        data = client.get(f"/api/races/{unvalidated[0]}/laps/5/dynamics").json()
        assert all(v is None for v in data["intervals"].values())
        assert all("low" not in d["lapTime"] for d in data["drivers"])


def test_dynamics_covers_every_replayable_race():
    if not main.dynamics_races():
        pytest.skip("race-dynamics artifact not installed")
    replayable = {r["raceId"] for r in client.get("/api/races?task=inRace&model_id=inrace-condlogit-f0f1-v0.4").json()}
    assert replayable <= main.dynamics_races()
