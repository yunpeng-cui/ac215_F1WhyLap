"""The live endpoints answer 503 ("ask again") when a file the runner is replacing cannot be read.

On Cloud Run and GKE the live files sit on a Cloud Storage mount that the runner rewrites every
tick, so a read can land on a half-written or vanished file. Before this, history, track,
track/head and track/progress let that error escape as a 500. These tests need no DVC data.
"""

import json

import main
import pytest
from fastapi.testclient import TestClient

client = TestClient(main.app)
SESSION = 99001


@pytest.fixture
def live(tmp_path, monkeypatch):
    """A live root with a fresh snapshot for one session; tests then break one file each."""
    monkeypatch.setattr(main, "LIVE_ROOT", tmp_path)
    folder = tmp_path / str(SESSION)
    folder.mkdir()
    (folder / "snapshot.json").write_text(json.dumps({"sessionKey": SESSION}), encoding="utf-8")
    return folder


def good_manifest(folder):
    (folder / "manifest.json").write_text(
        json.dumps({"sessionKey": SESSION, "samples": 4, "durationS": 2, "sampleHz": 2, "strideBytes": 3}),
        encoding="utf-8",
    )


def test_readable_files_are_still_served(live):
    (live / "history.json").write_text(json.dumps({"laps": []}), encoding="utf-8")
    good_manifest(live)
    (live / "progress.bin").write_bytes(bytes(range(12)))
    history = client.get("/api/live/history")
    assert history.status_code == 200 and history.json()["laps"] == [] and "fresh" in history.json()
    assert client.get("/api/live/track").json()["samples"] == 4
    assert client.get("/api/live/track/head").json()["samples"] == 4
    progress = client.get("/api/live/track/progress?from_s=0&to_s=1")
    assert progress.status_code == 200 and progress.headers["X-Sample-Count"] == "3"


def test_half_written_history_is_503(live):
    (live / "history.json").write_text('{"laps": [', encoding="utf-8")
    assert client.get("/api/live/history").status_code == 503


def test_unreadable_history_is_503(live):
    (live / "history.json").mkdir()  # exists, but reading it raises OSError, like a stale handle
    assert client.get("/api/live/history").status_code == 503


@pytest.mark.parametrize("route", ["/api/live/track", "/api/live/track/head", "/api/live/track/progress?to_s=1"])
def test_half_written_manifest_is_503(live, route):
    (live / "manifest.json").write_text('{"sessionKey": ', encoding="utf-8")
    (live / "progress.bin").write_bytes(b"")
    assert client.get(route).status_code == 503


def test_unreadable_positions_are_503(live):
    good_manifest(live)
    (live / "progress.bin").mkdir()
    assert client.get("/api/live/track/progress?to_s=1").status_code == 503


def test_incomplete_manifest_is_503(live):
    (live / "manifest.json").write_text(json.dumps({"sessionKey": SESSION}), encoding="utf-8")
    (live / "progress.bin").write_bytes(b"")
    assert client.get("/api/live/track/progress?to_s=1").status_code == 503


def test_nothing_published_is_still_404(live):
    # Missing is not the same as unreadable: no file yet keeps its 404
    assert client.get("/api/live/history").status_code == 404
    assert client.get("/api/live/track").status_code == 404
