"""Incremental projection of live car positions onto a track.

The batch builder sees a whole race at once; this one sees it a batch at a time and must produce
the same trajectory. The failures that actually happened during development were all at batch
boundaries - a car held still through a gap and then teleporting, and a lap crossing read as a
lap backwards - so that is what these pin down.

Run: cd src/data-processor && uv run pytest
"""

import json
import math

import numpy as np
import pytest
from live_track import SAMPLE_HZ, LiveTrack, find_centreline, unpack

RADIUS = 200.0  # a circular circuit, so distance travelled has a closed form
LAP = 2 * math.pi * RADIUS
POINTS = 720


def circle_manifest() -> dict:
    centreline = [
        [RADIUS * math.cos(2 * math.pi * i / POINTS), RADIUS * math.sin(2 * math.pi * i / POINTS)]
        for i in range(POINTS)
    ]
    return {"centreline": centreline, "trackLengthM": LAP, "circuit": "Testing Oval"}


def drivers(n=2) -> list[dict]:
    return [{"driverNumber": 10 + i, "code": f"D{i}", "team": "T"} for i in range(n)]


def samples(car: int, start_s: float, end_s: float, speed_mps: float, step=0.25, phase=0.0):
    """Raw location rows for a car lapping at a constant speed."""
    rows = []
    t = start_s
    while t < end_s:
        distance = phase + speed_mps * t
        angle = 2 * math.pi * (distance % LAP) / LAP
        rows.append(
            {
                "driver_number": car,
                "date": _stamp(t),
                "x": RADIUS * math.cos(angle) * 10,  # decimetres
                "y": RADIUS * math.sin(angle) * 10,
            }
        )
        t += step
    return rows


def _stamp(seconds: float) -> str:
    from datetime import datetime, timedelta, timezone

    return (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seconds)).isoformat()


def make(tmp_path, n=2) -> LiveTrack:
    from datetime import datetime, timezone

    return LiveTrack(str(tmp_path), circle_manifest(), drivers(n), datetime(2026, 1, 1, tzinfo=timezone.utc))


def travelled(track: LiveTrack, tmp_path) -> np.ndarray:
    track.write_manifest(1, "Test", 10)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    return unpack(str(tmp_path / "progress.bin"), manifest["cars"], [d["startDm"] for d in manifest["drivers"]])


# ---------- the basics ----------


def test_a_car_lapping_at_constant_speed_covers_the_right_distance(tmp_path):
    track = make(tmp_path, n=1)
    track.add(samples(10, 0, 120, speed_mps=50))
    out = travelled(track, tmp_path)
    covered = out[-1, 0] - out[0, 0]
    # ~118 s of running after the settle window, at 50 m/s
    assert covered == pytest.approx(50 * (track.samples - 1) / SAMPLE_HZ, rel=0.02)


def test_distance_only_ever_grows(tmp_path):
    track = make(tmp_path, n=1)
    track.add(samples(10, 0, 200, speed_mps=60))
    out = travelled(track, tmp_path)
    steps = np.diff(out[:, 0])
    assert steps.min() > -0.5, "a car must not travel backwards across the start/finish line"


def test_crossing_the_line_is_not_read_as_a_lap_backwards(tmp_path):
    """The whole point of wrapping the step into [-L/2, +L/2]."""
    track = make(tmp_path, n=1)
    speed = 80.0
    track.add(samples(10, 0, 3 * LAP / speed + 10, speed_mps=speed))
    out = travelled(track, tmp_path)
    laps = (out[-1, 0] - out[0, 0]) / LAP
    assert laps == pytest.approx(speed * (track.samples - 1) / SAMPLE_HZ / LAP, rel=0.03)
    assert laps > 2.5, "three laps of running should read as about three laps"


# ---------- batch boundaries, where the real bugs were ----------


def test_batches_join_without_a_jump(tmp_path):
    """Fed in pieces, a car must trace the same smooth line as one fed whole."""
    track = make(tmp_path, n=1)
    for start in range(0, 180, 20):
        track.add(samples(10, start, start + 20, speed_mps=55))
    out = travelled(track, tmp_path)
    steps = np.diff(out[:, 0])
    expected = 55 / SAMPLE_HZ
    # No step may be wildly larger than a quarter second of travel.
    assert steps.max() < expected * 3, f"seam jump: {steps.max():.1f} m in a quarter second"


def test_one_batch_matches_many(tmp_path):
    whole = make(tmp_path / "whole", n=1)
    whole.add(samples(10, 0, 160, speed_mps=45))
    a = travelled(whole, tmp_path / "whole")

    pieces = make(tmp_path / "pieces", n=1)
    for start in range(0, 160, 10):
        pieces.add(samples(10, start, start + 10, speed_mps=45))
    b = travelled(pieces, tmp_path / "pieces")

    n = min(len(a), len(b))
    assert n > 100
    assert np.abs(a[:n, 0] - b[:n, 0]).max() < 2.0, "splitting the feed changed the trajectory"


def test_a_car_whose_feed_drops_out_keeps_the_distance_it_really_covered(tmp_path):
    """A car silent for a minute has still been driving.

    The gap is longer than half a lap at this speed, so wrapping alone would put it back where
    it was a few hundred metres ago and quietly lose two laps. The step is resolved from its
    known speed instead, and the total must match the car that never dropped out.
    """
    track = make(tmp_path, n=2)
    track.add(samples(10, 0, 60, speed_mps=50) + samples(11, 0, 60, speed_mps=50, phase=100))
    track.add(samples(10, 60, 120, speed_mps=50))  # car 11 goes quiet for a minute
    track.add(samples(10, 120, 180, speed_mps=50) + samples(11, 120, 180, speed_mps=50, phase=100))
    out = travelled(track, tmp_path)
    steady = out[-1, 0] - out[0, 0]
    dropped = out[-1, 1] - out[0, 1]
    assert dropped == pytest.approx(steady, rel=0.05), (
        f"the car that dropped out covered {dropped:.0f} m against {steady:.0f} m for the one that did not"
    )


def test_a_restart_does_not_write_a_second_race_onto_the_end_of_the_first(tmp_path):
    """Restarting the collector must start the progress file over, not extend it.

    The runner resets `fetched_to` to the session start on restart and refetches every position,
    so a kept file would hold the abandoned attempt followed by the new one while the manifest
    counted only the new rows. The API slices that file by byte offset, so the page would have
    served the *old* run's positions under the new run's manifest and said nothing. The runbook
    tells you to restart the collector after a crash, so this is the ordinary path, not an edge.
    """
    first = make(tmp_path, n=1)
    first.add(samples(10, 0, 120, speed_mps=50))
    first.write_manifest(1, "Test", 10)
    size = (tmp_path / "progress.bin").stat().st_size
    assert size > 0

    restarted = make(tmp_path, n=1)  # same directory, as a restart would be
    restarted.add(samples(10, 0, 120, speed_mps=50))
    out = travelled(restarted, tmp_path)
    assert (tmp_path / "progress.bin").stat().st_size == size
    assert len(out) == restarted.samples, "the file still holds rows from the abandoned run"


def test_a_sample_that_arrives_late_is_not_replayed(tmp_path):
    """Overlapping batches must not advance a car twice for the same movement."""
    track = make(tmp_path, n=1)
    track.add(samples(10, 0, 80, speed_mps=50))
    before = travelled(track, tmp_path)[-1, 0]
    track.add(samples(10, 40, 80, speed_mps=50))  # the same stretch again
    after = travelled(track, tmp_path)[-1, 0]
    assert after == pytest.approx(before, abs=1.0)


# ---------- nulls and the centre line ----------


def test_null_fixes_are_dropped(tmp_path):
    track = make(tmp_path, n=1)
    rows = samples(10, 0, 60, speed_mps=50)
    for i in range(0, len(rows), 7):
        rows[i]["x"], rows[i]["y"] = 0, 0  # the feed's null, not the middle of the track
    track.add(rows)
    out = travelled(track, tmp_path)
    steps = np.diff(out[:, 0])
    assert steps.min() > -0.5
    assert steps.max() < 50 / SAMPLE_HZ * 3


def test_a_circuit_with_no_artifact_has_no_centre_line(tmp_path):
    assert find_centreline(str(tmp_path), "Nowhere") is None
    assert find_centreline(str(tmp_path), None) is None


def test_the_manifest_reports_cars_that_have_sent_nothing(tmp_path):
    track = make(tmp_path, n=2)
    track.add(samples(10, 0, 60, speed_mps=50))  # only car 10 reports
    track.write_manifest(1, "Test", 10)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert [d["code"] for d in manifest["missingDrivers"]] == ["D1"]
