"""Project live car positions onto a track, incrementally, into the replay's own artifact format.

    Output: {ARTIFACT_ROOT}/live/{session_key}/{manifest.json, progress.bin}

The replay builder does this for a finished race in one pass. Live, the positions arrive a batch
at a time and the browser must be able to read what exists so far, so the work is the same but
the state is kept between batches: the 4 Hz grid is filled as samples arrive and appended to the
binary, never rewritten. The output is byte-for-byte the format `TrackMap` already reads, so the
live page reuses the replay's rendering rather than growing a second one.

The centre line is not fitted live. Fitting needs a clean fast lap, which does not exist in the
first ten minutes of a race - exactly when a viewer is watching. Instead it is taken from a
replay artifact already built at the same circuit (`circuit` in the manifest). Mexico and
Interlagos both have one from 2024. If no artifact matches, the track view is simply unavailable
and the timing tower carries the session on its own; a guessed shape would be worse than none.

Lateral position is still not measured - see ADR-013. This only ever computes distance along the
fitted line.
"""

import json
import os
import time
from datetime import datetime

import numpy as np

SAMPLE_HZ = 4.0
UNITS_PER_M = 10.0  # OpenF1 positions are in decimetres
# How far behind the newest sample the grid is allowed to be written. A car's samples can arrive
# slightly out of order, so the tail is held back until it is certainly complete.
SETTLE_S = 2.0
# Beyond this gap between a car's samples, the step between them can no longer be resolved by
# wrapping alone: at racing speed a car covers more than half a lap, and "shortest way round"
# then guesses wrong. Past it the step is chosen using the car's last known speed instead.
MAX_WRAP_GAP_S = 8.0


def parse_time(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def find_centreline(artifact_root: str, circuit: str | None) -> dict | None:
    """A replay manifest already built at this circuit, newest first."""
    if not circuit:
        return None
    root = os.path.join(artifact_root, "replay-tracks")
    if not os.path.isdir(root):
        return None
    best, best_key = None, None
    for name in os.listdir(root):
        path = os.path.join(root, name, "manifest.json")
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        if (manifest.get("circuit") or "").strip().lower() != circuit.strip().lower():
            continue
        key = (manifest.get("season", 0), manifest.get("round", 0))
        if best_key is None or key > best_key:
            best, best_key = manifest, key
    return best


class LiveTrack:
    """Accumulates car positions into a growing progress file.

    One scalar per car per 4 Hz sample - distance travelled along the fitted centre line - packed
    sample-major so a time window is a contiguous byte range. That layout is what lets the API
    serve only the part of the session that has happened (ADR-002), and it is also the only
    layout that can be appended to, since each new sample adds one row across all cars.
    """

    def __init__(self, out_dir: str, centreline_manifest: dict, drivers: list[dict], t0: datetime):
        self.out_dir = out_dir
        self.t0 = t0
        self.points = np.array(centreline_manifest["centreline"], dtype=float)
        self.length = float(centreline_manifest["trackLengthM"])
        self.arc = np.linspace(0, self.length, len(self.points), endpoint=False)
        self.circuit = centreline_manifest.get("circuit")

        self.drivers = drivers
        self.index = {int(d["driverNumber"]): i for i, d in enumerate(drivers)}
        self.cars = len(drivers)

        self.samples = 0  # grid rows written so far
        # Per-car running state. Each car is advanced strictly forward through its own samples
        # and never re-reads one, so a batch boundary cannot double-count or rewind it.
        self.travelled = np.zeros(self.cars)  # cumulative distance, metres
        self.started = np.zeros(self.cars, dtype=bool)
        self.last_arc = np.zeros(self.cars)  # where on the lap the car was last seen
        self.last_t = np.full(self.cars, -np.inf)  # race time of that sample
        # Recent (race time, distance travelled) points per car. The grid is interpolated over
        # these, so there is always a point on either side of every row being written; keeping
        # only the newest point would leave the rows between the last write and it unsupported,
        # which is what produced a 90 m step at every batch boundary.
        self.history: dict[int, list[tuple[float, float]]] = {}
        self.speed = np.zeros(self.cars)  # metres per second, for resolving long gaps
        self.pending: dict[int, list[tuple[float, float, float]]] = {}  # car -> [(t, x, y)]
        self.start_dm: list[int | None] = [None] * self.cars

        os.makedirs(out_dir, exist_ok=True)
        self.blob_path = os.path.join(out_dir, "progress.bin")
        # Truncated, not appended to. A restarted collector refetches positions from t0 - the
        # runner resets `fetched_to` to the session start - so a kept file would have the whole
        # session written onto the end of the previous attempt, while the manifest counted only
        # the new rows. The API slices that file by byte offset, so the page would then have
        # served the *old* run's positions under the new run's manifest, silently. The runbook
        # tells you to restart the collector after a crash, which is how this would have been met.
        open(self.blob_path, "wb").close()

    # ---------- projection ----------

    def _nearest_arc(self, points: np.ndarray) -> np.ndarray:
        found = np.empty(len(points))
        for start in range(0, len(points), 1024):
            chunk = points[start : start + 1024]
            dx = chunk[:, 0, None] - self.points[None, :, 0]
            dy = chunk[:, 1, None] - self.points[None, :, 1]
            found[start : start + 1024] = self.arc[np.argmin(dx * dx + dy * dy, axis=1)]
        return found

    def add(self, rows: list[dict]) -> int:
        """Take a batch of raw location rows. Returns how many grid samples were written."""
        for row in rows:
            number = row.get("driver_number")
            if number is None or int(number) not in self.index:
                continue
            x, y = row.get("x"), row.get("y")
            if not x and not y:  # (0,0) is the feed's null, not a place on the track
                continue
            stamp = parse_time(row.get("date"))
            if stamp is None:
                continue
            self.pending.setdefault(int(number), []).append(
                ((stamp - self.t0).total_seconds(), x / UNITS_PER_M, y / UNITS_PER_M)
            )
        return self._flush()

    def _flush(self) -> int:
        """Write every grid row that is now certainly complete.

        Each car's new samples are walked in time order and turned into cumulative distance: the
        step between consecutive samples is wrapped into [-L/2, +L/2], so crossing the
        start/finish line reads as a short step forward rather than a lap backwards. The result
        is appended to that car's history, and the output grid is interpolated over the history
        rather than over the new batch alone - a batch boundary is then just another pair of
        points, not a seam.
        """
        if not self.pending:
            return 0
        newest = max((times[-1][0] for times in self.pending.values() if times), default=None)
        if newest is None:
            return 0
        ready = int((newest - SETTLE_S) * SAMPLE_HZ)
        if ready <= self.samples:
            return 0

        count = ready - self.samples
        grid = np.arange(self.samples, ready) / SAMPLE_HZ
        block = np.zeros((count, self.cars), dtype=np.int64)
        half = self.length / 2

        for number, samples in list(self.pending.items()):
            car = self.index[number]
            fresh = sorted(s for s in samples if s[0] > self.last_t[car])
            self.pending[number] = []

            if fresh:
                arc = self._nearest_arc(np.array([[s[1], s[2]] for s in fresh]))
                if not self.started[car]:
                    self.started[car] = True
                    self.travelled[car] = float(arc[0])
                    self.last_arc[car] = float(arc[0])
                    self.start_dm[car] = int(round(arc[0] * UNITS_PER_M))
                    self.history[car] = [(fresh[0][0], float(arc[0]))]

                running, previous = self.travelled[car], self.last_arc[car]
                previous_t = self.last_t[car]
                points = self.history.setdefault(car, [])
                for (stamp, _x, _y), value in zip(fresh, arc, strict=True):
                    step = (value - previous + half) % self.length - half
                    gap = stamp - previous_t if np.isfinite(previous_t) else 0.0
                    if gap > MAX_WRAP_GAP_S and self.speed[car] > 0:
                        # The car may have covered whole laps unobserved. Pick the number of laps
                        # that best matches how fast it was going, instead of assuming the
                        # shortest way round - which would silently lose a lap each time.
                        expected = self.speed[car] * gap
                        step += round((expected - step) / self.length) * self.length
                    if gap > 0:
                        # A slow exponential average; one noisy pair must not move it much.
                        self.speed[car] = 0.8 * self.speed[car] + 0.2 * (step / gap) if self.speed[car] else step / gap
                    running += step
                    previous, previous_t = value, stamp
                    points.append((stamp, running))
                self.travelled[car] = running
                self.last_arc[car] = float(previous)
                self.last_t[car] = float(fresh[-1][0])

            points = self.history.get(car)
            if not points:
                # Never seen this car: hold it at zero rather than inventing a position.
                continue
            times = np.array([p[0] for p in points])
            values = np.array([p[1] for p in points])
            on_grid = np.interp(grid, times, values, left=values[0], right=values[-1])
            block[:, car] = np.round(on_grid * UNITS_PER_M).astype(np.int64)

            # Keep one point before the next grid row so the following batch still has a point
            # on each side; drop the rest.
            edge = ready / SAMPLE_HZ
            keep = [p for p in points if p[0] >= edge]
            older = [p for p in points if p[0] < edge]
            self.history[car] = ([older[-1]] if older else []) + keep

        self._append(block)
        self.samples = ready
        return count

    def _append(self, block: np.ndarray) -> None:
        """int16 deltas against the previous grid row, appended to the binary."""
        previous = self._last_row()
        deltas = np.diff(np.vstack([previous, block]), axis=0)
        packed = np.clip(deltas, -32768, 32767).astype("<i2")
        with open(self.blob_path, "ab") as handle:
            handle.write(packed.tobytes())
        self._cache_last = block[-1].copy()

    def _last_row(self) -> np.ndarray:
        if self.samples == 0:
            # The first row is the baseline the deltas are measured from; it is carried in the
            # manifest as startDm, exactly as the replay builder does.
            return np.array([[v if v is not None else 0 for v in self.start_dm]], dtype=np.int64)
        return getattr(self, "_cache_last", np.zeros(self.cars, dtype=np.int64)).reshape(1, -1)

    # ---------- the manifest ----------

    def write_manifest(self, session_key: int, event_name: str, total_laps: int) -> None:
        manifest = {
            "sessionKey": session_key,
            "eventName": event_name,
            "circuit": self.circuit,
            "live": True,
            "sampleHz": SAMPLE_HZ,
            "samples": self.samples,
            "durationS": round(self.samples / SAMPLE_HZ, 2),
            "t0": self.t0.isoformat(),
            "trackLengthM": round(self.length, 1),
            "totalLaps": total_laps,
            "cars": self.cars,
            "strideBytes": self.cars * 2,
            "units": "progress.bin is sample-major int16 deltas of distance travelled, in "
            "decimetres: sample i for car j is at byte (i * cars + j) * 2, added to startDm",
            "projection": "distance along a centre line fitted at this circuit from an earlier "
            "race; lateral position is NOT measured (ADR-013)",
            "centrelineFrom": f"{self.circuit}",
            "centreline": [[round(x, 1), round(y, 1)] for x, y in self.points],
            "drivers": [
                {**driver, "startDm": self.start_dm[i] if self.start_dm[i] is not None else 0}
                for i, driver in enumerate(self.drivers)
            ],
            "missingDrivers": [
                {"driverNumber": d["driverNumber"], "code": d.get("code"), "reason": "no position data yet"}
                for i, d in enumerate(self.drivers)
                if not self.started[i]
            ],
            "stoppages": [],
        }
        tmp = os.path.join(self.out_dir, "manifest.json.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle)
        # Atomic, so a reader never sees half a manifest. On Windows the move fails outright if
        # a reader has the file open, and the API polls it every few seconds, so retry rather
        # than lose the batch of samples this manifest was announcing.
        target = os.path.join(self.out_dir, "manifest.json")
        for attempt in range(5):
            try:
                os.replace(tmp, target)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.1)


def unpack(path: str, cars: int, start_dm: list[int]) -> np.ndarray:
    """Read a progress file back as metres travelled. For checks, not for serving."""
    raw = np.fromfile(path, dtype="<i2")
    if raw.size == 0:
        return np.zeros((0, cars))
    block = raw.reshape(-1, cars).astype(np.int64)
    return (np.array(start_dm) + np.cumsum(block, axis=0)) / UNITS_PER_M
