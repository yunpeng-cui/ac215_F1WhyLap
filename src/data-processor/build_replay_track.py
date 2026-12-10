"""Step 4: turn OpenF1 car position into a replay artifact the browser can animate.

    Output: {ARTIFACT_ROOT}/replay-tracks/{season}_{round:02d}/{manifest.json, progress.bin}

The raw feed is 3.79 Hz per car, which for a race is about 719,000 rows and 91 MB of JSON
(ADR-013). Three things shrink that to something a page can load, and the third is the one that
also makes the picture honest.

**One number per car per sample, not two.** OpenF1's `x`/`y` carry no usable lateral information:
measured over the 2025 Mexico City race, two cars level with each other through an overtake sit a
median of 0.09 m apart, and 55% of the time under 2 m - they are drawn on top of each other
(ADR-013). What the feed does support is *progress along the track*. So each car's position is
projected onto a fitted centre line and stored as distance travelled, a single scalar. The
browser turns it back into a point by looking it up on the centre line, and offsets cars laterally
by running order, which is a presentation choice rather than a false claim about the data.

**A fixed time grid.** The raw samples jitter around 3.79 Hz. Resampling to a fixed rate means the
file carries no timestamps at all: sample `i` is at `t0 + i / rate`.

**Monotonic deltas in int16.** Distance travelled only increases, so the lap boundary needs no
special case and successive differences are small and similar - about 175 decimetres per sample at
racing speed - which gzip compresses hard.

The centre line itself comes from the data: OpenF1 has no circuit geometry, and a shape fitted
from the telemetry is guaranteed to be in the same coordinate frame as the cars. It is taken from
one clean fast lap, resampled to a fixed step in arc length (raw samples bunch up in slow corners,
and a curve fitted to them wobbles exactly where people look), smoothed, and closed.
"""

import argparse
import gzip
import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data-collector"))

from openf1_client import OpenF1Client  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ARTIFACT_ROOT = os.getenv("WHYLAP_ARTIFACT_ROOT", os.path.join(REPO_ROOT, "data", "artifacts"))

SAMPLE_HZ = 4.0  # the feed runs at 3.79 Hz; 4 Hz is a round grid that does not invent detail
CENTRELINE_STEP_M = 5.0  # one centre-line point every 5 metres of track
SMOOTH_WINDOW = 9  # points, must be odd; ~45 m of track
UNITS_PER_M = 10.0  # OpenF1 positions are in decimetres (verified against Monaco's bounding box)


class UnbuildableSession(Exception):
    """This session does not carry enough position data to build a replay track from.

    An ordinary Exception, and emphatically not `SystemExit`, which is what these four refusals
    used to raise. `build` is a library function as much as a CLI: `backfill_replay_assets`
    imports it and wraps every race in `except Exception` precisely so that one unusable session
    cannot take the rest of the season with it. `SystemExit` derives from BaseException, so that
    handler never saw these, and on 2026-11-12 a single bad race - 2026 round 1, whose fastest
    lap carries no position samples at all - killed the 2025 and 2026 runs outright. Both died
    before the publish step, so 44 races of completed work went with them: exactly the loss that
    publishing before reporting failures was introduced to prevent.

    The CLI below turns this back into a non-zero exit, which is the only place that belongs.
    """


def parse_time(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


# ---------- fetching, with a cache so re-runs are free ----------


def fetch(client: OpenF1Client, session_key: int, cache_dir: str) -> dict:
    """Location for every car, plus laps and drivers. Cached as JSON: a race is ~90 MB of it."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"session_{session_key}.json")
    if os.path.exists(path):
        print(f"  using cached {path}")
        with open(path, encoding="utf-8") as handle:
            cached = json.load(handle)
        # Top up a cache written before a table was added, rather than refetch ~100 MB of
        # positions to pick up a few kilobytes of pit stops.
        missing = [name for name in ("pit", "session") if name not in cached]
        for name in missing:
            if name == "session":
                rows = client.get("sessions", allow_missing=True, session_key=session_key)
                cached[name] = rows[0] if rows else {}
                print(f"  cache had no session row; fetched {cached[name].get('circuit_short_name')}")
            else:
                cached[name] = client.get(name, allow_missing=True, session_key=session_key)
                print(f"  cache had no {name}; fetched {len(cached[name])} rows")
        if missing:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(cached, handle)
        return cached

    sessions = client.get("sessions", allow_missing=True, session_key=session_key)
    drivers = client.get("drivers", session_key=session_key)
    laps = client.get("laps", session_key=session_key)
    pits = client.get("pit", allow_missing=True, session_key=session_key)
    numbers = sorted({int(d["driver_number"]) for d in drivers})
    location = {}
    for number in numbers:
        rows = client.get("location", allow_missing=True, session_key=session_key, driver_number=number)
        # (0,0) is the feed's null, not a position on the track.
        location[str(number)] = [[r["date"], r["x"], r["y"]] for r in rows if (r.get("x") or r.get("y"))]
        print(f"  car {number}: {len(location[str(number)])} samples", flush=True)
    payload = {
        "drivers": drivers,
        "laps": laps,
        "pit": pits,
        "location": location,
        "session": sessions[0] if sessions else {},
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return payload


# ---------- the centre line ----------


def clean_laps_fastest_first(laps: list[dict]) -> list[dict]:
    """Laps that are not out-laps, quickest first: the cleanest single traces of the circuit."""
    usable = [
        lap
        for lap in laps
        if lap.get("lap_duration") and not lap.get("is_pit_out_lap") and parse_time(lap.get("date_start"))
    ]
    return sorted(usable, key=lambda lap: lap["lap_duration"])


def fastest_clean_lap(laps: list[dict]) -> dict | None:
    """The quickest lap that is not an out-lap."""
    ordered = clean_laps_fastest_first(laps)
    return ordered[0] if ordered else None


# How many of the next-fastest laps to try when the fastest has no position trace. OpenF1 sometimes
# has no location samples for the car that set it (2026 Monaco: zero), while the next lap, a tenth
# slower, has a full trace of the same circuit.
CENTRELINE_CANDIDATES = 20


def resample_by_arc_length(points: np.ndarray, step_m: float) -> np.ndarray:
    """Re-space a polyline so successive points are `step_m` apart along it.

    Raw samples are dense in slow corners and sparse on straights, which makes any smoothing
    stronger in the corners - exactly where the shape matters.
    """
    deltas = np.diff(points, axis=0)
    seg = np.hypot(deltas[:, 0], deltas[:, 1])
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = arc[-1]
    if total <= 0:
        return points
    wanted = np.arange(0, total, step_m)
    return np.column_stack([np.interp(wanted, arc, points[:, 0]), np.interp(wanted, arc, points[:, 1])])


def smooth_closed(points: np.ndarray, window: int) -> np.ndarray:
    """Moving average that wraps around, so the start/finish join has no kink."""
    if window < 3 or len(points) < window:
        return points
    kernel = np.ones(window) / window
    padded = np.vstack([points[-window:], points, points[:window]])
    smoothed = np.column_stack(
        [np.convolve(padded[:, 0], kernel, mode="same"), np.convolve(padded[:, 1], kernel, mode="same")]
    )
    return smoothed[window : window + len(points)]


def build_centreline(location: dict, laps: list[dict], step_m: float) -> np.ndarray:
    """Fit the track shape from one clean fast lap, in metres."""
    candidates = clean_laps_fastest_first(laps)[:CENTRELINE_CANDIDATES]
    if not candidates:
        raise UnbuildableSession("no usable lap to fit a centre line from")
    tried = []
    for lap in candidates:
        number = str(int(lap["driver_number"]))
        start = parse_time(lap["date_start"])
        end = start + timedelta(seconds=float(lap["lap_duration"]))
        rows = [r for r in location.get(number, []) if start <= parse_time(r[0]) <= end]
        if len(rows) >= 50:
            break
        tried.append(len(rows))
    else:
        raise UnbuildableSession(
            f"none of the {len(candidates)} fastest clean laps has 50 position samples "
            f"(most: {max(tried)}); cannot fit a centre line"
        )
    if tried:
        print(f"  the {len(tried)} faster lap(s) had too few position samples ({tried}); using the next one")
    print(f"  centre line from car {number} lap {lap['lap_number']} ({lap['lap_duration']:.3f}s), {len(rows)} samples")

    points = np.array([[r[1], r[2]] for r in rows], dtype=float) / UNITS_PER_M
    # Close the loop before resampling: the car does not finish exactly where it started, and a
    # gap there would leave the fitted shape open.
    points = np.vstack([points, points[:1]])
    points = resample_by_arc_length(points, step_m)
    return smooth_closed(points, SMOOTH_WINDOW)


def arc_lengths(centreline: np.ndarray) -> tuple[np.ndarray, float]:
    deltas = np.diff(np.vstack([centreline, centreline[:1]]), axis=0)
    seg = np.hypot(deltas[:, 0], deltas[:, 1])
    return np.concatenate([[0.0], np.cumsum(seg)[:-1]]), float(seg.sum())


# ---------- projecting cars onto it ----------


def project(points: np.ndarray, centreline: np.ndarray, arc: np.ndarray, length: float) -> np.ndarray:
    """Distance along the track for each point, unwrapped so it only ever increases.

    Nearest-point search in chunks: a race is ~23,000 samples per car against ~900 centre-line
    points, and doing it in one array would allocate gigabytes.
    """
    found = np.empty(len(points))
    for start in range(0, len(points), 2048):
        chunk = points[start : start + 2048]
        dx = chunk[:, 0, None] - centreline[None, :, 0]
        dy = chunk[:, 1, None] - centreline[None, :, 1]
        found[start : start + 2048] = arc[np.argmin(dx * dx + dy * dy, axis=1)]
    # A step backwards of more than half the lap is the start/finish line, not the car reversing.
    steps = np.diff(found)
    steps[steps < -length / 2] += length
    steps[steps > length / 2] -= length
    return np.concatenate([[found[0]], found[0] + np.cumsum(steps)])


def resample_to_grid(times: np.ndarray, values: np.ndarray, t0: float, count: int, rate: float) -> np.ndarray:
    grid = t0 + np.arange(count) / rate
    return np.interp(grid, times, values, left=values[0], right=values[-1])


# ---------- the artifact ----------


def encode(columns: list[np.ndarray]) -> tuple[bytes, list[int]]:
    """Pack every car's distance travelled into one sample-major int16 delta block.

    Sample-major, not car-major, so that a time window is a contiguous byte range: sample `i`
    begins at `i * cars * 2`. That is what lets the API serve only the part of the race that has
    already happened (ADR-002) - a car-major file would hand the browser every car's finishing
    position the moment it loaded. It is also the shape the live path needs, where the rest of
    the race does not exist yet.

    Returns the block and each car's starting value, which goes in the manifest.
    """
    scaled = [np.round(series * UNITS_PER_M).astype(np.int64) for series in columns]
    deltas = [np.diff(np.concatenate([[s[0]], s])) for s in scaled]
    block = np.clip(np.column_stack(deltas), -32768, 32767).astype("<i2")
    return block.tobytes(), [int(s[0]) for s in scaled]


def find_stoppages(columns: list[np.ndarray], min_minutes: float = 2.0) -> list[tuple[int, int]]:
    """Stretches where no car moves: a red flag, which the replay should be able to skip.

    São Paulo 2024 is stopped for over an hour of its 2h08 - watching that in real time is not
    what a replay is for, but silently cutting it would misstate how long the race took.
    """
    if not columns:
        return []
    moving = np.zeros(len(columns[0]), dtype=bool)
    for series in columns:
        step = np.abs(np.diff(series, prepend=series[0]))
        moving |= step > 1.0  # metres per sample; a parked car still jitters by centimetres
    # One car twitching on the grid splits a single stoppage into several, so close any gap
    # shorter than a minute before measuring how long each one lasted.
    raw, start = [], None
    for index, active in enumerate(list(moving) + [True]):
        if not active and start is None:
            start = index
        elif active and start is not None:
            raw.append((start, index))
            start = None
    merged: list[list[int]] = []
    for first, last in raw:
        if merged and (first - merged[-1][1]) / SAMPLE_HZ < 60:
            merged[-1][1] = last
        else:
            merged.append([first, last])
    return [(a, b) for a, b in merged if (b - a) / SAMPLE_HZ >= min_minutes * 60]


MAX_CLOCK_SPREAD_S = 2.0  # how far apart the two sources' clocks may disagree across shared laps


def laps_from_fastf1(path: str, openf1_laps: list[dict]) -> list[dict]:
    """OpenF1-shaped lap records built from a FastF1 lap table, on OpenF1's clock.

    For a race whose OpenF1 lap timing has holes (2025 Miami: no start time for lap 1, nothing for
    laps 2-24) while its car positions are complete. FastF1 has every lap, but only as seconds since
    the session started (`LapStartTime`); the offset to wall-clock time is taken from the laps both
    sources have, and refused unless every one of them agrees on it within MAX_CLOCK_SPREAD_S.
    """
    import pandas as pd  # noqa: PLC0415 - only this path needs it

    fastf1 = pd.read_parquet(path)
    fastf1 = fastf1.dropna(subset=["LapStartTime", "LapNumber", "DriverNumber"])
    fastf1["driver_number"] = fastf1["DriverNumber"].astype(int)
    fastf1["lap_number"] = fastf1["LapNumber"].astype(int)
    openf1 = pd.DataFrame([lap for lap in openf1_laps if lap.get("date_start")])
    shared = openf1.merge(fastf1, on=["driver_number", "lap_number"])
    if shared.empty:
        raise UnbuildableSession("no lap is in both OpenF1 and FastF1; cannot put FastF1's laps on a clock")
    offsets = pd.to_datetime(shared["date_start"], utc=True, format="mixed") - pd.to_timedelta(
        shared["LapStartTime"], unit="s"
    )
    spread = (offsets.max() - offsets.min()).total_seconds()
    if spread > MAX_CLOCK_SPREAD_S:
        raise UnbuildableSession(f"OpenF1 and FastF1 lap clocks disagree by {spread:.1f}s across {len(shared)} laps")
    origin = offsets.median()
    print(f"  laps from FastF1 ({len(fastf1)}), clock from {len(shared)} shared laps (spread {spread:.2f}s)")
    return [
        {
            "driver_number": int(row.driver_number),
            "lap_number": int(row.lap_number),
            "date_start": (origin + pd.to_timedelta(row.LapStartTime, unit="s")).isoformat(),
            "lap_duration": float(row.LapTime) if pd.notna(row.LapTime) else None,
            "is_pit_out_lap": bool(pd.notna(row.PitOutTime)) if "PitOutTime" in fastf1 else False,
        }
        for row in fastf1.itertuples(index=False)
    ]


def build(
    session_key: int, season: int, rnd: int, out_root: str, cache_dir: str, fastf1_laps: str | None = None
) -> str:
    with OpenF1Client() as client:
        data = fetch(client, session_key, cache_dir)
    laps, drivers, location = data["laps"], data["drivers"], data["location"]
    if fastf1_laps:
        laps = laps_from_fastf1(fastf1_laps, laps)
    pits = data.get("pit", [])

    centreline = build_centreline(location, laps, CENTRELINE_STEP_M)
    arc, length = arc_lengths(centreline)
    print(f"  centre line: {len(centreline)} points, {length:.0f} m lap")

    # Race time starts when the leader begins lap 1; everything is expressed against that.
    starts = [parse_time(lap.get("date_start")) for lap in laps if lap.get("lap_number") == 1]
    starts = [s for s in starts if s]
    if not starts:
        raise UnbuildableSession("no lap 1 in this session; cannot anchor the replay clock")
    t0 = min(starts)
    ends = [
        parse_time(lap["date_start"]) + timedelta(seconds=float(lap["lap_duration"]))
        for lap in laps
        if lap.get("date_start") and lap.get("lap_duration")
    ]
    duration = (max(ends) - t0).total_seconds()
    count = int(duration * SAMPLE_HZ) + 1
    print(f"  race time: {duration:.0f}s -> {count} samples per car at {SAMPLE_HZ:g} Hz")

    by_number = {int(d["driver_number"]): d for d in drivers}
    columns, meta, missing = [], [], []
    for number in sorted(by_number):
        rows = location.get(str(number), [])
        stamps = np.array([(parse_time(r[0]) - t0).total_seconds() for r in rows]) if rows else np.array([])
        keep = (stamps >= -60) & (stamps <= duration + 60) if len(stamps) else np.array([], dtype=bool)
        rows_in, stamps = [r for r, k in zip(rows, keep, strict=True) if k], stamps[keep] if len(stamps) else stamps
        if len(rows_in) < 100:
            # Not a bug to fix here: OpenF1 simply has no race-time position for this car. Record
            # it so the replay can say a car is absent rather than quietly showing a short grid.
            reason = "no position data at all" if not rows else "position feed stops before the race"
            missing.append(
                {
                    "driverNumber": number,
                    "code": by_number[number].get("name_acronym"),
                    "samplesInWindow": len(rows_in),
                    "samplesTotal": len(rows),
                    "reason": reason,
                }
            )
            print(f"  car {number}: {len(rows_in)} samples in the race window - {reason}, skipped")
            continue
        points = np.array([[r[1], r[2]] for r in rows_in], dtype=float) / UNITS_PER_M
        travelled = project(points, centreline, arc, length)
        columns.append(resample_to_grid(stamps, travelled, 0.0, count, SAMPLE_HZ))
        driver = by_number[number]
        meta.append(
            {
                "driverNumber": number,
                "code": driver.get("name_acronym"),
                "name": driver.get("full_name"),
                "team": driver.get("team_name"),
                "colour": f"#{driver.get('team_colour')}" if driver.get("team_colour") else None,
                "countryCode": driver.get("country_code"),
                # Official portrait, used for the hover card. The page falls back to a
                # coloured badge when it does not load, so a dead link costs nothing.
                "headshot": driver.get("headshot_url"),
            }
        )
    if not columns:
        raise UnbuildableSession("no car had enough position data to build a replay")
    block, starts = encode(columns)
    for entry, start in zip(meta, starts, strict=True):
        entry["startDm"] = start

    out_dir = os.path.join(out_root, "replay-tracks", f"{season}_{rnd:02d}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "progress.bin"), "wb") as handle:
        handle.write(block)

    stoppages = find_stoppages(columns)
    for first, last in stoppages:
        print(
            f"  field stationary from {first / SAMPLE_HZ:.0f}s to {last / SAMPLE_HZ:.0f}s "
            f"({(last - first) / SAMPLE_HZ / 60:.0f} min) - red flag"
        )

    # Lap boundaries per driver, so the probability curve can step where that driver crossed the
    # line rather than at some shared instant (ADR-013).
    lap_times: dict[str, list] = {}
    for lap in laps:
        stamp = parse_time(lap.get("date_start"))
        if stamp is None or lap.get("lap_number") is None:
            continue
        lap_times.setdefault(str(int(lap["driver_number"])), []).append(
            [int(lap["lap_number"]), round((stamp - t0).total_seconds(), 2)]
        )
    for series in lap_times.values():
        series.sort()

    # Pit stops, in race time. The API serves these sliced like the positions, so a stop that
    # has not happened yet never reaches the browser.
    events = []
    for stop in pits:
        stamp = parse_time(stop.get("date"))
        if stamp is None or stop.get("driver_number") is None:
            continue
        events.append(
            {
                "type": "pit",
                "atS": round((stamp - t0).total_seconds(), 2),
                "driverNumber": int(stop["driver_number"]),
                "lap": stop.get("lap_number"),
                "durationS": stop.get("pit_duration"),
            }
        )
    events.sort(key=lambda e: e["atS"])
    print(f"  {len(events)} pit stops")

    manifest = {
        "season": season,
        "round": rnd,
        "sessionKey": session_key,
        # The circuit key is what lets a live session reuse a centre line already
        # fitted at the same track, instead of waiting for a clean lap to fit one.
        "circuit": (data.get("session") or {}).get("circuit_short_name"),
        "country": (data.get("session") or {}).get("country_name"),
        "sampleHz": SAMPLE_HZ,
        "samples": count,
        "durationS": round(duration, 2),
        "t0": t0.isoformat(),
        "trackLengthM": round(length, 1),
        "cars": len(meta),
        "strideBytes": len(meta) * 2,
        "units": "progress.bin is sample-major int16 deltas of distance travelled, in decimetres: "
        "sample i for car j is at byte (i * cars + j) * 2, added to that car's startDm",
        "projection": "distance along a centre line fitted from the fastest clean lap; "
        "lateral position is NOT measured (ADR-013)",
        "centreline": [[round(x, 1), round(y, 1)] for x, y in centreline],
        "drivers": meta,
        "missingDrivers": missing,
        "stoppages": [{"fromS": round(a / SAMPLE_HZ, 1), "toS": round(b / SAMPLE_HZ, 1)} for a, b in stoppages],
        "events": events,
        "lapStarts": lap_times,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle)

    packed = len(gzip.compress(block, 9))
    print(f"\n  {len(meta)} cars, progress.bin {len(block) / 1024:.0f} KB ({packed / 1024:.0f} KB gzipped)")
    print(f"  manifest.json {os.path.getsize(os.path.join(out_dir, 'manifest.json')) / 1024:.0f} KB")
    print(f"  -> {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a replay track artifact from OpenF1 position data.")
    parser.add_argument("--session-key", type=int, required=True)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--out", default=ARTIFACT_ROOT)
    parser.add_argument("--cache", default=os.path.join(REPO_ROOT, ".cache", "openf1"))
    parser.add_argument(
        "--fastf1-laps",
        default=None,
        help="FastF1 laps parquet to take lap timing from, for a session whose OpenF1 laps have holes",
    )
    args = parser.parse_args()
    # Run directly, an unusable session is a non-zero exit with the reason on stderr. Imported,
    # it is an exception the caller decides what to do with.
    try:
        build(args.session_key, args.season, args.round, args.out, args.cache, args.fastf1_laps)
    except UnbuildableSession as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
