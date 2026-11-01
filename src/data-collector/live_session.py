"""Step 2: follow one session while it is running, instead of collecting it once it is over.

    Output: {DATA_ROOT}/live/{session_key}.db, a SQLite accumulator

`collect_openf1.py` fetches a finished session, builds seven tables and exits. That shape cannot
serve a race in progress: rows arrive over two hours, a lap row is revised as its final sector
lands, and a dropped connection must not cost the laps already collected. This module keeps the
same seven endpoints but accumulates them, so that at any moment the store holds "the race so
far" and the processor can be run over it (ADR-012).

Three things make that work.

**A cursor per endpoint, not one for the session.** OpenF1 does not timestamp every table the same
way. `laps` orders its rows by `date_start`; most others use `date`; `stints` and `drivers` carry
no timestamp at all and are small enough (59 and 20 rows for a whole race) to refetch each poll.
The cursor is also rewound by CURSOR_OVERLAP_S on every poll, because rows do not always arrive in
timestamp order and a strict `>` would step over one that landed late.

**Last write wins, keyed by what identifies the row.** A lap is published more than once - sector
1, then sector 2, then the completed lap with `lap_duration` - so the store is keyed on
`(driver_number, lap_number)` and the newest version replaces the older. That same rule absorbs
the duplicate rows the cursor overlap deliberately refetches. It is why this is SQLite and not
appended Parquet: a Parquet file cannot be revised in place.

**A lap counts as run when it has a duration.** Sector times appear while the car is still on the
lap, so the presence of a row means nothing on its own; `lap_duration` is what says the car
crossed the line.

Rehearsal matters more than elegance here. OpenF1 serves live and historical data through the same
endpoints with the same filters, so `--replay` points this module at a race that finished months
ago and feeds it out against a simulated clock. That path is the one that can be debugged on a
Tuesday; the live path differs only in which clock it reads.
"""

import argparse
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone

from openf1_client import OpenF1Client, OpenF1Error

DATA_ROOT = os.getenv("DATA_ROOT", "/data")
POLL_INTERVAL_S = float(os.getenv("LIVE_POLL_INTERVAL_S", "15"))
# Rewind every cursor by this much before asking again. Rows are not guaranteed to arrive in
# timestamp order, and a row that lands late would otherwise be stepped over and never seen.
# Duplicates are free: the store overwrites by key.
CURSOR_OVERLAP_S = 30.0
# How long a lap row stays unfinished: it appears when the lap starts and is completed when the
# car crosses the line, so the window has to cover the slowest lap anyone might run plus the lag
# before OpenF1 publishes it. Five minutes covers a pit lap, a safety car lap and a red flag out
# lap with room to spare, and costs about ninety refetched rows a poll - rows the store absorbs
# by key anyway, because last write wins.
LAP_REVISION_S = 300.0
# OpenF1 serves a session as live from 30 minutes before it starts until 30 minutes after it ends.
LIVE_MARGIN = timedelta(minutes=30)


class Endpoint:
    """One OpenF1 table: how to page through it, and what makes a row unique."""

    def __init__(self, name: str, time_field: str | None, key: tuple[str, ...], overlap_s: float = CURSOR_OVERLAP_S):
        self.name = name
        self.time_field = time_field  # None -> no timestamp, refetch the whole table each poll
        self.key = key
        # How far to rewind the cursor each poll. The default covers rows that simply arrive out
        # of order. A table whose rows are *revised* after they first appear needs a window wider
        # than the revision takes, or the cursor walks past a row before its final version exists
        # and the first version is kept for ever.
        self.overlap_s = overlap_s

    def row_key(self, row: dict) -> str:
        return "|".join("" if row.get(k) is None else str(row[k]) for k in self.key)


# The seven tables the in-race processor consumes, plus `intervals`, which is not a model feature
# but is the only source of a gap that is current between lap boundaries (ADR-012 rejects feeding
# it to the model; it is collected for display and for diagnosing the live path).
ENDPOINTS = [
    Endpoint("drivers", None, ("driver_number",)),
    # `laps` is filtered on `date_start`, which is when the lap *began* - but the row is not
    # finished until the car crosses the line, and `lap_duration` is written then. A Mexico lap
    # is about 80 s, an in-lap or a safety car lap far longer, so a 30 s rewind guarantees the
    # cursor has passed the row before its duration exists: the null version is stored and never
    # looked at again. Measured live at Mexico FP1 2026-10-30 - OpenF1 held 78 laps with
    # durations while our store held 0, after ten minutes of running.
    #
    # No rehearsal could have caught this. Replaying a finished session refetches rows that were
    # completed long ago, so every row arrives final on the first read.
    Endpoint("laps", "date_start", ("driver_number", "lap_number"), overlap_s=LAP_REVISION_S),
    Endpoint("stints", None, ("driver_number", "stint_number")),
    Endpoint("pit", "date", ("driver_number", "lap_number", "date")),
    Endpoint("position", "date", ("driver_number", "date")),
    Endpoint("intervals", "date", ("driver_number", "date")),
    Endpoint("race_control", "date", ("date", "category", "message")),
    Endpoint("weather", "date", ("date",)),
]

# `location` is deliberately not in that list. Asked for without a date window it answers with
# nothing (measured: 0 rows for a whole session), so it cannot ride the generic cursor, which
# starts unfiltered. It is fetched in explicit windows instead - see `location_window` - which is
# also the cheap way to get it: one request returns the entire field for a span of time, 60 s of
# all twenty cars being 4,520 rows in a single call.
BY_NAME = {e.name: e for e in ENDPOINTS}


def api_time(moment: datetime) -> str:
    """OpenF1 wants a naive-looking UTC stamp: `2025-05-25T13:30:00`, no offset suffix."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def parse_time(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


# ---------- the store ----------


class SessionStore:
    """Every row seen so far for one session, keyed so that a re-sent row replaces the old one."""

    def __init__(self, path: str, session_key: int):
        self.session_key = session_key
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")  # survives a kill mid-write
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS rows ("
            " endpoint TEXT NOT NULL, key TEXT NOT NULL, ts TEXT, payload TEXT NOT NULL,"
            " PRIMARY KEY (endpoint, key))"
        )
        self.db.execute("CREATE TABLE IF NOT EXISTS cursors (endpoint TEXT PRIMARY KEY, ts TEXT)")
        self.db.execute("CREATE INDEX IF NOT EXISTS rows_endpoint_ts ON rows (endpoint, ts)")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def upsert(self, endpoint: Endpoint, rows: list[dict]) -> int:
        """Write rows, replacing any already held under the same key. Returns rows written."""
        if not rows:
            return 0
        payload = [
            (
                endpoint.name,
                endpoint.row_key(r),
                None if endpoint.time_field is None else r.get(endpoint.time_field),
                json.dumps(r, separators=(",", ":")),
            )
            for r in rows
        ]
        self.db.executemany("INSERT OR REPLACE INTO rows VALUES (?,?,?,?)", payload)
        self.db.commit()
        return len(payload)

    def drain(self, endpoint_name: str) -> list[dict]:
        """Take every row of one endpoint and delete it, in a single transaction.

        For `location`, which arrives at 3.79 Hz per car. Keeping a race's worth would make the
        accumulator about 90 MB and every read would load all of it; the runner consumes each
        batch into the track artifact instead, which is the form the browser wants anyway.
        The cursor is untouched, so draining never causes a refetch.
        """
        with self.db:
            cur = self.db.execute("SELECT payload FROM rows WHERE endpoint=?", (endpoint_name,))
            out = [json.loads(p) for (p,) in cur]
            self.db.execute("DELETE FROM rows WHERE endpoint=?", (endpoint_name,))
        return out

    def rows(self, endpoint_name: str) -> list[dict]:
        cur = self.db.execute("SELECT payload FROM rows WHERE endpoint=?", (endpoint_name,))
        return [json.loads(p) for (p,) in cur]

    def count(self, endpoint_name: str) -> int:
        (n,) = self.db.execute("SELECT COUNT(*) FROM rows WHERE endpoint=?", (endpoint_name,)).fetchone()
        return int(n)

    def get_cursor(self, endpoint_name: str) -> datetime | None:
        row = self.db.execute("SELECT ts FROM cursors WHERE endpoint=?", (endpoint_name,)).fetchone()
        return parse_time(row[0]) if row and row[0] else None

    def set_cursor(self, endpoint_name: str, moment: datetime) -> None:
        self.db.execute("INSERT OR REPLACE INTO cursors VALUES (?,?)", (endpoint_name, moment.isoformat()))
        self.db.commit()

    def advance_cursor(self, endpoint: Endpoint, rows: list[dict]) -> None:
        """Move the cursor to the newest timestamp seen, so the next poll starts from there."""
        if endpoint.time_field is None or not rows:
            return
        stamps = [parse_time(r.get(endpoint.time_field)) for r in rows]
        newest = max((s for s in stamps if s is not None), default=None)
        if newest is not None:
            self.set_cursor(endpoint.name, newest)

    # ---------- what the processor and the UI ask ----------

    def completed_laps(self) -> dict[int, int]:
        """Highest lap each car has actually finished. A row without `lap_duration` is in progress."""
        done: dict[int, int] = {}
        for row in self.rows("laps"):
            if row.get("lap_duration") is None:
                continue
            number, lap = row.get("driver_number"), row.get("lap_number")
            if number is None or lap is None:
                continue
            done[int(number)] = max(done.get(int(number), 0), int(lap))
        return done

    def leader_lap(self) -> int:
        """The furthest any car has got. This is the lap a snapshot is keyed on (ADR-012)."""
        return max(self.completed_laps().values(), default=0)


# ---------- the sources ----------


class RestPoller:
    """Ask OpenF1 for whatever is new. Works unchanged on a live session and a finished one."""

    def __init__(self, client: OpenF1Client, session_key: int, store: SessionStore, verbose: bool = False):
        self.client = client
        self.session_key = session_key
        self.store = store
        self.verbose = verbose

    def _filters(self, endpoint: Endpoint) -> list[str]:
        if endpoint.time_field is None:
            return []
        cursor = self.store.get_cursor(endpoint.name)
        if cursor is None:
            return []
        since = cursor - timedelta(seconds=endpoint.overlap_s)
        return [f"{endpoint.time_field}>={api_time(since)}"]

    def poll(self) -> dict[str, int]:
        """One pass over every endpoint. Returns rows written per endpoint."""
        written: dict[str, int] = {}
        for endpoint in ENDPOINTS:
            try:
                rows = self.client.get(
                    endpoint.name,
                    allow_missing=True,
                    filters=self._filters(endpoint) or None,
                    session_key=self.session_key,
                )
            except OpenF1Error as exc:
                # One endpoint failing must not end the session. The next poll asks again from the
                # same cursor, so nothing is lost as long as the process keeps running.
                if self.verbose:
                    print(f"  [live] {endpoint.name}: {exc}", flush=True)
                written[endpoint.name] = 0
                continue
            written[endpoint.name] = self.store.upsert(endpoint, rows)
            self.store.advance_cursor(endpoint, rows)
        return written


class ReplayPoller:
    """Feed a finished session out against a simulated clock, so the live path can be rehearsed.

    Everything downstream of `poll()` cannot tell this from `RestPoller`, which is the point: the
    accumulator, the lap-closed rule and the processor are exercised exactly as they will be on
    Sunday, on a race whose answers are already known.
    """

    def __init__(
        self,
        client: OpenF1Client,
        session_key: int,
        store: SessionStore,
        speed: float = 60.0,
        verbose: bool = False,
    ):
        self.store = store
        self.speed = speed
        self.verbose = verbose
        # Each timestamped table is sorted once by the moment its row would reach a live client,
        # and a pointer walks it. Re-filtering 28,000 interval rows on every poll would otherwise
        # dominate the replay, and would report a cumulative count where a live poll reports new
        # rows only.
        self.queued: dict[str, list[tuple[datetime, dict]]] = {}
        self.at: dict[str, int] = {}
        self.untimed: dict[str, list[dict]] = {}
        for endpoint in ENDPOINTS:
            try:
                rows = client.get(endpoint.name, allow_missing=True, session_key=session_key)
            except OpenF1Error:
                rows = []
            if verbose:
                print(f"  [replay] {endpoint.name}: {len(rows)} rows", flush=True)
            if endpoint.time_field is None:
                self.untimed[endpoint.name] = rows
                continue
            timed = [(self._arrival(endpoint, r), r) for r in rows]
            self.queued[endpoint.name] = sorted(((s, r) for s, r in timed if s is not None), key=lambda pair: pair[0])
            self.at[endpoint.name] = 0

        # Start the clock when cars start running, not at the earliest row of any table: the
        # position and weather feeds open about an hour before the race, and replaying that hour
        # at any sensible speed is a long wait for nothing.
        laps = self.queued.get("laps") or []
        everything = [s for queue in self.queued.values() for s, _ in queue]
        if not everything:
            raise OpenF1Error(f"session {session_key} has no timestamped rows to replay")
        self.start = laps[0][0] if laps else min(everything)
        self.end = max(everything)
        self.now = self.start
        self.finished = False

    @staticmethod
    def _arrival(endpoint: Endpoint, row: dict) -> datetime | None:
        """When a live client would first see this row."""
        stamp = parse_time(row.get(endpoint.time_field))
        if stamp is None:
            return None
        if endpoint.name == "laps" and row.get("lap_duration") is not None:
            # `date_start` is when the lap began; the row cannot exist until the lap is over.
            stamp += timedelta(seconds=float(row["lap_duration"]))
        return stamp

    def poll(self) -> dict[str, int]:
        """Advance the simulated clock by one poll interval and release what has 'arrived'."""
        self.now += timedelta(seconds=POLL_INTERVAL_S * self.speed)
        if self.now >= self.end:
            self.now, self.finished = self.end, True
        written: dict[str, int] = {}
        for endpoint in ENDPOINTS:
            if endpoint.time_field is None:
                # No timestamp to pace these by; a live poller refetches them whole each time.
                written[endpoint.name] = self.store.upsert(endpoint, self.untimed[endpoint.name])
                continue
            queue, index = self.queued[endpoint.name], self.at[endpoint.name]
            fresh = []
            while index < len(queue) and queue[index][0] <= self.now:
                fresh.append(queue[index][1])
                index += 1
            self.at[endpoint.name] = index
            written[endpoint.name] = self.store.upsert(endpoint, fresh)
        return written


# ---------- session discovery ----------


def location_window(client: OpenF1Client, session_key: int, start: datetime, end: datetime) -> list[dict]:
    """Every car's position between two instants, in one request.

    The window is explicit because an unfiltered `location` query returns nothing. Rows carry
    `(0,0)` when the feed has no fix; the caller drops those rather than plotting the origin.
    """
    if end <= start:
        return []
    return client.get(
        "location",
        allow_missing=True,
        filters=[f"date>={api_time(start)}", f"date<{api_time(end)}"],
        session_key=session_key,
    )


def live_session(client: OpenF1Client, when: datetime | None = None) -> dict | None:
    """The session OpenF1 would serve as live right now, or None if nothing is running."""
    moment = when or datetime.now(timezone.utc)
    try:
        sessions = client.sessions(year=moment.year)
    except OpenF1Error:
        return None
    for session in sessions:
        start, end = parse_time(session.get("date_start")), parse_time(session.get("date_end"))
        if start and end and start - LIVE_MARGIN <= moment <= end + LIVE_MARGIN:
            return session
    return None


# ---------- entry point ----------


def follow(
    session_key: int,
    db_path: str,
    replay: bool = False,
    speed: float = 60.0,
    interval: float = POLL_INTERVAL_S,
    max_polls: int | None = None,
    verbose: bool = True,
) -> SessionStore:
    """Poll until the session ends or `max_polls` is reached. Returns the store, left open."""
    store = SessionStore(db_path, session_key)
    client = OpenF1Client(verbose=verbose)
    source = (
        ReplayPoller(client, session_key, store, speed=speed, verbose=verbose)
        if replay
        else RestPoller(client, session_key, store, verbose=verbose)
    )
    if verbose:
        mode = f"replay x{speed:g}" if replay else "live"
        print(f"[live] session {session_key}, {mode}, every {interval:g}s -> {db_path}", flush=True)

    polls, last_lap = 0, 0
    try:
        while max_polls is None or polls < max_polls:
            started = time.monotonic()
            written = source.poll()
            polls += 1
            lap = store.leader_lap()
            if verbose:
                changed = ", ".join(f"{k}+{v}" for k, v in written.items() if v)
                marker = " <- lap closed" if lap > last_lap else ""
                print(f"  [{polls:3d}] leader lap {lap:3d}  {changed or 'nothing new'}{marker}", flush=True)
            last_lap = lap
            if getattr(source, "finished", False):
                if verbose:
                    print("[live] replay reached the end of the session", flush=True)
                break
            if max_polls is None or polls < max_polls:
                time.sleep(max(0.0, interval - (time.monotonic() - started)) if not replay else 0.0)
    except KeyboardInterrupt:
        if verbose:
            print("\n[live] stopped; the store keeps everything collected so far", flush=True)
    finally:
        client.close()
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description="Follow one OpenF1 session into a SQLite store.")
    parser.add_argument("--session-key", type=int, help="session to follow; omit to find the live one")
    parser.add_argument("--replay", action="store_true", help="rehearse against a finished session")
    parser.add_argument("--speed", type=float, default=60.0, help="replay speed multiplier")
    parser.add_argument("--interval", type=float, default=POLL_INTERVAL_S, help="seconds between polls")
    parser.add_argument("--max-polls", type=int, help="stop after this many polls")
    parser.add_argument("--db", help="store path; defaults to {DATA_ROOT}/live/{session_key}.db")
    args = parser.parse_args()

    session_key = args.session_key
    if session_key is None:
        with OpenF1Client() as client:
            session = live_session(client)
        if session is None:
            raise SystemExit("no session is live right now; pass --session-key to follow a specific one")
        session_key = int(session["session_key"])
        print(f"[live] found {session.get('session_name')} at {session.get('circuit_short_name')}")

    db_path = args.db or os.path.join(DATA_ROOT, "live", f"{session_key}.db")
    store = follow(
        session_key,
        db_path,
        replay=args.replay,
        speed=args.speed,
        interval=args.interval,
        max_polls=args.max_polls,
    )
    print(f"[live] leader lap {store.leader_lap()}, " + ", ".join(f"{e.name} {store.count(e.name)}" for e in ENDPOINTS))
    store.close()


if __name__ == "__main__":
    main()
