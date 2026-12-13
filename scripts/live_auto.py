"""The decisions `live_runner.py auto` makes on its own, kept apart from the runner so they can be tested.

A race day with nobody at the keyboard needs the runner to answer four questions that a person
answers today:

    is it time yet?          `start_check`    - a Race moved later re-arms its timers and exits
    what is the grid?        `grid_from_classification`, or a hand-written override file
    how long is the race?    `total_laps`     - deploy/race_laps.json, never guessed
    is it over?              `StopRule`       - chequered flag + grace, or a hard cap

and one that nobody had to answer while there was only one laptop:

    is another runner already following this session?   `RunnerLock`

Everything here is plain Python with no network, except `RunnerLock`, which talks to Cloud
Storage through `gcp_rest` when it is given a client and to the local disk when it is not.
"""

from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import gcp_rest

# After the chequered flag: time for the last car to cross the line and the final laps to be
# completed in OpenF1, which writes `lap_duration` about eighty seconds after a lap ends.
FLAG_GRACE = timedelta(minutes=10)
# From the scheduled start. A Grand Prix is capped at three hours including suspensions, so four
# is only reached if the flag message never arrives. The Cloud Run task timeout (5 h) is behind it.
HARD_CAP = timedelta(hours=4)
# A timer that fires more than this before the start means the race was moved later.
TOO_EARLY = timedelta(minutes=60)
# A lock not refreshed for this long belongs to a runner that died without letting go.
LOCK_STALE = timedelta(minutes=5)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_utc(value) -> datetime | None:
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


# ---------- is it time yet? ----------


def start_check(session: dict, now: datetime) -> str:
    """ "run", or "early" when the Race now starts more than an hour away (it was moved later)."""
    start = parse_utc(session.get("date_start"))
    if start is not None and start - now > TOO_EARLY:
        return "early"
    return "run"


# ---------- is it over? ----------


def chequered_at(race_control: list[dict]) -> datetime | None:
    """When the chequered flag was first shown, from race control rows the collector already stores.

    The first one is the leader's. Later rows for the same flag are the rest of the field.
    """

    def is_flag(row: dict) -> bool:
        flag, message = str(row.get("flag") or "").upper(), str(row.get("message") or "").upper()
        return flag == "CHEQUERED" or "CHEQUERED FLAG" in message

    moments = [parse_utc(row.get("date")) for row in race_control if is_flag(row)]
    moments = [m for m in moments if m is not None]
    return min(moments) if moments else None


@dataclass
class StopRule:
    """Stop after the flag plus `grace`, or at `deadline`, whichever comes first."""

    deadline: datetime | None
    grace: timedelta = FLAG_GRACE

    def reason(self, now: datetime, race_control: list[dict]) -> str | None:
        flag = chequered_at(race_control)
        if flag is not None and now >= flag + self.grace:
            return f"chequered flag at {flag:%H:%M:%S} UTC, plus {int(self.grace.total_seconds() // 60)} min grace"
        if self.deadline is not None and now >= self.deadline:
            return f"hard cap reached ({self.deadline:%H:%M} UTC) without a chequered flag"
        return None


# ---------- the pre-race facts ----------


def grid_from_classification(rows: list[dict]) -> dict[str, int]:
    """Qualifying order as a grid: classified cars in order, then unclassified ones behind them.

    Rows are `live_runner.qualifying_rows`, already sorted with unclassified cars last. An
    unclassified car goes to the back rather than to 0: grid 0 means a pit lane start, which is a
    stewards' decision and not something to read into an empty qualifying row (docs/guides/LIVE_RUNBOOK.md).
    Penalties are not in this feed - which is why a hand-written override file wins over this.
    """
    grid: dict[str, int] = {}
    for row in rows:
        code = str(row.get("code") or "").strip().upper()
        if code and code not in grid:
            grid[code] = len(grid) + 1
    return grid


def total_laps(circuit: str, table: dict[str, int]) -> int:
    laps = table.get(str(circuit or "").strip().lower())
    if not laps:
        raise SystemExit(
            f"[auto] no scheduled lap count for circuit {circuit!r} in deploy/race_laps.json. "
            "Refusing to start: without it RaceProgress sits at 1.0 for the whole race. Add the circuit "
            "or put a hand-built entry list in the config folder, then start the runner again."
        )
    return int(laps)


# ---------- is another runner following this session? ----------


class RunnerLock:
    """One runner per session.

    Two runners publishing to the same session folder interleave their writes (docs/guides/LIVE_RUNBOOK.md).
    On Cloud Run the lock is a small object in the data bucket, created only if absent
    (`ifGenerationMatch=0`), so of two racing runners exactly one sees its write succeed. On a
    laptop it is a file created with O_EXCL. Either way it carries a heartbeat, refreshed every
    tick; one older than LOCK_STALE belongs to a runner that died, and may be taken over.
    """

    def __init__(self, session_key: int, gcp: gcp_rest.Gcp | None = None, local_dir: str | None = None):
        self.session_key = session_key
        self.gcp = gcp
        self.object = f"locks/live-runner-{session_key}.json"
        self.path = os.path.join(local_dir or ".", f".live-runner-{session_key}.lock")
        self.generation: int | None = None
        self.owner = f"{socket.gethostname()}:{os.getpid()}"

    def _body(self, now: datetime) -> dict:
        return {"sessionKey": self.session_key, "owner": self.owner, "heartbeat": now.isoformat()}

    def acquire(self, now: datetime) -> bool:
        if self.gcp is None:
            return self._acquire_file(now)
        generation = self.gcp.write_object(self.object, self._body(now), if_generation=0)
        if generation is None:
            held = self.gcp.read_object(self.object)
            if held is not None:
                body, held_generation = held
                beat = parse_utc(body.get("heartbeat"))
                if beat is not None and now - beat < LOCK_STALE:
                    return False
                # Stale: take it over, but only from that exact generation, so two runners
                # reclaiming the same dead lock still cannot both win.
                generation = self.gcp.write_object(self.object, self._body(now), if_generation=held_generation)
            else:
                generation = self.gcp.write_object(self.object, self._body(now), if_generation=0)
        self.generation = generation
        return generation is not None

    def heartbeat(self, now: datetime) -> None:
        if self.gcp is None:
            if os.path.exists(self.path):
                os.utime(self.path)
            return
        if self.generation is not None:
            generation = self.gcp.write_object(self.object, self._body(now), if_generation=self.generation)
            if generation is not None:
                self.generation = generation

    def release(self) -> None:
        if self.gcp is None:
            try:
                os.remove(self.path)
            except FileNotFoundError:
                pass
            return
        if self.generation is not None:
            self.gcp.delete_object(self.object, if_generation=self.generation)
            self.generation = None

    def _acquire_file(self, now: datetime) -> bool:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        try:
            handle = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            age = time.time() - os.path.getmtime(self.path)
            if age < LOCK_STALE.total_seconds():
                return False
            os.remove(self.path)
            return self._acquire_file(now)
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump(self._body(now), out)
        return True
