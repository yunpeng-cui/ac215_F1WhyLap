"""Turn the live accumulator into the tables the in-race processor already understands.

`live_session.py` keeps raw OpenF1 rows as they arrive. `process_inrace.py` expects the
FastF1-shaped tables that `collect_openf1.py` writes. This is the join between them, and it is
deliberately thin: it calls the very same builders the batch collector uses, so a lap row
produced during a race is assembled by the same code that produced every row the model was
trained on. A second implementation here is exactly the kind of drift that makes a live model
quietly disagree with its own training set (ADR-012).

What it cannot supply is anything the race has not produced yet: the official classification, and
with it `DriverId`, `TeamId` and the labels. Those come from the entry list frozen before the
start - see `entry_list.py`.
"""

import pandas as pd
from collect_openf1 import (
    build_event,
    build_laps,
    build_race_control,
    build_track_status,
    build_weather,
)
from live_session import ENDPOINTS, SessionStore

# The tables `process_inrace.build()` reads, minus the two that come from the entry list.
LIVE_TABLES = ["laps", "weather", "track_status", "race_control", "event"]


def frame(store: SessionStore, endpoint: str) -> pd.DataFrame:
    rows = store.rows(endpoint)
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def session_start(store: SessionStore, session: dict | None = None) -> pd.Timestamp:
    """The clock every table's seconds are measured from.

    The batch collector uses the session's published start. Live, the session row may not have
    been fetched, so the earliest lap start is used instead - the same anchor the replay builder
    picks, and the two agree to within the formation lap.
    """
    if session and session.get("date_start"):
        return pd.to_datetime(session["date_start"], utc=True, format="mixed")
    laps = frame(store, "laps")
    if not laps.empty and "date_start" in laps.columns:
        stamps = pd.to_datetime(laps["date_start"], utc=True, format="mixed", errors="coerce")
        if stamps.notna().any():
            return stamps.min()
    raise ValueError("no session start and no lap timestamps; cannot anchor the session clock")


def build_tables(
    store: SessionStore,
    season: int,
    rnd: int,
    session: dict | None = None,
    event_name: str = "",
    total_laps: int | None = None,
) -> dict[str, pd.DataFrame]:
    """The race so far, in the batch collector's layout."""
    start = session_start(store, session)
    laps = frame(store, "laps")
    if laps.empty:
        return {name: None for name in LIVE_TABLES}

    tables = {
        "laps": build_laps(
            laps,
            frame(store, "stints"),
            frame(store, "pit"),
            frame(store, "position"),
            frame(store, "drivers"),
            start,
            season,
            rnd,
        ),
        "weather": build_weather(frame(store, "weather"), start, season, rnd),
        "track_status": build_track_status(frame(store, "race_control"), start, season, rnd),
        "race_control": build_race_control(frame(store, "race_control"), start, season, rnd),
    }

    row = dict(session or {})
    row.setdefault("date_start", start.isoformat())
    event = build_event(row, event_name, season, rnd)
    # `scheduled_laps()` reads TotalLaps and, without it, falls back to the highest lap seen -
    # which mid-race is the lap in progress, pinning RaceProgress to 1.0 for the whole race
    # (ADR-012). The entry list is what knows the real distance.
    if total_laps is not None:
        event["TotalLaps"] = int(total_laps)
    tables["event"] = event

    # A lap is only usable once it has a duration; sector times arrive while the car is still on
    # the lap. Dropping the in-progress row here keeps every downstream window honest.
    done = tables["laps"]
    if "LapTime" in done.columns:
        tables["laps"] = done[done["LapTime"].notna()].reset_index(drop=True)
    return tables


def completed_laps(store: SessionStore) -> dict[int, int]:
    """Highest finished lap per car number, straight from the accumulator."""
    return store.completed_laps()


def coverage(store: SessionStore) -> dict:
    """What the accumulator currently holds, for logging and for the live page's status line."""
    return {endpoint.name: store.count(endpoint.name) for endpoint in ENDPOINTS}
