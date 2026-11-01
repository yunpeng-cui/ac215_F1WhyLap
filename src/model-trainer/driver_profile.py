"""Background facts about a driver, as of a point in the season and no later.

The agent is rigid because the only things it can say are things it can look up in the current
snapshot. Asked to introduce a driver it goes hunting for lap data, because lap data is all it
has. What it actually needs is the kind of fact a commentator has in their head - how many races
this is, how often this driver has won, whether this season is going well - and those are not in
the snapshot and must not be fetched from the open internet mid-session, because the open
internet knows how the race ends.

So this computes them from the project's own processed table, from races strictly earlier than
the one being watched. Every number here was true before the current race started, which is what
makes it safe to say out loud at any lap of it.

Two rules this file exists to enforce:

**Earlier races only.** The cut is `(Season, Round)` strictly before the current race. Not "up to
the current lap" - a driver's career record does not change mid-race, and reading the current
race at all would mean reading its result.

**Background is not attribution.** None of this reaches the model: the deployed configuration is
F0+F1, and the driver-history family (F4) was measured and left out (ADR-014). So a sentence may
say "he has won here before" as context, and may never say "the model rates him highly because he
has won here before". The two are different claims and only the first one is supported.
"""

from __future__ import annotations

import pandas as pd

RACE_KEY = ["Season", "Round"]
# The same window the features use, for the same reason: a career average flatters a driver who
# was quick five years ago, and the recent record is what a viewer means by "form" (ADR-011).
RECENT_RACES = 10
PODIUM = 3


def earlier(frame: pd.DataFrame, season: int, rnd: int) -> pd.DataFrame:
    """Rows from races strictly before this one. The whole point of the module."""
    return frame[(frame["Season"] < season) | ((frame["Season"] == season) & (frame["Round"] < rnd))]


def _finishes(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per race for this driver: where they finished, and when."""
    if rows.empty:
        return rows
    last = rows.sort_values("LapNumber").groupby(RACE_KEY, as_index=False).tail(1)
    return last.sort_values(RACE_KEY)


def profile(frame: pd.DataFrame, season: int, rnd: int, driver_id: str, event: str | None = None) -> dict:
    """What can be said about this driver before the current race has run.

    Returns plain numbers and names. No prose: the phrasing belongs to whatever speaks, and a
    fact that arrives pre-phrased cannot be checked against the table it came from.
    """
    history = earlier(frame, season, rnd)
    mine = history[history["DriverId"].astype(str) == str(driver_id)]
    races = _finishes(mine)
    if races.empty:
        return {
            "driver": driver_id,
            "asOf": {"beforeSeason": int(season), "beforeRound": int(rnd)},
            "starts": 0,
            "note": "no earlier races in this dataset",
        }

    finished = races["FinishPosition"].dropna() if "FinishPosition" in races else pd.Series(dtype=float)
    recent = races.tail(RECENT_RACES)
    recent_finished = recent["FinishPosition"].dropna() if "FinishPosition" in recent else pd.Series(dtype=float)
    this_season = races[races["Season"] == season]
    season_finished = (
        this_season["FinishPosition"].dropna() if "FinishPosition" in this_season else pd.Series(dtype=float)
    )

    out = {
        "driver": driver_id,
        "name": _latest(races, "Driver"),
        "team": _latest(races, "TeamName"),
        # Said plainly so a consumer cannot mistake this for a live figure.
        "asOf": {"beforeSeason": int(season), "beforeRound": int(rnd), "basis": "races strictly earlier"},
        "starts": int(len(races)),
        "seasons": sorted(int(s) for s in races["Season"].unique()),
        "career": _record(finished),
        "recent": {"races": int(len(recent)), **_record(recent_finished)},
        "thisSeason": {"races": int(len(this_season)), **_record(season_finished)},
    }
    if event and "EventName" in history.columns:
        # Matched on `EventName`, not on the `circuit` feature: `circuit` is built by the
        # feature layer (F2) and is absent from the processed table, so asking for it here
        # would silently return nothing. "Has he won here before" is one of the first things a
        # newcomer asks, and silently returning nothing is the worst way to answer it.
        here = _finishes(mine[mine["EventName"].astype(str) == str(event)])
        at_track = here["FinishPosition"].dropna() if "FinishPosition" in here else pd.Series(dtype=float)
        out["atThisEvent"] = {"event": str(event), "races": int(len(here)), **_record(at_track)}
    return out


def _record(finishes: pd.Series) -> dict:
    if finishes.empty:
        return {"classified": 0, "wins": 0, "podiums": 0, "bestFinish": None, "meanFinish": None}
    return {
        "classified": int(len(finishes)),
        "wins": int((finishes == 1).sum()),
        "podiums": int((finishes <= PODIUM).sum()),
        "bestFinish": int(finishes.min()),
        "meanFinish": round(float(finishes.mean()), 2),
    }


def _latest(races: pd.DataFrame, column: str):
    if column not in races.columns or races.empty:
        return None
    values = races[column].dropna()
    return None if values.empty else str(values.iloc[-1])


def field_profiles(frame: pd.DataFrame, season: int, rnd: int, drivers, event: str | None = None) -> dict:
    """Every driver in one call, which is how the agent should load it - once per race, not once
    per question. The whole field for a season is a few hundred rows of arithmetic."""
    return {str(d): profile(frame, season, rnd, d, event=event) for d in drivers}
