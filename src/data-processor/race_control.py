"""Turn the race control message feed into per-lap, per-driver counts.

The `race_control` table is collected for every race in both data versions and has never been
read. It carries the stewards' running commentary: penalties, cars under investigation, track
limit warnings and deleted lap times. A five second penalty, or being under investigation while
defending a position, changes a driver's race and is currently invisible to the model.

Everything here is a count of what had already been announced by the end of the lap, so a row
never sees a message issued later in the race.

Message wording differs between the two feeds and between seasons, so matching is done on broad
regular expressions rather than exact strings, and `message_match_rate` in the quality report
makes it visible when a season's wording stops matching.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Broad patterns: the stewards' phrasing varies ("CAR 44 (HAM) 5 SECOND TIME PENALTY",
# "PENALTY SERVED BY CAR 44"), so anything mentioning a penalty counts as one.
PATTERNS = {
    "penalty": re.compile(r"\bPENALT", re.I),
    "investigation": re.compile(r"\bINVESTIGAT", re.I),
    "track_limits": re.compile(r"TRACK LIMIT", re.I),
    "deleted_lap": re.compile(r"\bDELETED\b", re.I),
}
# Per-driver counts carry the car number; the rest describe the race as a whole.
PER_DRIVER = ("penalty", "investigation", "track_limits", "deleted_lap")
COLUMNS = [f"rc_{name}_so_far" for name in PER_DRIVER] + ["rc_field_penalties_so_far"]


def _lap_of(control: pd.DataFrame, laps: pd.DataFrame) -> pd.Series:
    """The lap each message belongs to: its own Lap column, else the lap that was running."""
    lap = pd.to_numeric(control.get("Lap"), errors="coerce")
    if lap.notna().mean() > 0.5:
        return lap
    # Fall back to the leader's lap boundaries, the same clock the processor uses elsewhere.
    leader = laps.loc[laps.groupby("LapNumber")["Time"].idxmin()].sort_values("Time")
    time = pd.to_numeric(control.get("Time"), errors="coerce")
    position = np.searchsorted(leader["Time"].to_numpy(dtype=float), time.to_numpy(dtype=float))
    numbers = leader["LapNumber"].to_numpy()
    return pd.Series(
        np.where(position < len(numbers), numbers[np.clip(position, 0, len(numbers) - 1)], np.nan), index=control.index
    )


def add_race_control(laps: pd.DataFrame, control: pd.DataFrame | None, report: dict) -> pd.DataFrame:
    """Attach cumulative steward counts to every driver-lap row."""
    laps = laps.copy()
    if control is None or control.empty or "Message" not in control.columns:
        for column in COLUMNS:
            laps[column] = 0
        report["race_control_available"] = False
        return laps

    control = control.copy()
    messages = control["Message"].astype("string").fillna("")
    control["_lap"] = _lap_of(control, laps)
    control["_car"] = pd.to_numeric(control.get("RacingNumber"), errors="coerce").astype("Int64").astype("string")
    matched = pd.Series(False, index=control.index)
    for name, pattern in PATTERNS.items():
        control[name] = messages.str.contains(pattern, na=False)
        matched |= control[name]
    report["race_control_rows"] = len(control)
    report["message_match_rate"] = round(float(matched.mean()), 3)

    usable = control.dropna(subset=["_lap"])
    usable = usable[usable["_lap"] > 0]
    laps = laps.sort_values(["DriverNumber", "LapNumber"])

    for name in PER_DRIVER:
        events = usable[usable[name] & usable["_car"].notna()]
        counts = events.groupby(["_car", "_lap"]).size().rename("n").reset_index()
        counts.columns = ["DriverNumber", "LapNumber", "n"]
        merged = laps[["DriverNumber", "LapNumber"]].merge(counts, on=["DriverNumber", "LapNumber"], how="left")
        per_lap = merged["n"].fillna(0).to_numpy()
        laps[f"rc_{name}_so_far"] = (
            pd.Series(per_lap, index=laps.index).groupby(laps["DriverNumber"]).cumsum().astype(int)
        )

    # The whole field's penalty count: a chaotic race is different from a clean one.
    field = usable[usable["penalty"]].groupby("_lap").size().rename("n")
    by_lap = laps["LapNumber"].map(field).fillna(0)
    laps["rc_field_penalties_so_far"] = by_lap.groupby(laps["DriverNumber"]).cumsum().astype(int)

    report["race_control_available"] = True
    return laps
