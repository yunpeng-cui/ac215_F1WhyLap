"""Has a race finished *and settled*, so that training on it is safe?

The chequered flag is not the signal. `docs/design/AUTO_RETRAIN.md` section 1 has the standing
counter-example, and it is from our own data: at **2024 round 14** Russell led the final lap and
Hamilton is the recorded winner, because Russell was disqualified for an underweight car hours
afterwards. A job triggered at the flag would have learned that the car leading at the end does
not win - from a race where it did, until the stewards said otherwise. The label itself changed
after the race was over.

So this answers a narrower question than "is the race over".

## How settling is detected

The design originally said: pull the race twice, at least an hour apart, and proceed only when
the two pulls agree. That needs state carried between runs, and it is weak evidence anyway - one
source repeating itself is consistent, not correct. A provisional classification served twice is
served twice.

This compares **two independent sources** instead: OpenF1's `session_result` for the session, and
the official classification from Ergast/Jolpica that the collector already uses. They are
published by different systems on different schedules, so a stewards' decision that has reached
one and not the other shows up as a disagreement - which is exactly the 2024 round 14 case, and
exactly the case that must not train. Agreement between two sources is also checkable in a single
run, so the job stays stateless.

A margin after `date_end` is still required, because immediately after a race both sources can be
briefly empty, and "neither has published anything" must not read as "they agree".

## What this deliberately does not decide

Whether the race is *usable* - whether `process_race` excludes it for unmatched drivers or thin
lap coverage - is the processor's judgement and is made downstream, on the processed table. This
module only says whether the result has stopped changing.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for package in ("data-collector", "model-trainer"):
    path = os.path.join(REPO, "src", package)
    if path not in sys.path:
        sys.path.insert(0, path)

import httpx  # noqa: E402
from pipeline_log import log_event  # noqa: E402

OPENF1 = "https://api.openf1.org/v1"
# Both sources can be briefly empty straight after a race, and "neither has published" must not
# be mistaken for "they agree". Six hours is the design's figure and is far inside the gap
# between a race and the next one.
SETTLE_HOURS = 6
# How far down the order the two sources must match. The podium and the points are what the model
# is scored on; a disagreement about who was nineteenth is usually a classification nicety
# (retired but classified, laps-down handling) rather than a stewards' decision in flight.
COMPARE_TOP = 10


@dataclass
class Verdict:
    ready: bool
    reason: str
    season: int | None = None
    round: int | None = None
    sessionKey: int | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


def session_for_round(season: int, rnd: int) -> tuple[int, datetime] | None:
    """(session_key, date_end) of the race session for one championship round, or None.

    Matched on the **race date**, never on position in a list. OpenF1 carries sessions for events
    that were dropped from the championship - 2026 still lists Sakhir and Jeddah, which the
    official calendar does not have - so the nth race session is not round n, and the two
    numberings differ by two for late-2026 rounds. `collect_openf1.ergast_rounds` documents this
    and keys on the date for the same reason. Getting it wrong here would pair one race's session
    with another race's classification and report a disagreement that is really a mis-join.
    """
    from collect_openf1 import ergast_rounds

    wanted = {date for date, number in ergast_rounds(season).items() if number == rnd}
    if not wanted:
        return None
    rows = httpx.get(f"{OPENF1}/sessions", params={"year": season, "session_name": "Race"}, timeout=40).json()
    for row in rows:
        start, end = row.get("date_start"), row.get("date_end")
        if not start or not end:
            continue
        if str(start)[:10] not in wanted:
            continue
        stamp = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
        return int(row["session_key"]), stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)
    return None


def openf1_order(session_key: int) -> dict[int, str]:
    """position -> driver code, from OpenF1's own classification."""
    result = httpx.get(f"{OPENF1}/session_result", params={"session_key": session_key}, timeout=40).json()
    drivers = httpx.get(f"{OPENF1}/drivers", params={"session_key": session_key}, timeout=40).json()
    code = {d["driver_number"]: str(d.get("name_acronym") or "") for d in drivers}
    out = {}
    for row in result:
        position, number = row.get("position"), row.get("driver_number")
        if position is None or number is None:
            continue
        out[int(position)] = code.get(number, f"#{number}")
    return out


def ergast_order(season: int, rnd: int) -> dict[int, str]:
    """position -> driver code, from the official classification the collector already uses."""
    from collect_openf1 import ergast_round

    results, _quali, _name, _date = ergast_round(season, rnd)
    if results is None or not len(results):
        return {}
    out = {}
    for row in results.to_dict("records"):
        position, code = row.get("position"), row.get("driverCode")
        if position is None or not code:
            continue
        out[int(position)] = str(code)
    return out


def disagreements(a: dict[int, str], b: dict[int, str], top: int = COMPARE_TOP) -> list[str]:
    """Positions where the two sources name different drivers, over the compared range."""
    out = []
    for position in range(1, top + 1):
        left, right = a.get(position), b.get(position)
        if left and right and left != right:
            out.append(f"P{position}: OpenF1 {left}, official {right}")
        elif bool(left) != bool(right):
            out.append(f"P{position}: {'only OpenF1' if left else 'only official'} has a driver")
    return out


def check(season: int, rnd: int, settle_hours: int = SETTLE_HOURS, now: datetime | None = None) -> Verdict:
    """Whether `season` round `rnd` has settled enough to train on."""
    now = now or datetime.now(timezone.utc)
    found = session_for_round(season, rnd)
    if found is None:
        return Verdict(False, f"no race session found for {season} round {rnd}", season, rnd)
    session_key, ended = found
    if now < ended:
        return Verdict(False, f"the race has not finished (ends {ended:%Y-%m-%d %H:%M} UTC)", season, rnd, session_key)
    if now - ended < timedelta(hours=settle_hours):
        waited = (now - ended).total_seconds() / 3600
        return Verdict(
            False,
            f"the most recent race ended {waited:.1f}h ago; {settle_hours}h is required before "
            "an empty classification can be told from an agreed one",
            season,
            rnd,
            session_key,
        )

    one = openf1_order(session_key)
    two = ergast_order(season, rnd)
    if not one or not two:
        missing = "OpenF1" if not one else "the official classification"
        return Verdict(False, f"{missing} has published no classification yet", season, rnd, session_key)

    differs = disagreements(one, two)
    if differs:
        return Verdict(
            False,
            "the two sources disagree, so the result is still moving: " + "; ".join(differs[:3]),
            season,
            rnd,
            session_key,
        )
    return Verdict(True, f"both sources agree on the top {COMPARE_TOP}", season, rnd, session_key)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument(
        "--round", type=int, required=True, help="championship round, as the processed table numbers it"
    )
    parser.add_argument("--settle-hours", type=int, default=SETTLE_HOURS)
    args = parser.parse_args()

    verdict = check(args.season, args.round, settle_hours=args.settle_hours)
    log_event(
        "race_ready" if verdict.ready else "race_not_ready",
        f"[ready] {args.season} round {args.round}: {verdict.reason}",
        severity="INFO",
        **verdict.as_dict(),
    )
    # 0 ready, 1 not ready. Not an error either way: "not yet" is the expected answer most days,
    # and a scheduled job that treated it as a failure would page somebody every week.
    return 0 if verdict.ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
