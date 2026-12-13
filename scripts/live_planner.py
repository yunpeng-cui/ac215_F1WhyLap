"""Once a week: read the F1 calendar and set exact timers for every Race in the coming days.

    Cloud Scheduler (Mondays 10:00 UTC) -> this job -> up to three Cloud Tasks per Race:

        race-<key>-<start>       start - 45 min   Cloud Run Job whylap-live-runner, `auto` mode
        k8s-up-<key>-<start>     start - 40 min   Cloud Build runs `make k8s-up`   (ready ~30 min before)
        k8s-down-<key>-<start>   start + 5 h      Cloud Build runs `make k8s-down` (the backstop)

The runner takes the cluster down itself after the chequered flag; the last timer is only there
so that a runner that crashed, hung or never started cannot leave the cluster up overnight.
Deleting a cluster that is already gone does nothing, so the backstop is safe to fire anyway.

Why timers and not a checker every few minutes: four short runs a month instead of ~8,600, and
the duplicate protection comes free with the task names. A task name includes the scheduled
start, so a Race OpenF1 moves gets new timers next Monday (or from the runner, which checks the
start time again when it wakes - see `live_runner.auto`), while running this job twice in a week
creates nothing new. Cloud Tasks refuses a name it has already seen.

Only Races. Sprints, qualifying and practice are skipped: the in-race model is trained on Grands
Prix, and practice carries reserve drivers the model cannot identify (docs/guides/LIVE_RUNBOOK.md).

Usage:
    python scripts/live_planner.py                 # plan the next 8 days
    python scripts/live_planner.py --dry-run       # print the timers, create nothing
    make live-plan-now                              # the same, through the deployed job
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src", "data-collector"))

import gcp_rest  # noqa: E402

HORIZON = timedelta(days=8)  # a Monday run covers through the following Monday, with a day spare
# `make k8s-up` takes about 10 minutes from nothing, so the GKE site is up about 30 minutes before
# lights out. It does not have to come first: the runner writes to the bucket, not to the cluster,
# and the pods read whatever is there when they start.
K8S_UP_LEAD = timedelta(minutes=40)
RUNNER_LEAD = timedelta(minutes=45)  # OpenF1 opens a session's live window 30 minutes before it
K8S_DOWN_AFTER = timedelta(hours=5)  # a race is capped at 3 h including red flags; the runner at 4 h
RACE_LAPS_PATH = os.path.join(REPO, "deploy", "race_laps.json")


@dataclass(frozen=True)
class Timer:
    name: str
    fire_at: datetime
    kind: str  # "k8s-up" | "race" | "k8s-down"
    session_key: int


def parse_utc(value: str) -> datetime:
    moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def rfc3339(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_grand_prix(session: dict) -> bool:
    """A Grand Prix, not a Sprint. OpenF1 gives both `session_type: Race`; the name tells them apart."""
    return str(session.get("session_name", "")).strip().lower() == "race"


def upcoming_races(sessions: list[dict], now: datetime, horizon: timedelta = HORIZON) -> list[dict]:
    """Grands Prix starting between now and now + horizon, soonest first."""
    out = []
    for session in sessions:
        if not is_grand_prix(session) or not session.get("date_start"):
            continue
        start = parse_utc(session["date_start"])
        if now <= start <= now + horizon:
            out.append(session)
    return sorted(out, key=lambda s: parse_utc(s["date_start"]))


def timers_for(session: dict, with_cluster: bool) -> list[Timer]:
    """The timers for one Race. The scheduled start is part of every name, so a moved race is a new set."""
    key = int(session["session_key"])
    start = parse_utc(session["date_start"])
    stamp = start.strftime("%Y%m%d%H%M")
    timers = [Timer(f"race-{key}-{stamp}", start - RUNNER_LEAD, "race", key)]
    if with_cluster:
        timers.append(Timer(f"k8s-up-{key}-{stamp}", start - K8S_UP_LEAD, "k8s-up", key))
        timers.append(Timer(f"k8s-down-{key}-{stamp}", start + K8S_DOWN_AFTER, "k8s-down", key))
    return timers


def cancel_cluster_timers(gcp: gcp_rest.Gcp, session_key: int, stamp: str) -> list[str]:
    """Cancel the k8s-up and k8s-down timers set for a start that no longer holds.

    Used by the runner when it wakes to find its race moved later. Without it the old k8s-up timer
    (5 minutes after the runner's) would bring a cluster up for nothing, and the old k8s-down
    backstop could take the cluster down in the middle of the race at its new time.
    """
    cancelled = []
    for kind in ("k8s-up", "k8s-down"):
        name = f"{kind}-{session_key}-{stamp}"
        if gcp.delete_task(name):
            cancelled.append(name)
    return cancelled


def schedule_race(gcp: gcp_rest.Gcp, session: dict, now: datetime) -> list[tuple[Timer, str]]:
    """Create the timers for one Race. Returns (timer, outcome), outcome "created" or "exists".

    Only Races that have not started reach here (`upcoming_races`), so every timer is still worth
    having. One whose moment has already passed - the planner run by hand an hour before lights
    out - fires at once rather than being skipped: a late cluster beats no cluster.
    """
    settings = gcp.settings
    results = []
    for timer in timers_for(session, with_cluster=bool(settings.k8s_trigger)):
        if timer.kind == "race":
            stamp = timer.name.rsplit("-", 1)[1]
            url, body = settings.run_job_url(), gcp_rest.run_job_body(timer.session_key, stamp)
        else:
            url, body = settings.build_trigger_url(), gcp_rest.build_trigger_body(timer.kind.removeprefix("k8s-"))
        created = gcp.create_task(timer.name, rfc3339(max(timer.fire_at, now)), url, body)
        results.append((timer, "created" if created else "exists"))
    return results


def load_race_laps(path: str = RACE_LAPS_PATH) -> dict[str, int]:
    """circuit_short_name (lower case) -> scheduled race distance in laps."""
    with open(path, encoding="utf-8") as handle:
        table = json.load(handle)
    return {name.strip().lower(): int(laps) for name, laps in table["laps"].items()}


def input_warnings(session: dict, race_laps: dict[str, int]) -> list[str]:
    """What the runner will need on race day and cannot invent, said on Monday rather than Sunday."""
    circuit = str(session.get("circuit_short_name", "")).strip()
    warnings = []
    if circuit.lower() not in race_laps:
        warnings.append(
            f"no lap count for circuit {circuit!r} in deploy/race_laps.json - the runner will refuse to start "
            "(add it, or put a hand-built entry list in the bucket's config/ folder)"
        )
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print the timers; create nothing")
    parser.add_argument("--now", help="pretend it is this UTC time (ISO 8601), for testing")
    args = parser.parse_args()

    from openf1_client import OpenF1Client  # noqa: PLC0415 - late, so --help needs no credentials

    now = parse_utc(args.now) if args.now else datetime.now(timezone.utc)
    settings = gcp_rest.Settings.from_env()
    with OpenF1Client() as client:
        sessions = []
        for year in sorted({now.year, (now + HORIZON).year}):
            sessions += client.get("sessions", allow_missing=True, year=year, session_type="Race")
    races = upcoming_races(sessions, now)
    race_laps = load_race_laps()
    print(f"[plan] {now:%Y-%m-%d %H:%M} UTC: {len(races)} race(s) in the next {HORIZON.days} days", flush=True)
    if not args.dry_run and not settings.enabled:
        raise SystemExit("WHYLAP_GCP_PROJECT is not set; run with --dry-run, or from the deployed job")
    gcp = None if args.dry_run else gcp_rest.Gcp(settings)
    for session in races:
        label = f"{session.get('circuit_short_name')} (session {session['session_key']}, {session['date_start']})"
        for warning in input_warnings(session, race_laps):
            print(f"  WARNING {label}: {warning}", flush=True)
        if gcp is None:
            for timer in timers_for(session, with_cluster=bool(settings.k8s_trigger) or args.dry_run):
                print(f"  [dry-run] {timer.name} at {rfc3339(timer.fire_at)}", flush=True)
            continue
        for timer, outcome in schedule_race(gcp, session, now):
            print(f"  [{outcome}] {timer.name} at {rfc3339(timer.fire_at)}", flush=True)


if __name__ == "__main__":
    main()
