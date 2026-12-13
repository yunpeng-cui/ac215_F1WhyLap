"""A tiny, made-up race weekend in the shapes OpenF1 and Ergast send, for tests with no network.

Three cars, four laps, one pit stop, one safety car, one weather reading. Used by
`test_collector_pipelines.py` to drive whole collector runs (`collect_openf1.main`,
`collect_sessions.main`, `entry_list.main`, `collect_ergast_prerace.collect`) end to end, where
the existing tests cover the builders one at a time.
"""

from __future__ import annotations

import pandas as pd

START = pd.Timestamp("2026-03-08T04:00:00Z")
SEASON, ROUND, SESSION_KEY = 2026, 1, 9158
CARS = [(1, "VER", "Red Bull Racing", "max_verstappen", "red_bull"),
        (4, "NOR", "McLaren", "norris", "mclaren"),
        (16, "LEC", "Ferrari", "leclerc", "ferrari")]  # fmt: skip
LAPS = 4
LAP_S = 90.0


def at(seconds: float) -> str:
    return (START + pd.to_timedelta(seconds, unit="s")).isoformat()


def session(name: str = "Race", key: int = SESSION_KEY, meeting: int = 1, start: pd.Timestamp = START) -> dict:
    return {
        "session_key": key, "session_name": name, "meeting_key": meeting,
        "date_start": start.isoformat(), "date_end": (start + pd.Timedelta(hours=2)).isoformat(),
        "circuit_short_name": "Melbourne", "country_name": "Australia", "meeting_name": "Australian Grand Prix",
    }  # fmt: skip


def openf1_tables() -> dict[str, list[dict]]:
    laps, positions = [], []
    for order, (number, *_rest) in enumerate(CARS):
        for lap in range(1, LAPS + 1):
            begin = (lap - 1) * LAP_S + order * 0.8
            laps.append({
                "driver_number": number, "lap_number": lap, "lap_duration": LAP_S, "date_start": at(begin),
                "is_pit_out_lap": number == 4 and lap == 3, "duration_sector_1": 30.0,
                "duration_sector_2": 30.0, "duration_sector_3": 30.0,
                "i1_speed": 300, "i2_speed": 280, "st_speed": 320,
            })  # fmt: skip
        positions.append({"driver_number": number, "position": order + 1, "date": at(-60)})
    return {
        "laps": laps,
        "position": positions,
        "stints": [
            {"driver_number": n, "stint_number": 1, "lap_start": 1, "lap_end": 2 if n == 4 else LAPS,
             "compound": "MEDIUM", "tyre_age_at_start": 0}
            for n, *_ in CARS
        ] + [{"driver_number": 4, "stint_number": 2, "lap_start": 3, "lap_end": LAPS,
              "compound": "HARD", "tyre_age_at_start": 0}],
        "pit": [{"driver_number": 4, "lap_number": 2, "date": at(170), "pit_duration": 22.0}],
        "drivers": [{"driver_number": n, "name_acronym": code, "team_name": team} for n, code, team, *_ in CARS],
        "weather": [{"date": at(10), "track_temperature": 38.0, "rainfall": 0, "air_temperature": 25.0}],
        "race_control": [
            {"date": at(100), "category": "SafetyCar", "message": "SAFETY CAR DEPLOYED", "flag": None,
             "scope": None, "lap_number": 2},
            {"date": at(170), "category": "SafetyCar", "message": "SAFETY CAR IN THIS LAP", "flag": None,
             "scope": None, "lap_number": 2},
            {"date": at(200), "category": "Flag", "message": "GREEN LIGHT", "flag": "GREEN",
             "scope": "Track", "lap_number": 3},
        ],
    }  # fmt: skip


def ergast_results() -> pd.DataFrame:
    return pd.DataFrame([
        {"driverId": did, "driverNumber": n, "number": n, "driverCode": code, "constructorId": tid,
         "constructorName": team, "position": i + 1, "grid": i + 1, "status": "Finished", "laps": LAPS}
        for i, (n, code, team, did, tid) in enumerate(CARS)
    ])  # fmt: skip


def ergast_quali() -> pd.DataFrame:
    return pd.DataFrame([
        {"driverNumber": n, "number": n, "driverCode": code, "position": i + 1,
         "Q1": pd.Timedelta(seconds=80 + i * 0.4), "Q2": pd.NaT, "Q3": pd.NaT}
        for i, (n, code, *_rest) in enumerate(CARS)
    ])  # fmt: skip


def ergast_round(season: int, rnd: int):
    """Stand-in for `collect_openf1.ergast_round`: results, quali, race name, race date."""
    return ergast_results(), ergast_quali(), "Australian Grand Prix", START.strftime("%Y-%m-%d")


class FakeClient:
    """Stand-in for `openf1_client.OpenF1Client`: answers from `openf1_tables()`, records calls."""

    authenticated = False

    def __init__(self, *args, sessions: list[dict] | None = None, tables: dict | None = None, **kwargs):
        self._sessions = sessions if sessions is not None else [session()]
        self._tables = tables if tables is not None else openf1_tables()
        self.calls: list[tuple[str, dict]] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, endpoint: str, allow_missing: bool = False, **params):
        self.calls.append((endpoint, params))
        if endpoint == "sessions":
            return self.sessions(**params)
        return list(self._tables.get(endpoint, []))

    def sessions(self, **params):
        name = params.get("session_name")
        return [s for s in self._sessions if name is None or s["session_name"] == name]
