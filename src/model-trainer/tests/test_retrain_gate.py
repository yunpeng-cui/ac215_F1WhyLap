"""Tests for the gate `retrain_job` applies before a fitted bundle may become a candidate.

Two rules, both documented in docs/ml-workflow.md: the relative tripwire (all-laps win Brier may not
worsen by more than REGRESSION against the incumbent) and the absolute floor (every model must beat
the leader rule, and the primary model over the closing quarter too). The fit is not run; the rules are pure
functions of scores, so they are tested on scores.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import retrain_job  # noqa: E402


def test_tripwire_passes_a_small_change_and_refuses_a_large_one():
    ok, _ = retrain_job.compare({"m": 0.1040}, {"m": 0.1000})  # +4%
    assert ok
    ok, lines = retrain_job.compare({"m": 0.1060}, {"m": 0.1000})  # +6%
    assert not ok and "REGRESSION" in lines[0]


def test_tripwire_never_refuses_an_improvement():
    ok, _ = retrain_job.compare({"m": 0.05}, {"m": 0.10})
    assert ok


def test_tripwire_without_an_incumbent_passes_and_says_so():
    ok, lines = retrain_job.compare({"m": 0.1}, None)
    assert ok and "no incumbent" in lines[0]


PRIMARY = retrain_job.PRIMARY_MODEL


def _floor(scores, late, leader=0.030, leader_late=0.010):
    return retrain_job.floor_check(scores, leader, late, leader_late)


def test_floor_passes_the_served_bundle_as_measured():
    """The numbers of the bundle in service on 2026-12-13: the floor must not block it."""
    scores = {PRIMARY: 0.01834, "lightgbm": 0.02223, "ebm": 0.02147}
    late = {PRIMARY: 0.00952, "lightgbm": 0.01457, "ebm": 0.01728}
    ok, lines = retrain_job.floor_check(scores, 0.02758, late, 0.01054)
    assert ok, lines


def test_floor_refuses_a_bundle_if_any_model_loses_to_the_leader_rule_over_all_laps():
    ok, lines = _floor({PRIMARY: 0.020, "b": 0.031}, {PRIMARY: 0.005})
    assert not ok
    assert any("BELOW FLOOR" in line and line.startswith("b:") for line in lines)


def test_floor_refuses_a_primary_model_that_loses_late_in_the_race():
    ok, lines = _floor({PRIMARY: 0.020}, {PRIMARY: 0.011})
    assert not ok and "closing quarter" in lines[-1]


def test_floor_lets_a_comparison_model_lose_late_if_it_wins_overall():
    ok, _ = _floor({PRIMARY: 0.020, "b": 0.025}, {PRIMARY: 0.005, "b": 0.015})
    assert ok


def test_floor_refuses_a_bundle_without_its_primary_model():
    ok, _ = _floor({"b": 0.020}, {"b": 0.005})
    assert not ok


def test_floor_is_strict_a_tie_with_the_leader_rule_is_not_enough():
    ok, _ = _floor({PRIMARY: 0.030}, {PRIMARY: 0.005})
    assert not ok


def _race(rnd: int, laps: int = 4) -> pd.DataFrame:
    """Two cars, `laps` laps. Car A leads throughout and wins."""
    rows = []
    for lap in range(1, laps + 1):
        for driver, position, won in (("A", 1, 1), ("B", 2, 0)):
            rows.append(
                {"Season": 2024, "Round": rnd, "LapNumber": lap, "DriverId": driver, "Position": position,
                 "won": won, "RaceProgress": lap / laps}
            )  # fmt: skip
    return pd.DataFrame(rows)


def test_late_scores_use_only_the_closing_quarter_and_the_leader_rule():
    ordered = _race(1)
    # A model that is perfect on the last lap only (the one lap past 75%) and wrong everywhere else.
    late_mask = ordered["RaceProgress"] > retrain_job.LATE_STAGE
    perfect_late = np.where(late_mask, ordered["won"], 1 - ordered["won"]).astype(float)
    late, leader = retrain_job.late_scores(ordered, {PRIMARY: perfect_late})
    assert late[PRIMARY] == 0.0
    assert leader == 0.0  # the leader did win this race
    ok, _ = retrain_job.floor_check({PRIMARY: 0.0}, 0.01, late, leader)
    assert not ok  # matching the leader rule is not beating it


def test_late_scores_weight_races_equally():
    ordered = pd.concat([_race(1, laps=4), _race(2, laps=8)], ignore_index=True)
    # Wrong by 0.5 on every late row of race 1, exact on race 2: race mean is 0.25 and 0.0.
    probabilities = ordered["won"].astype(float).to_numpy().copy()
    probabilities[(ordered["Round"] == 1).to_numpy()] = 0.5
    late, _ = retrain_job.late_scores(ordered, {"m": probabilities})
    assert late["m"] == 0.125
