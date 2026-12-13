"""The retrain job's publish gate (`scripts/retrain_job.py`), the part of the ML pipeline that
decides whether a freshly fitted model is allowed to replace the one being served.

The gate compares the new bundle's win Brier on a fixed period with the incumbent's and refuses
to publish when it is more than `REGRESSION` (5%) worse, and holds every model to an absolute
floor against the leader rule (docs/guides/ml-workflow.md, G1 and G2). These tests pin that rule, the
race-weighted score it reads, the cut it trains up to, and the "nothing to do this week" path.
The fit itself (`live_runner.fit`) is covered elsewhere and is not re-run here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import retrain_job  # noqa: E402

# ---------- compare: the threshold ----------


def test_no_incumbent_passes_and_says_so():
    ok, lines = retrain_job.compare({"condlogit": 0.05}, None)
    assert ok and "no incumbent" in lines[0]


def test_a_small_change_passes_and_a_large_worsening_is_refused():
    old = {"condlogit": 0.100, "ebm": 0.100}
    ok, lines = retrain_job.compare({"condlogit": 0.104, "ebm": 0.090}, old)  # +4% and -10%
    assert ok and all(line.endswith("ok") for line in lines)
    ok, lines = retrain_job.compare({"condlogit": 0.106, "ebm": 0.090}, old)  # +6%
    assert not ok and lines[0].endswith("REGRESSION")


def test_the_threshold_is_five_percent_worse():
    before = 0.1
    assert retrain_job.REGRESSION == 0.05
    assert retrain_job.compare({"m": before * 1.049}, {"m": before})[0]
    assert not retrain_job.compare({"m": before * 1.051}, {"m": before})[0]


def test_a_model_the_incumbent_lacked_is_reported_not_failed():
    ok, lines = retrain_job.compare({"new": 0.2, "m": 0.1}, {"m": 0.1})
    assert ok and any("new model, no incumbent" in line for line in lines)


def test_a_zero_baseline_does_not_divide_by_zero():
    ok, _ = retrain_job.compare({"m": 0.1}, {"m": 0.0})
    assert ok


# ---------- the score the gate reads ----------


def test_race_brier_weights_each_race_equally_not_each_row():
    # Race 1 has three rows all perfectly predicted, race 2 one row totally wrong.
    frame = pd.DataFrame({"Season": 2024, "Round": [1, 1, 1, 2], "won": [1, 0, 0, 1]})
    probabilities = np.array([1.0, 0.0, 0.0, 0.0])
    assert retrain_job.race_brier(frame, probabilities) == pytest.approx(0.5)  # not 0.25 by row


def test_score_bundle_refuses_a_table_without_the_gate_season():
    frame = pd.DataFrame({"Season": [2023], "Round": [1], "LapNumber": [1], "won": [1]})
    with pytest.raises(ValueError, match="gate period"):
        retrain_job.score_bundle({}, frame, [], [])


def test_score_bundle_scores_every_model_on_the_gate_season(monkeypatch):
    frame = pd.DataFrame({"Season": [2023, 2024, 2024], "Round": [1, 1, 1], "LapNumber": [1, 1, 1],
                          "won": [1, 1, 0]})  # fmt: skip
    monkeypatch.setattr(retrain_job.live_explain, "predict_all",
                        lambda ordered, bundles, groups, target: {"m": [1.0, 0.0]})  # fmt: skip
    assert retrain_job.score_bundle({"m": object()}, frame, [], []) == {"m": 0.0}


def test_earlier_is_strictly_before_the_cut():
    frame = pd.DataFrame({"Season": [2023, 2024, 2024, 2024], "Round": [24, 1, 2, 3]})
    assert retrain_job.earlier(frame, 2024, 2)["Round"].tolist() == [24, 1]


# ---------- what the bundle in place was trained up to ----------


def test_already_trained_to_reads_the_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"trainedOn": {"upTo": "2026 round 19 (exclusive)"}}))
    assert retrain_job.already_trained_to(str(tmp_path)) == (2026, 19)


@pytest.mark.parametrize("content", [None, "{}", '{"trainedOn": {"upTo": "sometime"}}'])
def test_already_trained_to_is_none_when_it_cannot_tell(tmp_path, content):
    if content is not None:
        (tmp_path / "manifest.json").write_text(content)
    assert retrain_job.already_trained_to(str(tmp_path)) is None
    assert retrain_job.already_trained_to(None) is None


# ---------- --auto: train on everything, but only once the newest race has settled ----------


@pytest.fixture
def table(tmp_path):
    pd.DataFrame({"Season": [2026, 2026, 2026], "Round": [17, 18, 18]}).to_parquet(tmp_path / "inrace.parquet")
    return tmp_path


def _ready(ready: bool):
    verdict = SimpleNamespace(ready=ready, reason="settled" if ready else "provisional")
    verdict.as_dict = lambda: {"ready": ready}
    return SimpleNamespace(check=lambda season, rnd: verdict)


def test_auto_trains_before_the_race_after_the_newest(table, monkeypatch):
    monkeypatch.setitem(sys.modules, "race_ready", _ready(True))
    args = SimpleNamespace(processed=str(table), auto=2026, incumbent=None)
    assert retrain_job.resolve_auto(args) == (2026, 19, "2026:18")


def test_auto_waits_for_a_provisional_result(table, monkeypatch):
    monkeypatch.setitem(sys.modules, "race_ready", _ready(False))
    assert retrain_job.resolve_auto(SimpleNamespace(processed=str(table), auto=2026, incumbent=None)) is None


def test_auto_does_nothing_when_the_bundle_is_already_current(table, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "race_ready", _ready(True))
    incumbent = tmp_path / "bundle"
    incumbent.mkdir()
    (incumbent / "manifest.json").write_text(json.dumps({"trainedOn": {"upTo": "2026 round 19 (exclusive)"}}))
    args = SimpleNamespace(processed=str(table), auto=2026, incumbent=str(incumbent))
    assert retrain_job.resolve_auto(args) is None


def test_auto_with_no_race_of_that_season_or_no_table(table, monkeypatch):
    monkeypatch.setitem(sys.modules, "race_ready", _ready(True))
    assert retrain_job.resolve_auto(SimpleNamespace(processed=str(table), auto=2027, incumbent=None)) is None
    with pytest.raises(FileNotFoundError):
        retrain_job.resolve_auto(SimpleNamespace(processed=str(table / "none"), auto=2026, incumbent=None))


# ---------- the floor: an absolute bar against the leader rule (G2 in docs/guides/ml-workflow.md) ----------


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
