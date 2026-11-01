"""Tests for the gate that decides a race has stopped changing.

The live checks against OpenF1 and the official classification are exercised by running the CLI;
what cannot be exercised that way is the case the gate exists for. Every race in the archive has
long since settled, so the *disagreement* branch never fires against real data - which is exactly
why it needs a test with the disagreement constructed by hand.
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

from race_ready import COMPARE_TOP, Verdict, check, disagreements  # noqa: E402

SETTLED = {1: "HAM", 2: "PIA", 3: "LEC", 4: "VER", 5: "NOR", 6: "RUS", 7: "SAI", 8: "ALO", 9: "GAS", 10: "OCO"}


# ---------- the branch that matters ----------


def test_a_disqualification_that_has_reached_one_source_is_a_disagreement():
    """2024 round 14 in miniature: the timing feed still has the car that led, the official
    classification has already promoted the driver behind it."""
    provisional = dict(SETTLED)
    official = {**SETTLED, 1: "PIA", 2: "LEC"}
    found = disagreements(provisional, official)
    assert found, "a changed winner must not read as settled"
    assert "P1" in found[0]


def test_identical_orders_agree():
    assert disagreements(dict(SETTLED), dict(SETTLED)) == []


def test_a_difference_outside_the_compared_range_is_not_a_disagreement():
    """Who was nineteenth is usually a classification nicety, not a stewards' decision in flight.
    Gating on it would stall training for days on something the model is not scored on."""
    a = {**SETTLED, 19: "ZHO"}
    b = {**SETTLED, 19: "BOT"}
    assert disagreements(a, b) == []


def test_one_source_missing_a_position_is_a_disagreement():
    """Half a classification is not agreement. If one source has published P3 and the other has
    not, the result is still arriving."""
    short = {k: v for k, v in SETTLED.items() if k != 3}
    assert any("P3" in line for line in disagreements(short, dict(SETTLED)))


@pytest.mark.parametrize("position", [1, 2, 3, COMPARE_TOP])
def test_every_compared_position_is_actually_compared(position):
    """Guard the guard: a range that quietly stopped short would pass every other test here."""
    changed = {**SETTLED, position: "XXX"}
    assert disagreements(dict(SETTLED), changed), f"P{position} is inside the range but was not compared"


# ---------- the time margin ----------


def test_a_race_that_has_not_ended_is_refused(monkeypatch):
    end = datetime.now(timezone.utc) + timedelta(hours=2)
    monkeypatch.setattr("race_ready.session_for_round", lambda s, r: (999, end))
    verdict = check(2026, 19)
    assert verdict.ready is False
    assert "not finished" in verdict.reason


def test_a_race_that_just_ended_is_refused_before_the_margin(monkeypatch):
    """Both sources can be briefly empty right after a race, and "neither has published" must not
    be read as "they agree"."""
    end = datetime.now(timezone.utc) - timedelta(hours=1)
    monkeypatch.setattr("race_ready.session_for_round", lambda s, r: (999, end))
    verdict = check(2026, 19, settle_hours=6)
    assert verdict.ready is False
    assert "required before" in verdict.reason


def test_past_the_margin_and_agreeing_is_ready(monkeypatch):
    end = datetime.now(timezone.utc) - timedelta(hours=9)
    monkeypatch.setattr("race_ready.session_for_round", lambda s, r: (999, end))
    monkeypatch.setattr("race_ready.openf1_order", lambda key: dict(SETTLED))
    monkeypatch.setattr("race_ready.ergast_order", lambda s, r: dict(SETTLED))
    assert check(2026, 19).ready is True


def test_past_the_margin_but_disagreeing_is_not_ready(monkeypatch):
    end = datetime.now(timezone.utc) - timedelta(hours=9)
    monkeypatch.setattr("race_ready.session_for_round", lambda s, r: (999, end))
    monkeypatch.setattr("race_ready.openf1_order", lambda key: dict(SETTLED))
    monkeypatch.setattr("race_ready.ergast_order", lambda s, r: {**SETTLED, 1: "PIA"})
    verdict = check(2026, 19)
    assert verdict.ready is False
    assert "still moving" in verdict.reason


def test_an_empty_source_is_not_agreement(monkeypatch):
    """Two empty classifications match each other perfectly and mean nothing."""
    end = datetime.now(timezone.utc) - timedelta(hours=9)
    monkeypatch.setattr("race_ready.session_for_round", lambda s, r: (999, end))
    monkeypatch.setattr("race_ready.openf1_order", lambda key: {})
    monkeypatch.setattr("race_ready.ergast_order", lambda s, r: {})
    verdict = check(2026, 19)
    assert verdict.ready is False
    assert "published no classification" in verdict.reason


def test_a_round_with_no_session_is_refused(monkeypatch):
    monkeypatch.setattr("race_ready.session_for_round", lambda s, r: None)
    assert check(2026, 99).ready is False


# ---------- the verdict object ----------


def test_the_verdict_carries_what_it_decided_about():
    """A log line saying "not ready" without naming the race is not checkable afterwards."""
    verdict = Verdict(False, "because", season=2026, round=19, sessionKey=11404)
    assert verdict.as_dict() == {
        "ready": False, "reason": "because", "season": 2026, "round": 19, "sessionKey": 11404,
    }  # fmt: skip
