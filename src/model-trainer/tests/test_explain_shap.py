"""SHAP grouped into viewer factors, and the plain sentences built from it.

The grouping is only worth showing if it is still the model's arithmetic: the factors have to add
back up to the block they divide, for all three models, and the sentences must not slip back into
the mistakes `render.py` guards against (wrong unit, a cause, a confident line over cancelled parts).
"""

import numpy as np
import pytest
from explain import explain_change, scorer_for, shap_summary
from explain import shap_view as sv
from test_explain_models import COLUMNS, KINDS, fitted, lap_of


def summaries(kind: str, lap: int = 5):
    model, X, groups, names = fitted(kind)
    scorer = scorer_for(model, COLUMNS)
    before = scorer.score(*lap_of(X, groups, names, lap - 1))
    after = scorer.score(*lap_of(X, groups, names, lap))
    driver = after.drivers[int(np.argmax(after.z))]
    change = explain_change(before, after, driver)
    return shap_summary(after, driver, change, f"{kind}+F0+F1@test"), change, after, driver


@pytest.mark.parametrize("kind", KINDS)
def test_factors_add_up_to_the_driver_block(kind):
    shap, change, _, _ = summaries(kind)
    if shap["driver"]["cancelled"]:
        assert all(v == 0 for v in shap["driver"]["factors"].values())
    else:
        assert sum(shap["driver"]["factors"].values()) == pytest.approx(change.driver_points, abs=1e-12)
    assert shap["driver"]["points"] + shap["field"]["points"] == pytest.approx(shap["change"], abs=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_versus_factors_add_up_to_the_pairwise_margin(kind):
    shap, _, now, driver = summaries(kind)
    rival = shap["versus"]["rival"]
    margin = now.z[now.index(driver)] - now.z[now.index(rival)]
    assert sum(shap["versus"]["factors"].values()) == pytest.approx(margin, abs=1e-9)


def test_every_input_has_a_named_factor():
    """An input that falls into "other" is never named as a reason, so it should be rare."""
    from explain.render import LABELS

    unnamed = [term for term in LABELS["en"] if term != "_baseline" and term not in sv.FACTOR_OF]
    assert unnamed == []


def test_an_interaction_is_split_between_its_two_factors():
    assert sv.group(["Position & TrackTemp"], [0.4]) == {"position": 0.2, "weather": 0.2}


def pack(change=0.034, driver=-0.009, field=0.043, cancelled=False):
    return {
        "driver": "max_verstappen",
        "model_version": "lightgbm+F0+F1@v0.4",
        "observed": [
            {"feature": "Position", "after": 1, "missing": False},
            {"feature": "Compound", "after": "MEDIUM", "missing": False},
            {"feature": "TyreLife", "after": 12.0, "missing": False},
            {"feature": "PitThisLap", "after": 1, "missing": False},
        ],
        "shap": {
            "probability": 0.399,
            "change": change,
            "driver": {"points": driver, "factors": {"tyres": 0.011, "position": -0.02}, "cancelled": cancelled},
            "field": {"points": field, "rivals": [{"driver": "norris", "points": 0.03, "factors": {}}]},
            "left": [],
            "joined": [],
            "versus": {"rival": "norris", "rivalProbability": 0.336, "factors": {"position": 0.5, "start": -0.2}},
        },
    }


def test_plain_lines_use_points_names_and_no_jargon():
    text = " ".join(sv.plain(pack()))
    lines = sv.plain(pack())
    assert lines[0] == "Verstappen: 36.5% → 39.9% chance to win (+3.4 pts)."
    assert "max_verstappen" not in text
    assert "Main reason: Norris's chances fell." in lines
    assert "Now: P1, on 12-lap-old medium tyres, pitted this lap." in lines
    # Direct: no "the model rates / gives / predicts", no jargon, no causes
    for jargon in ("SHAP", "logit", "margin", "coefficient", "feature", "model", "caused"):
        assert jargon not in text


def test_factors_are_said_as_what_happened_on_track():
    # tyres helped and the car pitted this lap: name the stop, not "tyres & pit stops"
    lines = sv.plain(pack())
    assert "Helped by pitting this lap for medium tyres (+1.1 pts)." in lines


def observed(**values):
    return [{"feature": k, "before": b, "after": a, "missing": a is None} for k, (b, a) in values.items()]


def test_an_event_is_named_only_when_its_direction_agrees():
    gained = observed(Position=(3, 2), GapToLeader=(2.0, 1.0))
    closed = observed(Position=(3, 3), GapToLeader=(2.1, 1.1))
    assert sv._what_changed("position", sv._obs({"observed": gained}), "en", 1) == "moving up from P3 to P2"
    # closing the gap but the factor hurt: do not say "held back by closing the gap"
    said = sv._what_changed("position", sv._obs({"observed": closed}), "en", -1)
    assert "closing" not in said and "P3, 1.1s behind the leader" in said
    assert sv._what_changed("position", sv._obs({"observed": closed}), "en", 1).startswith("gap to the leader closing")


def test_the_rival_comparison_quotes_both_cars():
    me = pack()
    me["observed"] += [{"feature": "Stops", "after": 1, "missing": False}]
    rival = {"observed": observed(Position=(2, 3), TyreLife=(20.0, 21.0), Stops=(0, 0))}
    me["shap"]["versus"]["factors"] = {"position": 0.5, "tyres": -0.2}
    last = sv.plain(me, rival_pack=rival)[-1]
    assert "Verstappen is ahead on the road (P1 vs P3)" in last
    assert "Norris" in last and "model" not in last


def test_cancelled_parts_are_not_given_a_size():
    text = " ".join(sv.plain(pack(cancelled=True)))
    assert "cancelled each other out" in text
    assert "Helped by" not in text


def test_chinese_lines():
    text = "".join(sv.plain(pack(), "zh"))
    assert "36.5% → 39.9%" in text and "个百分点" in text and "最大对手：Norris" in text and "模型" not in text
    assert "本圈进站" in text


def test_old_packs_are_summarised_from_their_top_inputs():
    old = {
        "driver": "sainz",
        "model_version": "condlogit+F0+F1@v0.4",
        "probability": {"before": 0.5, "after": 0.56, "change": 0.06},
        "blocks": {"driver": 0.05, "field": 0.01},
        "driver_features": {
            "cancelled": False,
            "top": [["GapToAhead", 0.2, 0.04], ["TyreLife", 0.05, 0.01]],
            "other": {"terms": 30, "in_points": 0.0},
        },  # fmt: skip
        "field_move": {"per_rival": {"norris": 0.1}},
        "rival_features": {},
    }
    shap = sv.summary(old)
    assert shap["driver"]["factors"] == {"position": 0.04, "tyres": 0.01}
    assert sv.plain(old)[0] == "Sainz: 50.0% → 56.0% chance to win (+6.0 pts)."


@pytest.mark.parametrize("kind", KINDS)
def test_the_bars_add_up_to_the_headline_change(kind):
    """The panel's bars - own factors plus the other cars - must sum to the change it prints."""
    shap, _, _, _ = summaries(kind)
    rows = sv.bar_rows(shap)
    assert {r["kind"] for r in rows} <= {"own", "field"}
    if not shap["driver"]["cancelled"]:
        assert sum(r["points"] for r in rows) == pytest.approx(shap["change"], abs=1e-12)
