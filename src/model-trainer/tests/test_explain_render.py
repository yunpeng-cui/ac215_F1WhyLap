"""Tests for the sentences.

These guard the mistakes that read perfectly well and are false anyway: the wrong unit, a causal
claim, a confident sentence built on parts that cancelled, and a share quoted as if it were a
probability. None of them would be caught by looking at the output, which is why they are here.

The output is English by default. That is not a presentation choice - the agent, the cached
packs and the downloadable results all read the same strings, so a language decided in the
frontend would leave three other surfaces in a different one.
"""

import pytest
from explain.render import (
    DEFAULT_LANGUAGE,
    LABELS,
    TEMPLATES,
    label_for,
    percent,
    points,
    render,
    render_level,
    signed_points,
)

# Phrasings that assert something about the race rather than about the model. A decomposition of
# an arithmetic pipeline cannot support any of them, in either language.
FORBIDDEN = [
    "导致",
    "造成",
    "因为",
    "本该",
    "失误",
    "代价",
    "毁了",
    # A car leaving the field is observed; a retirement is an inference, and on the last lap it
    # is the wrong one - the first real race run had nine cars "retiring" at the chequered flag.
    "退出",
    "退赛",
    "caused",
    "cost him",
    "mistake",
    "should have",
    "ruined",
    "because of",
    "retire",
    "crashed",
]


def pack(**overrides) -> dict:
    base = {
        "season": 2024,
        "round": 20,
        "lap": 31,
        "as_of": "2024-10-27T20:31:00Z",
        "model_version": "ebm",
        "driver": "NOR",
        "probability": {"before": 0.34, "after": 0.26, "change": -0.08},
        "blocks": {"driver": -0.065, "field": -0.015},
        "field_move": {
            "departures": 0.0,
            "movement": -0.3,
            "arrivals": 0.0,
            "per_rival": {"VER": -0.24, "LEC": -0.06},
            "residual": 0.0,
        },
        "eligibility": {"left": [], "joined": []},
        "driver_features": {
            "allocation": "proportional-within-block",
            "cancelled": False,
            "top": [("Position", -0.4, -0.041), ("GapToLeader", -0.3, -0.019)],
            "other": {"terms": 34, "in_z": -0.02, "in_points": -0.005},
            "offsetting": 0.78,
        },
        "rival_features": {},
        "observed": [
            {"feature": "Position", "before": 2, "after": 5, "missing": False, "delta": 3},
            {"feature": "GapToLeader", "before": 2.1, "after": 18.4, "missing": False, "delta": 16.3},
            {"feature": "TyreLife", "before": 24, "after": 1, "missing": False, "delta": -23},
        ],
    }
    base.update(overrides)
    return base


# ---------- the default is English, everywhere ----------


def test_english_is_the_default_rather_than_a_frontend_choice():
    """The agent, the cached packs and the downloaded results all read these strings. A language
    chosen in the frontend would leave those three surfaces in another one."""
    assert DEFAULT_LANGUAGE == "en"
    assert "percentage points" in render(pack())[1]


def test_an_unknown_language_is_refused_rather_than_guessed():
    with pytest.raises(ValueError, match="templates"):
        render(pack(), language="fr")


def test_every_template_key_exists_in_both_languages():
    assert set(TEMPLATES["zh"]) == set(TEMPLATES["en"])


# ---------- the four layers, in order ----------


def test_the_first_line_is_what_the_inputs_did_not_what_the_model_did():
    """A reader cannot check "position and gap were the largest negative contributions". They
    can check "P2 to P5, gap 2.1 to 18.4". The observation leads."""
    first = render(pack())[0]
    assert "track position 2 to 5" in first
    assert "%" not in first, "the first layer is raw inputs, not probabilities"


def test_the_observed_line_is_ordered_by_the_models_ranking_not_by_raw_size():
    """Raw sizes are not comparable across units: a tyre twenty-three laps younger is a bigger
    number than a gap sixteen seconds wider, and says much less about the move."""
    first = render(pack())[0]
    assert first.index("track position") < first.index("gap to the leader") < first.index("tyre age")


def test_the_second_line_names_the_probability_and_the_direction():
    second = render(pack())[1]
    assert "34.0%" in second and "26.0%" in second and "down" in second


def test_the_last_line_names_something_to_watch():
    last = render(pack())[-1]
    assert last.startswith("Watch ")
    assert "will" not in last and "expect" not in last, "a variable to follow, not a prediction"


# ---------- units ----------


def test_a_change_is_in_percentage_points_and_never_a_percentage():
    """34% to 26% is eight percentage points. Calling it "an 8% fall" reads fine and is a
    different, wrong number - the error a reader is least likely to catch."""
    line = render(pack())[1]
    assert "8.0 percentage points" in line
    assert "8.0%" not in line


def test_points_drop_the_sign_and_signed_points_keep_it():
    assert points(-0.15) == "15.0"
    assert signed_points(-0.15) == "-15.0"
    assert signed_points(0.04) == "+4.0"


def test_a_near_certainty_is_not_rounded_into_a_certainty():
    """The first live rehearsal showed `100.0%`. The model had said 0.99998."""
    assert percent(0.99998) == ">99.9%"
    assert percent(1.0) == "100.0%", "an exact 1 is a deliberate cap and should be visible"
    assert percent(0.998) == "99.8%"


def test_a_rival_still_running_is_never_shown_at_zero():
    """At lap 69 of the live rehearsal one car was scored 0.0 by two models and 0.00064689 by
    the third - same car, same lap. The zeros are `exp` of a very negative number hitting the
    floor of a float, so there is nothing for them to be a statement of."""
    assert percent(0.00001) == "<0.1%"
    assert percent(0.0) == "<0.1%"
    assert percent(0.002) == "0.2%"


# ---------- what may not be said ----------


@pytest.mark.parametrize("language", ["zh", "en"])
def test_no_template_contains_a_causal_claim(language):
    blob = " ".join(str(v) for v in TEMPLATES[language].values())
    for word in FORBIDDEN:
        assert word not in blob, f"{word!r} asserts something about the race"


def test_the_drivers_block_is_called_his_input_signals_not_his_situation():
    """ "His own situation" is not accurate: his inputs include gaps to other cars and the
    field's strategy, so the block is not purely his own doing."""
    line = next(line for line in render(pack()) if "points came from" in line)
    assert "input signals" in line
    assert "his own situation" not in line


def test_a_label_never_states_an_inference_as_an_observed_fact():
    """Three labels were doing this. `is_neutral` is true under a safety car, a virtual safety
    car *and* a yellow, so "safety car" asserts one of the three as though the feed had said so.
    The `OwesStop` family is a strategy heuristic, not the stewards' record."""
    neutral = label_for("is_neutral", "en")
    assert "safety car" in neutral and ("VSC" in neutral or "yellow" in neutral)
    for column in ("OwesStop", "cars_ahead_owing_stop", "cars_behind_owing_stop"):
        assert "inferred" in label_for(column, "en"), column


def test_a_feature_label_is_never_invented():
    assert label_for("GapToLeader", "en") == "gap to the leader"
    assert label_for("some_new_column", "en") == "some_new_column"


def test_a_label_never_falls_back_to_the_other_language():
    assert label_for("not_a_column", "en") == "not_a_column"


def test_the_two_label_tables_cover_the_same_columns():
    assert set(LABELS["zh"]) == set(LABELS["en"])


def test_every_derived_feature_has_a_human_name_in_both_languages():
    """The gap this catches reached the screen once: the first real race run printed
    `GapToBehind` and `PaceRel3` at a viewer because nobody had written them down."""
    import features

    for name in ("F1", "F2", "F3"):
        for column in features.ADDED[name]:
            assert column in LABELS["zh"], f"{column} ({name}) has no Chinese label"
            assert column in LABELS["en"], f"{column} ({name}) has no English label"


# ---------- truncation and abstention ----------


def test_a_truncated_signal_list_says_what_it_left_out():
    """Five features shown out of thirty-seven, summing to the whole move, reads as though those
    five are the move. The remainder has to be on screen for the arithmetic to be complete."""
    text = " ".join(render(pack()))
    assert "remaining 34 inputs" in text


def test_cancelling_features_get_a_sentence_saying_so_and_no_list():
    lines = render(
        pack(
            driver_features={
                "allocation": "proportional-within-block",
                "cancelled": True,
                "top": [("Position", 5.0, 0.0), ("TyreLife", -4.99, 0.0)],
                "other": {"terms": 0, "in_z": 0.0, "in_points": 0.0},
                "offsetting": 9.99,
            }
        )
    )
    text = " ".join(lines)
    assert "largely offset" in text
    assert "Largest signals" not in text


def test_a_quiet_lap_says_so_briefly():
    lines = render(
        pack(
            probability={"before": 0.61, "after": 0.611, "change": 0.001},
            driver_features={
                "allocation": "proportional-within-block",
                "cancelled": False,
                "top": [],
                "other": {"terms": 0, "in_z": 0.0, "in_points": 0.0},
                "offsetting": 0.001,
            },
        )
    )
    assert any("steady" in line for line in lines)
    assert not any("points came from" in line for line in lines)


def test_a_lap_whose_signals_cancelled_is_still_explained():
    """A net move of nothing is not the same as nothing happening. A pit stop and a safety car
    cancelling each other out is the most interesting lap of the race, and the first version
    reported it as "steady" and stopped."""
    lines = render(pack(probability={"before": 0.34, "after": 0.341, "change": 0.001}))
    text = " ".join(lines)
    assert "largely cancelled" in text
    assert "Largest signals" in text, "the signals are still named"


# ---------- eligibility ----------


def test_a_car_leaving_the_field_is_not_called_a_retirement():
    """The snapshot says a car is no longer in the lap's field. It does not say why, and on the
    last lap the reason is the chequered flag."""
    lines = render(pack(eligibility={"left": ["PER"], "joined": []}))
    line = next(line for line in lines if "PER" in line)
    assert "denominator" in line
    assert "retire" not in line.lower()


# ---------- the standing picture ----------


def test_a_rivals_share_is_never_quoted_as_his_win_probability():
    """A driver on 70% with a rival on 20% gives that rival a 67% share of what the leader does
    not hold. Printed alone it reads as "he has a 67% chance" - wrong by a factor of three."""
    with_level = pack()
    with_level["level"] = {
        "driver": "NOR",
        "probability": 0.26,
        "threats": [{"driver": "VER", "share": 0.69, "probability": 0.51, "margin": -0.7, "features": []}],
    }
    line = render_level(with_level)[0]
    assert "51.0%" in line, "the rival's own probability is stated"
    assert "share of the 74.0% he does not hold" in line, "the share says what it is a share of"
    assert "69.0% of it" in line


def test_no_level_block_means_no_sentence_rather_than_a_guess():
    assert render_level(pack()) == []
