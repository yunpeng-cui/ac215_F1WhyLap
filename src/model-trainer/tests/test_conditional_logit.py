"""Tests for the conditional logit.

The properties worth protecting are the ones that motivated the model: probabilities that sum to
one inside a lap without rescaling, a denominator that follows the field as cars retire, and a
podium figure derived from the same scores as the win figure rather than from a second model.
"""

import numpy as np
import pytest
from conditional_logit import ConditionalLogit, _group_bounds, _softmax


def lap(scores_feature: list[float], winner: int, group: str = "g1"):
    """One lap snapshot: a single feature per driver and the index of the one who won."""
    X = np.array(scores_feature, dtype=float).reshape(-1, 1)
    y = np.zeros(len(scores_feature))
    y[winner] = 1.0
    return X, y, np.array([group] * len(scores_feature))


def stack(*laps):
    Xs, ys, gs = zip(*laps, strict=True)
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)


# ---------- helpers ----------


def test_group_bounds_finds_contiguous_blocks():
    assert _group_bounds(np.array(["a", "a", "b", "b", "b"])) == [(0, 2), (2, 5)]


def test_group_bounds_handles_an_empty_input():
    assert _group_bounds(np.array([])) == []


def test_softmax_sums_to_one_and_survives_large_scores():
    out = _softmax(np.array([1000.0, 1001.0, 999.0]))
    assert np.isclose(out.sum(), 1.0)
    assert np.all(np.isfinite(out))


def test_softmax_of_identical_scores_is_uniform():
    assert np.allclose(_softmax(np.zeros(4)), 0.25)


# ---------- the property the model exists for ----------


def test_probabilities_sum_to_one_within_a_lap_without_rescaling():
    X, y, g = stack(lap([3.0, 2.0, 1.0], winner=0, group="a"), lap([1.0, 5.0], winner=1, group="b"))
    model = ConditionalLogit(l2=0.01).fit(X, y, groups=g)
    win = model.predict_proba(X, groups=g)[:, 1]
    assert np.isclose(win[:3].sum(), 1.0)
    assert np.isclose(win[3:].sum(), 1.0)


def test_the_denominator_follows_the_field_when_a_car_retires():
    """Three cars on one lap, two on the next: each lap must still total one."""
    X, y, g = stack(lap([2.0, 1.0, 0.0], winner=0, group="lap1"), lap([2.0, 1.0], winner=0, group="lap2"))
    model = ConditionalLogit(l2=0.01).fit(X, y, groups=g)
    win = model.predict_proba(X, groups=g)[:, 1]
    assert np.isclose(win[:3].sum(), 1.0) and np.isclose(win[3:].sum(), 1.0)
    # The same driver is more likely to win against fewer rivals.
    assert win[3] > win[0]


def test_a_feature_shift_applied_to_every_car_in_a_lap_cancels():
    """Track temperature moves every car together; it cannot change who wins."""
    X, y, g = stack(lap([3.0, 2.0, 1.0], winner=0))
    model = ConditionalLogit(l2=0.01).fit(X, y, groups=g)
    base = model.predict_proba(X, groups=g)[:, 1]
    shifted = model.predict_proba(X + 10.0, groups=g)[:, 1]
    assert np.allclose(base, shifted)


def test_the_model_learns_which_direction_wins():
    laps = [lap([5.0, 1.0], winner=0, group=f"g{i}") for i in range(20)]
    X, y, g = stack(*laps)
    model = ConditionalLogit(l2=1e-4).fit(X, y, groups=g)
    assert model.coef_[0] > 0  # the higher feature belongs to the winner
    win = model.predict_proba(X, groups=g)[:, 1]
    assert win[0] > win[1]


def test_a_stronger_ridge_penalty_shrinks_the_weights():
    laps = [lap([5.0, 1.0], winner=0, group=f"g{i}") for i in range(20)]
    X, y, g = stack(*laps)
    weak = ConditionalLogit(l2=1e-4).fit(X, y, groups=g).coef_[0]
    strong = ConditionalLogit(l2=10.0).fit(X, y, groups=g).coef_[0]
    assert abs(strong) < abs(weak)


# ---------- degenerate input ----------


def test_a_lap_with_no_winner_is_skipped_rather_than_poisoning_the_fit():
    good = [lap([5.0, 1.0], winner=0, group=f"g{i}") for i in range(10)]
    X, y, g = stack(*good)
    orphan_X = np.array([[9.0], [9.0]])
    full_X = np.vstack([X, orphan_X])
    full_y = np.concatenate([y, [0.0, 0.0]])  # nobody won this one
    full_g = np.concatenate([g, ["orphan", "orphan"]])
    model = ConditionalLogit(l2=1e-4).fit(full_X, full_y, groups=full_g)
    assert model.n_groups_ == 10
    assert model.coef_[0] > 0


def test_a_single_car_lap_carries_no_information():
    X, y, g = stack(lap([5.0, 1.0], winner=0, group="a"), lap([3.0], winner=0, group="solo"))
    model = ConditionalLogit(l2=1e-4).fit(X, y, groups=g)
    assert model.n_groups_ == 1


def test_missing_groups_is_an_error_not_a_silent_wrong_answer():
    X, y, _ = stack(lap([2.0, 1.0], winner=0))
    with pytest.raises(ValueError, match="groups"):
        ConditionalLogit().fit(X, y)


def test_mismatched_group_length_is_reported():
    X, y, _ = stack(lap([2.0, 1.0], winner=0))
    with pytest.raises(ValueError, match="rows"):
        ConditionalLogit().fit(X, y, groups=np.array(["a"]))


# ---------- podium derived from the same scores ----------


def test_podium_probability_sums_to_three_within_a_lap():
    X, y, g = stack(lap([5.0, 4.0, 3.0, 2.0, 1.0, 0.0], winner=0))
    model = ConditionalLogit(l2=1e-4, podium_samples=4000).fit(X, y, groups=g)
    podium = model.predict_podium_proba(X, groups=g)[:, 1]
    assert podium.sum() == pytest.approx(3.0, abs=0.01)


def test_podium_is_ordered_the_same_way_as_the_win_probability():
    X, y, g = stack(lap([5.0, 4.0, 3.0, 2.0, 1.0, 0.0], winner=0))
    model = ConditionalLogit(l2=1e-4, podium_samples=4000).fit(X, y, groups=g)
    podium = model.predict_podium_proba(X, groups=g)[:, 1]
    assert np.all(np.diff(podium) <= 0.02), "a stronger car must not have a lower podium chance"


def test_a_field_of_three_or_fewer_is_all_podium():
    X, y, g = stack(lap([5.0, 1.0, 0.0], winner=0))
    model = ConditionalLogit(l2=1e-4).fit(X, y, groups=g)
    assert np.allclose(model.predict_podium_proba(X, groups=g)[:, 1], 1.0)


def test_podium_probability_always_exceeds_win_probability():
    X, y, g = stack(lap([5.0, 4.0, 3.0, 2.0, 1.0, 0.0], winner=0))
    model = ConditionalLogit(l2=1e-4, podium_samples=4000).fit(X, y, groups=g)
    win = model.predict_proba(X, groups=g)[:, 1]
    podium = model.predict_podium_proba(X, groups=g)[:, 1]
    assert np.all(podium >= win - 1e-9)


def test_podium_sampling_is_reproducible():
    X, y, g = stack(lap([5.0, 4.0, 3.0, 2.0, 1.0, 0.0], winner=0))
    model = ConditionalLogit(l2=1e-4, podium_samples=500, random_state=7).fit(X, y, groups=g)
    first = model.predict_podium_proba(X, groups=g)
    second = model.predict_podium_proba(X, groups=g)
    assert np.allclose(first, second)
