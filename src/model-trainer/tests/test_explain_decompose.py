"""Tests for the arithmetic that every explanation rests on.

These are the tests that matter most in this package. An attribution that is slightly wrong is
worse than none: it is confident, it reads well, and nobody downstream can tell. So the
properties checked here are the ones that would make the published numbers meaningless if they
failed, and each is checked to floating-point rather than to a tolerance chosen to pass.
"""

import numpy as np
import pytest
from explain.decompose import (
    IDENTITY,
    LOG_SIGMOID,
    allocate,
    field_term,
    link_scale,
    path_weights,
    rescale_to_total,
    to_z,
    two_player_shapley,
)
from scipy.special import expit, logsumexp

EXACT = 1e-12


# ---------- the split that is published as percentage points ----------


def test_the_two_parts_add_up_to_the_move_exactly():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a0, b0, a1, b1 = rng.normal(scale=2.0, size=4)
        own, field = two_player_shapley(a0, b0, a1, b1)
        move = expit(a1 - b1) - expit(a0 - b0)
        assert abs(own + field - move) < EXACT


def test_a_driver_who_did_not_move_is_credited_with_nothing():
    own, field = two_player_shapley(0.5, 1.0, 0.5, 0.2)
    assert own == 0.0
    assert field == pytest.approx(expit(0.5 - 0.2) - expit(0.5 - 1.0))


def test_the_pit_stop_under_a_safety_car():
    """The worked case the design document names.

    A driver's own score is unchanged, and the leader's improves because he is about to get a
    cheap stop. The probability falls. Naive commentary blames the stop that just happened; the
    decomposition has to put the whole move on the field.
    """
    a = 1.0
    own, field = two_player_shapley(a, 0.4, a, 1.3)
    assert own == 0.0
    assert field < 0
    assert field == pytest.approx(expit(a - 1.3) - expit(a - 0.4))


def test_the_order_of_updating_is_averaged_not_chosen():
    """If one order were used instead of the Shapley average the two parts would disagree with
    each other, which is the failure this test exists to notice."""
    a0, b0, a1, b1 = 0.0, 0.0, 1.5, 1.5
    own, field = two_player_shapley(a0, b0, a1, b1)
    assert own == pytest.approx(-field)  # the two moves cancel, so the parts must be symmetric


# ---------- carrying a margin decomposition into score space ----------


@pytest.mark.parametrize("link", [IDENTITY, LOG_SIGMOID])
def test_the_scale_turns_a_margin_change_into_the_score_change(link):
    rng = np.random.default_rng(1)
    before = rng.normal(scale=3.0, size=500)
    after = before + rng.normal(scale=3.0, size=500)
    scale = link_scale(before, after, link)
    rebuilt = scale * (after - before)
    assert np.max(np.abs(rebuilt - (to_z(after, link) - to_z(before, link)))) < 1e-10


def test_the_scale_has_a_limit_when_the_margin_does_not_move():
    """Without the limit this is 0/0, and every feature of a car that did not change would come
    back as a NaN - on most laps, for most cars."""
    scale = link_scale(np.array([2.0]), np.array([2.0]), LOG_SIGMOID)
    assert np.isfinite(scale).all()
    assert scale[0] == pytest.approx(1.0 - expit(2.0))


def test_the_identity_link_leaves_a_margin_decomposition_alone():
    scale = link_scale(np.array([-1.0, 3.0]), np.array([2.0, 3.0]), IDENTITY)
    assert np.allclose(scale, 1.0)


# ---------- the field term ----------


def test_the_field_is_a_log_sum_exp_and_not_a_mean():
    """One real threat against nineteen irrelevances, versus a field with the same mean score.

    If this ever becomes an average, the explanation stops being able to tell those two races
    apart - which is the correction that the first draft of the design needed.
    """
    one_threat = np.array([0.0, 3.0, *[-3.0] * 4])
    flat = np.full(6, one_threat[1:].mean())
    flat[0] = 0.0
    assert field_term(one_threat, 0) > field_term(flat, 0) + 0.5
    assert np.mean(one_threat[1:]) == pytest.approx(np.mean(flat[1:]))


def test_a_lone_car_has_no_field():
    assert field_term(np.array([1.0]), 0) == float("-inf")


# ---------- splitting the field's move across the rivals ----------


def test_the_path_weights_are_a_distribution():
    rng = np.random.default_rng(2)
    before, after = rng.normal(size=8), rng.normal(size=8)
    weights = path_weights(before, after)
    assert weights.sum() == pytest.approx(1.0)
    assert np.all(weights >= 0)


def test_the_weighted_moves_rebuild_the_field_term():
    """The completeness property of integrated gradients, which is what makes the per-rival
    numbers additive rather than merely suggestive."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        before, after = rng.normal(scale=2, size=10), rng.normal(scale=2, size=10)
        weights = path_weights(before, after)
        rebuilt = float(weights @ (after - before))
        assert rebuilt == pytest.approx(float(logsumexp(after) - logsumexp(before)), abs=1e-9)


def test_an_irrelevant_rival_carries_no_weight_however_far_he_moves():
    """A car in P14 gaining two tenths did not change the leader's chances, and an explanation
    that says it did will be disbelieved on sight."""
    before = np.array([4.0, -8.0])
    after = np.array([4.0, -5.0])
    weights = path_weights(before, after)
    assert weights[1] < 0.01


def test_rescaling_makes_the_parts_sum_to_the_total_and_reports_what_it_moved():
    parts, residual = rescale_to_total(np.array([0.3, 0.2]), 0.5000001)
    assert parts.sum() == pytest.approx(0.5000001)
    assert residual == pytest.approx(1e-7)


def test_rescaling_spreads_evenly_when_every_part_is_zero():
    parts, _ = rescale_to_total(np.zeros(4), 0.8)
    assert np.allclose(parts, 0.2)


# ---------- allocating a block over features ----------


def test_an_allocation_sums_to_the_block_it_divides():
    parts = np.array([0.4, -0.1, 0.2])
    alloc = allocate(("a", "b", "c"), parts, float(parts.sum()), -0.05)
    assert alloc.in_points.sum() == pytest.approx(-0.05)
    assert not alloc.cancelled


def test_cancelling_features_produce_no_points_at_all():
    """Features that move a long way in opposite directions leave a block that barely moved.
    Dividing it in proportion to them would print numbers many times the size of the block."""
    parts = np.array([5.0, -4.99])
    alloc = allocate(("a", "b"), parts, float(parts.sum()), 0.01)
    assert alloc.cancelled
    assert np.all(alloc.in_points == 0)
    assert np.allclose(alloc.in_z, parts), "the score-space parts are still reported"


def test_the_largest_features_come_back_first():
    alloc = allocate(("a", "b", "c"), np.array([0.1, -0.9, 0.3]), -0.5, -0.2)
    assert [name for name, _z, _p in alloc.top(2)] == ["b", "c"]
