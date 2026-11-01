"""The same explanation, read out of all three candidate models.

The point of these tests is that the three agree on what they are explaining even though they
disagree about almost everything else - a linear score, a tree margin and a sum of shape
functions all have to come back as parts that rebuild the probability actually displayed.

Each model is fitted on a small synthetic season where the car in front usually wins, which is
enough structure for the fits to be non-degenerate without being slow.
"""

import numpy as np
import pandas as pd
import pytest
from backtest import Config, conditional_logit_factory
from ebm import EBMModel
from explain import evidence, explain_change, explain_level, scorer_for
from gbm import LightGBMModel

NUMERIC = ["Position", "GapToLeader", "TyreLife", "laps_since_pit"]
CATEGORICAL = ["Compound"]
COLUMNS = NUMERIC + CATEGORICAL
CHEAP_EBM = {"outer_bags": 1, "inner_bags": 0, "max_rounds": 40, "max_bins": 32, "learning_rate": 0.25}
CHEAP_GBM = {"n_estimators": 30, "num_leaves": 7, "min_child_samples": 20}


def season(laps: int = 60, drivers: int = 10, seed: int = 0):
    """Lap snapshots with a leader who usually wins, in lap-major order."""
    rng = np.random.default_rng(seed)
    rows, won, groups, names = [], [], [], []
    for lap in range(laps):
        quality = rng.normal(size=drivers)
        order = np.argsort(-quality)
        for rank, who in enumerate(order):
            rows.append(
                {
                    "Position": float(rank + 1),
                    "GapToLeader": float(rank) * 1.8 + rng.normal() * 0.2,
                    "TyreLife": float(rng.integers(1, 30)),
                    "laps_since_pit": float(rng.integers(0, 25)),
                    "Compound": rng.choice(["SOFT", "MEDIUM", "HARD"]),
                }
            )
            won.append(1 if rank == 0 else 0)
            groups.append(lap)
            names.append(f"DRV{who:02d}")
    return pd.DataFrame(rows), np.array(won), np.array(groups), names


def fitted(kind: str):
    X, y, groups, names = season()
    if kind == "condlogit":
        model = conditional_logit_factory(NUMERIC, CATEGORICAL, Config(params={"l2": 1e-5}))
        model.fit(X[COLUMNS], y, groups=groups)
    elif kind == "ebm":
        model = EBMModel(NUMERIC, CATEGORICAL, params=CHEAP_EBM).fit(X[COLUMNS], y)
    else:
        model = LightGBMModel(NUMERIC, CATEGORICAL, params=CHEAP_GBM, monotone=False).fit(X[COLUMNS], y)
    return model, X, groups, names


def lap_of(X, groups, names, lap: int):
    mask = groups == lap
    return X[mask].reset_index(drop=True), [n for n, keep in zip(names, mask, strict=True) if keep]


KINDS = ["condlogit", "lightgbm", "ebm"]


# ---------- the parts have to rebuild the model ----------


@pytest.mark.parametrize("kind", KINDS)
def test_the_contributions_rebuild_the_score_the_model_produced(kind):
    """Nothing downstream means anything if this fails: every later step assumes the parts are
    the score, not an approximation of it."""
    model, X, groups, names = fitted(kind)
    scorer = scorer_for(model, COLUMNS)
    frame, drivers = lap_of(X, groups, names, 0)
    scorer.score(frame, drivers).verify()


@pytest.mark.parametrize("kind", KINDS)
def test_the_scores_reproduce_the_probabilities_on_screen(kind):
    """The softmax over `z` has to equal what the backtest normalises and displays."""
    model, X, groups, names = fitted(kind)
    frame, drivers = lap_of(X, groups, names, 3)
    scored = scorer_for(model, COLUMNS).score(frame, drivers)
    from_scores = np.exp(scored.z - scored.z.max())
    from_scores = from_scores / from_scores.sum()

    if kind == "condlogit":
        shown = model.predict_proba(frame[COLUMNS], groups=np.zeros(len(frame)))[:, 1]
    else:
        raw = model.predict_proba(frame[COLUMNS])[:, 1]
        shown = raw / raw.sum()
    assert np.allclose(from_scores, shown, atol=1e-9)


def test_the_linear_model_is_explained_in_the_original_columns_not_the_one_hot():
    """The conditional logit is fitted on a one-hot expansion. If the explanation kept those
    columns it would talk about `Compound_SOFT`, which the other two models do not have, and the
    three would stop being comparable for no gain."""
    model, X, groups, names = fitted("condlogit")
    frame, drivers = lap_of(X, groups, names, 0)
    scored = scorer_for(model, COLUMNS).score(frame, drivers)
    assert set(scored.terms) == set(COLUMNS)


# ---------- the move ----------


@pytest.mark.parametrize("kind", KINDS)
def test_the_published_split_adds_up_to_the_move_for_every_driver(kind):
    model, X, groups, names = fitted(kind)
    scorer = scorer_for(model, COLUMNS)
    before = scorer.score(*lap_of(X, groups, names, 5))
    after = scorer.score(*lap_of(X, groups, names, 6))
    for driver in before.drivers:
        change = explain_change(before, after, driver)
        assert abs(change.driver_points + change.field_points - change.change) < 1e-9


@pytest.mark.parametrize("kind", KINDS)
def test_the_feature_parts_add_up_to_the_block_they_divide(kind):
    model, X, groups, names = fitted(kind)
    scorer = scorer_for(model, COLUMNS)
    before = scorer.score(*lap_of(X, groups, names, 2))
    after = scorer.score(*lap_of(X, groups, names, 3))
    change = explain_change(before, after, before.drivers[0])
    assert change.driver_features.in_z.sum() == pytest.approx(change.delta_a, abs=1e-9)
    if not change.driver_features.cancelled:
        assert change.driver_features.in_points.sum() == pytest.approx(change.driver_points, abs=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_the_field_move_splits_into_three_named_pieces(kind):
    model, X, groups, names = fitted(kind)
    scorer = scorer_for(model, COLUMNS)
    before = scorer.score(*lap_of(X, groups, names, 8))
    after = scorer.score(*lap_of(X, groups, names, 9))
    change = explain_change(before, after, before.drivers[1])
    assert change.field_move.departures == 0.0 and change.field_move.arrivals == 0.0
    assert abs(change.field_move.residual) < 1e-9
    assert sum(change.field_move.per_rival.values()) == pytest.approx(change.field_move.movement, abs=1e-9)


# ---------- a car leaving the denominator ----------


@pytest.mark.parametrize("kind", KINDS)
def test_a_retirement_is_reported_as_a_retirement(kind):
    """The most common reason a probability jumps. Narrating it as the driver improving would be
    exactly the failure the eligibility channel exists to prevent."""
    model, X, groups, names = fitted(kind)
    scorer = scorer_for(model, COLUMNS)
    before = scorer.score(*lap_of(X, groups, names, 10))
    frame, drivers = lap_of(X, groups, names, 11)
    survivors = [d for d in drivers if d != drivers[0]]
    keep = [i for i, d in enumerate(drivers) if d != drivers[0]]
    after = scorer.score(frame.iloc[keep].reset_index(drop=True), survivors)

    driver = [d for d in before.drivers if d in set(survivors)][0]
    change = explain_change(before, after, driver)
    assert change.left == (drivers[0],)
    assert change.field_move.departures < 0, "losing a rival can only shrink the denominator"
    change.check()


# ---------- the standing picture ----------


@pytest.mark.parametrize("kind", KINDS)
def test_the_threat_shares_are_a_distribution_over_the_rivals(kind):
    model, X, groups, names = fitted(kind)
    frame, drivers = lap_of(X, groups, names, 4)
    scored = scorer_for(model, COLUMNS).score(frame, drivers)
    level = explain_level(scored, scored.drivers[0], top_rivals=len(drivers) - 1)
    assert sum(t.share for t in level.threats) == pytest.approx(1.0)
    assert level.probability == pytest.approx(np.exp(scored.z[0]) / np.exp(scored.z).sum())


@pytest.mark.parametrize("kind", KINDS)
def test_a_pairwise_margin_is_made_of_the_features(kind):
    """`z_i - z_k` is a single scalar multiple of `m_i - m_k`, so the margin against a named
    rival decomposes exactly even for the two models with a link function."""
    model, X, groups, names = fitted(kind)
    frame, drivers = lap_of(X, groups, names, 4)
    scored = scorer_for(model, COLUMNS).score(frame, drivers)
    level = explain_level(scored, scored.drivers[0], top_rivals=1)
    threat = level.threats[0]
    rival = scored.index(threat.driver)
    from explain import link_scale

    scale = float(link_scale(scored.margin[rival], scored.margin[0], scored.link))
    parts = scale * (scored.contrib[0] - scored.contrib[rival])
    assert parts.sum() == pytest.approx(threat.margin, abs=1e-9)


# ---------- the pack ----------


@pytest.mark.parametrize("kind", KINDS)
def test_the_pack_records_which_model_and_which_cutoff(kind):
    """An explanation is only true of one model at one cutoff. A pack that does not say which is
    not re-checkable, and an unre-checkable explanation is not evidence."""
    model, X, groups, names = fitted(kind)
    scorer = scorer_for(model, COLUMNS)
    before = scorer.score(*lap_of(X, groups, names, 1))
    after = scorer.score(*lap_of(X, groups, names, 2))
    change = explain_change(before, after, before.drivers[0])
    pack = evidence((2024, 20, 2), f"{kind}@test", "2024-10-27T20:31:00Z", change)
    assert pack["model_version"] == f"{kind}@test"
    assert pack["as_of"] == "2024-10-27T20:31:00Z"
    assert pack["driver_features"]["allocation"] == "proportional-within-block"
    assert pack["blocks"]["driver"] + pack["blocks"]["field"] == pytest.approx(pack["probability"]["change"], abs=1e-9)
