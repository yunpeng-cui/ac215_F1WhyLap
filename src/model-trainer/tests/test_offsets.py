"""Tests for the shrunk per-driver correction layer.

The properties worth guarding are the ones that make the layer honest rather than the ones that
make it accurate: that it reduces to the base model when it has learned nothing, that a driver it
has never seen gets nothing, that a race cannot vote once per lap, and that the prior actually
shrinks. An offset layer that quietly fails any of these would still produce plausible numbers.
"""

import numpy as np
import pandas as pd
import pytest
from offsets import PROGRESS_POINTS, DriverOffsets, snapshot_rows


def make_frame(
    races: int = 30,
    drivers: int = 6,
    laps: int = 20,
    winner: str | None = None,
    seed: int = 0,
    from_races: int = 5,
) -> pd.DataFrame:
    """Races where the base model gives everyone the same chance.

    A flat base is the clearest setting to read an offset off: any departure from uniform that
    the layer learns came from the outcomes, not from the base model.
    """
    rng = np.random.default_rng(seed)
    names = [f"d{i}" for i in range(drivers)]
    rows = []
    for r in range(races):
        champion = winner or names[rng.integers(drivers)]
        for lap in range(1, laps + 1):
            for name in names:
                rows.append(
                    {
                        "Season": 2024,
                        "Round": r + 1,
                        "LapNumber": lap,
                        "DriverId": name,
                        "RaceProgress": lap / laps,
                        "base_prob": 1.0 / drivers,
                        "won": int(name == champion),
                        "base_from_races": from_races,
                    }
                )
    return pd.DataFrame(rows)


# ---------- the layer reduces to the base model ----------


def test_zero_offsets_reproduce_the_base_model_exactly():
    """The whole point of the multiplicative form: the correction can only be credited with
    what it adds, so with nothing learned it must change nothing."""
    frame = make_frame()
    layer = DriverOffsets()
    layer.offsets_ = {}
    assert np.allclose(layer.transform(frame), frame["base_prob"].to_numpy())


def test_corrected_probabilities_sum_to_one_within_each_lap():
    frame = make_frame(races=10)
    layer = DriverOffsets(sigma=1.0).fit(frame)
    frame = frame.assign(corrected=layer.transform(frame))
    totals = frame.groupby(["Season", "Round", "LapNumber"])["corrected"].sum()
    assert np.allclose(totals.to_numpy(), 1.0)


def test_an_uneven_base_is_preserved_in_the_ordering_when_offsets_are_zero():
    frame = make_frame(races=4, drivers=4)
    rng = np.random.default_rng(1)
    frame["base_prob"] = rng.uniform(0.05, 0.5, len(frame))
    layer = DriverOffsets()
    layer.offsets_ = dict.fromkeys(frame["DriverId"].unique(), 0.0)
    out = layer.transform(frame)
    first_lap = frame[(frame.Round == 1) & (frame.LapNumber == 1)]
    base_order = first_lap["base_prob"].rank().to_numpy()
    new_order = pd.Series(out[first_lap.index]).rank().to_numpy()
    assert np.array_equal(base_order, new_order)


# ---------- what it learns ----------


def test_a_driver_who_wins_more_than_the_base_says_gets_a_positive_offset():
    frame = make_frame(races=40, drivers=5, winner="d0")
    layer = DriverOffsets(sigma=1.0).fit(frame)
    table = layer.table().set_index("DriverId")
    assert table.loc["d0", "delta"] > 0
    assert table.loc["d0", "delta"] > table.loc["d1", "delta"]
    assert table.loc["d0", "odds_multiplier"] > 1.0


def test_the_correction_improves_on_a_base_model_that_is_wrong_in_a_learnable_way():
    frame = make_frame(races=40, drivers=5, winner="d0")
    layer = DriverOffsets(sigma=1.0).fit(frame)
    truth = frame["won"].to_numpy()

    def brier(p):
        return float(np.mean((p - truth) ** 2))

    assert brier(layer.transform(frame)) < brier(frame["base_prob"].to_numpy())


def test_a_flat_truth_leaves_the_offsets_near_zero():
    """When every driver wins equally often the base model is already right, and the layer
    should decline to invent differences."""
    rng = np.random.default_rng(3)
    frame = make_frame(races=60, drivers=4, seed=int(rng.integers(1000)))
    layer = DriverOffsets(sigma=0.25).fit(frame)
    assert max(abs(v) for v in layer.offsets_.values()) < 0.5


# ---------- shrinkage ----------


def test_a_tighter_prior_shrinks_the_offsets():
    frame = make_frame(races=40, drivers=5, winner="d0")
    loose = DriverOffsets(sigma=1.0).fit(frame)
    tight = DriverOffsets(sigma=0.05).fit(frame)
    assert abs(tight.offsets_["d0"]) < abs(loose.offsets_["d0"])


def test_a_driver_with_little_support_is_shrunk_harder_than_one_with_plenty():
    """Partial pooling is the whole reason for this layer: an estimate has to earn its distance
    from zero, and 2 races cannot earn as much as 40."""
    many = make_frame(races=40, drivers=4, winner="d0")
    few = make_frame(races=40, drivers=4, winner="d0", seed=7)
    # d3 wins only twice, at the very end; d0 wins the other 38.
    few.loc[few.Round > 38, "won"] = (few.loc[few.Round > 38, "DriverId"] == "d3").astype(int)
    few.loc[few.Round <= 38, "won"] = (few.loc[few.Round <= 38, "DriverId"] == "d0").astype(int)
    layer = DriverOffsets(sigma=0.3).fit(few)
    assert abs(layer.offsets_["d3"]) < abs(layer.offsets_["d0"])
    assert DriverOffsets(sigma=0.3).fit(many).offsets_["d0"] > 0


def test_a_driver_never_seen_in_the_fit_gets_no_correction():
    frame = make_frame(races=20, drivers=4, winner="d0")
    layer = DriverOffsets(sigma=0.5).fit(frame)
    debut = frame.head(4).copy()
    debut["DriverId"] = "rookie"
    assert np.allclose(layer.delta(debut["DriverId"]), 0.0)


# ---------- the protocol it refuses to break ----------


@pytest.mark.parametrize("column", ["base_prob", "won", "base_from_races", "DriverId"])
def test_fitting_without_the_required_columns_is_an_error_not_a_guess(column):
    frame = make_frame(races=5)
    with pytest.raises(ValueError, match=column):
        DriverOffsets().fit(frame.drop(columns=[column]))


def test_predictions_made_with_no_earlier_races_are_not_used():
    """A base prediction trained on nothing is not out-of-fold evidence, it is a prior."""
    frame = make_frame(races=20, drivers=4, winner="d0")
    frame.loc[frame.Round <= 18, "base_from_races"] = 0
    layer = DriverOffsets(sigma=1.0).fit(frame)
    assert layer.n_races_ == 2, "races whose base prediction saw no history must be dropped"


# ---------- one race, one vote per snapshot ----------


def test_only_the_chosen_progress_points_are_fitted_on():
    frame = make_frame(races=5, drivers=4, laps=20)
    sample = snapshot_rows(frame)
    per_race = sample.groupby(["Season", "Round"])["LapNumber"].nunique()
    assert (per_race <= len(PROGRESS_POINTS)).all()


def test_a_longer_race_does_not_contribute_more_snapshots():
    short = make_frame(races=1, drivers=4, laps=10)
    long = make_frame(races=1, drivers=4, laps=70)
    long["Round"] = 2
    both = pd.concat([short, long], ignore_index=True)
    counts = snapshot_rows(both).groupby("Round")["LapNumber"].nunique()
    assert counts.loc[1] == counts.loc[2]


def test_adding_laps_to_a_race_does_not_change_what_is_learned():
    """A driver's offset is constant through a race, so pooling laps would count one outcome
    dozens of times and make the estimate look far better supported than it is."""
    sparse = DriverOffsets(sigma=0.5).fit(make_frame(races=25, drivers=4, laps=10, winner="d0"))
    dense = DriverOffsets(sigma=0.5).fit(make_frame(races=25, drivers=4, laps=60, winner="d0"))
    assert sparse.offsets_["d0"] == pytest.approx(dense.offsets_["d0"], rel=0.15)


# ---------- the hierarchical version ----------


def make_hier_frame(races: int = 40, drivers: int = 5, laps: int = 20, winner: str = "d0") -> pd.DataFrame:
    frame = make_frame(races=races, drivers=drivers, laps=laps, winner=winner)
    # Two constructors, so a team-season term has something to separate.
    frame["TeamId"] = np.where(frame["DriverId"].isin(["d0", "d1"]), "alpha", "beta")
    return frame


def test_zeroing_the_extra_priors_reduces_it_to_the_simple_layer():
    """The comparison between the two is only fair if one is a special case of the other."""
    from offsets import HierarchicalOffsets

    frame = make_hier_frame()
    simple = DriverOffsets(sigma=0.3).fit(frame)
    full = HierarchicalOffsets(sigma=0.3, sigma_team=0.0, sigma_stage=0.0).fit(frame)
    for name in simple.offsets_:
        assert full.offsets_[name] == pytest.approx(simple.offsets_[name], abs=1e-3)


def test_the_stage_term_is_shrunk_harder_than_the_level_by_default():
    from offsets import HierarchicalOffsets

    layer = HierarchicalOffsets()
    assert layer.sigma_stage < layer.sigma


def test_a_team_that_wins_in_one_season_only_does_not_move_the_driver_term():
    """The point of the team-season term: a car that was strong for one year should be charged
    to that car-year, not to the driver's long-run effect."""
    from offsets import HierarchicalOffsets

    frame = make_hier_frame(races=40, winner="d0")
    frame["Season"] = np.where(frame["Round"] <= 20, 2023, 2024)
    # alpha wins everything in 2023 and nothing in 2024.
    frame["won"] = np.where(
        frame["Season"] == 2023, (frame["DriverId"] == "d0").astype(int), (frame["DriverId"] == "d4").astype(int)
    )
    layer = HierarchicalOffsets(sigma=0.3, sigma_team=0.5, sigma_stage=0.05).fit(frame)
    assert layer.team_offsets_["alpha@2023"] > layer.team_offsets_["alpha@2024"]


def test_the_corrected_probabilities_still_sum_to_one_within_a_lap():
    from offsets import HierarchicalOffsets

    frame = make_hier_frame(races=12)
    layer = HierarchicalOffsets(sigma=0.5, sigma_team=0.5, sigma_stage=0.2).fit(frame)
    frame = frame.assign(corrected=layer.transform(frame))
    totals = frame.groupby(["Season", "Round", "LapNumber"])["corrected"].sum()
    assert np.allclose(totals.to_numpy(), 1.0)


def test_an_unseen_driver_and_an_unseen_team_both_get_nothing():
    from offsets import HierarchicalOffsets

    frame = make_hier_frame(races=20)
    layer = HierarchicalOffsets(sigma=0.5, sigma_team=0.5).fit(frame)
    # A whole lap: renormalising within a partial lap would correctly change the numbers, and
    # that would be the test's fault rather than the layer's.
    first = frame[(frame.Round == 1) & (frame.LapNumber == 1)]
    novel = first.copy()
    novel["DriverId"], novel["TeamId"], novel["Season"] = "rookie", "newteam", 2099
    assert np.allclose(layer.transform(novel), novel["base_prob"].to_numpy())


def test_fitting_without_a_team_column_is_an_error():
    from offsets import HierarchicalOffsets

    with pytest.raises(ValueError, match="TeamId"):
        HierarchicalOffsets().fit(make_hier_frame(races=5).drop(columns=["TeamId"]))
